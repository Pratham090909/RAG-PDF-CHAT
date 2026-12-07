"""Command-line interface.

    rag-pdf chat data/report.pdf
    rag-pdf eval data/report.pdf --set both --unanswerable --judge
    rag-pdf eval data/report.pdf --set both --retrieval-only --no-expand   # no API key needed

Options left out fall back to RAG_* environment variables, then to the defaults in Config.
"""

import argparse
import io
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import asdict
from getpass import getpass
from typing import Any

from .chat import ChatSession
from .config import Config
from .errors import RAGError
from .evaluator import Evaluator
from .llm import LLMClient
from .logging_utils import setup_logging
from .pipeline import RAGPipeline, Source

logger = logging.getLogger(__name__)

# Command-line options that map one-to-one onto Config fields.
CONFIG_OPTIONS = (
    "llm_model",
    "final_k",
    "expand_queries",
    "table_mode",
    "section_headers",
    "judge_model",
    "log_level",
    "log_format",
)


def _common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("pdf", help="path to the PDF file")
    parser.add_argument("--model", dest="llm_model", help="Groq model name")
    parser.add_argument("--final-k", type=int, help="passages sent to the model")
    parser.add_argument(
        "--no-expand",
        dest="expand_queries",
        action="store_false",
        default=None,
        help="skip the keyword rewrite of each question",
    )
    parser.add_argument(
        "--table-mode",
        choices=["text", "both"],
        help="text: tables as page text only; both: also append them as markdown",
    )
    parser.add_argument(
        "--no-section-headers",
        dest="section_headers",
        action="store_false",
        default=None,
        help="don't prefix chunks with their ITEM / Note heading",
    )
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-format", choices=["text", "json"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-pdf", description="Chat with a PDF")
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="interactive chat with a PDF")
    _common_options(chat)

    ev = sub.add_parser("eval", help="measure retrieval and answer quality")
    _common_options(ev)
    ev.add_argument("--data", default="eval_data.json", help="evaluation questions (JSON)")
    ev.add_argument(
        "--set", dest="eval_set", default="eval_set", choices=["eval_set", "test_set", "both"]
    )
    ev.add_argument(
        "--unanswerable",
        action="store_true",
        help="also run the questions the document cannot answer",
    )
    ev.add_argument(
        "--judge",
        action="store_true",
        help="also grade answers with an LLM judge (correctness and faithfulness)",
    )
    ev.add_argument("--judge-model", dest="judge_model", help="Groq model for the judge")
    ev.add_argument(
        "--retrieval-only",
        action="store_true",
        help="score retrieval only; with --no-expand this makes no LLM calls (no API key)",
    )
    ev.add_argument("--output", help="also write the full results to this JSON file")
    ev.add_argument("--verbose", action="store_true", help="print every answer")
    return parser


def config_from_args(args: argparse.Namespace) -> Config:
    """Only options given on the command line override the environment."""
    overrides: dict[str, Any] = {
        f: getattr(args, f) for f in CONFIG_OPTIONS if getattr(args, f, None) is not None
    }
    return Config(**overrides)


def _format_source(source: Source) -> str:
    return f"[{source.ref}] page {source.page}" if source.ref else f"page {source.page}"


def run_chat(args: argparse.Namespace, config: Config) -> None:
    api_key = config.api_key() or getpass("Enter your GROQ API key: ")

    print("Loading models...")
    pipeline = RAGPipeline(config, api_key=api_key)
    print(f"Reading {args.pdf}...")
    pipeline.index_pdf(args.pdf)
    print(f"Indexed {pipeline.n_pages} pages into {pipeline.n_chunks} passages.")
    print("Ask a question. Commands: /reset (clear memory), exit\n")

    session = ChatSession(pipeline)
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question == "/reset":
            session.reset()
            print("Conversation cleared.\n")
            continue

        try:
            answer = session.ask(question)
        except Exception as exc:  # e.g. retired model, network or rate-limit errors
            logger.exception("question failed")
            print(f"\nRequest failed: {exc}\n")
            continue

        print(f"\nAnswer: {answer.text}")
        if answer.sources:
            print("Sources: " + ", ".join(_format_source(s) for s in answer.sources))
        print()


def run_eval(args: argparse.Namespace, config: Config) -> None:
    pipeline = RAGPipeline(config)
    pipeline.index_pdf(args.pdf)
    judge = None
    if args.judge and not args.retrieval_only:
        judge = LLMClient(config, model=config.judge_model or config.llm_model)
    evaluator = Evaluator(pipeline, final_k=config.final_k, judge=judge)

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    output: dict[str, Any] = {"config": _run_settings(config, args)}

    names = ["eval_set", "test_set"] if args.eval_set == "both" else [args.eval_set]
    for name in names:
        print(f"\n===== {name} =====")
        report = evaluator.run(
            Evaluator.load_cases(args.data, name), generate=not args.retrieval_only
        )
        report.print(verbose=args.verbose)
        output[name] = report.to_dict()

    if args.unanswerable and not args.retrieval_only:
        print("\n===== unanswerable questions =====")
        results = evaluator.check_unanswerable(data["unanswerable"])
        Evaluator.print_unanswerable(results)
        output["unanswerable"] = [asdict(r) for r in results]

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"\nResults written to {args.output}")


def _run_settings(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    """What produced these numbers, saved next to them. Never includes the API key."""
    settings = config.model_dump(exclude={"groq_api_key"})
    settings.update(judge=args.judge, retrieval_only=args.retrieval_only, pdf=args.pdf)
    return settings


def safe_console() -> None:
    """Print characters the console can't encode as "?" instead of crashing.

    Windows consoles often use cp1252, which has no glyph for characters such as the
    narrow no-break space that models put inside numbers.
    """
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    safe_console()
    args = build_parser().parse_args(argv)
    try:
        config = config_from_args(args)
        setup_logging(config.log_level, config.log_format)
        if args.command == "chat":
            run_chat(args, config)
        else:
            run_eval(args, config)
    except (RAGError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

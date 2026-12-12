"""Command-line interface.

    rag-pdf chat data/report.pdf
    rag-pdf eval data/report.pdf --set all --unanswerable --judge
    rag-pdf eval data/report.pdf --set both --retrieval-only --no-expand   # no API key needed
    rag-pdf serve                         # web UI on http://127.0.0.1:5000
    rag-pdf serve --auth                  # with sign-in, for a shared server
    rag-pdf users add alice               # create an account for --auth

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
from typing import TYPE_CHECKING, Any

from .chat import ChatSession
from .config import Config
from .errors import ConfigurationError, RAGError
from .evaluator import CaseResult, Evaluator, UnanswerableResult
from .llm import LLMClient
from .logging_utils import setup_logging
from .pipeline import RAGPipeline, Source

if TYPE_CHECKING:
    from .web.settings import WebSettings

logger = logging.getLogger(__name__)

# Question sets in the evaluation file; "followups" are multi-turn conversations.
EVAL_SETS = ("eval_set", "test_set", "followups")

# Command-line options that map one-to-one onto Config fields.
CONFIG_OPTIONS = (
    "llm_model",
    "final_k",
    "expand_queries",
    "table_mode",
    "section_headers",
    "table_captions",
    "judge_model",
    "cache_index",
    "log_level",
    "log_format",
)


def _common_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("pdf", help="path to the PDF file")
    parser.add_argument(
        "--no-cache",
        dest="cache_index",
        action="store_false",
        default=None,
        help="rebuild the index instead of loading it from .rag_cache/",
    )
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
    parser.add_argument(
        "--no-table-captions",
        dest="table_captions",
        action="store_false",
        default=None,
        help="don't prefix chunks that start inside a table with the table's caption",
    )
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    parser.add_argument("--log-format", choices=["text", "json"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-pdf", description="Chat with a PDF")
    sub = parser.add_subparsers(dest="command", required=True)

    chat = sub.add_parser("chat", help="interactive chat with a PDF")
    _common_options(chat)
    chat.add_argument(
        "--no-stream",
        dest="stream",
        action="store_false",
        help="print each answer when it is complete instead of as it is written",
    )

    ev = sub.add_parser("eval", help="measure retrieval and answer quality")
    _common_options(ev)
    ev.add_argument("--data", default="eval_data.json", help="evaluation questions (JSON)")
    ev.add_argument(
        "--set",
        dest="eval_set",
        default="eval_set",
        choices=[*EVAL_SETS, "both", "all"],
        help="both: eval_set and test_set; all: also the follow-up questions",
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
    ev.add_argument(
        "--resume",
        metavar="RESULTS_JSON",
        help="continue an earlier run: reuse its results for questions that completed "
        "and run the rest; results are written back to this file unless --output is given",
    )
    ev.add_argument("--verbose", action="store_true", help="print every answer")

    srv = sub.add_parser("serve", help="web UI for chatting with PDFs")
    srv.add_argument("--data-dir", help="folder with PDFs; uploads go here (default: data)")
    srv.add_argument("--host", default="127.0.0.1", help="address to listen on")
    srv.add_argument("--port", type=int, default=5000)
    srv.add_argument("--max-upload-mb", type=int)
    srv.add_argument(
        "--auth",
        action="store_true",
        default=None,
        help="require sign-in, with a folder of PDFs per user (needs RAG_WEB_SECRET_KEY)",
    )
    srv.add_argument("--model", dest="llm_model", help="Groq model name")
    srv.add_argument("--final-k", type=int, help="passages sent to the model")
    srv.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    srv.add_argument("--log-format", choices=["text", "json"])

    usr = sub.add_parser("users", help="manage web app accounts")
    usr.add_argument("action", choices=["add", "set-password", "delete", "list"])
    usr.add_argument("username", nargs="?")
    usr.add_argument("--users-db", help="account database (default: RAG_WEB_USERS_DB)")
    usr.add_argument("--data-dir", help="folder with the users' PDFs (default: RAG_WEB_DATA_DIR)")
    usr.add_argument(
        "--conversations-db",
        help="saved conversations (default: RAG_WEB_CONVERSATIONS_DB, else in --data-dir)",
    )
    usr.add_argument(
        "--password-stdin",
        action="store_true",
        help="read the password from standard input instead of prompting (for scripts)",
    )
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
    from_cache = pipeline.index_pdf(args.pdf)
    source = " (loaded from cache)" if from_cache else ""
    print(f"Indexed {pipeline.n_pages} pages into {pipeline.n_chunks} passages{source}.")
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

        ask_and_print(session, question, stream=args.stream)


def ask_and_print(session: ChatSession, question: str, stream: bool = True) -> None:
    """One chat turn: the answer is printed as it streams in, then its sources."""
    printed: list[str] = []

    def show(piece: str) -> None:
        if not printed:
            print("\nAnswer: ", end="")
        printed.append(piece)
        print(piece, end="", flush=True)

    try:
        answer = session.ask(question, on_token=show if stream else None)
    except RAGError as exc:  # e.g. rate limit or timeout after all retries
        print(f"\nRequest failed: {exc}\n")
        return
    except Exception as exc:  # unexpected: keep the chat alive, log the traceback
        logger.exception("question failed")
        print(f"\nRequest failed: {exc}\n")
        return

    if printed:
        print()
        if not answer.found:  # the model wrote text but flagged it as not found
            print(answer.text)
    else:
        print(f"\nAnswer: {answer.text}")
    if answer.sources:
        print("Sources: " + ", ".join(_format_source(s) for s in answer.sources))
    print()


def run_eval(args: argparse.Namespace, config: Config) -> int:
    settings = _run_settings(config, args)
    previous = _load_previous(args.resume, settings) if args.resume else {}
    output_path = args.output or args.resume

    pipeline = RAGPipeline(config)
    pipeline.index_pdf(args.pdf)
    judge = None
    if args.judge and not args.retrieval_only:
        judge = LLMClient(config, model=config.judge_model or config.llm_model)
    evaluator = Evaluator(pipeline, final_k=config.final_k, judge=judge)

    with open(args.data, encoding="utf-8") as f:
        data = json.load(f)
    # sets this run does not touch keep their earlier results
    output: dict[str, Any] = {**previous, "config": settings}

    names = {"both": ["eval_set", "test_set"], "all": list(EVAL_SETS)}.get(
        args.eval_set, [args.eval_set]
    )
    for name in names:
        print(f"\n===== {name} =====")
        cases = Evaluator.load_cases(args.data, name)
        if args.retrieval_only and any(c.history for c in cases):
            print("skipped: follow-up questions are rewritten by the LLM, so they need it")
            continue
        earlier = [CaseResult.from_dict(r) for r in previous.get(name, {}).get("results", [])]
        report = evaluator.run(cases, generate=not args.retrieval_only, previous=earlier)
        report.print(verbose=args.verbose)
        output[name] = report.to_dict()

    if args.unanswerable and not args.retrieval_only:
        print("\n===== unanswerable questions =====")
        questions = data["unanswerable"]
        earlier_u = [UnanswerableResult(**r) for r in previous.get("unanswerable", [])]
        results = evaluator.check_unanswerable(questions, previous=earlier_u)
        Evaluator.print_unanswerable(results, total=len(questions))
        output["unanswerable"] = [asdict(r) for r in results]

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"\nResults written to {output_path}")
    if evaluator.stopped:
        print(f"\nThe run stopped early: {evaluator.stopped}", file=sys.stderr)
        if output_path:
            print(
                f"Finish it later with the same command plus --resume {output_path}: "
                "questions already scored are not run again.",
                file=sys.stderr,
            )
        return 1
    return 0


# Settings that don't change results, so a run may be resumed with different values.
_RESUME_IGNORED = {
    "log_level",
    "log_format",
    "cache_dir",
    "cache_index",
    "llm_timeout",
    "llm_max_retries",
    "retrieval_only",
}


def _load_previous(path: str, settings: dict[str, Any]) -> dict[str, Any]:
    """Results of an earlier run, checked to come from the same settings."""
    try:
        with open(path, encoding="utf-8") as f:
            previous: dict[str, Any] = json.load(f)
    except FileNotFoundError:
        return {}  # nothing to resume yet: start a fresh run that writes this file
    old = previous.get("config", {})
    changed = sorted(
        k
        for k in set(old) | set(settings)
        if k not in _RESUME_IGNORED and old.get(k) != settings.get(k)
    )
    if changed:
        raise ConfigurationError(
            f"{path} was produced with different settings ({', '.join(changed)}), "
            "so its results can't be combined with this run."
        )
    return previous


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def web_settings(**overrides: Any) -> "WebSettings":
    """WebSettings from the environment plus the options given on the command line."""
    from pydantic import ValidationError

    from .web.settings import WebSettings

    try:
        return WebSettings(**{k: v for k, v in overrides.items() if v is not None})
    except ValidationError as exc:
        messages = "; ".join(str(e["msg"]).removeprefix("Value error, ") for e in exc.errors())
        raise ConfigurationError(messages) from None


def run_serve(args: argparse.Namespace, config: Config) -> None:
    from .web import create_app  # Flask is only needed for this command

    settings = web_settings(
        data_dir=args.data_dir, max_upload_mb=args.max_upload_mb, auth=args.auth
    )
    if args.host not in LOOPBACK and not settings.auth:
        raise ConfigurationError(
            f"Refusing to listen on {args.host} without sign-in: anyone who can reach this "
            "machine could use the app and your Groq key. Add --auth (see 'rag-pdf users'), "
            "or keep the default host 127.0.0.1."
        )
    app = create_app(config, settings)
    mode = "sign-in required" if settings.auth else "local, no sign-in"
    print(f"RAG PDF Chat on http://{args.host}:{args.port}  ({mode}; Ctrl+C to stop)")
    if settings.auth and not settings.secure_cookies:
        print(
            "Note: session cookies are also sent over plain HTTP. Behind HTTPS, set "
            "RAG_WEB_SECURE_COOKIES=true.",
            file=sys.stderr,
        )
    # debug stays off: the Werkzeug debugger would let any visitor run code.
    # For production use a WSGI server instead (see rag_pdf/web/wsgi.py and the Dockerfile).
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


def _read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\r\n")
    password = getpass("Password: ")
    if getpass("Repeat the password: ") != password:
        raise ConfigurationError("The passwords don't match.")
    return password


def run_users(args: argparse.Namespace) -> None:
    import shutil

    from .web.accounts import AccountError, UserStore
    from .web.conversations import ConversationStore

    # accounts are managed whether or not the server has sign-in turned on right now
    settings = web_settings(
        users_db=args.users_db,
        data_dir=args.data_dir,
        conversations_db=args.conversations_db,
        auth=False,
    )
    store = UserStore(settings.users_db)
    if args.action == "list":
        accounts = store.list()
        for username, created in accounts:
            print(f"{username:32} created {created}")
        if not accounts:
            print("No accounts yet. Create one with: rag-pdf users add <username>")
        return
    if not args.username:
        raise ConfigurationError(f"'rag-pdf users {args.action}' needs a username.")
    try:
        if args.action == "add":
            user = store.add(args.username, _read_password(args.password_stdin))
            print(f"Created {user.username}.")
        elif args.action == "set-password":
            store.set_password(args.username, _read_password(args.password_stdin))
            print(f"Changed the password of {args.username}. Their sessions are signed out.")
        else:
            user = store.delete(args.username)
            folder = settings.user_dir(user.id)
            shutil.rmtree(folder, ignore_errors=True)
            if settings.conversations_path.exists():
                ConversationStore(settings.conversations_path).delete_owner(user.id)
            print(f"Deleted {user.username}, their documents ({folder}) and conversations.")
    except AccountError as exc:
        raise ConfigurationError(str(exc)) from None


def _run_settings(config: Config, args: argparse.Namespace) -> dict[str, Any]:
    """What produced these numbers, saved next to them. Never includes the API key."""
    settings = config.model_dump(mode="json", exclude={"groq_api_key"})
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
        elif args.command == "serve":
            run_serve(args, config)
        elif args.command == "users":
            run_users(args)
        else:
            return run_eval(args, config)
    except (RAGError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

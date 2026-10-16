"""Interactive chat with a PDF.   Usage:  python main.py data/your_file.pdf"""

import argparse
import os
from getpass import getpass

from dotenv import load_dotenv

from rag_pdf import ChatSession, Config, RAGPipeline


def ensure_api_key() -> None:
    load_dotenv()
    if not os.environ.get("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = getpass("Enter your GROQ API key: ")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a PDF")
    parser.add_argument("pdf", help="path to the PDF file")
    parser.add_argument("--model", default=Config.llm_model, help="Groq model name")
    parser.add_argument("--final-k", type=int, default=Config.final_k,
                        help="passages sent to the model")
    parser.add_argument("--no-expand", action="store_true",
                        help="skip the keyword rewrite of each question")
    args = parser.parse_args()

    ensure_api_key()
    config = Config(llm_model=args.model, final_k=args.final_k,
                    expand_queries=not args.no_expand)

    print("Loading models...")
    pipeline = RAGPipeline(config)
    print(f"Reading {args.pdf}...")
    pipeline.index_pdf(args.pdf)
    print(f"Indexed {pipeline.n_pages} pages into {pipeline.n_chunks} passages.")
    print("Ask a question. Commands: /reset (clear memory), exit\n")

    session = ChatSession(pipeline)
    while True:
        question = input("You: ").strip()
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
            print(f"\nRequest failed: {exc}\n")
            continue

        print(f"\nAnswer: {answer.text}")
        if answer.sources:
            print("Sources: " + ", ".join(f"page {s.page}" for s in answer.sources))
        print()


if __name__ == "__main__":
    main()

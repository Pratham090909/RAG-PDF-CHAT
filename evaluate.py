"""Run the evaluation sets.   Usage:  python evaluate.py data/your_file.pdf --set test_set"""

import argparse
import json

from dotenv import load_dotenv

from rag_pdf import Config, Evaluator, RAGPipeline

DATA = "eval_data.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers")
    parser.add_argument("pdf", help="path to the PDF the eval sets were written for")
    parser.add_argument("--set", default="eval_set", choices=["eval_set", "test_set", "both"])
    parser.add_argument("--final-k", type=int, default=Config.final_k)
    parser.add_argument("--no-expand", action="store_true")
    parser.add_argument("--unanswerable", action="store_true",
                        help="also run the questions the document cannot answer")
    parser.add_argument("--verbose", action="store_true", help="print every answer")
    args = parser.parse_args()

    load_dotenv()
    pipeline = RAGPipeline(Config(final_k=args.final_k, expand_queries=not args.no_expand))
    pipeline.index_pdf(args.pdf)
    evaluator = Evaluator(pipeline, final_k=args.final_k)

    names = ["eval_set", "test_set"] if args.set == "both" else [args.set]
    for name in names:
        print(f"\n===== {name} =====")
        evaluator.run(Evaluator.load_cases(DATA, name)).print(verbose=args.verbose)

    if args.unanswerable:
        print("\n===== unanswerable questions =====")
        with open(DATA, encoding="utf-8") as f:
            evaluator.check_unanswerable(json.load(f)["unanswerable"])


if __name__ == "__main__":
    main()

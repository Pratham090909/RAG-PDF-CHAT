"""Run the evaluation sets.   Usage:  python evaluate.py data/your_file.pdf --set test_set

Kept for convenience; equivalent to ``rag-pdf eval data/your_file.pdf ...``.
"""

import sys

from rag_pdf.cli import main

if __name__ == "__main__":
    sys.exit(main(["eval", *sys.argv[1:]]))

"""Interactive chat with a PDF.   Usage:  python main.py data/your_file.pdf

Kept for convenience; equivalent to ``rag-pdf chat data/your_file.pdf``.
"""

import sys

from rag_pdf.cli import main

if __name__ == "__main__":
    sys.exit(main(["chat", *sys.argv[1:]]))

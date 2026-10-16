# Chat with a PDF

Hybrid retrieval (BM25 + vectors), cross-encoder reranking, query rewriting,
conversation memory and page citations, organised as classes.

## Setup (VS Code)

1. Open this folder in VS Code (File > Open Folder).
2. Create a virtual environment and install packages (Terminal > New Terminal):
   ```
   python -m venv .venv
   .venv\Scripts\activate          # Windows
   source .venv/bin/activate       # macOS / Linux
   pip install -r requirements.txt
   ```
3. Pick the interpreter: Ctrl+Shift+P > "Python: Select Interpreter" > `.venv`.
4. Copy `.env.example` to `.env` and put your Groq key in it.
5. Put your PDF in `data/`.

## Run

```
python main.py data/tsla-20251231-gen.pdf
python evaluate.py data/tsla-20251231-gen.pdf --set both --unanswerable
```
Or press F5 and choose a configuration from `.vscode/launch.json`.

## Structure

| File | Class | Job |
|---|---|---|
| `rag_pdf/config.py` | `Config` | every setting in one place |
| `rag_pdf/loader.py` | `PDFLoader` | pages + tables to Documents |
| `rag_pdf/chunker.py` | `SectionChunker` | split at ITEM headings, then by size |
| `rag_pdf/retriever.py` | `Tokenizer`, `HybridRetriever`, `Reranker` | search and rerank |
| `rag_pdf/llm.py` | `LLMClient`, `QueryRewriter` | Groq calls and question rewriting |
| `rag_pdf/pipeline.py` | `RAGPipeline`, `Answer`, `Source` | index, retrieve, generate |
| `rag_pdf/chat.py` | `ChatSession` | conversation memory |
| `rag_pdf/evaluator.py` | `Evaluator`, `EvalCase` | recall and accuracy scoring |

Use it from your own code:

```python
from rag_pdf import RAGPipeline, ChatSession

pipeline = RAGPipeline()
pipeline.index_pdf("data/report.pdf")
print(pipeline.ask("Where is the company headquartered?").text)
```

`expected_pages` in `eval_data.json` are 0-based PDF page indices. Sources
printed in the chat are 1-based (page numbers as a PDF viewer shows them).

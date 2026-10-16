# RAG-PDF-CHAT

A retrieval-augmented generation (RAG) assistant that answers questions about a PDF and **cites the pages its answers come from**. Built and tested on a 139-page SEC 10-K filing, where numbers, tables and legal sections make naive RAG fail in interesting ways.

```
You: What was Tesla's total revenue for fiscal year 2025?
Answer: Tesla's total revenue for fiscal year 2025 was $94.827 billion.
Sources: page 53, page 96, page 54

You: How does that compare to the previous year?
Answer: Revenue fell in 2025 versus the prior year: $94.827 billion vs $97.690 billion
in 2024, a decrease of roughly $2.86 billion (about 3%).
Sources: page 53, page 34, page 54
```

The second question never names Tesla or revenue. The assistant rewrites follow-ups into standalone questions using conversation memory.

## Features

- **Hybrid retrieval**: BM25 keyword search and FAISS vector search, merged with weighted reciprocal-rank fusion.
- **Cross-encoder reranking** of the merged candidates before they reach the LLM.
- **Query rewriting**: the LLM turns a question into document-style keywords ("Where is Tesla headquartered?" becomes "Tesla principal executive offices"), and the rewrite is fused with the original query.
- **Table-aware PDF parsing**: tables are extracted and kept as markdown, so figures stay next to their row and column labels.
- **Section-based chunking**: pages are split at `ITEM n.` headings before size-based chunking, so short sections like "Item 4. Mine Safety Disclosures" get their own chunk.
- **Page citations** for every answer, and an explicit "not found" response when the document doesn't contain the answer.
- **Conversation memory** with follow-up question rewriting.
- **Evaluation harness** that measures retrieval recall and answer accuracy.

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[PDFLoader<br/>text + tables]
    B --> C[SectionChunker]
    C --> D[(BM25 index<br/>+ FAISS index)]
    Q[Question] --> R[QueryRewriter]
    R --> D
    D --> F[Rank fusion]
    F --> G[Cross-encoder<br/>reranker]
    G --> H[LLM answer<br/>+ page citations]
```

| Class | File | Responsibility |
|---|---|---|
| `Config` | `rag_pdf/config.py` | every setting in one place |
| `PDFLoader` | `rag_pdf/loader.py` | pages and tables into documents |
| `SectionChunker` | `rag_pdf/chunker.py` | split at ITEM headings, then by size |
| `Tokenizer`, `HybridRetriever`, `Reranker` | `rag_pdf/retriever.py` | hybrid search and reranking |
| `LLMClient`, `QueryRewriter` | `rag_pdf/llm.py` | Groq calls and question rewriting |
| `RAGPipeline` | `rag_pdf/pipeline.py` | index, retrieve, generate |
| `ChatSession` | `rag_pdf/chat.py` | conversation memory |
| `Evaluator` | `rag_pdf/evaluator.py` | recall and accuracy scoring |

## Setup

You need Python 3.11 or 3.12 and a free [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/Pratham090909/RAG-PDF-CHAT.git
cd RAG-PDF-CHAT

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Create a `.env` file in the project folder (copy `.env.example`):

```
GROQ_API_KEY=your_key_here
```

Put a PDF in the `data/` folder. The evaluation questions are written for Tesla's FY2025 10-K, which you can download from [SEC EDGAR](https://www.sec.gov/edgar) or Tesla's investor relations page. Save it as `data/tsla-20251231-gen.pdf`.

## Usage

Chat with a PDF:

```bash
python main.py data/tsla-20251231-gen.pdf
```

Type a question at the `You:` prompt. Commands: `/reset` clears the conversation memory, `exit` quits. Options: `--final-k 8` (passages sent to the model), `--no-expand` (skip the query rewrite), `--model <groq model>`.

Run the evaluation:

```bash
python evaluate.py data/tsla-20251231-gen.pdf --set both --unanswerable
```

Use it as a library:

```python
from rag_pdf import RAGPipeline

pipeline = RAGPipeline()
pipeline.index_pdf("data/report.pdf")
answer = pipeline.ask("Where is the company headquartered?")
print(answer.text, [s.page for s in answer.sources])
```

## Results

Evaluated with keyword matching on the answers and page matching on retrieval (`eval_data.json`).

| Test set | Retrieval recall | Answer accuracy |
|---|---|---|
| 10-question dev set (used while tuning) | 70% before fixes, **100%** after | **100%** after fixes |
| 14 held-out questions (not used for tuning) | 86% | 93% |
| 3 unanswerable questions | n/a | 3/3 correctly answered "not found" |

Held-out numbers were measured at 5 retrieved passages. The default is now 8. The 10-question set was used to debug the pipeline, so the held-out score is the fairer measure.

## What I learned

Most of the improvement came from debugging retrieval, not from changing the model:

- **BM25 was case-sensitive.** The default tokenizer never matched a lowercase query like "mine safety disclosures" to the heading "Mine Safety Disclosures". A lowercase, punctuation-stripping tokenizer fixed it.
- **Long mixed pages hide small sections.** Item 2, 3 and 4 of the filing sit on one page with cybersecurity text. Splitting at `ITEM` headings gave each section a clean chunk that the reranker scores well.
- **A bad query rewrite can hurt.** Taking the maximum reranker score across the original and rewritten query let a poor rewrite push the right page out. Fusing the two rankings fixed that.
- **Some failures were in the eval, not the retriever.** Models sometimes emit non-breaking spaces inside numbers, which broke keyword matching, and several facts appear legitimately on more than one page.

## Limitations

- Scanned PDFs are not supported (no OCR).
- Section splitting targets SEC-style `ITEM n.` headings. On other documents it does nothing, and chunking falls back to size-based splitting.
- Evaluation uses keyword matching, which can mark a correct answer wrong when it is worded differently. An LLM judge would be more accurate.
- The index is rebuilt each time the program starts.

## Roadmap

- Web interface with PDF upload and deployment
- Save and reload the vector index
- LLM-based answer grading
- Generic heading detection for non-SEC documents

## Tech stack

Python, LangChain components, FAISS, rank_bm25, Sentence-Transformers (all-MiniLM-L6-v2 embeddings, ms-marco-MiniLM cross-encoder), pdfplumber, Groq API.

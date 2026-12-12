# RAG-PDF-CHAT

A retrieval-augmented generation (RAG) assistant that answers questions about a PDF and **cites the pages its answers come from**. Built and tested on a 139-page SEC 10-K filing, where numbers, tables and legal sections make naive RAG fail in interesting ways.

```
You: What was Tesla's total revenue for fiscal year 2025?
Answer: Tesla's total revenue for fiscal year 2025 was $94,827 million (approximately
$94.83 billion) [1] [7].
Sources: [1] page 53, [7] page 34
```

Each `[n]` points at the passage the fact came from, and the sources list only the passages the answer actually cites. Follow-up questions such as "How does that compare to the previous year?" work too: the assistant rewrites them into standalone questions using conversation memory.

## Features

- **Hybrid retrieval**: BM25 keyword search and FAISS vector search, merged with weighted reciprocal-rank fusion.
- **Cross-encoder reranking** of the merged candidates before they reach the LLM, fused with the search ranking (`search_rank_weight`, default 0.5) so a table the small cross-encoder scores poorly can't sink from the top of the search results out of the top 8.
- **Query rewriting**: the LLM turns a question into document-style keywords ("Where is Tesla headquartered?" becomes "Tesla principal executive offices"), and the rewrite is fused with the original query.
- **Table-aware PDF parsing**: tables are kept as laid out in the page text, where each figure stays on the line with its row label and below its year headers. Appending pdfplumber's markdown version as well (`--table-mode both`) is optional: it duplicates every table and loses the column headers on this filing.
- **Section-based chunking**: pages are split at `ITEM n.` headings before size-based chunking, so short sections like "Item 4. Mine Safety Disclosures" get their own chunk.
- **Contextual section headers**: every chunk is prefixed with the ITEM or Note heading it falls under (`[Note 16 – Segment Reporting and Information about Geographic Areas]`), carried across page breaks, so a table cut from the middle of a note still says what it is about.
- **Section headings for any PDF**: in documents that aren't SEC filings, headings are found from the layout: lines set in bold or larger than the body text that read like titles. Table cells, contents-page entries and running headers are left out. Numbered headings are labelled with their parent (`[5.1.1 Memorized Secrets > 5.1.1.2 Memorized Secret Verifiers]`). SEC filings keep their wording-based headings, because their bold text is mostly table labels.
- **Table captions carried into chunks**: a chunk that starts partway through a table also gets the sentence that introduced it ("The following table presents revenues by geographic area ... (in millions):"), so rows like "United States $ 47,627" are never separated from what they measure. Financial statement titles ("Consolidated Balance Sheets (in millions)") are carried the same way.
- **Grounded citations**: passages are numbered, the model cites the ones it used inline (`[2]`), and only those passages' pages are shown as sources.
- **Structured answers**: the model replies in JSON with an explicit `found` flag, so "not in the document" is detected reliably instead of by matching a sentence.
- **Prompt-injection hardening**: document text is wrapped in delimiter tags that it cannot close, and the model is told to treat it as data.
- **Conversation memory** with follow-up rewriting. The standalone question and the keyword query come from one LLM call, so a follow-up costs two calls instead of three.
- **Evaluation harness**: 45 questions plus 6 multi-turn follow-up conversations and 7 unanswerable questions. It measures retrieval recall and MRR, keyword accuracy, an **LLM judge** for correctness and faithfulness, and abstention, and has a retrieval-only mode that needs no API key. A question whose LLM call fails is reported as an error rather than scored as a wrong answer, a used-up daily quota stops the run cleanly, and `--resume` finishes it later.
- **Index cache**: the parsed, chunked and embedded document is saved to `.rag_cache/`, keyed by a hash of the PDF and of the indexing settings. Indexing the 10-K drops from 114 s to 0.2 s on later runs. The cache is plain JSON and NumPy files, never pickle, so a tampered cache file cannot run code.
- **Streaming answers**: the answer is printed as the model writes it. An incremental parser pulls the answer text out of the model's JSON reply, including escapes split across chunks.
- **Local web app**: `rag-pdf serve` opens a browser chat with PDF upload, streamed answers, clickable citations that show the cited passage, and saved conversations you can reopen later, with their memory for follow-ups. By default it runs only on your machine.
- **Deployable with user accounts**: `rag-pdf serve --auth`, or the Docker image, adds sign-in. Each person has their own password and sees only their own PDFs and conversations, with per-user limits on uploads and questions to protect the Groq quota. Docker Compose runs it on any server, with an optional Caddy front end for automatic HTTPS.
- **Timeouts and retries**: each LLM request has a timeout (the client's default is none), and rate limits and server errors are retried with exponential backoff. A question that still fails is reported without ending the chat, and an evaluation run records the error and continues.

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
| `find_headings` | `rag_pdf/headings.py` | section headings from the layout, for any PDF |
| `Tokenizer`, `HybridRetriever`, `Reranker` | `rag_pdf/retriever.py` | hybrid search and reranking |
| `LLMClient`, `QueryRewriter` | `rag_pdf/llm.py` | Groq calls and question rewriting |
| `RAGPipeline` | `rag_pdf/pipeline.py` | index, retrieve, generate |
| `IndexStore` | `rag_pdf/index_store.py` | on-disk index cache, keyed by PDF and settings |
| `AnswerFieldStream` | `rag_pdf/streaming.py` | live answer text from a streaming JSON reply |
| `ChatSession` | `rag_pdf/chat.py` | conversation memory |
| `Evaluator` | `rag_pdf/evaluator.py` | recall and accuracy scoring |
| CLI | `rag_pdf/cli.py` | `rag-pdf chat`, `eval`, `serve` and `users` commands |
| `create_app` | `rag_pdf/web/app.py` | Flask app: JSON API, streamed answers, sign-in |
| `DocumentRegistry` | `rag_pdf/web/documents.py` | uploads, validation and background indexing |
| `UserStore` | `rag_pdf/web/accounts.py` | accounts in SQLite with scrypt password hashes |
| `ConversationStore` | `rag_pdf/web/conversations.py` | saved conversations in SQLite, per user |
| `WebSettings` | `rag_pdf/web/settings.py` | `RAG_WEB_*` settings for the web app and deployment |
| `setup_logging` | `rag_pdf/logging_utils.py` | text or JSON logs with latency and token counts |
| `RAGError` and subclasses | `rag_pdf/errors.py` | errors callers can catch |

## Setup

You need Python 3.12 and a free [Groq API key](https://console.groq.com).

```bash
git clone https://github.com/Pratham090909/RAG-PDF-CHAT.git
cd RAG-PDF-CHAT

python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -e . --no-deps
```

`requirements.txt` pins every package to an exact, tested version. `-e . --no-deps` then installs this project itself and adds the `rag-pdf` command.

Copy `.env.example` to `.env` and add your key:

```
GROQ_API_KEY=your_key_here
```

Put a PDF in the `data/` folder. The evaluation questions are written for Tesla's FY2025 10-K, which you can download from [SEC EDGAR](https://www.sec.gov/edgar) or Tesla's investor relations page. Save it as `data/tsla-20251231-gen.pdf`.

## Usage

Chat with a PDF:

```bash
rag-pdf chat data/tsla-20251231-gen.pdf      # or: python main.py data/tsla-20251231-gen.pdf
```

Type a question at the `You:` prompt. Commands: `/reset` clears the conversation memory, `exit` quits. Options: `--final-k 8` (passages sent to the model), `--no-expand` (skip the query rewrite), `--model <groq model>`, `--no-stream` (print each answer when complete), `--no-cache` (rebuild the index), `--log-level INFO` (show timings and token usage), `--log-format json`.

The first run on a PDF builds the index (about two minutes for the 139-page 10-K on a laptop CPU). Later runs load it from `.rag_cache/` in a fraction of a second. A changed PDF or changed chunking settings produce a new cache entry automatically; delete the folder to clear it.

### Web app

```bash
rag-pdf serve                    # then open http://127.0.0.1:5000
```

Pick a PDF from `data/` or upload one, wait for the **Ready** badge, and ask questions. Answers stream in as the model writes them. Click a citation such as `[2]` or a page chip to read the passage it came from. Conversations are saved after their first answer and listed under **Conversations** for the selected PDF. Click one to reopen it, with its messages and its memory for follow-ups, or **×** to delete it. **New chat** starts a fresh conversation and keeps the current one in the list. They are stored in `data/conversations.db` (`RAG_WEB_CONVERSATIONS_DB` to change it). Options: `--data-dir data`, `--port 5000`, `--max-upload-mb 50`, `--model`, `--final-k`, `--log-level INFO`.

Without `--auth` the app is meant for your own machine:

- It listens on `127.0.0.1` only, so other computers cannot reach it. Without sign-in it refuses to listen on any other address: to share it, see [Deployment](#deployment).
- Uploads must start with the PDF signature, are capped in size, are saved under a sanitized name, and are identified by a hash of their content (uploading the same file twice reuses it).
- Every state-changing request needs a custom header that another website cannot send, and pages are served with a strict Content-Security-Policy. The page builds its content without `innerHTML`, so text from a PDF or the model is never run as HTML.
- The Groq key stays in `.env` on the server and is never sent to the browser.

Run the evaluation:

```bash
# full run: every question set, LLM judge, unanswerable questions, results saved as JSON
rag-pdf eval data/tsla-20251231-gen.pdf --set all --unanswerable --judge --output results.json

# retrieval only, no LLM calls and no API key: fast check after changing parsing or chunking
rag-pdf eval data/tsla-20251231-gen.pdf --set both --retrieval-only --no-expand
```

The question sets in [`eval_data.json`](eval_data.json): `eval_set` (10 questions used while tuning), `test_set` (35 held-out questions) and `followups` (6 conversations: earlier questions are asked first, then a follow-up such as "What was it in 2024?" is scored). `--set both` runs the first two, `--set all` all three. Follow-ups need the LLM to rewrite them, so retrieval-only runs skip them.

`--judge` asks an LLM to grade each answer for **correctness** (does it convey the expected facts, allowing for different wording and rounding) and **faithfulness** (is every claim supported by the retrieved passages). The judge uses the answering model unless you pass `--judge-model`; a different model avoids a model grading its own work. `--output` saves every answer, judgement and the settings that produced them, so runs can be compared.

Free API tiers have daily token limits (Groq's free tier allows 200,000 tokens a day per model), and a full judged run of every set uses more than that. When the limit runs out, the run stops, saves what it has, and tells you how to continue:

```bash
# next day: questions already scored are reused, the rest are run
rag-pdf eval data/tsla-20251231-gen.pdf --set all --unanswerable --judge --resume results.json
```

`--resume` refuses a results file produced with different settings, so numbers from different configurations are never mixed. Limits are per model, so judging with another model (`--judge-model`) also spreads the usage.

Parsing options for experiments: `--table-mode text|both` (tables as page text only, or also as markdown), `--no-section-headers` and `--no-table-captions`.

A larger reranker can be swapped in with `RAG_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-12-v2`. On the 24 original questions (retrieval only, no query rewrite) it raised held-out MRR from 0.73 to 0.79 without changing recall, but reranking took about three times as long on a laptop CPU, so the default stays with the 6-layer model.

### Configuration

Every setting in [`rag_pdf/config.py`](rag_pdf/config.py) can be changed without editing code. Precedence: command-line option, then environment variable or `.env` line named `RAG_<SETTING>`, then the default.

```bash
RAG_FINAL_K=5 RAG_LOG_LEVEL=INFO rag-pdf chat data/report.pdf
```

Invalid values (for example `chunk_overlap` larger than `chunk_size`) are rejected at startup with a clear message.

### Logging

With `--log-level INFO`, each question logs the retrieval queries, the pages retrieved, and the latency and token counts of every LLM call:

```
12:00:01 INFO    rag_pdf.llm: llm call model=openai/gpt-oss-120b latency_ms=812.4 input_tokens=3021 output_tokens=58
12:00:01 INFO    rag_pdf.pipeline: retrieved queries=[...] candidates=41 pages=[53, 96, 54] latency_ms=1404.2
```

`--log-format json` writes one JSON object per line for log tools.

Use it as a library:

```python
from rag_pdf import Config, RAGPipeline

pipeline = RAGPipeline(Config(final_k=5))
pipeline.index_pdf("data/report.pdf")
answer = pipeline.ask("Where is the company headquartered?")
print(answer.text, [s.page for s in answer.sources])
```

## Deployment

To share the app with other people, turn on accounts. Each person signs in with their own username and password and sees only their own PDFs and conversations. There is no sign-up page: you create the accounts.

### With Docker (recommended)

Needs Docker with Compose 2.24 or later, and a machine with at least 2 GB of RAM. The image includes CPU-only PyTorch and both local models, so the container never downloads anything at start.

1. In `.env`, set `GROQ_API_KEY` and a session secret:

   ```bash
   python -c "import secrets; print(secrets.token_hex(32))"   # paste as RAG_WEB_SECRET_KEY=...
   ```

2. Build, start, and create the first account (you are asked for the password):

   ```bash
   docker compose up -d --build
   docker compose exec app rag-pdf users add alice
   ```

3. Open http://127.0.0.1:8000. This port listens on the server itself only.

Accounts, PDFs, saved conversations and the index cache live on the `rag-data` volume, so they survive rebuilds. Manage accounts with `docker compose exec app rag-pdf users list`, `set-password <name>` and `delete <name>`. Deleting an account also deletes its PDFs and conversations; changing a password signs that person out everywhere. Logs are JSON lines on standard output (`docker compose logs -f app`).

To check a deployment end to end, run the smoke test from any machine with Python. It signs in, uploads a small PDF, waits for it to be indexed, opens a chat and signs out. It asks no question, so it uses no Groq quota:

```bash
docker compose exec app rag-pdf users add smoke          # a test account
SMOKE_PASSWORD='...' python deploy/smoke_test.py --url https://chat.example.com --username smoke
docker compose exec app rag-pdf users delete smoke        # removes its test PDF too
```

### Public server with HTTPS

[`docker-compose.https.yml`](docker-compose.https.yml) puts [Caddy](https://caddyserver.com) in front of the app. Caddy gets and renews a Let's Encrypt certificate automatically. The override also makes the session cookie HTTPS-only and closes the app's own port.

On any cloud VM (for example AWS Lightsail, DigitalOcean or Hetzner, 2 GB RAM or more, Ubuntu):

1. Point a domain's DNS `A` record at the server's IP address, and open ports 80 and 443 in its firewall.
2. Install Docker ([docs.docker.com/engine/install](https://docs.docker.com/engine/install/)), then copy the project and your `.env` to the server.
3. Start it:

   ```bash
   DOMAIN=chat.example.com docker compose -f docker-compose.yml -f docker-compose.https.yml up -d --build
   docker compose exec app rag-pdf users add alice
   ```

4. Open `https://chat.example.com`.

### Without Docker

```bash
rag-pdf users add alice                 # accounts are stored in data/users.db
rag-pdf serve --auth                    # needs RAG_WEB_SECRET_KEY in .env
```

On Linux or macOS, run it under Gunicorn instead of Flask's development server: `gunicorn rag_pdf.web.wsgi:app --workers 1 --worker-class gthread --threads 16 --timeout 180`, with `RAG_WEB_AUTH=true`. Use **one worker**: conversations and rate limits live in that process's memory.

### Settings

| Variable | Default | Meaning |
|---|---|---|
| `RAG_WEB_SECRET_KEY` | none | Signs the session cookie. Required with accounts; at least 32 characters |
| `RAG_WEB_MAX_UPLOAD_MB` | 50 | Largest PDF accepted |
| `RAG_WEB_MAX_DOCUMENTS_PER_USER` | 20 | PDFs each person can keep |
| `RAG_WEB_QUESTIONS_PER_HOUR` | 60 | Questions per person per hour, which protects your Groq quota |
| `RAG_WEB_LOGIN_ATTEMPTS` | 5 | Failed sign-ins per account per 15 minutes before a pause (4 times that per IP address) |
| `RAG_WEB_SESSION_DAYS` | 7 | How long a sign-in lasts |
| `RAG_WEB_SECURE_COOKIES` | false | Send the cookie over HTTPS only. The HTTPS setup turns it on |
| `RAG_WEB_TRUST_PROXY` | false | Take the client address from the proxy. Only behind a proxy you run |

The `RAG_*` pipeline settings work in the container as well. The image is built for its two bundled models: to change `RAG_EMBEDDING_MODEL` or `RAG_RERANKER_MODEL`, change the download step in the [`Dockerfile`](Dockerfile) too, because the container runs offline.

### Security

- Passwords are stored as scrypt hashes. Signing in with an unknown username takes as long as with a wrong password, so response times don't reveal which accounts exist.
- Sessions are signed, HttpOnly, SameSite=Lax cookies. With `RAG_WEB_SECURE_COOKIES` they are also HTTPS-only, and responses carry HSTS. The sign-in form has its own CSRF token.
- Every request for another person's document or conversation returns 404, so it doesn't reveal that the item exists.
- The container runs as an unprivileged user, and only Caddy is exposed in the HTTPS setup.
- The index cache is shared and keyed by the PDF's content. Someone who uploads a PDF that another person has already uploaded gets it indexed faster, which shows that the file was uploaded before. Their documents and conversations stay private.

## Development

```bash
pip install -r requirements-dev.txt
pre-commit install          # lint and format on every commit

pytest --cov                # unit tests: offline, no API key or model downloads
ruff check . && ruff format --check .
mypy
```

The tests replace the embedding model, cross-encoder and LLM with small fakes (see [`tests/conftest.py`](tests/conftest.py)), so the suite runs in seconds. [GitHub Actions](.github/workflows/ci.yml) runs on every push and pull request:

- lint, type checks and tests on Python 3.12;
- a dependency audit ([pip-audit](https://github.com/pypa/pip-audit)) of every pinned package against known vulnerabilities. Four orjson advisories with no fixed release are ignored, with the reason, in the workflow; any other advisory fails the build;
- a Docker build, then the [smoke test](deploy/smoke_test.py) against the running container. This checks that the image starts, runs as a non-root user, and indexes a PDF with its bundled models while offline.

[Dependabot](.github/dependabot.yml) opens weekly pull requests for outdated packages, the base image and the Actions, and each one goes through the same checks.

## Results

Questions and expected answers are in [`eval_data.json`](eval_data.json). Latest run (default settings, 8 passages, answers by `openai/gpt-oss-120b`, judged by `openai/gpt-oss-20b`), with full answers, rewrites and judge reasoning in [`eval_results/2026-12-08-tesla-10k.json`](eval_results/2026-12-08-tesla-10k.json):

| Question set | Recall@8 | MRR | Keyword accuracy | Judge: correct | Judge: faithful |
|---|---|---|---|---|---|
| 10-question dev set (used while tuning) | 100% | 0.914 | 100% | 100% | 100% |
| 35 held-out questions | 94.3% | 0.703 | 94.3% | 94.3% | 100% |
| 6 follow-up conversations | 100% | 0.722 | 100% | 100% | 100% |
| 7 unanswerable questions | n/a | n/a | n/a | 7/7 declined | n/a |

- **No hallucinations in 58 questions.** Every claim was supported by the retrieved passages, and all seven questions the filing cannot answer (other years, other companies, forecasts, data it doesn't report) were declined.
- **The earlier miss is fixed.** "How much revenue did Tesla earn from the United States?" failed because the chunk holding the geographic revenue rows had lost the sentence introducing the table. Carrying table captions into chunks fixed it; all 14 of the original held-out questions are now answered correctly.
- **Follow-ups work.** All six conversations were rewritten into correct standalone questions ("What was it in 2024?" became "What was the energy generation and storage segment revenue in 2024?") and answered correctly.
- **Two misses remain, both retrieval.** "Total stockholders' equity" needs the balance sheet: hybrid search ranks it 2nd, and without the query rewrite it reaches the top 8, but the rewrite pulls in the equity incentive notes instead. "Since what year has the current auditor served Tesla?" needs one sentence at the end of the audit report. In both cases the model said it couldn't find the answer rather than guessing.

Read these numbers with care. The 21 newest held-out questions were written after the table-caption change, but the weight that fuses the search ranking into reranking was chosen by looking at all 45 single questions, so the held-out set is not fully unseen for that one setting. One held-out question moves the score by about 3 points. Two page labels were corrected after this run: the trading symbol and stock exchange also appear on page 32, where the model found them, so the run was rescored from its saved retrieved pages without new LLM calls.

### A second document

To check that the pipeline isn't tuned to one filing, [`eval_data_nist.json`](eval_data_nist.json) has 24 questions on a very different PDF: [NIST SP 800-63B](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf), the US digital identity guidelines (80 pages, public domain). Its sections are numbered bold headings, not SEC wording, and the questions use everyday words ("password") where the document uses its own terms ("memorized secret").

Retrieval only, no query rewriting (`--retrieval-only --no-expand`, no API key needed):

| Chunking | Recall@8 | MRR |
|---|---|---|
| Size-based only (before layout headings) | 95.8% (23/24) | 0.795 |
| With layout headings | 100% (24/24) | 0.790 |

The headings found the one passage that was missed before ("What is the minimum length for a password the user chooses themselves?"), and otherwise left the ranking about where it was. The bigger gain is in what the model reads: each passage now says which section it comes from. On the 10-K, the 669 chunks are identical to before, so the results above still apply.

```bash
curl -o data/nist-sp800-63b.pdf https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf
rag-pdf eval data/nist-sp800-63b.pdf --data eval_data_nist.json --retrieval-only --no-expand
```

## What I learned

Most of the improvement came from debugging retrieval, not from changing the model:

- **BM25 was case-sensitive.** The default tokenizer never matched a lowercase query like "mine safety disclosures" to the heading "Mine Safety Disclosures". A lowercase, punctuation-stripping tokenizer fixed it.
- **Long mixed pages hide small sections.** Item 2, 3 and 4 of the filing sit on one page with cybersecurity text. Splitting at `ITEM` headings gave each section a clean chunk that the reranker scores well.
- **A bad query rewrite can hurt.** Taking the maximum reranker score across the original and rewritten query let a poor rewrite push the right page out. Fusing the two rankings fixed that.
- **Some failures were in the eval, not the retriever.** Models sometimes emit non-breaking spaces inside numbers, which broke keyword matching, and several facts appear legitimately on more than one page.
- **Keyword grading is not stable across runs.** A rerun marked two correct answers wrong: "$94.83 billion" instead of "94,827", and "has no mine safety disclosures" instead of "not applicable". That is why the eval now has an LLM judge, and why the answer prompt asks for figures exactly as the filing states them.
- **A missed table was a chunking problem, not a retrieval one.** The US revenue question failed because the chunk holding the geographic revenue rows had lost the sentence that introduced the table, so nothing in it said "revenue". Hybrid search still ranked it 4th, but the reranker pushed it to 7th and the query rewrite then pushed it out of the top 8. Carrying table captions into chunks raised its reranker score from -0.45 to 2.74.
- **More table formats did not mean better retrieval.** pdfplumber's markdown tables dropped the year headers on this filing and duplicated every table. Removing them cut the index by 7% without changing retrieval on any of the 24 questions, measured with the key-free `--retrieval-only` mode.

## Limitations

- Scanned PDFs are not supported (no OCR).
- Headings from the layout need a PDF that sets them in bold or a larger font. A document whose headings look like body text gets no section labels. Outside SEC filings, chunks are split by size, not at headings.
- The full evaluation (answers and judge) covers one filing. With 35 held-out questions, one question moves the score by about 3 points. The second document is so far measured on retrieval only.
- The models still load on every start (about 10 s), even when the index comes from the cache.
- Cache entries are never deleted automatically; delete `.rag_cache/` to reclaim space.
- The deployed app runs as one process: open document indexes and rate limits are kept in memory, so after a restart each PDF is indexed again (from the cache) and the hourly question count starts over. Accounts, PDFs and saved conversations are kept. It can't be scaled out to several servers as is.
- Unit tests cover the pipeline's logic with fake models. Answer quality is measured separately by `rag-pdf eval`, which needs the real models and a Groq key.

## Roadmap

- Shared state for more than one server process (sessions in Redis, accounts in Postgres)
- Full answer and judge evaluation on the second document, and on more document types

## Tech stack

Python, Pydantic Settings, LangChain components, FAISS, rank_bm25, Sentence-Transformers (all-MiniLM-L6-v2 embeddings, ms-marco-MiniLM cross-encoder), pdfplumber, Groq API, Flask, SQLite, Gunicorn, Docker, Caddy.

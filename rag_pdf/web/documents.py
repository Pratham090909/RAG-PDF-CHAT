"""The documents the web app knows about: PDFs in the data folder plus uploads.

Each document is identified by a hash of its bytes, so the same file uploaded twice is
one document, and an id never points at a file outside the data folder.
Indexing runs in the background; the browser polls the document's status.
"""

import hashlib
import logging
import os
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from werkzeug.utils import secure_filename

from ..errors import RAGError
from ..pipeline import RAGPipeline

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"


class UploadError(ValueError):
    """The uploaded file is not acceptable (wrong type, empty, not a PDF)."""


@dataclass
class DocumentEntry:
    id: str
    name: str
    path: Path
    status: str = "new"  # new -> indexing -> ready | error
    error: str | None = None
    pages: int = 0
    chunks: int = 0
    from_cache: bool = False
    pipeline: RAGPipeline | None = None
    # one question at a time per document: the models are shared and not thread-safe
    lock: threading.Lock = field(default_factory=threading.Lock)

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "status": self.status,
            "error": self.error,
            "pages": self.pages,
            "chunks": self.chunks,
            "from_cache": self.from_cache,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class DocumentRegistry:
    def __init__(
        self,
        data_dir: str | Path,
        pipeline_factory: Callable[[], RAGPipeline],
        executor: Executor,
    ):
        self.data_dir = Path(data_dir)
        self._factory = pipeline_factory
        self._executor = executor
        self._lock = threading.Lock()
        self._entries: dict[str, DocumentEntry] = {}
        self._hash_cache: dict[tuple[str, int, int], str] = {}  # (path, size, mtime) -> id

    # ---- discovery
    def _doc_id(self, path: Path) -> str:
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in self._hash_cache:
            self._hash_cache[key] = _sha256(path)[:16]
        return self._hash_cache[key]

    def scan(self) -> list[DocumentEntry]:
        """All PDFs in the data folder, sorted by name, keeping known entries' state."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            for path in sorted(self.data_dir.glob("*.pdf"), key=lambda p: p.name.lower()):
                if path.is_file() and not path.name.startswith("."):  # skip partial uploads
                    doc_id = self._doc_id(path)
                    if doc_id not in self._entries:
                        self._entries[doc_id] = DocumentEntry(doc_id, path.name, path)
            return sorted(self._entries.values(), key=lambda e: e.name.lower())

    def get(self, doc_id: str) -> DocumentEntry | None:
        if doc_id not in self._entries:
            self.scan()
        return self._entries.get(doc_id)

    # ---- uploads
    def add_upload(self, filename: str, stream: IO[bytes]) -> DocumentEntry:
        if not filename.lower().endswith(".pdf"):
            raise UploadError("Only PDF files can be uploaded.")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(suffix=".pdf", dir=self.data_dir, prefix=".upload-")
        tmp = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as out:
                head = stream.read(len(PDF_MAGIC))
                if head != PDF_MAGIC:
                    raise UploadError("The file is not a PDF.")
                out.write(head)
                for block in iter(lambda: stream.read(1 << 20), b""):
                    out.write(block)
            doc_id = _sha256(tmp)[:16]
            existing = self.get(doc_id)
            if existing is not None:
                return existing
            name = secure_filename(filename) or "document.pdf"
            if not name.lower().endswith(".pdf"):
                name += ".pdf"
            target = self.data_dir / name
            if target.exists():
                target = self.data_dir / f"{target.stem}-{doc_id[:8]}.pdf"
            os.replace(tmp, target)
        finally:
            tmp.unlink(missing_ok=True)
        with self._lock:
            entry = DocumentEntry(doc_id, target.name, target)
            self._entries[doc_id] = entry
        # not "name": that is a LogRecord attribute, and logging refuses to overwrite it
        logger.info("pdf uploaded", extra={"document": doc_id, "file_name": target.name})
        return entry

    # ---- indexing
    def start_indexing(self, entry: DocumentEntry) -> None:
        with self._lock:
            if entry.status in {"indexing", "ready"}:
                return
            entry.status, entry.error = "indexing", None
        self._executor.submit(self._index, entry)

    def _index(self, entry: DocumentEntry) -> None:
        try:
            pipeline = self._factory()
            entry.from_cache = pipeline.index_pdf(str(entry.path))
            entry.pages, entry.chunks = pipeline.n_pages, pipeline.n_chunks
            entry.pipeline = pipeline
            entry.status = "ready"
        except (RAGError, OSError) as exc:
            entry.status, entry.error = "error", str(exc)
        except Exception as exc:  # unexpected: keep the details in the log, not the UI
            logger.exception("indexing failed", extra={"document": entry.id})
            entry.status, entry.error = "error", f"Indexing failed ({type(exc).__name__})."

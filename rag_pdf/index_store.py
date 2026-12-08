"""On-disk cache of a built index, so a PDF is parsed and embedded only once.

Parsing the 139-page 10-K takes about 40 s and embedding its chunks about 40 s more;
loading both from the cache takes well under a second.

What is stored, per cache key, in ``<cache_dir>/<key>/``:

- ``chunks.json``: chunk texts and metadata, in index order
- ``vectors.npy``: one embedding per chunk (float32)
- ``meta.json``: format version, page count and the settings behind the key

No pickle is used, so a tampered cache file cannot run code when loaded. The BM25
index is not stored: rebuilding it from the chunks takes milliseconds.

The key is a hash of the PDF's bytes and of every setting that changes the index
(parsing, chunking, embedding model). Change any of them and a new index is built;
old entries are left in place and can be deleted with the folder.
"""

import hashlib
import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document

from .chunker import CHUNKER_VERSION
from .config import Config

logger = logging.getLogger(__name__)

FORMAT_VERSION = 1
# Settings that change what gets indexed. Retrieval-time settings (final_k etc.) do not.
INDEX_SETTINGS = (
    "table_mode",
    "section_headers",
    "table_captions",
    "chunk_size",
    "chunk_overlap",
    "embedding_model",
)


@dataclass
class CachedIndex:
    n_pages: int
    chunks: list[Document]
    vectors: np.ndarray  # shape (len(chunks), embedding_dim), float32


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def cache_key(pdf_path: str | Path, config: Config) -> str:
    settings = {name: getattr(config, name) for name in INDEX_SETTINGS}
    payload = json.dumps(
        {
            "pdf": file_sha256(pdf_path),
            "settings": settings,
            "format": FORMAT_VERSION,
            "chunker": CHUNKER_VERSION,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


class IndexStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key

    def load(self, key: str) -> CachedIndex | None:
        """The cached index, or None if missing or unreadable (it is then rebuilt)."""
        folder = self.path(key)
        if not folder.is_dir():
            return None
        try:
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if meta.get("format") != FORMAT_VERSION:
                return None
            records = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
            vectors = np.load(folder / "vectors.npy", allow_pickle=False)
            chunks = [Document(page_content=r["text"], metadata=r["metadata"]) for r in records]
            if vectors.ndim != 2 or len(vectors) != len(chunks) or not chunks:
                raise ValueError(f"{len(chunks)} chunks but vectors of shape {vectors.shape}")
            return CachedIndex(int(meta["n_pages"]), chunks, vectors)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("ignoring unreadable index cache", extra={"key": key, "error": str(exc)})
            return None

    def save(
        self,
        key: str,
        index: CachedIndex,
        info: dict[str, Any] | None = None,
    ) -> None:
        """Write atomically: a crash mid-save never leaves a half-written entry behind."""
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{key}-", dir=self.root))
        try:
            records = [{"text": c.page_content, "metadata": c.metadata} for c in index.chunks]
            (tmp / "chunks.json").write_text(json.dumps(records), encoding="utf-8")
            np.save(tmp / "vectors.npy", np.asarray(index.vectors, dtype=np.float32))
            meta = {"format": FORMAT_VERSION, "n_pages": index.n_pages, **(info or {})}
            (tmp / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            target = self.path(key)
            if target.exists():
                shutil.rmtree(target)
            os.replace(tmp, target)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise

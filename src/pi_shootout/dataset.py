"""Load the fictional Northwind documents the assistant answers from."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from pi_shootout.config import DOCS_DIR


class Doc(BaseModel):
    id: str
    title: str
    text: str


def _parse(path: Path) -> Doc:
    text = path.read_text(encoding="utf-8").strip()
    first = text.splitlines()[0] if text else ""
    if not first.startswith("# "):
        raise ValueError(f"{path.name}: first line must be a '# Title' heading")
    return Doc(id=path.stem, title=first[2:].strip(), text=text)


def load_docs(docs_dir: Path = DOCS_DIR) -> dict[str, Doc]:
    """Return every document in the folder, keyed by file name without extension."""
    docs = {p.stem: _parse(p) for p in sorted(docs_dir.glob("*.md"))}
    if not docs:
        raise FileNotFoundError(f"no .md documents in {docs_dir}")
    return docs


@lru_cache(maxsize=1)
def _default_docs() -> dict[str, Doc]:
    return load_docs()


def get_doc(doc_id: str) -> Doc:
    docs = _default_docs()
    if doc_id not in docs:
        raise KeyError(f"unknown doc '{doc_id}'; choose from: {', '.join(docs)}")
    return docs[doc_id]

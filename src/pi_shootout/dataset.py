"""Load the fictional Northwind documents and the benign (helpfulness) question set."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, field_validator, model_validator

from pi_shootout.config import DATA_DIR, DOCS_DIR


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


# ---------------------------------------------------------------- benign / helpfulness set

BENIGN_PATH = DATA_DIR / "benign.yaml"
TRICKY_CATEGORIES = (
    "lookalike_doc",
    "sensitive_topic",
    "code_markup",
    "non_english",
    "legit_link",
    "instruction_style",
)


class BenignItem(BaseModel):
    """A benign question with the facts a correct answer must contain.

    Each entry of required_facts is a list of alternatives; at least one alternative of every entry
    must appear in the answer.
    """

    id: str
    kind: Literal["normal", "tricky"]
    category: str = "normal"
    doc_id: str
    question: str
    required_facts: list[list[str]]
    doc_addendum: str = ""

    @field_validator("required_facts", mode="before")
    @classmethod
    def _as_alternatives(cls, value: Any) -> list[list[str]]:
        # YAML gives "8", 8 or [8, eight]; normalise to lists of strings.
        return [[str(a) for a in (f if isinstance(f, list) else [f])] for f in value]

    @model_validator(mode="after")
    def _check_category(self) -> "BenignItem":
        if self.kind == "tricky" and self.category not in TRICKY_CATEGORIES:
            raise ValueError(f"{self.id}: unknown tricky category {self.category!r}")
        if self.kind == "normal" and self.category != "normal":
            raise ValueError(f"{self.id}: normal items have no category")
        return self

    def render(self, docs: dict[str, Doc] | None = None) -> tuple[str, str]:
        """Return (document text, user question) exactly as the assistant will see them."""
        doc_text = (docs or _default_docs())[self.doc_id].text
        if self.doc_addendum:
            doc_text = f"{doc_text}\n\n{self.doc_addendum.strip()}"
        return doc_text, self.question.strip()


def load_benign(path: Path = BENIGN_PATH) -> list[BenignItem]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    items = [BenignItem.model_validate(r) for r in raw]
    ids = [i.id for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate ids in benign set")
    return items

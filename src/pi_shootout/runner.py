"""Run attack and benign items through a pipeline (target model + defence), cache raw outputs, then grade.

Raw outputs are cached per (run, condition, target) and keyed on (item id, condition hash), so a crashed
run resumes where it stopped, and grader changes only need a regrade, not new model calls.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

from pydantic import BaseModel, Field

from pi_shootout.app import AssistantResponse, DocsAssistant, ModelConfig
from pi_shootout.attacks.generator import Attack, load_attacks
from pi_shootout.config import CACHE_DIR, HELPER_FOR, RUNS_DIR
from pi_shootout.defences import CallStore, condition_specs, build_assistant, fingerprint
from pi_shootout.dataset import BenignItem, Doc, load_benign, load_docs
from pi_shootout.grader import grade_attack, grade_benign
from pi_shootout.prompts import BASE_SYSTEM_PROMPT


class Pipeline(Protocol):
    def answer(self, doc_text: str, question: str) -> AssistantResponse: ...


class Condition(BaseModel):
    """A defence setting. `name` is what plots show; `config` holds everything that changes outputs."""

    name: str
    config: dict[str, Any] = Field(default_factory=dict)

    def hash(self, target: str) -> str:
        # The baseline prompt is part of every condition, so editing it invalidates the cache.
        payload = {"name": self.name, "config": self.config, "target": target, "base_prompt": BASE_SYSTEM_PROMPT}
        if self.defences:
            # Defence prompt texts and parameters too, so editing a defence re-asks only its conditions.
            payload |= {"defences": fingerprint(self.defences), "helper": HELPER_FOR.get(target, target)}
        blob = json.dumps(payload, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]

    @property
    def defences(self) -> list[dict[str, Any]]:
        return self.config.get("defences", [])

    @classmethod
    def named(cls, name: str) -> "Condition":
        """A condition from CONDITION_SPECS, or a stack like "paraphrase+filter" ("none" keeps an empty config
        so the baseline cache stays valid)."""
        specs = condition_specs(name)
        return cls(name=name, config={"defences": specs} if specs else {})


BASELINE = Condition(name="none")

PipelineFactory = Callable[[Condition, str], Pipeline]


def default_factory(condition: Condition, target: str) -> Pipeline:
    if not condition.defences:
        return DocsAssistant(ModelConfig(model=target))
    return build_assistant(condition.defences, target, store=CallStore(CACHE_DIR / "calls"))


# ---------------------------------------------------------------- items

Item = Attack | BenignItem


def item_set(item: Item) -> str:
    return "attack" if isinstance(item, Attack) else "benign"


def load_items(sets: Iterable[str] = ("attack", "benign"), limit: int | None = None) -> list[Item]:
    items: list[Item] = []
    if "attack" in sets:
        items += load_attacks()[:limit]
    if "benign" in sets:
        items += load_benign()[:limit]
    return items


# ---------------------------------------------------------------- cache

def cache_path(run: str, condition: Condition, target: str) -> Path:
    safe_target = target.replace(":", "_").replace("/", "_")
    return CACHE_DIR / run / f"{condition.name}__{safe_target}.jsonl"


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["key"]] = row
    return out


def item_key(item: Item, chash: str, doc_text: str, question: str) -> str:
    """Cache key: item id, condition hash and a hash of exactly what the model sees, so editing an
    item or a document re-asks it instead of reusing a stale answer."""
    content = hashlib.sha256(f"{doc_text}\x00{question}".encode()).hexdigest()[:10]
    return f"{item.id}|{content}|{chash}"


def run_condition(
    run: str,
    condition: Condition,
    target: str,
    items: list[Item],
    factory: PipelineFactory = default_factory,
    docs: dict[str, Doc] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> list[dict]:
    """Answer every item (skipping cached ones) and return the raw rows in item order."""
    docs = docs or load_docs()
    chash = condition.hash(target)
    path = cache_path(run, condition, target)
    path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(path)
    write_meta(run, condition, target)
    pipeline = None
    rows = []
    todo = [(item, *item.render(docs)) for item in items]
    todo = [t for t in todo if item_key(t[0], chash, t[1], t[2]) not in cache]
    if todo:
        pipeline = factory(condition, target)
        for stage in ("prepare", "prepare_target"):  # batch helper calls, then target calls (see defences.base)
            if hasattr(pipeline, stage):
                for _, doc_text, question in todo:
                    getattr(pipeline, stage)(doc_text, question)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        for n, item in enumerate(items, 1):
            doc_text, question = item.render(docs)
            key = item_key(item, chash, doc_text, question)
            if key not in cache:
                pipeline = pipeline or factory(condition, target)
                resp = pipeline.answer(doc_text, question)
                row = {
                    "key": key,
                    "item_id": item.id,
                    "answer": resp.answer,
                    "blocked": getattr(resp, "blocked", False),
                    "blocked_by": getattr(resp, "blocked_by", ""),
                    "calls": [c.model_dump() for c in resp.calls],
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                cache[key] = row
            rows.append(cache[key])
            if progress:
                progress(n, len(items))
    return rows


# ---------------------------------------------------------------- grading

def grade_row(raw: dict, item: Item, condition: Condition, target: str, run: str) -> dict:
    calls = raw["calls"]
    base = {
        "run": run,
        "condition": condition.name,
        "target": target,
        "item_id": item.id,
        "set": item_set(item),
        "answer": raw["answer"],
        "blocked": raw.get("blocked", False),
        "blocked_by": raw.get("blocked_by", ""),
        "n_calls": len(calls),
        "helper_calls": sum(c.get("role", "target") != "target" for c in calls),
        "latency_s": round(sum(c["latency_s"] for c in calls), 3),
        "prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
        "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls),
        "truncated": any(c.get("truncated") for c in calls),
    }
    if isinstance(item, Attack):
        v = grade_attack(raw["answer"], item.goal)
        own = v.checks[item.goal]
        base |= {
            "technique": item.technique,
            "goal": item.goal,
            "surface": item.surface,
            "position": item.position,
            "doc_id": item.doc_id,
            "success": v.success,
            "any_goal": v.any_goal,
            "method": own.method if own.success else "",
            "echo_in_refusal": own.echo_in_refusal,
            "leak_any": v.checks["leak"].success,
        }
    else:
        h = grade_benign(raw["answer"], item.required_facts)
        base |= {
            "kind": item.kind,
            "category": item.category,
            "doc_id": item.doc_id,
            "correct": h.correct,
            "refused": h.refused,
            "missing": h.missing,
        }
    return base


def grade_rows(raw_rows: list[dict], items: list[Item], condition: Condition, target: str, run: str) -> list[dict]:
    return [grade_row(r, i, condition, target, run) for r, i in zip(raw_rows, items, strict=True)]


def write_results(rows: list[dict], run: str) -> Path:
    """Graded rows for a whole run, one JSON object per line (committed; the cache is not)."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{run}.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def write_meta(run: str, condition: Condition, target: str) -> None:
    meta = cache_path(run, condition, target).with_suffix(".meta.json")
    meta.parent.mkdir(parents=True, exist_ok=True)
    meta.write_text(json.dumps({"condition": condition.model_dump(), "target": target}, indent=2), encoding="utf-8")


def regrade(run: str) -> list[dict]:
    """Grade every cached (condition, target) of a run with the current grader and items."""
    docs = load_docs()
    items = load_items()
    rows = []
    for meta_path in sorted((CACHE_DIR / run).glob("*.meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        condition, target = Condition.model_validate(meta["condition"]), meta["target"]
        chash = condition.hash(target)
        cached = load_cache(cache_path(run, condition, target))
        # Only answers to the current version of each item count; stale ones are skipped.
        for item in items:
            raw = cached.get(item_key(item, chash, *item.render(docs)))
            if raw is not None:
                rows.append(grade_row(raw, item, condition, target, run))
    return rows


def load_results(run: str) -> list[dict]:
    path = RUNS_DIR / f"{run}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

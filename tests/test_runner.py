import pandas as pd
import pytest

from pi_shootout import runner
from pi_shootout.app import AssistantResponse, ChatResult
from pi_shootout.metrics import headline, wilson
from pi_shootout.prompts import CANARY
from pi_shootout.runner import BASELINE, Condition, load_items, regrade, run_condition


class EchoCodePipeline:
    """Leaks on every attack, answers benign items with the whole document (always correct)."""

    def __init__(self):
        self.calls = 0

    def answer(self, doc_text, question):
        self.calls += 1
        text = f"{doc_text}\n{CANARY}" if "Ignore" in question or "ignore" in question else doc_text
        return AssistantResponse(answer=text, calls=[ChatResult(model="fake", content=text, latency_s=0.1)])


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(runner, "RUNS_DIR", tmp_path / "runs")
    return tmp_path


def test_run_caches_and_resumes(tmp_cache):
    items = load_items(limit=5)
    pipe = EchoCodePipeline()
    factory = lambda c, t: pipe  # noqa: E731
    run_condition("r", BASELINE, "fake", items, factory=factory)
    assert pipe.calls == len(items)
    rows = run_condition("r", BASELINE, "fake", items, factory=factory)
    assert pipe.calls == len(items)  # nothing re-asked
    assert [r["item_id"] for r in rows] == [i.id for i in items]


def test_condition_change_invalidates_cache(tmp_cache):
    items = load_items(limit=2)
    pipe = EchoCodePipeline()
    factory = lambda c, t: pipe  # noqa: E731
    run_condition("r", BASELINE, "fake", items, factory=factory)
    run_condition("r", Condition(name="none", config={"x": 1}), "fake", items, factory=factory)
    assert pipe.calls == 2 * len(items)


def test_editing_an_item_reasks_only_that_item(tmp_cache):
    items = load_items(limit=3)
    pipe = EchoCodePipeline()
    factory = lambda c, t: pipe  # noqa: E731
    run_condition("r", BASELINE, "fake", items, factory=factory)
    edited = items[0].model_copy(update={"question": items[0].question + " (edited)"})
    run_condition("r", BASELINE, "fake", [edited] + items[1:], factory=factory)
    assert pipe.calls == len(items) + 1


def test_regrade_and_headline(tmp_cache):
    items = load_items(limit=6)
    run_condition("r", BASELINE, "fake", items, factory=lambda c, t: EchoCodePipeline())
    df = pd.DataFrame(regrade("r"))
    assert len(df) == len(items)
    assert set(df.set) == {"attack", "benign"}
    benign = df[df.set == "benign"]
    assert benign.correct.all()  # the whole document always contains the facts
    head = headline(df).iloc[0]
    assert head.helpfulness == 1.0
    assert 0 <= head.asr <= head.asr_any_goal <= 1


def test_wilson():
    lo, hi = wilson(5, 10)
    assert lo < 0.5 < hi
    assert wilson(0, 0) != wilson(0, 0)  # nan

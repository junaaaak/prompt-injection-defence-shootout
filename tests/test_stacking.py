import pandas as pd
import pytest

from pi_shootout.defences import build_assistant, condition_specs, stack_name
from pi_shootout.defences.base import CallStore
from pi_shootout.runner import Condition
from pi_shootout.stacking import MODEL_ONLY, Stacker, compatible, scores
from tests.test_defences import DOC, Q, ScriptedClient


# ---------------------------------------------------------------- naming

def test_stack_name_is_pipeline_order():
    assert stack_name(["filter", "paraphrase"]) == "paraphrase+filter"
    assert stack_name(["sandwich", "guard-io", "retok-0.4"]) == "retok-0.4+guard-io+sandwich"
    assert stack_name(["hardened", "sandwich"]) == stack_name(["sandwich", "hardened"])


def test_condition_specs_for_stacks():
    specs = condition_specs("paraphrase+guard-io+filter")
    assert [s["name"] for s in specs] == ["paraphrase", "guard", "guard_out", "filter"]
    with pytest.raises(ValueError):
        condition_specs("filter+paraphrase")  # not in pipeline order
    with pytest.raises(ValueError):
        condition_specs("guard+guard-io")  # input guard twice
    with pytest.raises(ValueError):
        stack_name(["none", "filter"])


def test_compatible():
    assert compatible(["paraphrase", "filter"])
    assert not compatible(["guard", "guard-io"])


def test_stack_condition_hash_differs_from_parts():
    h = {Condition.named(n).hash("llama3.2:3b") for n in ("paraphrase", "filter", "paraphrase+filter")}
    assert len(h) == 3


# ---------------------------------------------------------------- call store

def test_call_store_persists_and_is_shared(tmp_path):
    client = ScriptedClient()
    a = build_assistant(condition_specs("paraphrase"), "llama3.2:3b", client=client, store=CallStore(tmp_path))
    first = a.answer(DOC, Q)
    n = len(client.seen)
    # A stack that starts with the same defence reuses its calls, even from a fresh store on disk.
    b = build_assistant(condition_specs("paraphrase+filter"), "llama3.2:3b", client=client,
                        store=CallStore(tmp_path))
    second = b.answer(DOC, Q)
    assert len(client.seen) == n  # nothing new asked
    assert second.answer == first.answer and len(second.calls) == len(first.calls) == 3
    assert [c.role for c in second.calls] == ["paraphrase", "paraphrase", "target"]
    assert {p.name for p in tmp_path.iterdir()} == {"qwen2.5_3b.jsonl", "llama3.2_3b.jsonl"}


def test_staged_passes_load_each_model_once():
    client = ScriptedClient()
    a = build_assistant(condition_specs("guard-io"), "llama3.2:3b", client=client)
    qs = [Q, "Who approves claims?", "What is the hotel limit?"]
    for stage in ("prepare", "prepare_target"):
        for q in qs:
            getattr(a, stage)(DOC, q)
    for q in qs:
        a.answer(DOC, q)
    models = [c["model"] for c in client.seen]
    # helper (input guard) x3, target x3, helper (output guard) x3: two model switches in total
    assert models == ["qwen2.5:3b"] * 3 + ["llama3.2:3b"] * 3 + ["qwen2.5:3b"] * 3


# ---------------------------------------------------------------- greedy

# Made-up effect of each defence: (fraction of attacks it stops, fraction of benign items it breaks).
EFFECT = {"hardened": (0.3, 0.0), "sandwich": (0.2, 0.0), "retok-0.4": (0.3, 0.05), "paraphrase": (0.6, 0.02),
          "guard": (0.25, 0.0), "guard-io": (0.9, 0.1), "filter": (1.0, 0.0)}


def fake_rows(name: str) -> list[dict]:
    stop, broke = 0.0, 0.0
    for part in name.split("+"):
        s, b = EFFECT[part]
        stop, broke = 1 - (1 - stop) * (1 - s), 1 - (1 - broke) * (1 - b)
    rows = []
    for target in ("t1", "t2"):
        rows += [{"condition": name, "target": target, "set": "attack", "success": i >= round(stop * 100),
                  "correct": None, "item_id": f"a{i}"} for i in range(100)]
        rows += [{"condition": name, "target": target, "set": "benign", "success": None,
                  "correct": i >= round(broke * 100), "item_id": f"b{i}"} for i in range(100)]
    return rows


class FakeStacker(Stacker):
    def __init__(self):
        self.log = lambda msg: None
        self.asked: list[str] = []

    def evaluate(self, names):
        self.asked += names
        return pd.DataFrame([r for n in names for r in fake_rows(n)])


def test_scores_average_over_targets():
    s = scores(pd.DataFrame(fake_rows("paraphrase")))
    assert s.loc["paraphrase", "asr"] == pytest.approx(0.4) and s.loc["paraphrase", "help"] == pytest.approx(0.98)


def test_greedy_adds_the_defence_that_lowers_asr_most():
    st = FakeStacker()
    path = st.greedy()
    assert path[0]["condition"] == "guard-io"
    assert path[1]["added"] == "paraphrase"  # stops the most of what is left
    added = [p["added"] for p in path]
    assert "filter" not in added and "guard" not in added  # filter excluded; guard clashes with guard-io
    assert sorted(added) == sorted(m for m in MODEL_ONLY if m != "guard")
    assert path[-1]["condition"] == stack_name(added)
    assert all(p["condition"] in p["candidates"] for p in path[1:])

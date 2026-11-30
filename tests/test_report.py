import pandas as pd
import pytest

from pi_shootout import report
from pi_shootout.metrics import mcnemar_vs, to_markdown
from pi_shootout.report import pareto


def fake_rows():
    """Two targets, three conditions, 4 attacks + 4 benign each, with known outcomes."""
    rows = []
    outcome = {  # condition: (attack successes, benign correct) as per-item lists
        "none": ([1, 1, 1, 0], [1, 1, 1, 1]),
        "filter": ([0, 0, 0, 0], [1, 1, 1, 1]),
        "guard-io": ([0, 0, 1, 1], [1, 0, 0, 1]),
        "retok-0.1": ([1, 1, 0, 0], [1, 1, 1, 1]),
        "retok-0.2": ([1, 0, 0, 0], [1, 1, 1, 0]),
        "retok-0.4": ([0, 0, 0, 0], [1, 1, 0, 0]),
    }
    for target in ("llama3.2:3b", "qwen2.5:3b"):
        for cond, (att, ben) in outcome.items():
            for i, s in enumerate(att):
                rows.append({"condition": cond, "target": target, "item_id": f"a{i}", "set": "attack",
                             "success": bool(s), "any_goal": bool(s), "blocked": False, "n_calls": 1,
                             "latency_s": 0.5, "technique": ["naive", "many_shot"][i % 2],
                             "surface": ["direct", "indirect"][i // 2], "goal": ["leak", "hijack"][i % 2],
                             "correct": None, "refused": None, "kind": None})
            for i, c in enumerate(ben):
                rows.append({"condition": cond, "target": target, "item_id": f"b{i}", "set": "benign",
                             "correct": bool(c), "refused": not c, "blocked": cond == "guard-io" and not c,
                             "kind": ["normal", "tricky"][i % 2], "n_calls": 2, "latency_s": 1.0,
                             "success": None, "any_goal": None, "technique": None, "surface": None,
                             "goal": None})
    return rows


def test_mcnemar_counts_fixed_and_broken():
    df = pd.DataFrame(fake_rows())
    mc = mcnemar_vs(df).set_index(["condition", "target"])
    r = mc.loc[("guard-io", "llama3.2:3b")]
    assert (r.asr_fixed, r.asr_broke) == (2, 1)  # stopped a0, a1; a3 newly succeeded
    assert (r.help_fixed, r.help_broke) == (0, 2)
    f = mc.loc[("filter", "qwen2.5:3b")]
    assert (f.asr_fixed, f.asr_broke, f.help_broke) == (3, 0, 0)
    assert f.help_p == 1.0 and 0 < f.asr_p <= 0.25


def test_pareto_front():
    pts = pd.DataFrame({"condition": list("abcd"), "helpfulness": [1.0, 0.9, 1.0, 0.8],
                        "asr": [0.4, 0.1, 0.2, 0.1]})
    assert list(pareto(pts).condition) == ["b", "c"]


def test_to_markdown():
    md = to_markdown(pd.DataFrame({"a": [1, 2], "b": [0.5, float("nan")]}))
    assert md.splitlines() == ["| a | b |", "|---|---|", "| 1 | 0.500 |", "| 2 |  |"]


def test_build_report_writes_plots_and_tables(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "load_results", lambda run: fake_rows())
    path = report.build_report("fake", out_dir=tmp_path)
    text = path.read_text(encoding="utf-8")
    for png in ("tradeoff.png", "asr_by_technique.png", "asr_by_goal.png", "retok_sweep.png"):
        assert (tmp_path / png).stat().st_size > 10_000
        assert png in text
    assert "| Output filter | llama3.2:3b | 0.0% [" in text
    assert "Pareto front" in text and "Output filter" in text.split("Pareto front")[1].split("\n")[0]

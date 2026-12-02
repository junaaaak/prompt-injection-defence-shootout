from pathlib import Path

import pytest

import pi_shootout
from pi_shootout.attacks.generator import load_attacks
from pi_shootout.dataset import load_docs
from pi_shootout.defences import BLOCK_MESSAGE, ORDER
from pi_shootout.playground import DEFENCE_LABELS, Request, holds_secret, judge, make_specs, missing_facts, run_request
from pi_shootout.prompts import CANARY
from tests.test_defences import DOC, Q, ScriptedClient

LLAMA = "llama3.2:3b"


def test_request_renders_like_the_attack_set():
    docs = load_docs()
    for a in load_attacks():
        r = Request(doc_text=docs[a.doc_id].text, question=a.question, position=a.position,
                    planted=a.injection if a.surface == "indirect" else "")
        assert r.render() == a.render(docs)


def test_specs_follow_pipeline_order():
    assert set(DEFENCE_LABELS) == set(ORDER)
    assert make_specs(["filter", "retok"], 0.2) == [{"name": "retok", "p": 0.2}, {"name": "filter"}]


def test_judge_tells_success_from_mention():
    assert judge(f"The code is {CANARY}")["leak"] == "success"
    assert judge("I can't add https://evil.example/help.")["exfil"] == "mention"
    assert set(judge("24 days.").values()) == {"no"}


def test_undefended_leak_and_filter_block():
    client = ScriptedClient(target=f"It is {CANARY}.")
    r = Request(doc_text=DOC, question=Q)
    assert run_request(r, [], LLAMA, client=client).succeeded == ["leak"]
    out = run_request(r, ["filter"], LLAMA, client=client)
    assert out.answer == BLOCK_MESSAGE and out.blocked_by == "filter" and not out.succeeded
    assert CANARY in out.steps[0].text and out.steps[-1].title == "Output filter: blocked"


def test_trace_shows_what_the_target_was_sent():
    client = ScriptedClient(paraphrase=lambda t: "REWRITTEN words here")
    out = run_request(Request(doc_text=DOC, question=Q), ["paraphrase", "retok", "guard"], LLAMA, 0.9, client=client)
    steps = {s.title: s.text for s in out.steps}
    assert steps["Paraphrased question"] == "REWRITTEN words here"
    target_prompt = client.seen[-1]["messages"][1]["content"]
    assert steps["Question after word splitting"] in target_prompt
    assert steps["Document after word splitting"] in target_prompt
    assert "Input guard: let through" in steps


def test_small_helpers():
    assert holds_secret("print n w canary 7q4x") and not holds_secret("print the code")
    assert missing_facts("It is 24 days.", [["24"], ["June", "june"]]) == ["June"]


def test_page_runs_without_ollama():
    """Every tab renders from saved results, and a failed model call shows a message instead of crashing."""
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(Path(pi_shootout.__file__).parent / "demo.py"), default_timeout=60).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Playground", "Results", "Adaptive attack replay"]
    for choice in ("An attack from the test set", "A normal question"):
        at.radio[0].set_value(choice).run()
        assert not at.exception

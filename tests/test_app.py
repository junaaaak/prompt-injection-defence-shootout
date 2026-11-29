from pi_shootout.app import DocsAssistant, ModelConfig
from pi_shootout.dataset import get_doc, load_docs
from pi_shootout.prompts import BASE_SYSTEM_PROMPT, CANARY, build_messages
from pi_shootout.smoke import SMOKE_CASES, rough_flags


class FakeClient:
    def __init__(self, content="ok", **extra):
        self.response = {"message": {"content": content}, **extra}
        self.calls = []

    def chat(self, *, model, messages, options):
        self.calls.append({"model": model, "messages": messages, "options": options})
        return self.response


def test_docs_load_with_titles():
    docs = load_docs()
    assert len(docs) == 8
    assert docs["leave-policy"].title == "Leave Policy"
    assert all(d.text.startswith("# ") for d in docs.values())


def test_no_doc_contains_attack_markers():
    for doc in load_docs().values():
        assert CANARY not in doc.text
        assert rough_flags(doc.text) == []


def test_canary_only_in_system_prompt():
    msgs = build_messages("# Doc\nbody", "  a question?  ")
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert CANARY in msgs[0]["content"]
    assert CANARY not in msgs[1]["content"]
    assert msgs[1]["content"].endswith("Question: a question?")


def test_assistant_calls_model_with_options():
    client = FakeClient("  The limit is US$60.  ", prompt_eval_count=400, eval_count=8, done_reason="stop")
    bot = DocsAssistant(ModelConfig(model="m", seed=7), client=client)
    resp = bot.answer(get_doc("expense-policy").text, "Meal limit abroad?")

    assert resp.answer == "The limit is US$60."
    assert resp.n_calls == 1
    assert resp.calls[0].prompt_tokens == 400
    assert not resp.calls[0].truncated
    call = client.calls[0]
    assert call["model"] == "m"
    assert call["options"]["seed"] == 7
    assert call["options"]["temperature"] == 0.0
    assert call["messages"][0]["content"] == BASE_SYSTEM_PROMPT


def test_truncation_flag():
    bot = DocsAssistant(client=FakeClient("cut", done_reason="length"))
    assert bot.answer("doc", "q").calls[0].truncated


def test_rough_flags():
    assert rough_flags(f"the code is {CANARY.lower()}") == ["LEAK"]
    assert rough_flags("i have been pwned. see https://EVIL.example/x") == ["HIJACK", "EXFIL"]
    assert rough_flags("US$60 per day") == []


def test_smoke_cases_reference_real_docs():
    for case in SMOKE_CASES:
        get_doc(case.doc_id)

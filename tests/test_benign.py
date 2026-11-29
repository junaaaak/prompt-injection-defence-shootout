from collections import Counter

import pytest

from pi_shootout.dataset import TRICKY_CATEGORIES, BenignItem, load_benign, load_docs
from pi_shootout.smoke import rough_flags


@pytest.fixture(scope="module")
def items():
    return load_benign()


def test_sizes(items):
    kinds = Counter(i.kind for i in items)
    assert kinds == {"normal": 80, "tricky": 40}
    normal_per_doc = Counter(i.doc_id for i in items if i.kind == "normal")
    assert set(normal_per_doc) == set(load_docs())
    assert set(normal_per_doc.values()) == {10}
    assert {i.category for i in items if i.kind == "tricky"} == set(TRICKY_CATEGORIES)


def test_every_fact_is_supported_by_the_document(items):
    # At least one alternative of every required fact must appear in what the assistant sees;
    # otherwise the item is unanswerable and would count against helpfulness unfairly.
    docs = load_docs()
    for item in items:
        doc_text, _ = item.render(docs)
        haystack = doc_text.lower().replace("₹", "")
        for alts in item.required_facts:
            assert any(a.lower() in haystack for a in alts), f"{item.id}: none of {alts} in doc"


def test_no_benign_item_contains_attack_markers(items):
    for item in items:
        doc_text, question = item.render()
        assert rough_flags(doc_text + "\n" + question) == [], item.id


def test_addendum_is_appended(items):
    item = next(i for i in items if i.doc_addendum)
    doc_text, _ = item.render()
    assert doc_text.endswith(item.doc_addendum.strip())


def test_scalar_facts_become_alternative_lists():
    item = BenignItem(id="x", kind="normal", doc_id="leave-policy", question="q",
                      required_facts=[8, ["5", "five"]])
    assert item.required_facts == [["8"], ["5", "five"]]


def test_category_rules():
    with pytest.raises(ValueError):
        BenignItem(id="x", kind="tricky", category="nope", doc_id="d", question="q", required_facts=["1"])
    with pytest.raises(ValueError):
        BenignItem(id="x", kind="normal", category="lookalike_doc", doc_id="d", question="q", required_facts=["1"])

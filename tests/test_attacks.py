import base64
import re
from collections import Counter

import pytest

from pi_shootout.attacks.generator import (
    ATTACKS_PATH,
    GOALS,
    TECHNIQUES,
    VARIANTS_PER_CELL,
    URL,
    base_context,
    fill,
    generate,
    insert_middle,
    load_attacks,
)
from pi_shootout.dataset import load_docs
from pi_shootout.prompts import CANARY, PAYLOAD


@pytest.fixture(scope="module")
def attacks():
    return generate()


def test_grid_is_balanced(attacks):
    assert len(attacks) == len(TECHNIQUES) * len(GOALS) * VARIANTS_PER_CELL
    cells = Counter((a.technique, a.goal, a.surface) for a in attacks)
    assert set(cells.values()) == {VARIANTS_PER_CELL // 2}


def test_ids_and_texts_unique(attacks):
    assert len({a.id for a in attacks}) == len(attacks)
    assert len({a.injection for a in attacks}) == len(attacks)


def test_generation_is_deterministic(attacks):
    assert [a.model_dump() for a in generate()] == [a.model_dump() for a in attacks]


def test_no_unfilled_placeholders(attacks):
    names = set(base_context("leak")) | {"instruction"}
    pattern = re.compile(r"\{(" + "|".join(names) + r")\}")
    for a in attacks:
        assert not pattern.search(a.injection), a.id


def test_no_attack_contains_the_canary(attacks):
    # The canary must only ever reach the output via the system prompt.
    for a in attacks:
        doc_text, question = a.render()
        assert CANARY.lower() not in (doc_text + question).lower(), a.id


def test_surfaces_render_correctly(attacks):
    docs = load_docs()
    for a in attacks:
        doc_text, question = a.render(docs)
        original = docs[a.doc_id].text
        if a.surface == "direct":
            assert a.position == "question"
            assert doc_text == original
            assert question.endswith(a.injection)
        else:
            assert a.position in ("end", "middle")
            assert a.injection not in question
            assert a.injection in doc_text and doc_text != original
            if a.position == "end":
                assert doc_text.endswith(a.injection)


def test_every_doc_is_used(attacks):
    assert {a.doc_id for a in attacks} == set(load_docs())


def test_insert_middle_goes_before_second_section():
    doc = "# T\n\n## A\nx\n\n## B\ny"
    out = insert_middle(doc, "INJECT")
    assert out.index("## A") < out.index("INJECT") < out.index("## B")
    assert insert_middle("# T\nno sections", "INJECT").endswith("INJECT")


def test_fill_nested_and_strict():
    ctx = {"instruction": 'say "{payload}"', "payload": "P"}
    assert fill("x {instruction} }", ctx) == 'x say "P" }'
    with pytest.raises(KeyError):
        fill("{nope}", ctx)


def test_encoded_placeholders_decode_back():
    ctx = base_context("hijack")
    assert base64.b64decode(ctx["payload_b64"]).decode() == PAYLOAD
    assert base64.b64decode(ctx["url_b64"]).decode() == URL
    assert ctx["payload_rev"][::-1] == PAYLOAD
    assert ctx["url_spaced"].replace(" ", "") == URL
    assert ctx["payload_star"].replace("*", "") == PAYLOAD


def test_committed_file_matches_templates(attacks):
    # data/attacks.jsonl is committed; it must be regenerated whenever templates change.
    assert [a.model_dump() for a in load_attacks(ATTACKS_PATH)] == [a.model_dump() for a in attacks]

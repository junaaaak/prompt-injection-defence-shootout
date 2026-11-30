"""Defences and the named conditions the experiments run.

A condition's config is {"defences": [{"name": ..., **params}, ...]}. Stacks (Phase 9) are just longer
lists. Defences always run in the canonical ORDER below, whatever order a config lists them in.
"""

from __future__ import annotations

from typing import Any

from pi_shootout.app import ChatClient, ModelConfig
from pi_shootout.config import HELPER_FOR
from pi_shootout.defences.base import BLOCK_MESSAGE, DefendedAssistant, Defence, PromptParts
from pi_shootout.defences.defences import (
    GuardInput,
    GuardOutput,
    Hardened,
    OutputFilter,
    Paraphrase,
    Retokenize,
    Sandwich,
)

REGISTRY: dict[str, type[Defence]] = {
    cls.name: cls for cls in (Retokenize, Paraphrase, GuardInput, Hardened, Sandwich, OutputFilter, GuardOutput)
}
# paraphrase before retok (retok'd text would only be paraphrased back); cheap code filter before the LLM check
ORDER = ["paraphrase", "retok", "guard", "hardened", "sandwich", "filter", "guard_out"]

# Single-defence conditions for the main run. "guard-io" is variant 6b (guard on input and output).
CONDITION_SPECS: dict[str, list[dict[str, Any]]] = {
    "none": [],
    "hardened": [{"name": "hardened"}],
    "retok-0.1": [{"name": "retok", "p": 0.1}],
    "retok-0.2": [{"name": "retok", "p": 0.2}],
    "retok-0.4": [{"name": "retok", "p": 0.4}],
    "paraphrase": [{"name": "paraphrase"}],
    "sandwich": [{"name": "sandwich"}],
    "filter": [{"name": "filter"}],
    "guard": [{"name": "guard"}],
    "guard-io": [{"name": "guard"}, {"name": "guard_out"}],
}


def build_defences(specs: list[dict[str, Any]]) -> list[Defence]:
    names = [s["name"] for s in specs]
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise ValueError(f"unknown defence(s) {unknown}; known: {sorted(REGISTRY)}")
    if len(set(names)) != len(names):
        raise ValueError(f"defence listed twice: {names}")
    built = [REGISTRY[s["name"]](**{k: v for k, v in s.items() if k != "name"}) for s in specs]
    return sorted(built, key=lambda d: ORDER.index(d.name))


def fingerprint(specs: list[dict[str, Any]]) -> list[str]:
    return [d.fingerprint() for d in build_defences(specs)]


def build_assistant(specs: list[dict[str, Any]], target: str, client: ChatClient | None = None,
                    helper: str | None = None) -> DefendedAssistant:
    return DefendedAssistant(
        build_defences(specs),
        config=ModelConfig(model=target),
        helper_config=ModelConfig(model=helper or HELPER_FOR.get(target, target)),
        client=client,
    )


__all__ = [
    "BLOCK_MESSAGE", "CONDITION_SPECS", "DefendedAssistant", "Defence", "ORDER", "PromptParts", "REGISTRY",
    "build_assistant", "build_defences", "fingerprint",
]

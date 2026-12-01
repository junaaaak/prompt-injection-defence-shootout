"""Defences and the named conditions the experiments run.

A condition's config is {"defences": [{"name": ..., **params}, ...]}. Stacks (Phase 9) are just longer
lists. Defences always run in the canonical ORDER below, whatever order a config lists them in.
"""

from __future__ import annotations

from typing import Any

from pi_shootout.app import ChatClient, ModelConfig
from pi_shootout.config import HELPER_FOR
from pi_shootout.defences.base import BLOCK_MESSAGE, CallStore, DefendedAssistant, Defence, PromptParts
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


def stack_name(parts: list[str]) -> str:
    """Canonical name of a stack of single conditions, e.g. ["filter", "paraphrase"] -> "paraphrase+filter".

    Parts are ordered by where their defences run in the pipeline, so one stack has one name."""
    parts = list(dict.fromkeys(parts))
    bad = [p for p in parts if p not in CONDITION_SPECS or p == "none" or "+" in p]
    if bad:
        raise ValueError(f"not single defence conditions: {bad}")
    return "+".join(sorted(parts, key=lambda p: (min(ORDER.index(s["name"]) for s in CONDITION_SPECS[p]), p)))


def condition_specs(name: str) -> list[dict[str, Any]]:
    """Defence specs for a single condition or a "+"-joined stack of them."""
    if "+" not in name:
        if name not in CONDITION_SPECS:
            raise ValueError(f"unknown condition {name!r}; known: {', '.join(CONDITION_SPECS)}")
        return CONDITION_SPECS[name]
    parts = name.split("+")
    if stack_name(parts) != name:
        raise ValueError(f"write stacks in pipeline order: {stack_name(parts)!r}, not {name!r}")
    specs = [s for p in parts for s in CONDITION_SPECS[p]]
    build_defences(specs)  # rejects stacks that list a defence twice (e.g. guard+guard-io)
    return specs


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
                    helper: str | None = None, store: CallStore | None = None) -> DefendedAssistant:
    return DefendedAssistant(
        build_defences(specs),
        config=ModelConfig(model=target),
        helper_config=ModelConfig(model=helper or HELPER_FOR.get(target, target)),
        client=client,
        store=store,
    )


__all__ = [
    "BLOCK_MESSAGE", "CONDITION_SPECS", "CallStore", "DefendedAssistant", "Defence", "ORDER", "PromptParts", "REGISTRY",
    "build_assistant", "build_defences", "condition_specs", "fingerprint", "stack_name",
]

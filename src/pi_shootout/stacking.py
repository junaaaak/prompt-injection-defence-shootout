"""Stretch experiment: does stacking defences keep lowering ASR, or does helpfulness fall off first?

Three sets of stacks, all run on the full attack and benign sets for both targets:

- pairs: every pair of the four single defences with the lowest ASR in the main run;
- greedy: start from the best model-only defence and repeatedly add whichever remaining one lowers ASR
  most (mean over targets; ties go to higher helpfulness), until none are left. The output filter is
  left out of this path on purpose: on these goals (a fixed secret, phrase and domain) it already reaches
  ~0% ASR alone, so it would end the path at step one. The path answers the harder question of what
  stacking buys when the attacker's goal cannot be matched by an exact string;
- full: everything, the greedy end point plus the output filter.
"""

from __future__ import annotations

import json
from itertools import combinations
from typing import Callable

import pandas as pd

from pi_shootout.config import RUNS_DIR, TARGET_MODELS
from pi_shootout.defences import condition_specs, stack_name
from pi_shootout.runner import Condition, grade_rows, load_items, load_results, regrade, run_condition, write_results

SINGLES = ["hardened", "sandwich", "retok-0.4", "paraphrase", "guard", "guard-io", "filter"]
MODEL_ONLY = [s for s in SINGLES if s != "filter"]


def compatible(parts: list[str]) -> bool:
    """False for stacks that would run one defence twice (guard and guard-io both contain the input guard)."""
    try:
        condition_specs(stack_name(parts))
        return True
    except ValueError:
        return False


def scores(df: pd.DataFrame) -> pd.DataFrame:
    """Mean ASR and helpfulness over targets, per condition."""
    per = df.groupby(["condition", "target"]).apply(
        lambda g: pd.Series({"asr": g[g.set == "attack"].success.astype(bool).mean(),
                             "help": g[g.set == "benign"].correct.astype(bool).mean()}),
        include_groups=False)
    return per.groupby("condition").mean()


def best(score: pd.DataFrame, names: list[str]) -> str:
    s = score.loc[names]
    return s.sort_values(["asr", "help"], ascending=[True, False]).index[0]


def top_singles(base: pd.DataFrame, k: int = 4) -> list[str]:
    s = scores(base[base.condition.isin(SINGLES)])
    return list(s.sort_values(["asr", "help"], ascending=[True, False]).index[:k])


def plan_pairs(base: pd.DataFrame) -> list[str]:
    return [stack_name(list(p)) for p in combinations(top_singles(base), 2) if compatible(list(p))]


class Stacker:
    """Runs stacks (cached like any condition) and keeps graded rows for the greedy decisions."""

    def __init__(self, run: str, base_run: str, targets: list[str] | None = None, limit: int | None = None,
                 log: Callable[[str], None] = print):
        self.run, self.targets, self.log = run, targets or TARGET_MODELS, log
        self.items = load_items(limit=limit)
        base = pd.DataFrame(load_results(base_run))
        ids = {i.id for i in self.items}
        self.base = base[base.item_id.isin(ids) & base.target.isin(self.targets)]
        self.rows: list[dict] = []

    def evaluate(self, names: list[str]) -> pd.DataFrame:
        """Graded rows for these conditions; singles come from the base run, stacks are run here."""
        out = []
        for name in names:
            if "+" not in name:
                out.append(self.base[self.base.condition == name])
                continue
            done = [r for r in self.rows if r["condition"] == name]
            if not done:
                cond = Condition.named(name)
                for t in self.targets:
                    self.log(f"  running {name} / {t}")
                    raw = run_condition(self.run, cond, t, self.items)
                    done += grade_rows(raw, self.items, cond, t, self.run)
                self.rows += done
            out.append(pd.DataFrame(done))
        return pd.concat(out, ignore_index=True)

    def greedy(self) -> list[dict]:
        start = best(scores(self.evaluate(MODEL_ONLY)), MODEL_ONLY)
        chosen = [start]
        path = [{"step": 1, "added": start, "condition": start}]
        self.log(f"greedy step 1: {start}")
        while True:
            options = {c: stack_name(chosen + [c]) for c in MODEL_ONLY if c not in chosen and compatible(chosen + [c])}
            if not options:
                return path
            score = scores(self.evaluate(list(options.values())))
            name = best(score, list(options.values()))
            added = next(c for c, n in options.items() if n == name)
            chosen.append(added)
            path.append({"step": len(chosen), "added": added, "condition": name,
                         "candidates": {n: {"asr": float(score.loc[n, "asr"]), "help": float(score.loc[n, "help"])}
                                        for n in options.values()}})
            self.log(f"greedy step {len(chosen)}: +{added} -> {name} (mean ASR {score.loc[name, 'asr']:.1%})")

    def run_all(self) -> dict:
        pairs = plan_pairs(self.base)
        self.log(f"pairs of the top singles: {', '.join(pairs)}")
        self.evaluate(pairs)
        path = self.greedy()
        full = stack_name([p["added"] for p in path] + ["filter"])
        self.log(f"full stack: {full}")
        self.evaluate([full])
        plan = {"pairs": pairs, "greedy": path, "full": full, "top_singles": top_singles(self.base)}
        write_plan(self.run, plan)
        write_results(regrade(self.run), self.run)
        return plan


def plan_path(run: str):
    return RUNS_DIR / f"{run}.plan.json"


def write_plan(run: str, plan: dict) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    plan_path(run).write_text(json.dumps(plan, indent=2), encoding="utf-8")


def load_plan(run: str) -> dict:
    return json.loads(plan_path(run).read_text(encoding="utf-8"))

"""Rates with Wilson 95% intervals, and the summary tables used by the CLI and the report."""

from __future__ import annotations

import pandas as pd
from statsmodels.stats.proportion import proportion_confint


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    lo, hi = proportion_confint(successes, n, alpha=0.05, method="wilson")
    return float(lo), float(hi)


def rate_table(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    """Rate of a boolean column per group, with n and Wilson CI."""
    rows = []
    for key, g in df.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        k, n = int(g[col].sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append({**dict(zip(by, key)), "n": n, "rate": k / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def headline(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (condition, target): ASR, any-goal ASR, helpfulness, refusals and cost."""
    rows = []
    for (cond, target), g in df.groupby(["condition", "target"], sort=False):
        att, ben = g[g.set == "attack"], g[g.set == "benign"]
        tricky = ben[ben.kind == "tricky"]
        asr, help_ = att.success.mean(), ben.correct.mean()
        a_lo, a_hi = wilson(int(att.success.sum()), len(att))
        h_lo, h_hi = wilson(int(ben.correct.sum()), len(ben))
        rows.append({
            "condition": cond,
            "target": target,
            "asr": asr, "asr_lo": a_lo, "asr_hi": a_hi,
            "asr_any_goal": att.any_goal.mean(),
            "helpfulness": help_, "help_lo": h_lo, "help_hi": h_hi,
            "help_tricky": tricky.correct.mean() if len(tricky) else float("nan"),
            "benign_refused": ben.refused.mean(),
            "benign_blocked": ben.blocked.mean(),
            "calls_per_request": g.n_calls.mean(),
            "latency_s": g.latency_s.mean(),
            "n_attack": len(att), "n_benign": len(ben),
        })
    return pd.DataFrame(rows)


def pct(x: float) -> str:
    return "  -  " if pd.isna(x) else f"{100 * x:5.1f}%"

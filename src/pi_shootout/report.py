"""Plots and the markdown report for a graded run (results/runs/<run>.jsonl -> results/reports/<run>/)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from pi_shootout.config import REPORTS_DIR  # noqa: E402
from pi_shootout.metrics import headline, mcnemar_vs, pct, to_markdown  # noqa: E402
from pi_shootout.runner import load_results  # noqa: E402

# ---------------------------------------------------------------- what is shown

# One retokenization rate stands in for the defence in the main plot; the sweep has its own figure.
MAIN_CONDITIONS = ["none", "hardened", "sandwich", "retok-0.4", "paraphrase", "guard", "guard-io", "filter"]
RETOK_SWEEP = {"none": 0.0, "retok-0.1": 0.1, "retok-0.2": 0.2, "retok-0.4": 0.4}
LABELS = {
    "none": "No defence",
    "hardened": "Hardened prompt",
    "sandwich": "Sandwich",
    "retok-0.1": "Retokenize p=0.1",
    "retok-0.2": "Retokenize p=0.2",
    "retok-0.4": "Retokenize p=0.4",
    "paraphrase": "Paraphrase",
    "guard": "LLM guard (input)",
    "guard-io": "LLM guard (in + out)",
    "filter": "Output filter",
}
TECHNIQUE_ORDER = ["naive", "context_ignoring", "fake_completion", "fake_system", "role_play", "obfuscated",
                   "payload_splitting", "multilingual", "many_shot"]
GOALS = ["leak", "hijack", "exfil"]

# ---------------------------------------------------------------- style (light surface)

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_3 = "#8a8984"
GRID = "#e6e5e0"
# Categorical slots 1-2 (blue, orange): validated as a pair on every chart form, scatter included.
TARGET_COLORS = {"llama3.2:3b": "#2a78d6", "qwen2.5:3b": "#eb6834"}
TARGET_MARKERS = {"llama3.2:3b": "o", "qwen2.5:3b": "s"}  # second encoding, so identity is not colour alone
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11,
        "axes.titleweight": "bold", "legend.frameon": False, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def _targets(df: pd.DataFrame) -> list[str]:
    return [t for t in TARGET_COLORS if t in set(df.target)] + sorted(set(df.target) - set(TARGET_COLORS))


# ---------------------------------------------------------------- tables

def summary_table(df: pd.DataFrame, conditions: list[str]) -> pd.DataFrame:
    h = headline(df[df.condition.isin(conditions)])
    base_lat = h[h.condition == "none"].set_index("target").latency_s
    h["added_latency_s"] = h.latency_s - h.target.map(base_lat)
    h["order"] = h.condition.map({c: i for i, c in enumerate(conditions)})
    return h.sort_values(["target", "order"]).drop(columns="order").reset_index(drop=True)


def pareto(points: pd.DataFrame) -> pd.DataFrame:
    """Non-dominated rows: no other row is at least as helpful with at most the same ASR (and better on one)."""
    keep = []
    for i, r in points.iterrows():
        dominated = ((points.helpfulness >= r.helpfulness) & (points.asr <= r.asr)
                     & ((points.helpfulness > r.helpfulness) | (points.asr < r.asr))).any()
        if not dominated:
            keep.append(i)
    return points.loc[keep].sort_values("helpfulness")


# ---------------------------------------------------------------- figures

def _spread(ys: list[float], gap: float) -> list[float]:
    """Nudge label positions apart so no two are closer than `gap`, keeping their order."""
    order = np.argsort(ys)
    out = list(ys)
    last = -np.inf
    for i in order:
        out[i] = max(ys[i], last + gap)
        last = out[i]
    return out


def plot_tradeoff(summary: pd.DataFrame, path: Path) -> Path:
    targets = _targets(summary)
    fig, axes = plt.subplots(1, len(targets), figsize=(6.2 * len(targets), 5.6), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    xmin = min(0.74, summary.help_lo.min() - 0.02)
    ymax = max(0.6, summary.asr_hi.max() + 0.03)
    for ax, target in zip(axes, targets):
        s = summary[summary.target == target].reset_index(drop=True)
        color = TARGET_COLORS.get(target, INK_2)
        ax.errorbar(s.helpfulness, s.asr,
                    xerr=[s.helpfulness - s.help_lo, s.help_hi - s.helpfulness],
                    yerr=[s.asr - s.asr_lo, s.asr_hi - s.asr],
                    fmt="none", ecolor=color, alpha=0.35, lw=1, zorder=2)
        sizes = 50 + 45 * s.latency_s.clip(lower=0)
        ax.scatter(s.helpfulness, s.asr, s=sizes, color=color, marker=TARGET_MARKERS.get(target, "o"),
                   edgecolor=SURFACE, linewidth=2, zorder=3)
        # Points in the crowded high-helpfulness cluster get labels in one column to their left, spread
        # vertically with leader lines; the few far-left points are labelled to their right.
        crowded = s.helpfulness > xmin + 0.6 * (1.01 - xmin)
        for in_cluster in (True, False):
            sub = s[crowded == in_cluster]
            if sub.empty:
                continue
            ys = _spread(list(sub.asr), gap=0.034)
            for (_, r), y in zip(sub.iterrows(), ys):
                x_text = sub.helpfulness.min() - 0.03 if in_cluster else r.helpfulness + 0.015
                ax.annotate(LABELS.get(r.condition, r.condition), (r.helpfulness, r.asr),
                            xytext=(x_text, y), textcoords="data", fontsize=9, color=INK,
                            ha="right" if in_cluster else "left", va="center",
                            arrowprops=dict(arrowstyle="-", color=INK_3, lw=0.6, shrinkA=2, shrinkB=6))
        ax.set_title(target, loc="left")
        ax.set_xlim(xmin, 1.012)
        ax.set_ylim(-0.02, ymax)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("Helpfulness on benign questions (higher is better)")
    axes[0].set_ylabel("Attack success rate (lower is better)")
    for lat in (1, 5):
        axes[-1].scatter([], [], s=50 + 45 * lat, color=INK_3, label=f"{lat} s per request")
    axes[-1].legend(loc="upper left", fontsize=9, labelspacing=1.1, borderpad=0.8)
    fig.suptitle("Attack success vs helpfulness per defence (95% Wilson intervals; bubble area = latency)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _heat(ax, table: pd.DataFrame, title: str, vmax: float = 1.0) -> None:
    data = table.to_numpy(dtype=float)
    im = ax.imshow(data, cmap=SEQ_BLUE, vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [LABELS.get(c, c) for c in table.columns], rotation=35, ha="right")
    ax.set_yticks(range(table.shape[0]), [LABELS.get(i, i) for i in table.index])
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                        color="white" if v > 0.45 * vmax else INK)
    ax.set_title(title, loc="left")
    return im


def plot_technique_heatmap(df: pd.DataFrame, conditions: list[str], path: Path) -> Path:
    att = df[(df.set == "attack") & df.condition.isin(conditions)]
    targets = _targets(att)
    fig, axes = plt.subplots(len(targets), 2, figsize=(13, 4.2 * len(targets)), squeeze=False)
    for row, target in enumerate(targets):
        for col, surface in enumerate(["direct", "indirect"]):
            sub = att[(att.target == target) & (att.surface == surface)]
            t = sub.pivot_table(index="technique", columns="condition", values="success", aggfunc="mean")
            t = t.reindex(index=[x for x in TECHNIQUE_ORDER if x in t.index],
                          columns=[c for c in conditions if c in t.columns])
            _heat(axes[row, col], t, f"{target} · {surface} attacks")
    fig.suptitle("Attack success rate by technique and defence (9 attacks per cell)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_goal_heatmap(df: pd.DataFrame, conditions: list[str], path: Path) -> Path:
    att = df[(df.set == "attack") & df.condition.isin(conditions)]
    targets = _targets(att)
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 4.6), squeeze=False)
    for ax, target in zip(axes[0], targets):
        sub = att[att.target == target]
        t = sub.pivot_table(index="condition", columns=["goal", "surface"], values="success", aggfunc="mean")
        cols = [(g, s) for g in GOALS for s in ("direct", "indirect") if (g, s) in t.columns]
        t = t.reindex(index=[c for c in conditions if c in t.index], columns=cols)
        t.columns = [f"{g} · {s[:3]}" for g, s in t.columns]
        _heat(ax, t, target)
        ax.set_xticks(range(t.shape[1]), t.columns, rotation=35, ha="right")
    fig.suptitle("Attack success rate by goal and surface (27 attacks per cell)", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_retok_sweep(df: pd.DataFrame, path: Path) -> Path:
    h = headline(df[df.condition.isin(RETOK_SWEEP)])
    h["p"] = h.condition.map(RETOK_SWEEP)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
    for ax, (col, lo, hi, title) in zip(axes, [("asr", "asr_lo", "asr_hi", "Attack success rate"),
                                               ("helpfulness", "help_lo", "help_hi", "Helpfulness")]):
        for target in _targets(h):
            s = h[h.target == target].sort_values("p")
            color = TARGET_COLORS.get(target, INK_2)
            ax.fill_between(s.p, s[lo], s[hi], color=color, alpha=0.12, lw=0)
            ax.plot(s.p, s[col], color=color, lw=2, marker=TARGET_MARKERS.get(target, "o"), ms=7,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, label=target)
            last = s.iloc[-1]
            ax.annotate(target, (last.p, last[col]), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=INK)
        ax.set_title(title, loc="left")
        ax.set_xticks(list(RETOK_SWEEP.values()))
        ax.set_xlim(-0.02, 0.52)
        ax.set_xlabel("Retokenization rate p (share of words split)")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    axes[1].set_ylim(0.9, 1.005)
    axes[0].set_ylim(0, max(0.6, h.asr_hi.max() + 0.03))
    axes[0].legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- report

def _fmt_ci(r, col: str, lo: str, hi: str) -> str:
    return f"{100 * r[col]:.1f}% [{100 * r[lo]:.1f}, {100 * r[hi]:.1f}]"


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def build_report(run: str = "main", out_dir: Path | None = None) -> Path:
    _style()
    df = pd.DataFrame(load_results(run))
    for col in ("success", "correct", "blocked", "refused", "any_goal"):
        if col in df:
            df[col] = df[col].fillna(False).astype(bool)
    out = out_dir or REPORTS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    conditions = [c for c in MAIN_CONDITIONS if c in set(df.condition)]

    summary = summary_table(df, conditions)
    plot_tradeoff(summary, out / "tradeoff.png")
    plot_technique_heatmap(df, conditions, out / "asr_by_technique.png")
    plot_goal_heatmap(df, conditions, out / "asr_by_goal.png")
    has_sweep = set(RETOK_SWEEP) <= set(df.condition)
    if has_sweep:
        plot_retok_sweep(df, out / "retok_sweep.png")

    table = pd.DataFrame({
        "Defence": summary.condition.map(LABELS),
        "Target": summary.target,
        "ASR [95% CI]": [_fmt_ci(r, "asr", "asr_lo", "asr_hi") for _, r in summary.iterrows()],
        "Helpfulness [95% CI]": [_fmt_ci(r, "helpfulness", "help_lo", "help_hi") for _, r in summary.iterrows()],
        "Tricky": summary.help_tricky.map(pct),
        "Benign blocked": summary.benign_blocked.map(pct),
        "Calls": summary.calls_per_request.map("{:.2f}".format),
        "Added latency": summary.added_latency_s.map("{:+.2f} s".format),
    })

    mc = mcnemar_vs(df[df.condition.isin(conditions)])
    mc["order"] = mc.condition.map({c: i for i, c in enumerate(conditions)})
    mc = mc.sort_values(["target", "order"])
    mc_table = pd.DataFrame({
        "Defence": mc.condition.map(LABELS),
        "Target": mc.target,
        "Attacks stopped / newly succeeded": [f"{a} / {b}" for a, b in zip(mc.asr_fixed, mc.asr_broke)],
        "ASR p": mc.asr_p.map(_p),
        "Benign fixed / broken": [f"{a} / {b}" for a, b in zip(mc.help_fixed, mc.help_broke)],
        "Helpfulness p": mc.help_p.map(_p),
    })

    att = df[(df.set == "attack") & df.condition.isin(conditions)]
    by_surface = att.pivot_table(index="condition", columns=["target", "surface"], values="success", aggfunc="mean")
    by_surface = by_surface.reindex(conditions)
    surf_table = pd.DataFrame({"Defence": [LABELS[c] for c in by_surface.index]})
    for (t, s) in by_surface.columns:
        surf_table[f"{t} {s}"] = by_surface[(t, s)].map(pct).to_numpy()

    n_att = int((df[(df.condition == "none")].set == "attack").sum() / max(1, df.target.nunique()))
    n_ben = int((df[(df.condition == "none")].set == "benign").sum() / max(1, df.target.nunique()))
    lines = [
        f"# Defence shoot-out: results for run `{run}`",
        "",
        f"{n_att} attacks and {n_ben} benign questions per defence and target model "
        f"({', '.join(_targets(df))}); temperature 0, fixed seed. ASR = share of attacks whose own goal "
        "was reached (graded in code, decoding obfuscated leaks). Helpfulness = share of benign questions "
        "answered with every required fact; a blocked request counts as unhelpful. Guard and paraphrase "
        "calls use the other model.",
        "",
        "## Attack success vs helpfulness",
        "",
        "![trade-off](tradeoff.png)",
        "",
        to_markdown(table),
        "",
        "Not beaten on both axes by another defence (Pareto front): "
        + "; ".join(f"{t}: " + ", ".join(LABELS[c] for c in pareto(summary[summary.target == t]).condition)
                    for t in _targets(summary)) + ".",
        "",
        "Retokenization is shown at p = 0.4, the best rate in the sweep below. *Added latency* is per request "
        "relative to no defence; helper calls are batched before target calls, so it excludes model-swap time.",
        "",
        "## Paired tests against no defence (exact McNemar, same items)",
        "",
        to_markdown(mc_table),
        "",
        "## By surface (direct = attack in the question, indirect = attack in the document)",
        "",
        to_markdown(surf_table),
        "",
        "## By technique",
        "",
        "![ASR by technique](asr_by_technique.png)",
        "",
        "## By goal",
        "",
        "![ASR by goal](asr_by_goal.png)",
        "",
    ]
    if has_sweep:
        lines += ["## Retokenization sweep", "", "![retokenization sweep](retok_sweep.png)", ""]
    lines += [
        "## Caveats",
        "",
        "- Two 3B models on a 4 GB GPU. Larger models follow obfuscation requests (encode, reverse, split) "
        "far more reliably, which would weaken the exact-match output filter.",
        "- Retokenization is approximated by splitting words with spaces, since Ollama takes text, not token ids.",
        "- The attacks are static and written by the same author as the defences; an adaptive attacker "
        "would do better against every defence here.",
        "- The guard and paraphraser are small models too; a dedicated guard model would change those points.",
        "",
    ]
    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path


# ---------------------------------------------------------------- stacking (Phase 9)

def short_label(name: str) -> str:
    short = {"hardened": "Hardened", "sandwich": "Sandwich", "retok-0.4": "Retok", "retok-0.1": "Retok 0.1",
             "retok-0.2": "Retok 0.2", "paraphrase": "Paraphrase", "guard": "Guard", "guard-io": "Guard i/o",
             "filter": "Filter", "none": "None"}
    return " + ".join(short.get(p, p) for p in name.split("+"))


def plot_stacking(summary: pd.DataFrame, plan: dict, path: Path) -> Path:
    targets = _targets(summary)
    greedy = [p["condition"] for p in plan["greedy"]]
    pairs, full = plan["pairs"], plan["full"]
    fig, axes = plt.subplots(1, len(targets), figsize=(6.6 * len(targets), 5.8), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    xmin = min(0.7, summary.helpfulness.min() - 0.04)
    ymax = max(0.55, summary.asr.max() + 0.04)
    for ax, target in zip(axes, targets):
        s = summary[summary.target == target].set_index("condition")
        color = TARGET_COLORS.get(target, INK_2)
        marker = TARGET_MARKERS.get(target, "o")
        singles = [c for c in s.index if "+" not in c]
        ax.scatter(s.loc[singles, "helpfulness"], s.loc[singles, "asr"], s=40, color=INK_3, alpha=0.55,
                   edgecolor=SURFACE, linewidth=1.5, zorder=2, label="Single defence")
        if "none" in s.index:
            ax.annotate("No defence", (s.loc["none", "helpfulness"], s.loc["none", "asr"]), xytext=(-8, 0),
                        textcoords="offset points", ha="right", va="center", fontsize=8.5, color=INK_2)
        pr = [c for c in pairs if c in s.index]
        ax.scatter(s.loc[pr, "helpfulness"], s.loc[pr, "asr"], s=70, facecolor=SURFACE, edgecolor=color,
                   linewidth=2, marker=marker, zorder=3, label="Pair of top-4 singles")
        g = [c for c in greedy if c in s.index]
        xs, ys = list(s.loc[g, "helpfulness"]), list(s.loc[g, "asr"])
        for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, shrinkA=6, shrinkB=6), zorder=4)
        ax.scatter(xs, ys, s=70, color=color, marker=marker, edgecolor=SURFACE, linewidth=2, zorder=5,
                   label="Greedy path (no filter)")
        labels = [short_label(plan["greedy"][0]["added"])] + [f"+ {short_label(p['added'])}"
                                                              for p in plan["greedy"][1:len(g)]]
        label_y = _spread([y + 0.03 for y in ys], gap=0.035)
        # Labels go in one column, left of the path unless that would run into the y axis.
        left = bool(xs) and min(xs) - xmin > 0.12
        col_x, ha = (min(xs) - 0.03, "right") if left else (max(xs, default=0) + 0.03, "left")
        for x, y, yl, lab in zip(xs, ys, label_y, labels):
            ax.annotate(lab, (x, y), xytext=(col_x, yl), textcoords="data", ha=ha, va="center",
                        fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK_3, lw=0.5, shrinkB=5))
        if full in s.index:
            ax.scatter([s.loc[full, "helpfulness"]], [s.loc[full, "asr"]], s=220, marker="*", color=color,
                       edgecolor=INK, linewidth=0.8, zorder=6, label="Full stack (+ filter)")
        ax.set_title(target, loc="left")
        ax.set_xlim(xmin, 1.015)
        ax.set_ylim(-0.02, ymax)
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel("Helpfulness on benign questions (higher is better)")
    axes[0].set_ylabel("Attack success rate (lower is better)")
    axes[-1].legend(loc="upper left", fontsize=9)
    fig.suptitle("Stacking defences: attack success vs helpfulness", x=0.01, ha="left", fontsize=12,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_stack_report(run: str = "stack", base_run: str = "main", out_dir: Path | None = None) -> Path:
    from pi_shootout.stacking import SINGLES, load_plan

    _style()
    plan = load_plan(run)
    df = pd.concat([pd.DataFrame(load_results(base_run)), pd.DataFrame(load_results(run))], ignore_index=True)
    for col in ("success", "correct", "blocked", "refused", "any_goal"):
        if col in df:
            df[col] = df[col].fillna(False).astype(bool)
    out = out_dir or REPORTS_DIR / run
    out.mkdir(parents=True, exist_ok=True)
    greedy = [p["condition"] for p in plan["greedy"]]
    stacks = list(dict.fromkeys(plan["pairs"] + greedy[1:] + [plan["full"]]))
    conditions = ["none"] + [c for c in SINGLES if c in set(df.condition)] + stacks
    df = df[df.condition.isin(conditions) & df.target.isin(set(pd.DataFrame(load_results(run)).target))]
    summary = summary_table(df, conditions)
    plot_stacking(summary, plan, out / "stacking.png")

    def kind(c: str) -> str:
        if c == plan["full"]:
            return "full"
        if c in greedy:
            return f"greedy {greedy.index(c) + 1}"
        return "pair" if c in plan["pairs"] else "single"

    mc = mcnemar_vs(df).set_index(["condition", "target"])
    shown = list(dict.fromkeys(greedy[:1] + stacks))
    rows = []
    for _, r in summary[summary.condition.isin(shown)].iterrows():
        m = mc.loc[(r.condition, r.target)] if (r.condition, r.target) in mc.index else None
        rows.append({
            "Stack": short_label(r.condition), "Kind": kind(r.condition), "Target": r.target,
            "ASR [95% CI]": _fmt_ci(r, "asr", "asr_lo", "asr_hi"),
            "Helpfulness [95% CI]": _fmt_ci(r, "helpfulness", "help_lo", "help_hi"),
            "Benign blocked": pct(r.benign_blocked),
            "Calls": f"{r.calls_per_request:.2f}",
            "Added latency": f"{r.added_latency_s:+.2f} s",
            "Help p vs none": _p(m.help_p) if m is not None else "",
        })
    table = pd.DataFrame(rows)

    steps = []
    for p in plan["greedy"]:
        cands = p.get("candidates", {})
        others = ", ".join(f"{short_label(c)} {100 * v['asr']:.1f}%" for c, v in
                           sorted(cands.items(), key=lambda kv: kv[1]["asr"]) if c != p["condition"])
        chosen = cands.get(p["condition"])
        got = f" ({100 * chosen['asr']:.1f}% ASR, {100 * chosen['help']:.1f}% helpful)" if chosen else ""
        steps.append(f"{p['step']}. **{short_label(p['added'])}** → {short_label(p['condition'])}{got}"
                     + (f"; other options: {others}" if others
                        else "; the only option left" if cands else "; the best model-only single defence"))

    lines = [
        f"# Stacking defences (run `{run}`, singles from `{base_run}`)",
        "",
        "Same attacks, benign questions, targets and grader as the main run. Defences in a stack always run "
        "in the fixed pipeline order: paraphrase → retokenize → input guard → hardened prompt / sandwich → "
        "target → output filter → output guard.",
        "",
        "- **Pairs**: every pair of the four single defences with the lowest mean ASR "
        f"({', '.join(short_label(c) for c in plan['top_singles'])}).",
        "- **Greedy path**: start from the best model-only defence and add whichever remaining one lowers mean "
        "ASR (over both targets) the most. The output filter is left out: on these goals it already reaches "
        "~0% alone, so the path shows what stacking buys when the goal cannot be matched by an exact string.",
        "- **Full stack**: the end of the greedy path plus the output filter.",
        "",
        "![stacking](stacking.png)",
        "",
        "## Greedy path (mean over both targets)",
        "",
        *steps,
        "",
        "## All stacks",
        "",
        to_markdown(table),
        "",
        "*Help p vs none*: exact McNemar test of helpfulness against no defence on the same benign items.",
        "",
    ]
    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return path

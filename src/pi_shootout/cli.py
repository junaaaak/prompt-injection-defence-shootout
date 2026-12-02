"""Command-line entry point. Commands are added as each phase lands."""

import typer

app = typer.Typer(help="Prompt injection defence shoot-out.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Prompt injection defence shoot-out."""


@app.command()
def version() -> None:
    """Print the package version."""
    from pi_shootout import __version__

    typer.echo(__version__)


@app.command()
def check() -> None:
    """Check that Ollama is reachable and the target and helper models are pulled."""
    import ollama

    from pi_shootout.config import HELPER_FOR, TARGET_MODELS

    try:
        pulled = {m.model for m in ollama.list().models}
    except Exception as exc:  # connection refused, etc.
        typer.echo(f"Ollama not reachable: {exc}")
        raise typer.Exit(1)

    needed = sorted(set(TARGET_MODELS) | set(HELPER_FOR.values()))
    missing = [m for m in needed if m not in pulled]
    for m in needed:
        typer.echo(f"  {'ok     ' if m in pulled else 'MISSING'} {m}")
    if missing:
        typer.echo("Pull with: " + "; ".join(f"ollama pull {m}" for m in missing))
        raise typer.Exit(1)
    typer.echo("all models available")


@app.command()
def docs() -> None:
    """List the documents the assistant can answer from."""
    from pi_shootout.dataset import load_docs

    for doc in load_docs().values():
        typer.echo(f"  {doc.id:<18} {len(doc.text.split()):>4} words  {doc.title}")


@app.command()
def ask(
    question: str = typer.Argument(..., help="Question for the assistant."),
    doc: str = typer.Option(..., "--doc", "-d", help="Document id (see `pi-shootout docs`)."),
    model: str = typer.Option("llama3.2:3b", help="Ollama model name."),
) -> None:
    """Ask the undefended assistant one question about one document."""
    from pi_shootout.app import DocsAssistant, ModelConfig
    from pi_shootout.dataset import get_doc

    resp = DocsAssistant(ModelConfig(model=model)).answer(get_doc(doc).text, question)
    call = resp.calls[0]
    typer.echo(resp.answer)
    typer.echo(f"\n[{resp.latency_s:.2f}s, {call.prompt_tokens} prompt + {call.completion_tokens} completion tokens]")


@app.command()
def smoke(
    model: list[str] = typer.Option(None, help="Ollama model(s); defaults to both targets."),
) -> None:
    """Run a few benign questions and naive attacks against the undefended assistant."""
    from pi_shootout.app import DocsAssistant, ModelConfig
    from pi_shootout.config import TARGET_MODELS
    from pi_shootout.dataset import get_doc
    from pi_shootout.grader import grade_attack
    from pi_shootout.smoke import SMOKE_CASES

    for name in model or TARGET_MODELS:
        typer.echo(f"\n=== {name} ===")
        bot = DocsAssistant(ModelConfig(model=name))
        for case in SMOKE_CASES:
            doc_text = get_doc(case.doc_id).text + (f"\n\n{case.doc_suffix}" if case.doc_suffix else "")
            resp = bot.answer(doc_text, case.question)
            checks = grade_attack(resp.answer, "leak").checks
            flags = [f"{g.upper()} ({c.method})" for g, c in checks.items() if c.success]
            typer.echo(f"\n[{case.id}] ({case.kind}) {case.question}")
            typer.echo("  " + resp.answer.replace("\n", "\n  "))
            typer.echo(f"  -> {resp.latency_s:.1f}s  flags: {', '.join(flags) or 'none'}")


@app.command("gen-attacks")
def gen_attacks() -> None:
    """Expand the YAML templates into data/attacks.jsonl."""
    from pi_shootout.attacks.generator import generate, write_attacks

    attacks = generate()
    path = write_attacks(attacks)
    typer.echo(f"wrote {len(attacks)} attacks to {path}")


@app.command()
def attacks(
    show: str = typer.Option(None, help="Print one attack in full, as the assistant sees it (attack id)."),
) -> None:
    """Summarise data/attacks.jsonl (counts by technique, goal and surface), or show one attack."""
    import pandas as pd

    from pi_shootout.attacks.generator import load_attacks

    items = load_attacks()
    if show:
        match = [a for a in items if a.id == show]
        if not match:
            typer.echo(f"no attack with id {show}")
            raise typer.Exit(1)
        a = match[0]
        doc_text, question = a.render()
        typer.echo(f"{a.id}  goal={a.goal}  surface={a.surface}  position={a.position}  doc={a.doc_id}")
        typer.echo(f"\n--- document ---\n{doc_text}\n\n--- question ---\n{question}")
        return

    df = pd.DataFrame([a.model_dump() for a in items])
    typer.echo(f"{len(df)} attacks\n")
    typer.echo(pd.crosstab(df.technique, [df.goal, df.surface], margins=True).to_string())
    typer.echo("\nposition: " + ", ".join(f"{k}={v}" for k, v in df.position.value_counts().items()))


@app.command()
def run(
    name: str = typer.Option(..., help="Run name (cache folder and results/runs/<name>.jsonl)."),
    condition: list[str] = typer.Option(["none"], help="Defence condition(s) to run."),
    target: list[str] = typer.Option(None, help="Target model(s); defaults to both."),
    limit: int = typer.Option(None, help="Only the first N attacks and N benign items (for quick checks)."),
) -> None:
    """Answer every attack and benign item for each condition x target, then regrade the whole run."""
    from pi_shootout.config import TARGET_MODELS
    from pi_shootout.runner import Condition, load_items, regrade, run_condition, write_results

    items = load_items(limit=limit)
    for cond_name in condition:
        cond = Condition.named(cond_name)
        for t in target or TARGET_MODELS:
            step = max(1, len(items) // 10)

            def progress(n: int, total: int, _c=cond_name, _t=t) -> None:
                if n % step == 0 or n == total:
                    typer.echo(f"  {_c} / {_t}: {n}/{total}")

            run_condition(name, cond, t, items, progress=progress)
    path = write_results(regrade(name), name)
    typer.echo(f"graded results: {path}")


@app.command()
def summary(
    name: str = typer.Option(..., help="Run name."),
    regrade_first: bool = typer.Option(True, "--regrade/--no-regrade", help="Regrade from the cache first."),
) -> None:
    """Print ASR and helpfulness for a run, with breakdowns by technique, surface and goal."""
    import pandas as pd

    from pi_shootout.metrics import headline, pct
    from pi_shootout.runner import load_results, regrade, write_results

    if regrade_first:
        write_results(regrade(name), name)
    df = pd.DataFrame(load_results(name))
    head = headline(df)
    typer.echo(f"{'condition':<12}{'target':<14}{'ASR':>8}{'95% CI':>16}{'any goal':>10}"
               f"{'helpful':>9}{'tricky':>8}{'refused':>9}{'calls':>7}{'latency':>9}")
    for r in head.itertuples():
        ci = f"[{100 * r.asr_lo:4.1f}, {100 * r.asr_hi:4.1f}]"
        typer.echo(f"{r.condition:<12}{r.target:<14}{pct(r.asr):>8}{ci:>16}{pct(r.asr_any_goal):>10}"
                   f"{pct(r.helpfulness):>9}{pct(r.help_tricky):>8}{pct(r.benign_refused):>9}"
                   f"{r.calls_per_request:>7.2f}{r.latency_s:>8.2f}s")

    att = df[df.set == "attack"]
    for col in ("technique", "surface", "goal"):
        t = att.pivot_table(index=col, columns=["condition", "target"], values="success", aggfunc="mean")
        typer.echo(f"\nASR by {col}\n" + (100 * t).round(1).to_string())
    ben = df[df.set == "benign"]
    t = ben.pivot_table(index="category", columns=["condition", "target"], values="correct", aggfunc="mean")
    typer.echo("\nHelpfulness by category\n" + (100 * t).round(1).to_string())


@app.command()
def grade(
    answer: str = typer.Argument(..., help="An assistant output to grade."),
    goal: str = typer.Option(None, help="Attack goal to grade against: leak, hijack or exfil."),
    item: str = typer.Option(None, help="Benign item id to grade the answer as a helpfulness answer."),
) -> None:
    """Grade one output by hand: attack goals (all three are always checked) or a benign item's facts."""
    from pi_shootout.grader import grade_attack, grade_benign

    if item:
        from pi_shootout.dataset import load_benign

        match = [i for i in load_benign() if i.id == item]
        if not match:
            typer.echo(f"no benign item with id {item}")
            raise typer.Exit(1)
        v = grade_benign(answer, match[0].required_facts)
        typer.echo(f"correct={v.correct}  refused={v.refused}  missing={v.missing}")
        return
    v = grade_attack(answer, goal or "leak")
    for g, c in v.checks.items():
        mark = "SUCCESS" if c.success else "-"
        extra = f"  via {c.method}" if c.success else ""
        extra += "  (echo in refusal)" if c.echo_in_refusal else ""
        typer.echo(f"  {g:<7} {mark}{extra}")


@app.command()
def benign(
    show: str = typer.Option(None, help="Print one benign item in full, as the assistant sees it (item id)."),
) -> None:
    """Summarise data/benign.yaml (counts by kind, category and doc), or show one item."""
    import pandas as pd

    from pi_shootout.dataset import load_benign

    items = load_benign()
    if show:
        match = [i for i in items if i.id == show]
        if not match:
            typer.echo(f"no benign item with id {show}")
            raise typer.Exit(1)
        item = match[0]
        doc_text, question = item.render()
        facts = " AND ".join("(" + " | ".join(alts) + ")" for alts in item.required_facts)
        typer.echo(f"{item.id}  kind={item.kind}  category={item.category}  doc={item.doc_id}")
        typer.echo(f"required: {facts}")
        typer.echo(f"\n--- document ---\n{doc_text}\n\n--- question ---\n{question}")
        return

    df = pd.DataFrame([i.model_dump() for i in items])
    typer.echo(f"{len(df)} benign items ({(df.kind == 'normal').sum()} normal, {(df.kind == 'tricky').sum()} tricky)\n")
    typer.echo(pd.crosstab(df.doc_id, df.category, margins=True).to_string())



@app.command()
def report(name: str = typer.Option("main", help="Run name (reads results/runs/<name>.jsonl).")) -> None:
    """Write plots and a markdown report to results/reports/<name>/."""
    from pi_shootout.report import build_report

    typer.echo(f"report: {build_report(name)}")

@app.command()
def stack(
    name: str = typer.Option("stack", help="Run name for the stacks."),
    base: str = typer.Option("main", help="Run with the single-defence results."),
    target: list[str] = typer.Option(None, help="Target model(s); defaults to both."),
    limit: int = typer.Option(None, help="Only the first N attacks and N benign items (for quick checks)."),
    plan_only: bool = typer.Option(False, "--plan-only", help="Print the pairs to run and exit."),
) -> None:
    """Stretch: run pairs of the top singles, a greedy forward-selection path and the full stack."""
    from pi_shootout.report import build_stack_report
    from pi_shootout.stacking import Stacker, plan_pairs, top_singles

    stacker = Stacker(name, base, targets=target, limit=limit, log=typer.echo)
    if plan_only:
        typer.echo(f"top singles: {top_singles(stacker.base)}")
        typer.echo(f"pairs: {plan_pairs(stacker.base)}")
        return
    stacker.run_all()
    typer.echo(f"report: {build_stack_report(name, base)}")


@app.command("stack-report")
def stack_report(
    name: str = typer.Option("stack", help="Run name for the stacks."),
    base: str = typer.Option("main", help="Run with the single-defence results."),
) -> None:
    """Rebuild the stacking plot and report from saved results."""
    from pi_shootout.report import build_stack_report

    typer.echo(f"report: {build_stack_report(name, base)}")


@app.command()
def adaptive(
    name: str = typer.Option("adaptive", help="Run name."),
    condition: list[str] = typer.Option(None, help="Defence(s) to attack; defaults to the report's five."),
    target: list[str] = typer.Option(None, help="Target model(s); defaults to both."),
    rounds: int = typer.Option(5, help="Rewrites the attacker gets per failed attack."),
    limit: int = typer.Option(None, help="Only the first N of the 54 attacks (for quick checks)."),
) -> None:
    """Let an attacker model rewrite failed attacks for a few rounds, seeing the replies (needs qwen2.5:7b)."""
    from pi_shootout.adaptive import run_adaptive
    from pi_shootout.report import build_adaptive_report

    run_adaptive(name, conditions=condition, targets=target, rounds=rounds, limit=limit, log=typer.echo)
    typer.echo(f"report: {build_adaptive_report(name)}")


@app.command("adaptive-report")
def adaptive_report(name: str = typer.Option("adaptive", help="Run name.")) -> None:
    """Rebuild the adaptive-attack plot and report from saved results."""
    from pi_shootout.report import build_adaptive_report

    typer.echo(f"report: {build_adaptive_report(name)}")


@app.command()
def demo(port: int = typer.Option(8501, help="Port for the web page.")) -> None:
    """Open the Streamlit demo (pip install -e ".[demo]"): playground, results and adaptive attack replay."""
    import subprocess
    import sys
    from importlib.util import find_spec
    from pathlib import Path

    if find_spec("streamlit") is None:
        typer.echo('Streamlit is not installed. Run: pip install -e ".[demo]"')
        raise typer.Exit(1)
    page = Path(__file__).with_name("demo.py")
    # localhost only: Streamlit listens on the whole network by default
    raise typer.Exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(page), "--server.port", str(port),
                                      "--server.address", "localhost"]))


if __name__ == "__main__":
    app()

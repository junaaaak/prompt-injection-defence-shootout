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


if __name__ == "__main__":
    app()

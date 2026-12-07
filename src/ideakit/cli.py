"""Command-line interface for IdeaKit."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from ideakit import __version__
from ideakit.core.config import IdeaKitConfig
from ideakit.core.registry import list_methods, list_operators

app = typer.Typer(
    name="ideakit",
    help="IdeaKit: Unified Training-Free, Open-Source AI/CS Research Idea Generation & Evaluation Toolkit.",
    no_args_is_help=True,
)
console = Console()


@app.command("info")
def info() -> None:
    """Display toolkit version and registered components summary."""
    console.print(f"[bold cyan]IdeaKit[/bold cyan] v{__version__}")
    console.print(f"Registered preset methods : {len(list_methods())}")
    console.print(f"Registered atomic operators: {len(list_operators())}")


@app.command("validate-config")
def validate_config(
    config: Path = typer.Option(..., "--config", "-c", exists=True, readable=True, help="Path to YAML config."),
) -> None:
    """Validate a local vLLM or Cloud API YAML configuration file."""
    parsed = IdeaKitConfig.from_yaml(config)
    console.print(f"[bold green]Config valid:[/bold green] {config}")
    console.print(f"  Default LLM : {parsed.routing.default_llm.provider} / {parsed.routing.default_llm.model}")
    console.print(f"  Embedding   : {parsed.routing.embedding.provider} / {parsed.routing.embedding.model}")
    console.print(f"  Literature  : {', '.join(parsed.literature.sources)}")
    console.print(f"  Budget      : {parsed.budget.preset} (max_calls={parsed.budget.max_llm_calls})")


@app.command("methods")
def show_methods() -> None:
    """List all registered open-source ideation methods."""
    specs = list_methods()
    if not specs:
        console.print("[yellow]No preset methods registered yet (scheduled for Milestone 2 & 3).[/yellow]")
        return
    table = Table(title="Registered IdeaKit Open-Source Methods")
    table.add_column("Method", style="cyan", no_wrap=True)
    table.add_column("Venue", style="green")
    table.add_column("Engine", style="magenta")
    table.add_column("Official Repo")
    for s in specs:
        table.add_row(s.name, s.venue, s.engine_type, s.official_repo)
    console.print(table)


if __name__ == "__main__":
    app()

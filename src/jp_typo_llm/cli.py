"""jp-typo CLI entry point."""

import platform
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(
    name="jp-typo", help="Japanese typo LLM analysis toolkit", invoke_without_command=True
)
config_app = typer.Typer(help="Configuration management commands")
data_app = typer.Typer(help="Dataset management commands")
app.add_typer(config_app, name="config")
app.add_typer(data_app, name="data")
console = Console()


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """Japanese typo LLM analysis toolkit."""
    if ctx.invoked_subcommand is None:
        console.print("[bold]jp-typo[/bold]: use --help to see available commands.")


@app.command()
def doctor() -> None:
    """Check environment: Python, packages, MPS, disk, etc."""
    import datasets
    import sklearn
    import torch
    import transformers

    table = Table(title="jp-typo doctor")
    table.add_column("Item", style="bold")
    table.add_column("Value")

    table.add_row("Platform", platform.platform())
    table.add_row("Architecture", platform.machine())
    table.add_row("Python", platform.python_version())
    table.add_row("torch", torch.__version__)
    table.add_row("transformers", transformers.__version__)
    table.add_row("datasets", datasets.__version__)
    table.add_row("scikit-learn", sklearn.__version__)
    table.add_row("MPS built", str(torch.backends.mps.is_built()))
    table.add_row("MPS available", str(torch.backends.mps.is_available()))

    # Disk free space
    project_root = Path(__file__).resolve().parent.parent.parent
    disk = shutil.disk_usage(project_root)
    free_gb = disk.free / (1024**3)
    table.add_row("Disk free", f"{free_gb:.1f} GB")

    # HF cache
    hf_cache = Path.home() / ".cache" / "huggingface"
    table.add_row("HF cache", str(hf_cache))
    table.add_row("HF cache exists", str(hf_cache.exists()))

    # Config / artifact dirs
    configs_dir = project_root / "configs"
    artifacts_dir = project_root / "artifacts"
    table.add_row("configs/ exists", str(configs_dir.exists()))
    table.add_row("artifacts/ writable", str(artifacts_dir.exists() and artifacts_dir.is_dir()))

    console.print(table)


@config_app.command()
def validate(
    config: Annotated[Path, typer.Option("--config", help="Path to YAML config file")],
) -> None:
    """Validate a YAML configuration file."""
    from jp_typo_llm.config import load_and_validate

    try:
        cfg, errors = load_and_validate(config)
    except (FileNotFoundError, TypeError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise typer.Exit(code=1) from None

    if errors:
        console.print("[red]Validation failed:[/red]")
        for err in errors:
            console.print(f"  - {err}")
        raise typer.Exit(code=1)

    console.print(f"[green]Config valid:[/green] {config}")
    table = Table(title="Configuration")
    table.add_column("Key", style="bold")
    table.add_column("Value")
    for key, value in cfg.items():
        table.add_row(str(key), str(value))
    console.print(table)


@data_app.command()
def inspect(
    path: Annotated[Path, typer.Argument(help="Path to JSON or Parquet file")],
    limit: Annotated[int, typer.Option("--limit", help="Number of examples to show")] = 5,
) -> None:
    """Inspect dataset examples from a JSON or Parquet file."""
    from jp_typo_llm.datasets.jcommonsenseqa import load_from_json
    from jp_typo_llm.schemas.examples import ExampleRecord
    from jp_typo_llm.storage.parquet import load_records

    if not path.exists():
        console.print(f"[red]Error:[/red] {path} not found")
        raise typer.Exit(code=1)

    if path.suffix == ".parquet":
        records = load_records(path, ExampleRecord)[:limit]
    else:
        records = load_from_json(path, limit=limit)

    table = Table(title=f"Dataset examples ({len(records)} shown)")
    table.add_column("#", style="dim")
    table.add_column("ID", style="bold", max_width=14)
    table.add_column("Dataset")
    table.add_column("Question", max_width=40)
    table.add_column("Answer", max_width=30)
    table.add_column("Choices", max_width=50)

    for i, rec in enumerate(records):
        choices_str = " / ".join(rec.choices) if rec.choices else "-"
        table.add_row(
            str(i),
            rec.example_id[:12],
            rec.dataset,
            rec.question,
            rec.answer_text or "-",
            choices_str,
        )

    console.print(table)

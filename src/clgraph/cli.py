"""
clgraph CLI — Column lineage analysis from the terminal.

Usage:
    clgraph analyze ./sql/ --dialect bigquery
    clgraph analyze query.sql --format json
    clgraph analyze query.sql --format dot
    clgraph diff old/ new/ --dialect bigquery
    clgraph mcp --pipeline ./sql/
"""

import json
from enum import Enum
from pathlib import Path
from typing import Optional

import typer
from typing_extensions import Annotated


class AnalyzeFormat(str, Enum):
    table = "table"
    json = "json"
    dot = "dot"


class DiffFormat(str, Enum):
    table = "table"
    json = "json"


app = typer.Typer(
    name="clgraph",
    help="Column lineage and pipeline dependency analysis for SQL.",
    no_args_is_help=True,
)


def _load_pipeline(path: Path, dialect: str):
    """Load a Pipeline from a file or directory."""
    from clgraph import Pipeline

    if path.is_dir():
        return Pipeline.from_sql_files(str(path), dialect=dialect)
    elif path.suffix == ".sql":
        sql = path.read_text()
        return Pipeline.from_sql_string(sql, dialect=dialect)
    elif path.suffix == ".json":
        return Pipeline.from_json_file(str(path))
    else:
        typer.echo(f"Error: unsupported file type: {path.suffix}", err=True)
        raise typer.Exit(code=1)


def _print_table_summary(pipeline):
    """Print a Rich table summary of the pipeline."""
    import sys

    from rich.console import Console
    from rich.table import Table

    console = Console(file=sys.stdout)

    summary = Table(title="Pipeline Tables")
    summary.add_column("Table", style="cyan")
    summary.add_column("Type", style="green")
    summary.add_column("Columns", justify="right")
    summary.add_column("Upstream", justify="right")
    summary.add_column("Downstream", justify="right")

    for table_name, table_node in pipeline.table_graph.tables.items():
        col_count = len(list(pipeline.get_columns_by_table(table_name)))
        upstream = pipeline.table_graph.get_dependencies(table_name)
        downstream = pipeline.table_graph.get_downstream(table_name)
        kind = "source" if table_node.is_source else "derived"

        summary.add_row(
            table_name,
            kind,
            str(col_count),
            str(len(upstream)),
            str(len(downstream)),
        )

    console.print(summary)

    total_tables = len(pipeline.table_graph.tables)
    total_cols = len(pipeline.columns)
    total_edges = len(pipeline.edges)
    console.print(
        f"\n[bold]{total_tables}[/bold] tables, "
        f"[bold]{total_cols}[/bold] columns, "
        f"[bold]{total_edges}[/bold] lineage edges"
    )

    issues = pipeline.get_all_issues()
    if issues:
        errors = [i for i in issues if i.severity.value == "error"]
        warnings = [i for i in issues if i.severity.value == "warning"]
        if errors:
            console.print(f"[red]{len(errors)} errors[/red]")
        if warnings:
            console.print(f"[yellow]{len(warnings)} warnings[/yellow]")


def _print_json_summary(pipeline):
    """Print pipeline summary as JSON."""
    tables = []
    for table_name, table_node in pipeline.table_graph.tables.items():
        columns = [
            {
                "name": col.column_name,
                "type": col.node_type,
                "pii": col.pii,
            }
            for col in pipeline.get_columns_by_table(table_name)
        ]
        tables.append(
            {
                "name": table_name,
                "is_source": table_node.is_source,
                "columns": columns,
            }
        )

    output = {
        "dialect": pipeline.dialect,
        "tables": tables,
        "columns": len(pipeline.columns),
        "edges": len(pipeline.edges),
        "issues": len(pipeline.get_all_issues()),
    }
    typer.echo(json.dumps(output, indent=2, default=str))


def _print_dot(pipeline):
    """Print pipeline lineage as Graphviz DOT."""
    from clgraph.visualizations import visualize_table_dependencies

    dot = visualize_table_dependencies(pipeline.table_graph)
    typer.echo(dot.source)


@app.command()
def analyze(
    path: Annotated[
        Path,
        typer.Argument(help="Path to SQL file, directory, or JSON pipeline file"),
    ],
    dialect: Annotated[
        str,
        typer.Option(help="SQL dialect"),
    ] = "bigquery",
    output_format: Annotated[
        AnalyzeFormat,
        typer.Option("--format", "-f", help="Output format: table, json, dot"),
    ] = AnalyzeFormat.table,
):
    """Analyze SQL files and display column lineage summary."""
    if not path.exists():
        typer.echo(f"Error: path does not exist: {path}", err=True)
        raise typer.Exit(code=1)

    pipeline = _load_pipeline(path, dialect)

    if output_format == AnalyzeFormat.json:
        _print_json_summary(pipeline)
    elif output_format == AnalyzeFormat.dot:
        _print_dot(pipeline)
    else:
        _print_table_summary(pipeline)


@app.command()
def diff(
    old_path: Annotated[
        Path,
        typer.Argument(help="Path to old SQL file or directory"),
    ],
    new_path: Annotated[
        Path,
        typer.Argument(help="Path to new SQL file or directory"),
    ],
    dialect: Annotated[
        str,
        typer.Option(help="SQL dialect"),
    ] = "bigquery",
    output_format: Annotated[
        DiffFormat,
        typer.Option("--format", "-f", help="Output format: table, json"),
    ] = DiffFormat.table,
):
    """Compare lineage between two SQL pipeline versions."""
    if not old_path.exists():
        typer.echo(f"Error: path does not exist: {old_path}", err=True)
        raise typer.Exit(code=1)
    if not new_path.exists():
        typer.echo(f"Error: path does not exist: {new_path}", err=True)
        raise typer.Exit(code=1)

    old_pipeline = _load_pipeline(old_path, dialect)
    new_pipeline = _load_pipeline(new_path, dialect)

    diff_result = new_pipeline.diff(old_pipeline)

    if output_format == DiffFormat.json:
        output = {
            "columns_added": diff_result.columns_added,
            "columns_removed": diff_result.columns_removed,
            "columns_modified": [
                {
                    "column": cd.full_name,
                    "field": cd.field_name,
                    "old_value": cd.old_value,
                    "new_value": cd.new_value,
                }
                for cd in diff_result.columns_modified
            ],
            "has_changes": diff_result.has_changes(),
        }
        typer.echo(json.dumps(output, indent=2, default=str))
    else:
        _print_diff_summary(diff_result)


def _print_diff_summary(diff_result):
    """Print diff summary as a Rich table."""
    import sys

    from rich.console import Console

    console = Console(file=sys.stdout)

    added = diff_result.columns_added
    removed = diff_result.columns_removed
    modified = diff_result.columns_modified

    if not added and not removed and not modified:
        console.print("[green]No lineage changes detected.[/green]")
        return

    if added:
        console.print(f"\n[green]+{len(added)} columns added[/green]")
        for col in added:
            console.print(f"  [green]+ {col}[/green]")

    if removed:
        console.print(f"\n[red]-{len(removed)} columns removed[/red]")
        for col in removed:
            console.print(f"  [red]- {col}[/red]")

    if modified:
        console.print(f"\n[yellow]~{len(modified)} columns modified[/yellow]")
        for cd in modified:
            console.print(f"  [yellow]~ {cd.full_name} ({cd.field_name})[/yellow]")


@app.command()
def detect(
    path: Annotated[
        Path,
        typer.Argument(help="Project directory to inspect"),
    ] = Path("."),
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit machine-readable JSON"),
    ] = False,
):
    """Propose which SQL to index and which dialect it is.

    Reports evidence and a confidence level; writes nothing and decides
    nothing. `clgraph init` records the answer.

    Confidence is what matters: "high" comes from a dbt profile's own
    adapter type and can be accepted as-is. Anything lower is a genuine
    question, because the wrong dialect produces a lineage graph that
    looks right and is not.
    """
    from clgraph.detect import detect as run_detection

    if not path.exists():
        typer.echo(f"Error: path does not exist: {path}", err=True)
        raise typer.Exit(code=1)

    result = run_detection(path)

    if as_json:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        return

    _print_detection(result)


def _print_detection(result) -> None:
    """Render a Detection for a human reader."""
    if not result.sql_dirs:
        typer.echo("No SQL files found.")
    else:
        typer.echo("SQL directories:")
        for candidate in result.sql_dirs:
            relative = candidate.to_dict(result.root)["path"]
            typer.echo(f"  {relative}  ({candidate.file_count} files, {candidate.kind})")

    guess = result.dialect
    typer.echo("")
    if guess.best is None:
        typer.echo("Dialect: no evidence found.")
    else:
        typer.echo(f"Dialect: {guess.best}  (confidence: {guess.confidence})")
        for reason in guess.evidence:
            typer.echo(f"  - {reason}")

    if guess.confidence != "high":
        typer.echo("")
        typer.echo("Confirm the dialect before indexing; clgraph will not guess it.")


@app.command()
def init(
    sql_dir: Annotated[
        Optional[str],
        typer.Option("--sql-dir", help="Directory of SQL files, or a JSON pipeline"),
    ] = None,
    dialect: Annotated[
        Optional[str],
        typer.Option(help="SQL dialect. Required for SQL files; never inferred."),
    ] = None,
    project_dir: Annotated[
        Path,
        typer.Option("--project-dir", help="Project root to configure"),
    ] = Path("."),
    into_pyproject: Annotated[
        bool,
        typer.Option("--into-pyproject", help="Write [tool.clgraph] instead of clgraph.toml"),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Overwrite existing clgraph configuration"),
    ] = False,
    yes: Annotated[
        bool,
        typer.Option("--yes", "-y", help="Never prompt; fail instead of asking"),
    ] = False,
):
    """Configure this project for clgraph.

    Run bare, it detects candidates and asks. With --yes it never prompts,
    which is how agents and CI invoke it: everything must be passed
    explicitly, and a missing dialect is an error rather than a guess.
    """
    from clgraph.config_writer import write_config
    from clgraph.detect import detect as run_detection

    detection = run_detection(project_dir)

    resolved_sql_dir = sql_dir or _choose_sql_dir(detection, yes)
    resolved_dialect = dialect or _choose_dialect(detection, resolved_sql_dir, yes)

    try:
        result = write_config(
            project_dir,
            sql_dir=resolved_sql_dir,
            dialect=resolved_dialect,
            into_pyproject=into_pyproject,
            force=force,
        )
    except (ValueError, FileExistsError) as err:
        typer.echo(f"Error: {err}", err=True)
        raise typer.Exit(code=1) from err

    typer.echo(f"Wrote {result.describe()}")
    if result.gitignore_updated:
        typer.echo("Added .clgraph/ to .gitignore")
    typer.echo("Next: clgraph index")


def _choose_sql_dir(detection, yes: bool) -> str:
    """Pick the SQL directory, prompting only when allowed."""
    candidates = detection.sql_dirs

    if yes:
        if not candidates:
            typer.echo(
                "Error: no SQL directory found and --sql-dir was not given.",
                err=True,
            )
            raise typer.Exit(code=1)
        return candidates[0].to_dict(detection.root)["path"]

    if not candidates:
        return typer.prompt("Where are your SQL files?")

    default = candidates[0].to_dict(detection.root)["path"]
    typer.echo("SQL directories found:")
    for candidate in candidates:
        relative = candidate.to_dict(detection.root)["path"]
        typer.echo(f"  {relative}  ({candidate.file_count} files, {candidate.kind})")
    return typer.prompt("Which directory holds your SQL?", default=default)


def _choose_dialect(detection, sql_dir: str, yes: bool) -> Optional[str]:
    """Pick the dialect, prompting only when allowed.

    A JSON pipeline carries its own dialect, so it is never asked about.
    """
    if sql_dir.endswith(".json"):
        return None

    guess = detection.dialect

    if yes:
        typer.echo(
            "Error: --dialect is required with --yes. clgraph does not guess: "
            "the wrong dialect yields a plausible but incorrect lineage graph.",
            err=True,
        )
        if guess.best:
            typer.echo(f"Detection suggests: {guess.best} ({guess.confidence})", err=True)
        raise typer.Exit(code=1)

    if guess.best:
        typer.echo(f"Detected dialect: {guess.best} (confidence: {guess.confidence})")
        for reason in guess.evidence:
            typer.echo(f"  - {reason}")
        return typer.prompt("Which SQL dialect?", default=guess.best)

    return typer.prompt("Which SQL dialect?")


@app.command()
def mcp(
    pipeline: Annotated[
        Optional[Path],
        typer.Option("--pipeline", "-p", help="Path to SQL files directory or JSON pipeline file"),
    ] = None,
    dialect: Annotated[
        Optional[str],
        typer.Option(help="SQL dialect. Required for SQL directories; never inferred."),
    ] = None,
    transport: Annotated[
        str,
        typer.Option(help="Transport type: stdio, http"),
    ] = "stdio",
    no_llm_tools: Annotated[
        bool,
        typer.Option("--no-llm-tools", help="Exclude LLM-dependent tools"),
    ] = False,
):
    """Start MCP server for LLM integration (Claude Code, Claude Desktop, etc.).

    --pipeline is optional. Without it, the project's own configuration
    decides what to index: $CLGRAPH_PIPELINE, then clgraph.toml, then
    [tool.clgraph] in pyproject.toml, then a cached .clgraph/pipeline.json.
    An unconfigured project still starts a server; its tools report that
    setup has not run yet.

    Requires the mcp extra: pip install clgraph[mcp]
    """
    from clgraph.mcp.config import load_pipeline, resolve

    if pipeline is not None and not pipeline.exists():
        typer.echo(f"Error: path does not exist: {pipeline}", err=True)
        raise typer.Exit(code=1)

    source = resolve(
        Path.cwd(),
        cli_path=str(pipeline) if pipeline is not None else None,
        cli_dialect=dialect,
    )

    try:
        from clgraph.mcp import run_mcp_server
    except ImportError as err:
        typer.echo(
            "Error: MCP dependencies not installed. Install with: pip install clgraph[mcp]",
            err=True,
        )
        raise typer.Exit(code=1) from err

    if source is None:
        typer.echo(
            "No clgraph configuration found; starting unconfigured. "
            "Run /clgraph:setup or pass --pipeline.",
            err=True,
        )
        loaded = None
    else:
        typer.echo(f"Loading pipeline from {source.describe()}", err=True)
        loaded = load_pipeline(source)

    run_mcp_server(
        loaded,
        llm=None,
        include_llm_tools=not no_llm_tools,
        transport=transport,
    )


if __name__ == "__main__":
    app()

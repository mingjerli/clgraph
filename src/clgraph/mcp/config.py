"""
Pipeline source resolution for the MCP server.

Plugin hosts spawn the server with no arguments, so it has to work out
what to index from the project itself. This module answers one question:
"what has this project been configured to index?"

It deliberately does not answer "what does this project probably want
indexed?" Guessing a SQL directory is only safe when the dialect is also
known, and an unconfirmed dialect produces a graph that is plausible and
wrong -- sqlglot parses most of a corpus under the wrong grammar without
complaining. So an unconfigured project resolves to None, and setup asks
the user instead.

Resolution order, first hit wins:

    1. --pipeline / --dialect command-line arguments
    2. $CLGRAPH_PIPELINE / $CLGRAPH_DIALECT
    3. clgraph.toml            (top-level keys, nearest ancestor)
    4. [tool.clgraph]          (in pyproject.toml, nearest ancestor)
    5. .clgraph/pipeline.json  (a warm cache with no config beside it)
    6. None
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Mapping, Optional

try:
    # tomllib is stdlib from 3.11; clgraph still supports 3.10, where the
    # tomli backport (a conditional dependency) stands in for it.
    import tomllib  # ty: ignore[unresolved-import]
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # ty: ignore[unresolved-import]

if TYPE_CHECKING:
    from ..pipeline import Pipeline

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "clgraph.toml"
PYPROJECT_FILENAME = "pyproject.toml"
CACHE_RELPATH = Path(".clgraph") / "pipeline.json"
DBT_PROJECT_FILENAME = "dbt_project.yml"

ENV_PIPELINE = "CLGRAPH_PIPELINE"
ENV_DIALECT = "CLGRAPH_DIALECT"
ENV_PROJECT_DIR = "CLGRAPH_PROJECT_DIR"

KIND_JSON = "json"
KIND_SQL_DIR = "sql_dir"
KIND_DBT = "dbt"


@dataclass(frozen=True)
class PipelineSource:
    """What this project has been configured to index.

    Attributes:
        path: Location of the SQL directory or serialized pipeline.
        dialect: SQL dialect, or None if it was never stated. Never
            defaulted -- see ``is_complete``.
        kind: One of "json", "sql_dir", "dbt".
        origin: Where this came from, for error messages and
            ``graph_status``: "cli", "env", "clgraph.toml",
            "pyproject.toml", or "cache".
    """

    path: Path
    dialect: Optional[str]
    kind: str
    origin: str

    @property
    def is_complete(self) -> bool:
        """Whether this source can be loaded as-is.

        A serialized pipeline carries its own dialect. A directory of SQL
        files does not, and indexing one without a stated dialect is the
        silent-wrong-graph failure this module exists to prevent.
        """
        return self.kind == KIND_JSON or bool(self.dialect)

    def describe(self) -> str:
        """One-line human-readable summary, for logs and status output."""
        dialect = self.dialect or "no dialect set"
        return f"{self.path} ({self.kind}, {dialect}, from {self.origin})"


def resolve(
    cwd: Path,
    cli_path: Optional[str] = None,
    cli_dialect: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[PipelineSource]:
    """Resolve what to index, or None if the project is unconfigured.

    Args:
        cwd: Directory to resolve from. Config lookup walks up from here.
        cli_path: Explicit --pipeline argument, if given.
        cli_dialect: Explicit --dialect argument, if given.
        env: Environment mapping. Defaults to os.environ.

    Returns:
        The configured source, or None if nothing configures this project.
        A returned source may still be incomplete -- check ``is_complete``.
    """
    env = os.environ if env is None else env
    cwd = Path(cwd)

    if cli_path:
        return _build(cwd, cli_path, cli_dialect, origin="cli")

    env_path = env.get(ENV_PIPELINE)
    if env_path:
        return _build(cwd, env_path, env.get(ENV_DIALECT), origin="env")

    from_config = _from_config_files(cwd)
    if from_config is not None:
        return from_config

    cache = _find_upwards(cwd, CACHE_RELPATH)
    if cache is not None:
        return PipelineSource(path=cache, dialect=None, kind=KIND_JSON, origin="cache")

    return None


# =============================================================================
# Config files
# =============================================================================


def _from_config_files(cwd: Path) -> Optional[PipelineSource]:
    """Read clgraph.toml, then [tool.clgraph] in pyproject.toml."""
    config_file = _find_upwards(cwd, Path(CONFIG_FILENAME))
    if config_file is not None:
        table = _read_toml(config_file)
        if table:
            source = _from_table(table, config_file, origin=CONFIG_FILENAME)
            if source is not None:
                return source

    pyproject = _find_upwards(cwd, Path(PYPROJECT_FILENAME))
    if pyproject is not None:
        data = _read_toml(pyproject)
        table = data.get("tool", {}).get("clgraph", {})
        if table:
            return _from_table(table, pyproject, origin=PYPROJECT_FILENAME)

    return None


def _from_table(table: Dict[str, Any], config_file: Path, origin: str) -> Optional[PipelineSource]:
    """Build a source from a parsed config table.

    Paths are resolved against the config file's own directory, not the
    cwd -- the server may be spawned from anywhere in the tree.
    """
    raw_path = table.get("sql_dir")
    if not raw_path:
        logger.warning("%s configures clgraph but sets no 'sql_dir'; ignoring it.", config_file)
        return None

    return _build(config_file.parent, str(raw_path), table.get("dialect"), origin=origin)


def _read_toml(path: Path) -> Dict[str, Any]:
    """Parse a TOML file, returning {} if it cannot be read.

    A malformed config must not take the server down: the tools report
    "not configured" and point at setup, which rewrites the file.
    """
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as err:
        logger.warning("Could not read %s: %s", path, err)
        return {}


# =============================================================================
# Paths
# =============================================================================


def _build(base: Path, raw_path: str, dialect: Optional[str], origin: str) -> PipelineSource:
    """Assemble a PipelineSource from a raw path string."""
    path = _absolute(base, raw_path)
    return PipelineSource(
        path=path,
        dialect=dialect or None,
        kind=_classify(path),
        origin=origin,
    )


def _absolute(base: Path, raw_path: str) -> Path:
    """Resolve raw_path against base, leaving absolute paths alone."""
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate
    return base / candidate


def _classify(path: Path) -> str:
    """Classify a configured path. Classification, not discovery."""
    if path.suffix == ".json":
        return KIND_JSON
    if (path / DBT_PROJECT_FILENAME).exists() or (path.parent / DBT_PROJECT_FILENAME).exists():
        return KIND_DBT
    return KIND_SQL_DIR


def _find_upwards(start: Path, relpath: Path) -> Optional[Path]:
    """Find relpath in start or its nearest ancestor."""
    start = Path(start).resolve()
    for directory in (start, *start.parents):
        candidate = directory / relpath
        if candidate.exists():
            return candidate
    return None


# =============================================================================
# Loading
# =============================================================================


def load_pipeline(source: PipelineSource) -> "Pipeline":
    """Load a resolved source into a Pipeline.

    Args:
        source: A source from :func:`resolve`.

    Returns:
        The built Pipeline.

    Raises:
        SystemExit: If the source names SQL files with no dialect. Parsing
            under the wrong grammar mostly succeeds, so the graph comes out
            plausible and wrong; refusing is the safe failure.
    """
    from ..pipeline import Pipeline

    if source.kind == KIND_JSON:
        return Pipeline.from_json_file(str(source.path))

    dialect = source.dialect
    if not dialect:
        raise SystemExit(
            f"clgraph: no SQL dialect set for {source.path} "
            f"(configured via {source.origin}).\n"
            f"Pass --dialect, set 'dialect' in clgraph.toml, or run /clgraph:setup.\n"
            f"clgraph does not guess: the wrong dialect yields a plausible but "
            f"incorrect lineage graph."
        )

    if source.kind == KIND_DBT:
        project_dir = (
            source.path if (source.path / DBT_PROJECT_FILENAME).exists() else source.path.parent
        )
        return Pipeline.from_dbt_models(str(project_dir), dialect=dialect)

    return Pipeline.from_sql_files(str(source.path), dialect=dialect)

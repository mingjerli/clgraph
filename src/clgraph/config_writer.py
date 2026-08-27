"""
Record the setup answers as project configuration.

This is the counterpart to :mod:`clgraph.mcp.config`, which reads what
this writes. Detection proposes, a human confirms, and this module makes
the answer durable so nothing downstream ever has to guess again.

Two surfaces are supported because plenty of dbt and warehouse repos have
no ``pyproject.toml`` at all: ``clgraph.toml`` at the project root is the
default and what the docs show, and ``[tool.clgraph]`` is available for
Python projects that would rather keep configuration in one file.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import FrozenSet, Optional

from sqlglot.dialects.dialect import Dialect

from .mcp.config import CACHE_RELPATH, CONFIG_FILENAME, PYPROJECT_FILENAME

logger = logging.getLogger(__name__)

GITIGNORE_FILENAME = ".gitignore"
GITIGNORE_ENTRY = ".clgraph/"
GITIGNORE_COMMENT = "# clgraph lineage index (rebuild with: clgraph index)"

PYPROJECT_TABLE = "[tool.clgraph]"

_CLGRAPH_TABLE_RE = re.compile(
    r"^\[tool\.clgraph\]\s*$.*?(?=^\[|\Z)",
    re.MULTILINE | re.DOTALL,
)


@dataclass(frozen=True)
class InitResult:
    """What ``write_config`` did, so callers can report it accurately."""

    config_path: Path
    target: str
    sql_dir: str
    dialect: Optional[str]
    gitignore_updated: bool

    def describe(self) -> str:
        """One-line summary for CLI and agent output."""
        dialect = self.dialect or "dialect from pipeline file"
        return f"{self.target}: sql_dir={self.sql_dir}, {dialect}"


def write_config(
    project_dir: Path,
    sql_dir: str,
    dialect: Optional[str],
    *,
    into_pyproject: bool = False,
    force: bool = False,
) -> InitResult:
    """Write project configuration and ignore the index directory.

    Args:
        project_dir: Project root. Config is written here.
        sql_dir: SQL directory or JSON pipeline, relative to project_dir.
            An absolute path inside the project is stored relative.
        dialect: SQL dialect. Required unless sql_dir is a .json pipeline,
            which carries its own.
        into_pyproject: Write ``[tool.clgraph]`` instead of clgraph.toml.
        force: Overwrite existing clgraph configuration.

    Returns:
        An InitResult describing what was written.

    Raises:
        ValueError: If the dialect is unknown or sql_dir does not exist.
            Validation runs before anything is written, so a rejected call
            leaves the project untouched.
        FileExistsError: If configuration already exists and force is not
            set.
    """
    root = Path(project_dir)
    relative_sql_dir = _validate(root, sql_dir, dialect)

    if into_pyproject:
        config_path = _write_pyproject(root, relative_sql_dir, dialect, force=force)
        target = PYPROJECT_FILENAME
    else:
        config_path = _write_clgraph_toml(root, relative_sql_dir, dialect, force=force)
        target = CONFIG_FILENAME

    return InitResult(
        config_path=config_path,
        target=target,
        sql_dir=relative_sql_dir,
        dialect=dialect,
        gitignore_updated=ensure_gitignore(root),
    )


# =============================================================================
# Validation
# =============================================================================


def _validate(root: Path, sql_dir: str, dialect: Optional[str]) -> str:
    """Check inputs and normalise sql_dir. Writes nothing."""
    target = _resolve_sql_dir(root, sql_dir)

    if not target.exists():
        raise ValueError(
            f"sql_dir does not exist: {target}\n"
            f"Run 'clgraph detect' to see which directories hold SQL."
        )

    if target.suffix != ".json":
        _validate_dialect(dialect)

    return _relative_sql_dir(root, target)


def _validate_dialect(dialect: Optional[str]) -> None:
    """Reject anything sqlglot cannot actually parse with."""
    if not dialect:
        raise ValueError(
            "A dialect is required for SQL files. clgraph does not guess: "
            "the wrong dialect yields a plausible but incorrect lineage graph.\n"
            f"Known dialects include: {_dialect_examples()}"
        )

    if dialect.lower() not in known_dialects():
        raise ValueError(
            f"Unknown dialect: {dialect!r}\nKnown dialects include: {_dialect_examples()}"
        )


def known_dialects() -> FrozenSet[str]:
    """Every dialect name sqlglot recognises."""
    return frozenset(name for name in Dialect.classes if name)


def _dialect_examples() -> str:
    """A readable subset for error messages, not the full registry."""
    common = ("bigquery", "snowflake", "postgres", "redshift", "duckdb", "databricks", "spark")
    available = known_dialects()
    return ", ".join(name for name in common if name in available) + ", ..."


def _resolve_sql_dir(root: Path, sql_dir: str) -> Path:
    candidate = Path(sql_dir.rstrip("/\\")).expanduser()
    return candidate if candidate.is_absolute() else root / candidate


def _relative_sql_dir(root: Path, target: Path) -> str:
    """Store paths relative to the project so the config stays portable."""
    try:
        return target.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return target.as_posix()


# =============================================================================
# Writers
# =============================================================================


def _write_clgraph_toml(root: Path, sql_dir: str, dialect: Optional[str], *, force: bool) -> Path:
    config_path = root / CONFIG_FILENAME

    if config_path.exists() and not force:
        raise FileExistsError(f"{config_path} already exists. Pass --force to overwrite it.")

    config_path.write_text(_render_toml(sql_dir, dialect))
    logger.info("Wrote %s", config_path)
    return config_path


def _render_toml(sql_dir: str, dialect: Optional[str]) -> str:
    lines = [
        "# clgraph project configuration",
        "# Written by `clgraph init`. Read by the CLI and the MCP server.",
        "",
        f'sql_dir = "{sql_dir}"',
    ]
    if dialect:
        lines.append(f'dialect = "{dialect}"')
    return "\n".join(lines) + "\n"


def _write_pyproject(root: Path, sql_dir: str, dialect: Optional[str], *, force: bool) -> Path:
    config_path = root / PYPROJECT_FILENAME
    existing = config_path.read_text() if config_path.exists() else ""

    if _CLGRAPH_TABLE_RE.search(existing):
        if not force:
            raise FileExistsError(
                f"{config_path} already has a {PYPROJECT_TABLE} table. Pass --force to replace it."
            )
        updated = _CLGRAPH_TABLE_RE.sub(_render_pyproject_table(sql_dir, dialect), existing)
    else:
        separator = "" if not existing or existing.endswith("\n\n") else "\n"
        updated = existing + separator + _render_pyproject_table(sql_dir, dialect)

    config_path.write_text(updated)
    logger.info("Wrote %s to %s", PYPROJECT_TABLE, config_path)
    return config_path


def _render_pyproject_table(sql_dir: str, dialect: Optional[str]) -> str:
    lines = [PYPROJECT_TABLE, f'sql_dir = "{sql_dir}"']
    if dialect:
        lines.append(f'dialect = "{dialect}"')
    return "\n".join(lines) + "\n"


# =============================================================================
# .gitignore
# =============================================================================


def ensure_gitignore(root: Path) -> bool:
    """Ignore the index directory, exactly once.

    The index is a build artifact: it goes stale on every SQL edit, and a
    committed one shows up as a spurious diff in every branch. CI rebuilds
    it with ``clgraph index --check``.

    Returns:
        True if the entry was added, False if it was already covered.
    """
    gitignore = root / GITIGNORE_FILENAME
    existing = gitignore.read_text() if gitignore.exists() else ""

    if _already_ignored(existing):
        return False

    # A blank separator line only makes sense when there is content above.
    if not existing:
        addition = f"{GITIGNORE_COMMENT}\n{GITIGNORE_ENTRY}\n"
    else:
        prefix = "" if existing.endswith("\n") else "\n"
        addition = f"{prefix}\n{GITIGNORE_COMMENT}\n{GITIGNORE_ENTRY}\n"
    gitignore.write_text(existing + addition)
    logger.info("Added %s to %s", GITIGNORE_ENTRY, gitignore)
    return True


def _already_ignored(contents: str) -> bool:
    """Whether any existing line already covers the index directory."""
    wanted = {GITIGNORE_ENTRY, GITIGNORE_ENTRY.rstrip("/"), str(CACHE_RELPATH)}
    return any(line.strip() in wanted for line in contents.splitlines())

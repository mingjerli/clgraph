"""
Propose a SQL source and dialect for a project.

Detection gathers evidence and rates its own confidence. It never
decides, and it never writes anything: ``clgraph init`` and
``/clgraph:setup`` take what this returns, show it to a human, and record
the answer.

That split exists because the dialect cannot be guessed safely. sqlglot
parses most of a corpus under the wrong grammar without complaining, so a
bad guess yields a lineage graph that looks right and is not -- the worst
failure mode for something an agent will trust. Confidence is the signal
setup keys on: HIGH is offered pre-selected, anything lower is a real
question.

Evidence, strongest first:

    1. A dbt profile's ``type:`` -- the warehouse's own config. HIGH.
    2. Syntax markers unique to one dialect (QUALIFY, SAFE_CAST, ...).
    3. Parse scoring: how many statements fail per candidate dialect.

Scoring is deliberately last, and weak. Snowflake-only syntax such as
QUALIFY and IFF() parses cleanly under all eight candidates, so scoring
separates almost nothing there; it earns its place mainly on BigQuery's
backticked paths and other syntax sqlglot genuinely cannot read. The
markers do most of the discriminating. See TestParseScoringIsWeak.
"""

import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sqlglot
from sqlglot import exp

logger = logging.getLogger(__name__)

try:
    import yaml

    YAML_AVAILABLE = True
except ImportError:  # pyyaml is an optional extra
    YAML_AVAILABLE = False


class Confidence:
    """How much weight setup should give the proposed dialect."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NONE = "none"


#: Dialects considered during scoring. Curated rather than exhaustive --
#: every extra candidate costs a full parse pass over the corpus.
CANDIDATE_DIALECTS: Tuple[str, ...] = (
    "bigquery",
    "snowflake",
    "postgres",
    "redshift",
    "duckdb",
    "mysql",
    "spark",
    "trino",
)

#: Directories never worth scanning for a project's own SQL.
IGNORED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "__pycache__",
        ".clgraph",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
        "target",
        "site-packages",
        ".tox",
        "htmlcov",
    }
)

#: Regexes that only appear in one dialect's SQL, with the label shown as
#: evidence. Kept small and strongly discriminating on purpose: a marker
#: that fires on two dialects is worse than no marker.
DIALECT_MARKERS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "snowflake": (
        (r"\bQUALIFY\b", "QUALIFY clause"),
        (r"\bIFF\s*\(", "IFF() function"),
        (r"::\s*VARIANT\b", "::VARIANT cast"),
        (r"\bLATERAL\s+FLATTEN\b", "LATERAL FLATTEN"),
        (r"\bCURRENT_WAREHOUSE\s*\(", "CURRENT_WAREHOUSE()"),
    ),
    "bigquery": (
        (r"\bSAFE_CAST\s*\(", "SAFE_CAST()"),
        (r"\bSTRUCT\s*<", "STRUCT<> type"),
        (r"`[\w-]+\.[\w-]+\.[\w-]+`", "backticked project.dataset.table"),
        (r"_PARTITIONTIME\b", "_PARTITIONTIME pseudo-column"),
        (r"\bSELECT\s+\*\s+EXCEPT\s*\(", "SELECT * EXCEPT()"),
    ),
    "postgres": (
        (r"\bSERIAL\b", "SERIAL type"),
        (r"\bILIKE\b", "ILIKE operator"),
        (r"\bRETURNING\b", "RETURNING clause"),
        (r"\bgenerate_series\s*\(", "generate_series()"),
    ),
    "redshift": (
        (r"\bDISTKEY\b", "DISTKEY"),
        (r"\bSORTKEY\b", "SORTKEY"),
        (r"\bENCODE\s+\w+", "column ENCODE"),
    ),
    "duckdb": (
        (r"\bread_csv_auto\s*\(", "read_csv_auto()"),
        (r"\bread_parquet\s*\(", "read_parquet()"),
    ),
    "mysql": (
        (r"\bAUTO_INCREMENT\b", "AUTO_INCREMENT"),
        (r"\bENGINE\s*=", "ENGINE="),
    ),
    "spark": (
        (r"\bUSING\s+DELTA\b", "USING DELTA"),
        (r"\bLATERAL\s+VIEW\b", "LATERAL VIEW"),
    ),
}

#: dbt adapter names that map onto a sqlglot dialect. Adapters absent here
#: (custom vendor adapters) are reported as unknown rather than guessed.
DBT_TYPE_TO_DIALECT = {
    "bigquery": "bigquery",
    "snowflake": "snowflake",
    "postgres": "postgres",
    "redshift": "redshift",
    "duckdb": "duckdb",
    "databricks": "spark",
    "spark": "spark",
    "trino": "trino",
    "athena": "trino",
    "mysql": "mysql",
}

MAX_FILES_SCORED = 40
"""Cap on files pushed through the parse-scoring pass, for large repos."""


@dataclass(frozen=True)
class SqlDirCandidate:
    """A directory that holds SQL, and how much of it."""

    path: Path
    file_count: int
    kind: str  # "sql_dir" | "dbt"

    def to_dict(self, root: Path) -> Dict[str, Any]:
        return {
            "path": _relative(self.path, root),
            "file_count": self.file_count,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class DialectGuess:
    """A proposed dialect, with the reasoning attached."""

    best: Optional[str]
    confidence: str
    evidence: Tuple[str, ...]
    scores: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "best": self.best,
            "confidence": self.confidence,
            "evidence": list(self.evidence),
            "scores": dict(self.scores),
        }


@dataclass(frozen=True)
class Detection:
    """Everything detection has to say about a project."""

    root: Path
    sql_dirs: Tuple[SqlDirCandidate, ...]
    dialect: DialectGuess

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sql_dirs": [c.to_dict(self.root) for c in self.sql_dirs],
            "dialect": self.dialect.to_dict(),
        }


def detect(project_dir: Path) -> Detection:
    """Inspect a project and propose what to index.

    Args:
        project_dir: Root of the project to inspect.

    Returns:
        A Detection. Writes nothing, decides nothing.
    """
    root = Path(project_dir)
    candidates = _find_sql_dirs(root)
    sql_files = _sample_sql_files(candidates)

    return Detection(root=root, sql_dirs=candidates, dialect=_guess_dialect(root, sql_files))


# =============================================================================
# SQL directories
# =============================================================================


def _find_sql_dirs(root: Path) -> Tuple[SqlDirCandidate, ...]:
    """Find directories containing .sql files, most populous first."""
    dbt_roots = _dbt_project_roots(root)
    counts: Dict[Path, int] = {}

    for sql_file in root.rglob("*.sql"):
        if _is_ignored(sql_file, root):
            continue
        counts[sql_file.parent] = counts.get(sql_file.parent, 0) + 1

    candidates = [
        SqlDirCandidate(
            path=directory,
            file_count=count,
            kind="dbt" if _under_any(directory, dbt_roots) else "sql_dir",
        )
        for directory, count in counts.items()
    ]
    candidates.sort(key=lambda c: (-c.file_count, str(c.path)))
    return tuple(candidates)


def _is_ignored(path: Path, root: Path) -> bool:
    """Whether any path segment below root is a noise directory."""
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return True
    return any(part in IGNORED_DIRS for part in parts)


def _dbt_project_roots(root: Path) -> Tuple[Path, ...]:
    """Directories containing a dbt_project.yml."""
    return tuple(
        found.parent for found in root.rglob("dbt_project.yml") if not _is_ignored(found, root)
    )


def _under_any(directory: Path, roots: Tuple[Path, ...]) -> bool:
    return any(directory == r or r in directory.parents for r in roots)


def _sample_sql_files(candidates: Tuple[SqlDirCandidate, ...]) -> List[Path]:
    """Collect SQL files to analyse, capped for large repositories."""
    files: List[Path] = []
    for candidate in candidates:
        for sql_file in sorted(candidate.path.glob("*.sql")):
            files.append(sql_file)
            if len(files) >= MAX_FILES_SCORED:
                return files
    return files


# =============================================================================
# Dialect
# =============================================================================


def _guess_dialect(root: Path, sql_files: List[Path]) -> DialectGuess:
    """Weigh the evidence and propose a dialect."""
    if not sql_files:
        return DialectGuess(best=None, confidence=Confidence.NONE, evidence=(), scores={})

    corpus = _read_corpus(sql_files)
    scores = _parse_scores(corpus)

    profile = _dialect_from_dbt_profile(root)
    if profile is not None:
        dialect, evidence = profile
        return DialectGuess(
            best=dialect,
            confidence=Confidence.HIGH,
            evidence=(evidence,),
            scores=scores,
        )

    marker_hits = _marker_hits(corpus)
    if marker_hits:
        ranked = sorted(marker_hits.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        best, reasons = ranked[0]
        tied = len(ranked) > 1 and len(ranked[1][1]) == len(reasons)
        return DialectGuess(
            best=best,
            confidence=Confidence.LOW if tied else Confidence.MEDIUM,
            evidence=tuple(f"{best}: {reason}" for reason in reasons),
            scores=scores,
        )

    return _from_parse_scores_alone(scores)


def _read_corpus(sql_files: List[Path]) -> str:
    """Concatenate readable SQL files into one blob."""
    chunks = []
    for sql_file in sql_files:
        try:
            chunks.append(sql_file.read_text(errors="replace"))
        except OSError as err:
            logger.warning("Could not read %s: %s", sql_file, err)
    return "\n".join(chunks)


def _marker_hits(corpus: str) -> Dict[str, List[str]]:
    """Which dialect-specific markers appear, by dialect."""
    hits: Dict[str, List[str]] = {}
    for dialect, markers in DIALECT_MARKERS.items():
        found = [label for pattern, label in markers if re.search(pattern, corpus, re.IGNORECASE)]
        if found:
            hits[dialect] = found
    return hits


@contextmanager
def _quiet_sqlglot():
    """Silence sqlglot while we parse under deliberately wrong dialects.

    Scoring works by trying every candidate, so failures are the signal,
    not an incident. Left unsilenced, sqlglot's warnings land on stdout in
    any process that configured logging there -- which corrupts
    `clgraph detect --json` for the agent reading it.
    """
    loggers = [logging.getLogger("sqlglot"), logging.getLogger("sqlglot.parser")]
    previous = [(log, log.level) for log in loggers]
    for log in loggers:
        log.setLevel(logging.ERROR)
    try:
        yield
    finally:
        for log, level in previous:
            log.setLevel(level)


def _parse_scores(corpus: str) -> Dict[str, int]:
    """Count parse failures per candidate dialect. Lower is better.

    A raised ParseError is only half the story: sqlglot more often
    degrades unsupported syntax into an ``exp.Command`` node rather than
    erroring, so counting exceptions alone would score a wrong dialect as
    a clean parse. Both count as failures here.
    """
    statements = [s for s in corpus.split(";") if s.strip()]
    scores: Dict[str, int] = {}

    with _quiet_sqlglot():
        for dialect in CANDIDATE_DIALECTS:
            scores[dialect] = sum(
                1 for statement in statements if not _parses_cleanly(statement, dialect)
            )

    return scores


def _parses_cleanly(statement: str, dialect: str) -> bool:
    """Whether sqlglot fully understood a statement in this dialect."""
    try:
        parsed = sqlglot.parse(statement, dialect=dialect)
    except Exception:
        return False

    return bool(parsed) and not any(
        node is None or isinstance(node, exp.Command) or node.find(exp.Command) for node in parsed
    )


def _from_parse_scores_alone(scores: Dict[str, int]) -> DialectGuess:
    """Fall back to parse scoring when no marker fired.

    Portable SQL parses cleanly everywhere, which is a tie, which is LOW.
    Saying so is the honest answer -- and the one that makes setup ask.
    """
    if not scores:
        return DialectGuess(best=None, confidence=Confidence.NONE, evidence=(), scores={})

    best_score = min(scores.values())
    winners = sorted(d for d, s in scores.items() if s == best_score)

    if len(winners) == 1:
        return DialectGuess(
            best=winners[0],
            confidence=Confidence.MEDIUM,
            evidence=(f"{winners[0]}: only dialect that parsed the corpus cleanly",),
            scores=scores,
        )

    return DialectGuess(
        best=winners[0],
        confidence=Confidence.LOW,
        evidence=(
            f"{len(winners)} dialects parse this corpus equally well "
            f"({', '.join(winners)}); nothing distinguishes them",
        ),
        scores=scores,
    )


def _dialect_from_dbt_profile(root: Path) -> Optional[Tuple[str, str]]:
    """Read the adapter type from a dbt profile, if there is one.

    Returns (dialect, evidence) or None. An adapter with no sqlglot
    equivalent returns None rather than a guess.
    """
    for profiles in _profile_candidates(root):
        adapter = _adapter_type(profiles)
        if adapter is None:
            continue
        dialect = DBT_TYPE_TO_DIALECT.get(adapter)
        if dialect is None:
            logger.info("dbt adapter '%s' has no known sqlglot dialect", adapter)
            continue
        return dialect, f"{profiles.name} declares adapter type '{adapter}'"
    return None


def _profile_candidates(root: Path) -> List[Path]:
    """Project-local profiles.yml first, then the user's ~/.dbt one."""
    found = [p for p in root.rglob("profiles.yml") if not _is_ignored(p, root)]
    home_profile = Path.home() / ".dbt" / "profiles.yml"
    if home_profile.exists():
        found.append(home_profile)
    return found


def _adapter_type(profiles: Path) -> Optional[str]:
    """Extract an output's ``type:`` from a dbt profiles.yml."""
    try:
        text = profiles.read_text(errors="replace")
    except OSError as err:
        logger.warning("Could not read %s: %s", profiles, err)
        return None

    if YAML_AVAILABLE:
        adapter = _adapter_from_yaml(text)
        if adapter is not None:
            return adapter

    match = re.search(r"^\s*type:\s*([\w-]+)\s*$", text, re.MULTILINE)
    return match.group(1).lower() if match else None


def _adapter_from_yaml(text: str) -> Optional[str]:
    """Walk parsed YAML for the first outputs.<target>.type value."""
    try:
        data = yaml.safe_load(text)
    except Exception as err:  # malformed YAML is not fatal; regex still tries
        logger.warning("Could not parse dbt profile YAML: %s", err)
        return None

    if not isinstance(data, dict):
        return None

    for profile in data.values():
        if not isinstance(profile, dict):
            continue
        outputs = profile.get("outputs")
        if not isinstance(outputs, dict):
            continue
        target = profile.get("target")
        ordered = [outputs[target]] if target in outputs else list(outputs.values())
        for output in ordered:
            if isinstance(output, dict) and isinstance(output.get("type"), str):
                return output["type"].lower()
    return None


def _relative(path: Path, root: Path) -> str:
    """Render path relative to root when possible, for readable output."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)

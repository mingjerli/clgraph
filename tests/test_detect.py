"""
Tests for clgraph.detect — proposing a SQL source and dialect.

Detection never decides. It gathers evidence and rates its own
confidence, so setup can pre-select a strong answer and ask a real
question about a weak one. The tests that matter most here are the ones
asserting it stays quiet when the evidence is thin.
"""

import pytest

from clgraph.detect import Confidence, detect


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


SNOWFLAKE_SQL = """
CREATE TABLE analytics.revenue AS
SELECT
    order_id,
    IFF(amount > 100, 'large', 'small') AS bucket,
    amount
FROM raw.orders
QUALIFY ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY ts DESC) = 1
"""

BIGQUERY_SQL = """
CREATE TABLE `proj.analytics.revenue` AS
SELECT
    order_id,
    SAFE_CAST(amount AS FLOAT64) AS amount
FROM `proj.raw.orders`
"""

POSTGRES_SQL = """
CREATE TABLE analytics.revenue AS
SELECT
    order_id,
    amount::numeric AS amount
FROM raw.orders
WHERE status ILIKE 'paid%'
"""

PLAIN_SQL = """
CREATE TABLE analytics.revenue AS
SELECT order_id, amount FROM raw.orders
"""


# =============================================================================
# SQL directory candidates
# =============================================================================


class TestSqlDirDiscovery:
    def test_finds_directory_with_sql_files(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", PLAIN_SQL)
        write(tmp_path / "sql" / "b.sql", PLAIN_SQL)

        result = detect(tmp_path)

        assert [c.path for c in result.sql_dirs] == [tmp_path / "sql"]
        assert result.sql_dirs[0].file_count == 2

    def test_ranks_directories_by_file_count(self, tmp_path):
        write(tmp_path / "small" / "a.sql", PLAIN_SQL)
        for name in "abc":
            write(tmp_path / "big" / f"{name}.sql", PLAIN_SQL)

        result = detect(tmp_path)

        assert [c.path.name for c in result.sql_dirs] == ["big", "small"]

    def test_ignores_noise_directories(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", PLAIN_SQL)
        write(tmp_path / ".venv" / "lib" / "x.sql", PLAIN_SQL)
        write(tmp_path / "node_modules" / "y.sql", PLAIN_SQL)
        write(tmp_path / ".git" / "z.sql", PLAIN_SQL)

        result = detect(tmp_path)

        assert [c.path.name for c in result.sql_dirs] == ["sql"]

    def test_no_sql_anywhere_yields_no_candidates(self, tmp_path):
        write(tmp_path / "README.md", "# nothing here")

        assert detect(tmp_path).sql_dirs == ()

    def test_dbt_models_directory_is_marked_dbt(self, tmp_path):
        write(tmp_path / "dbt_project.yml", "name: analytics\n")
        write(tmp_path / "models" / "stg_users.sql", PLAIN_SQL)

        result = detect(tmp_path)

        assert result.sql_dirs[0].kind == "dbt"

    def test_plain_directory_is_marked_sql_dir(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", PLAIN_SQL)

        assert detect(tmp_path).sql_dirs[0].kind == "sql_dir"


# =============================================================================
# Dialect evidence
# =============================================================================


class TestDbtProfileEvidence:
    def test_profiles_yml_target_type_is_high_confidence(self, tmp_path):
        write(tmp_path / "dbt_project.yml", "name: analytics\nprofile: analytics\n")
        write(
            tmp_path / "profiles.yml",
            "analytics:\n"
            "  target: prod\n"
            "  outputs:\n"
            "    prod:\n"
            "      type: snowflake\n"
            "      account: xy12345\n",
        )
        write(tmp_path / "models" / "a.sql", PLAIN_SQL)

        guess = detect(tmp_path).dialect

        assert guess.best == "snowflake"
        assert guess.confidence == Confidence.HIGH
        assert any("profiles.yml" in e for e in guess.evidence)

    def test_profile_type_beats_conflicting_syntax_markers(self, tmp_path):
        """The warehouse config is authoritative; markers are a heuristic."""
        write(tmp_path / "dbt_project.yml", "name: analytics\n")
        write(
            tmp_path / "profiles.yml",
            "analytics:\n  outputs:\n    prod:\n      type: postgres\n",
        )
        write(tmp_path / "models" / "a.sql", SNOWFLAKE_SQL)

        assert detect(tmp_path).dialect.best == "postgres"

    def test_unknown_profile_type_is_not_reported_as_a_dialect(self, tmp_path):
        write(tmp_path / "dbt_project.yml", "name: analytics\n")
        write(
            tmp_path / "profiles.yml",
            "analytics:\n  outputs:\n    prod:\n      type: some_vendor_db\n",
        )
        write(tmp_path / "models" / "a.sql", PLAIN_SQL)

        assert detect(tmp_path).dialect.best != "some_vendor_db"


class TestSyntaxMarkerEvidence:
    def test_snowflake_markers(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", SNOWFLAKE_SQL)

        guess = detect(tmp_path).dialect

        assert guess.best == "snowflake"
        assert guess.confidence == Confidence.MEDIUM

    def test_bigquery_markers(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", BIGQUERY_SQL)

        assert detect(tmp_path).dialect.best == "bigquery"

    def test_postgres_markers(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", POSTGRES_SQL)

        assert detect(tmp_path).dialect.best == "postgres"

    def test_evidence_names_the_marker_that_fired(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", SNOWFLAKE_SQL)

        evidence = " ".join(detect(tmp_path).dialect.evidence).lower()

        assert "qualify" in evidence


class TestParseScoring:
    def test_scores_are_reported_per_dialect(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", SNOWFLAKE_SQL)

        scores = detect(tmp_path).dialect.scores

        assert "snowflake" in scores
        assert "bigquery" in scores
        assert all(isinstance(v, int) for v in scores.values())

    def test_snowflake_corpus_never_scores_bigquery_best(self, tmp_path):
        """The regression guard for the whole silent-wrong-dialect class."""
        for name in "abc":
            write(tmp_path / "sql" / f"{name}.sql", SNOWFLAKE_SQL)

        assert detect(tmp_path).dialect.best != "bigquery"

    def test_bigquery_corpus_never_scores_snowflake_best(self, tmp_path):
        for name in "abc":
            write(tmp_path / "sql" / f"{name}.sql", BIGQUERY_SQL)

        assert detect(tmp_path).dialect.best != "snowflake"


class TestLowConfidence:
    def test_portable_sql_is_low_confidence(self, tmp_path):
        """Plain ANSI SQL parses everywhere. Saying so is the honest answer."""
        write(tmp_path / "sql" / "a.sql", PLAIN_SQL)

        guess = detect(tmp_path).dialect

        assert guess.confidence == Confidence.LOW

    def test_no_sql_means_no_guess(self, tmp_path):
        write(tmp_path / "README.md", "# nothing")

        guess = detect(tmp_path).dialect

        assert guess.best is None
        assert guess.confidence == Confidence.NONE

    def test_conflicting_markers_lower_confidence(self, tmp_path):
        write(tmp_path / "sql" / "snow.sql", SNOWFLAKE_SQL)
        write(tmp_path / "sql" / "pg.sql", POSTGRES_SQL)

        assert detect(tmp_path).dialect.confidence != Confidence.HIGH


# =============================================================================
# Serialization
# =============================================================================


class TestSerialization:
    def test_to_dict_is_json_serializable(self, tmp_path):
        import json

        write(tmp_path / "sql" / "a.sql", SNOWFLAKE_SQL)

        payload = json.loads(json.dumps(detect(tmp_path).to_dict()))

        assert payload["dialect"]["best"] == "snowflake"
        assert payload["sql_dirs"][0]["file_count"] == 1
        assert isinstance(payload["sql_dirs"][0]["path"], str)

    def test_paths_are_relative_to_the_project(self, tmp_path):
        """Absolute tmp paths would be noise in agent output."""
        write(tmp_path / "sql" / "a.sql", PLAIN_SQL)

        assert detect(tmp_path).to_dict()["sql_dirs"][0]["path"] == "sql"


class TestDetectionIsReadOnly:
    def test_detect_writes_nothing(self, tmp_path):
        write(tmp_path / "sql" / "a.sql", SNOWFLAKE_SQL)
        before = set(tmp_path.rglob("*"))

        detect(tmp_path)

        assert set(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    "confidence",
    [Confidence.HIGH, Confidence.MEDIUM, Confidence.LOW, Confidence.NONE],
)
def test_confidence_values_are_strings(confidence):
    """Setup branches on these, and they land in JSON."""
    assert isinstance(confidence, str)


class TestParseScoringIsWeak:
    """Documents why markers carry the weight, not parse scoring.

    sqlglot is permissive by design: Snowflake-only syntax parses cleanly
    under every candidate dialect. That permissiveness is exactly why a
    wrong dialect yields a plausible-but-wrong graph instead of an error,
    and why detection must not lean on scoring alone. If a future sqlglot
    gets stricter this test will fail loudly, which is the point.
    """

    def test_snowflake_syntax_parses_under_every_dialect(self):
        from clgraph.detect import CANDIDATE_DIALECTS, _parse_scores

        scores = _parse_scores(SNOWFLAKE_SQL)

        assert set(scores) == set(CANDIDATE_DIALECTS)
        assert all(failures == 0 for failures in scores.values())

    def test_backticked_bigquery_paths_do_discriminate(self):
        """The one marker family scoring actually catches."""
        from clgraph.detect import _parse_scores

        scores = _parse_scores(BIGQUERY_SQL)

        assert scores["bigquery"] < scores["postgres"]


class TestOutputPurity:
    """`clgraph detect --json` must be parseable, always.

    Parse scoring deliberately probes wrong dialects, and sqlglot logs a
    warning each time. In any process that has configured logging to
    stdout, those warnings land in the middle of the JSON an agent is
    trying to read. This is the regression test for that.
    """

    def test_scoring_emits_no_log_records(self, caplog):
        import logging

        from clgraph.detect import _parse_scores

        with caplog.at_level(logging.WARNING, logger="sqlglot"):
            _parse_scores(BIGQUERY_SQL)

        assert [r for r in caplog.records if r.name.startswith("sqlglot")] == []

    def test_logger_levels_are_restored(self):
        import logging

        from clgraph.detect import _parse_scores

        sqlglot_logger = logging.getLogger("sqlglot")
        sqlglot_logger.setLevel(logging.DEBUG)

        _parse_scores(BIGQUERY_SQL)

        assert sqlglot_logger.level == logging.DEBUG
        sqlglot_logger.setLevel(logging.NOTSET)

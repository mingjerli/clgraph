"""
Tests for clgraph.config_writer — recording the setup answers.

Writing config is the step that turns a proposal into a decision. It
validates before it writes, refuses to clobber an existing answer without
being told to, and produces a file that clgraph.mcp.config can read back
— that round trip is the contract that matters.
"""

import pytest

from clgraph.config_writer import write_config
from clgraph.mcp.config import resolve


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


@pytest.fixture
def project(tmp_path):
    write(tmp_path / "models" / "a.sql", "SELECT 1")
    return tmp_path


# =============================================================================
# clgraph.toml
# =============================================================================


class TestWriteClgraphToml:
    def test_writes_a_readable_config(self, project):
        result = write_config(project, sql_dir="models", dialect="snowflake")

        assert result.config_path == project / "clgraph.toml"
        assert result.target == "clgraph.toml"

    def test_round_trips_through_resolve(self, project):
        """The contract: what init writes, the MCP server reads back."""
        write_config(project, sql_dir="models", dialect="snowflake")

        source = resolve(project, env={})

        assert source.origin == "clgraph.toml"
        assert source.path == project / "models"
        assert source.dialect == "snowflake"
        assert source.is_complete is True

    def test_refuses_to_overwrite_without_force(self, project):
        write_config(project, sql_dir="models", dialect="snowflake")

        with pytest.raises(FileExistsError):
            write_config(project, sql_dir="models", dialect="postgres")

    def test_force_overwrites(self, project):
        write(project / "other" / "b.sql", "SELECT 1")
        write_config(project, sql_dir="models", dialect="snowflake")

        write_config(project, sql_dir="other", dialect="postgres", force=True)

        assert resolve(project, env={}).dialect == "postgres"


# =============================================================================
# pyproject.toml
# =============================================================================


class TestWriteIntoPyproject:
    def test_appends_tool_clgraph_section(self, project):
        write(project / "pyproject.toml", '[project]\nname = "demo"\n')

        result = write_config(project, sql_dir="models", dialect="postgres", into_pyproject=True)

        assert result.target == "pyproject.toml"
        assert resolve(project, env={}).origin == "pyproject.toml"

    def test_leaves_existing_content_intact(self, project):
        original = '[project]\nname = "demo"\nversion = "1.0"\n\n[tool.ruff]\nline-length = 100\n'
        write(project / "pyproject.toml", original)

        write_config(project, sql_dir="models", dialect="postgres", into_pyproject=True)

        updated = (project / "pyproject.toml").read_text()
        assert original in updated
        assert "[tool.clgraph]" in updated

    def test_refuses_existing_clgraph_table_without_force(self, project):
        write(
            project / "pyproject.toml",
            '[project]\nname = "demo"\n\n[tool.clgraph]\nsql_dir = "old"\ndialect = "mysql"\n',
        )

        with pytest.raises(FileExistsError):
            write_config(project, sql_dir="models", dialect="postgres", into_pyproject=True)

    def test_creates_pyproject_if_absent(self, project):
        write_config(project, sql_dir="models", dialect="postgres", into_pyproject=True)

        assert (project / "pyproject.toml").exists()
        assert resolve(project, env={}).dialect == "postgres"


# =============================================================================
# Validation — refusing bad input before it reaches config
# =============================================================================


class TestValidation:
    def test_unknown_dialect_is_rejected(self, project):
        with pytest.raises(ValueError, match="dialect"):
            write_config(project, sql_dir="models", dialect="not_a_warehouse")

    def test_error_names_some_valid_dialects(self, project):
        with pytest.raises(ValueError) as excinfo:
            write_config(project, sql_dir="models", dialect="nope")

        assert "snowflake" in str(excinfo.value)

    def test_missing_sql_dir_is_rejected(self, project):
        with pytest.raises(ValueError, match="does not exist"):
            write_config(project, sql_dir="nowhere", dialect="postgres")

    def test_empty_dialect_for_sql_dir_is_rejected(self, project):
        with pytest.raises(ValueError):
            write_config(project, sql_dir="models", dialect="")

    def test_nothing_is_written_when_validation_fails(self, project):
        before = set(project.rglob("*"))

        with pytest.raises(ValueError):
            write_config(project, sql_dir="models", dialect="nope")

        assert set(project.rglob("*")) == before


# =============================================================================
# .gitignore
# =============================================================================


class TestGitignore:
    def test_adds_clgraph_entry(self, project):
        result = write_config(project, sql_dir="models", dialect="postgres")

        assert result.gitignore_updated is True
        assert ".clgraph/" in (project / ".gitignore").read_text()

    def test_creates_gitignore_when_absent(self, project):
        write_config(project, sql_dir="models", dialect="postgres")

        assert (project / ".gitignore").exists()

    def test_entry_is_added_only_once(self, project):
        write_config(project, sql_dir="models", dialect="postgres")
        write_config(project, sql_dir="models", dialect="postgres", force=True)
        write_config(project, sql_dir="models", dialect="postgres", force=True)

        contents = (project / ".gitignore").read_text()
        assert contents.count(".clgraph/") == 1

    def test_preserves_existing_gitignore_content(self, project):
        write(project / ".gitignore", "*.pyc\n.venv/\n")

        write_config(project, sql_dir="models", dialect="postgres")

        contents = (project / ".gitignore").read_text()
        assert "*.pyc" in contents
        assert ".venv/" in contents
        assert ".clgraph/" in contents

    def test_reports_no_update_when_already_ignored(self, project):
        write(project / ".gitignore", ".clgraph/\n")

        result = write_config(project, sql_dir="models", dialect="postgres")

        assert result.gitignore_updated is False


# =============================================================================
# Paths
# =============================================================================


class TestPathHandling:
    def test_sql_dir_is_stored_relative_to_the_project(self, project):
        """An absolute tmp path in a committed config helps nobody."""
        write_config(project, sql_dir=str(project / "models"), dialect="postgres")

        assert 'sql_dir = "models"' in (project / "clgraph.toml").read_text()

    def test_trailing_slash_is_accepted(self, project):
        write_config(project, sql_dir="models/", dialect="postgres")

        assert resolve(project, env={}).path == project / "models"

    def test_json_pipeline_needs_no_dialect(self, project):
        write(project / "pipeline.json", '{"queries": {}}')

        write_config(project, sql_dir="pipeline.json", dialect=None)

        source = resolve(project, env={})
        assert source.kind == "json"
        assert source.is_complete is True


class TestGitignoreFormatting:
    def test_fresh_gitignore_has_no_leading_blank_line(self, project):
        write_config(project, sql_dir="models", dialect="postgres")

        contents = (project / ".gitignore").read_text()

        assert not contents.startswith("\n")
        assert contents.startswith("#")

    def test_separator_blank_line_when_appending(self, project):
        write(project / ".gitignore", "*.pyc\n")

        write_config(project, sql_dir="models", dialect="postgres")

        assert "*.pyc\n\n#" in (project / ".gitignore").read_text()

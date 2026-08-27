"""
Tests for clgraph.mcp.config — pipeline source resolution.

The MCP server is spawned by plugin hosts with no arguments, so it has to
work out what to index from the project itself. These tests pin the
resolution order and, just as importantly, pin what resolution refuses to
do: guess.
"""

import json
from dataclasses import FrozenInstanceError

import pytest

from clgraph.mcp.config import PipelineSource, resolve


def write(path, content):
    """Write text to path, creating parents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    return path


@pytest.fixture
def project(tmp_path):
    """A bare project directory with a SQL folder but no clgraph config."""
    write(tmp_path / "sql" / "users.sql", "CREATE TABLE s.users AS SELECT id FROM r.users")
    return tmp_path


# =============================================================================
# Resolution order
# =============================================================================


class TestResolutionOrder:
    def test_cli_path_wins_over_everything(self, project):
        write(project / "clgraph.toml", 'sql_dir = "from_toml/"\ndialect = "postgres"\n')
        env = {"CLGRAPH_PIPELINE": "from_env/", "CLGRAPH_DIALECT": "duckdb"}

        source = resolve(project, cli_path="from_cli/", cli_dialect="snowflake", env=env)

        assert source.origin == "cli"
        assert source.path == project / "from_cli"
        assert source.dialect == "snowflake"

    def test_env_used_when_no_cli_arg(self, project):
        write(project / "clgraph.toml", 'sql_dir = "from_toml/"\ndialect = "postgres"\n')
        env = {"CLGRAPH_PIPELINE": "from_env/", "CLGRAPH_DIALECT": "duckdb"}

        source = resolve(project, env=env)

        assert source.origin == "env"
        assert source.path == project / "from_env"
        assert source.dialect == "duckdb"

    def test_clgraph_toml_beats_pyproject(self, project):
        write(project / "clgraph.toml", 'sql_dir = "models/"\ndialect = "snowflake"\n')
        write(
            project / "pyproject.toml",
            '[tool.clgraph]\nsql_dir = "other/"\ndialect = "postgres"\n',
        )

        source = resolve(project, env={})

        assert source.origin == "clgraph.toml"
        assert source.path == project / "models"
        assert source.dialect == "snowflake"

    def test_pyproject_used_when_no_clgraph_toml(self, project):
        write(
            project / "pyproject.toml",
            '[tool.clgraph]\nsql_dir = "models/"\ndialect = "postgres"\n',
        )

        source = resolve(project, env={})

        assert source.origin == "pyproject.toml"
        assert source.path == project / "models"
        assert source.dialect == "postgres"

    def test_cache_used_when_no_config_at_all(self, project):
        write(project / ".clgraph" / "pipeline.json", json.dumps({"queries": {}}))

        source = resolve(project, env={})

        assert source.origin == "cache"
        assert source.kind == "json"
        assert source.path == project / ".clgraph" / "pipeline.json"

    def test_config_beats_cache(self, project):
        write(project / "clgraph.toml", 'sql_dir = "models/"\ndialect = "snowflake"\n')
        write(project / ".clgraph" / "pipeline.json", json.dumps({"queries": {}}))

        source = resolve(project, env={})

        assert source.origin == "clgraph.toml"


# =============================================================================
# Refusing to guess
# =============================================================================


class TestNoSilentDiscovery:
    def test_unconfigured_project_resolves_to_none(self, project):
        """A sql/ directory alone is not configuration."""
        assert resolve(project, env={}) is None

    def test_dbt_project_without_config_resolves_to_none(self, project):
        """Even an obvious dbt layout is not indexed until setup confirms it."""
        write(project / "dbt_project.yml", "name: analytics\n")
        write(project / "models" / "stg_users.sql", "SELECT 1")

        assert resolve(project, env={}) is None

    def test_dialect_is_never_defaulted(self, project):
        """A source with no dialect is incomplete, not silently bigquery."""
        write(project / "clgraph.toml", 'sql_dir = "models/"\n')

        source = resolve(project, env={})

        assert source.dialect is None
        assert source.is_complete is False

    def test_json_source_is_complete_without_dialect(self, project):
        """A serialized pipeline carries its own dialect."""
        write(project / ".clgraph" / "pipeline.json", json.dumps({"queries": {}}))

        source = resolve(project, env={})

        assert source.dialect is None
        assert source.is_complete is True


# =============================================================================
# Path handling
# =============================================================================


class TestPathResolution:
    def test_config_paths_are_relative_to_the_config_file(self, tmp_path):
        """Not relative to cwd — the server may be spawned anywhere."""
        root = tmp_path / "repo"
        write(root / "clgraph.toml", 'sql_dir = "models/"\ndialect = "snowflake"\n')
        nested = root / "a" / "b"
        nested.mkdir(parents=True)

        source = resolve(nested, env={})

        assert source.path == root / "models"

    def test_pyproject_lookup_walks_up_from_nested_cwd(self, tmp_path):
        root = tmp_path / "repo"
        write(
            root / "pyproject.toml",
            '[tool.clgraph]\nsql_dir = "models/"\ndialect = "postgres"\n',
        )
        nested = root / "src" / "deep"
        nested.mkdir(parents=True)

        source = resolve(nested, env={})

        assert source.origin == "pyproject.toml"
        assert source.path == root / "models"

    def test_pyproject_without_clgraph_table_is_skipped(self, project):
        write(project / "pyproject.toml", "[tool.ruff]\nline-length = 100\n")

        assert resolve(project, env={}) is None

    def test_absolute_configured_path_is_left_alone(self, tmp_path):
        root = tmp_path / "repo"
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir(parents=True)
        write(root / "clgraph.toml", f'sql_dir = "{elsewhere}"\ndialect = "postgres"\n')

        source = resolve(root, env={})

        assert source.path == elsewhere


# =============================================================================
# Source kind
# =============================================================================


class TestKindDetection:
    def test_json_suffix_is_json_kind(self, project):
        write(project / "clgraph.toml", 'sql_dir = "pipeline.json"\n')

        assert resolve(project, env={}).kind == "json"

    def test_plain_directory_is_sql_dir_kind(self, project):
        write(project / "clgraph.toml", 'sql_dir = "sql/"\ndialect = "postgres"\n')

        assert resolve(project, env={}).kind == "sql_dir"

    def test_configured_dbt_project_is_dbt_kind(self, project):
        """Classifying a path the user chose — not discovering one."""
        write(project / "dbt_project.yml", "name: analytics\n")
        write(project / "models" / "stg_users.sql", "SELECT 1")
        write(project / "clgraph.toml", 'sql_dir = "models/"\ndialect = "snowflake"\n')

        assert resolve(project, env={}).kind == "dbt"


# =============================================================================
# PipelineSource
# =============================================================================


class TestPipelineSource:
    def test_is_frozen(self, tmp_path):
        source = PipelineSource(path=tmp_path, dialect="postgres", kind="sql_dir", origin="cli")

        with pytest.raises(FrozenInstanceError):
            source.dialect = "snowflake"

    def test_describe_names_origin_and_dialect(self, tmp_path):
        source = PipelineSource(
            path=tmp_path / "models",
            dialect="snowflake",
            kind="sql_dir",
            origin="clgraph.toml",
        )

        described = source.describe()

        assert "snowflake" in described
        assert "clgraph.toml" in described


# =============================================================================
# Loading
# =============================================================================


class TestLoadPipeline:
    def test_incomplete_source_refuses_to_load(self, tmp_path):
        from clgraph.mcp.config import load_pipeline

        source = PipelineSource(
            path=tmp_path / "models", dialect=None, kind="sql_dir", origin="clgraph.toml"
        )

        with pytest.raises(SystemExit) as excinfo:
            load_pipeline(source)

        assert "dialect" in str(excinfo.value)

    def test_dbt_source_loads_from_the_project_root(self, project):
        """from_dbt_models wants the dbt project, not the models/ dir."""
        from unittest.mock import patch

        from clgraph.mcp.config import load_pipeline

        write(project / "dbt_project.yml", "name: analytics\n")
        write(project / "models" / "stg_users.sql", "SELECT 1")
        source = PipelineSource(
            path=project / "models",
            dialect="snowflake",
            kind="dbt",
            origin="clgraph.toml",
        )

        with patch("clgraph.pipeline.Pipeline.from_dbt_models") as mock_dbt:
            load_pipeline(source)

        assert mock_dbt.call_args.args[0] == str(project)
        assert mock_dbt.call_args.kwargs["dialect"] == "snowflake"

    def test_sql_dir_source_loads_with_its_dialect(self, project):
        from unittest.mock import patch

        from clgraph.mcp.config import load_pipeline

        source = PipelineSource(
            path=project / "sql", dialect="postgres", kind="sql_dir", origin="cli"
        )

        with patch("clgraph.pipeline.Pipeline.from_sql_files") as mock_sql:
            load_pipeline(source)

        assert mock_sql.call_args.kwargs["dialect"] == "postgres"

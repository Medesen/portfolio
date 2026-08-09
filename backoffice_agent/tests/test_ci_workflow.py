"""The CI workflow, pinned where an offline test can reach it.

The workflow file lives at the portfolio root (the only place GitHub
reads workflows from), so this test reads across the boundary,
read-only, to hold still the decisions PLAN.md's risk table names:
plain `ruff check .` with no --select to silently narrow it, coverage
pointed at the installed package with a floor, and the two stdlib
checkers that keep published numbers and tracked files honest.
"""

from __future__ import annotations

import pytest
import yaml

from backoffice import config

WORKFLOW_PATH = config.PROJECT_ROOT.parent / ".github" / "workflows" / "ci-backoffice-agent.yml"


@pytest.fixture(scope="module")
def workflow_text() -> str:
    assert WORKFLOW_PATH.exists(), "the CI workflow file is missing"
    return WORKFLOW_PATH.read_text()


@pytest.fixture(scope="module")
def run_lines(workflow_text: str) -> list[str]:
    """Every `run:` command across every job, flattened."""
    workflow = yaml.safe_load(workflow_text)
    lines: list[str] = []
    for job in workflow["jobs"].values():
        for step in job["steps"]:
            lines.extend(str(step.get("run", "")).splitlines())
    return [line.strip() for line in lines if line.strip()]


def test_lint_runs_the_configured_rule_set_unnarrowed(run_lines: list[str]) -> None:
    """`ruff check .` reads pyproject.toml's wide rule set; writing
    --select on the CI line would silently discard it (the risk table's
    'CI silently drops the wider lint rule set' row)."""
    assert "ruff check ." in run_lines
    assert "ruff format --check ." in run_lines
    assert not any("--select" in line for line in run_lines)


def test_coverage_names_the_installed_package_with_a_floor(run_lines: list[str]) -> None:
    """`--cov=src` measures an empty namespace for a src layout; the
    floor must exist and point at the package."""
    pytest_lines = [line for line in run_lines if line.startswith("pytest")]
    assert len(pytest_lines) == 1
    assert "--cov=backoffice" in pytest_lines[0]
    assert "--cov-fail-under=" in pytest_lines[0]
    assert "--cov=src" not in pytest_lines[0]


def test_the_two_stdlib_checkers_gate_the_build(run_lines: list[str]) -> None:
    assert "python3 scripts/check_readme.py" in run_lines
    assert "python3 scripts/check_no_secrets.py --all" in run_lines


def test_the_floor_is_recorded_with_its_measurement(workflow_text: str) -> None:
    """The floor is a measured number with a date, not an aspiration;
    the comment must carry both so the next measurement can move it
    honestly."""
    assert "--cov-fail-under=95" in workflow_text
    assert "measured 2026-08-09" in workflow_text


def test_the_workflow_watches_this_project_only(workflow_text: str) -> None:
    workflow = yaml.safe_load(workflow_text)
    # yaml 1.1 parses a bare `on:` key as boolean True.
    triggers = workflow[True] if True in workflow else workflow["on"]
    for event in ("push", "pull_request"):
        assert "backoffice_agent/**" in triggers[event]["paths"]


def test_house_style_reaches_the_workflow(workflow_text: str) -> None:
    assert "\u2014" not in workflow_text  # em-dash
    assert "\u2013" not in workflow_text  # en-dash

"""The Stage 12 ladder table builder, held to the real artifact shapes.

The rows under test are built through the real runner (run_tasks with the
fake client), so the script reads exactly what a paid or local arm
writes. A change to any artifact shape fails here rather than after the
arms have been run.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml
from conftest import FakeClient, calls_from, first_of_scenario, make_response

from backoffice.config_models import RunConfig
from backoffice.run_cmd import resolve_model
from backoffice.systems.runner import run_tasks

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "report_ladder.py"

spec = importlib.util.spec_from_file_location("report_ladder", SCRIPT)
assert spec and spec.loader
reporter = importlib.util.module_from_spec(spec)
sys.modules["report_ladder"] = reporter
spec.loader.exec_module(reporter)


def build_run(
    parent: Path,
    name: str,
    model_label: str,
    responses: list,
    **overrides,
) -> Path:
    cfg = RunConfig(system="s2", model_label=model_label, limit=1, n_boot=50, **overrides)
    run_dir = parent / name
    run_dir.mkdir(parents=True)
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))
    run_tasks(cfg, resolve_model(model_label), FakeClient(responses=responses), run_dir)
    return run_dir


def solved_episode(tasks: list[dict]) -> list:
    """Responses that enact scenario 1's expected outcome, then stop."""
    emitted = calls_from(first_of_scenario(tasks, 1)["expected_outcomes"][0])
    return [make_response(emitted), make_response(())]


@pytest.fixture(scope="module")
def rungs(tmp_path_factory: pytest.TempPathFactory, tasks: list[dict]) -> dict[str, Path]:
    parent = tmp_path_factory.mktemp("ladder")
    return {
        "mini": build_run(
            parent,
            "s2-gpt-5-mini-20260807-120000",
            "gpt-5-mini",
            solved_episode(tasks),
        ),
        "nano": build_run(
            parent,
            "s2-gpt-5-nano-20260807-120000",
            "gpt-5-nano",
            [make_response(())],  # does nothing at all
        ),
        "mini-older": build_run(
            parent,
            "s2-gpt-5-mini-20260807-110000",
            "gpt-5-mini",
            [make_response(())],
        ),
    }


def test_a_row_is_read_from_what_the_runner_actually_writes(rungs: dict[str, Path]) -> None:
    run = reporter.load_run(rungs["mini"])
    assert run["label"] == "gpt-5-mini"
    assert run["report"]["n_episodes"] == 1
    assert run["cap_stops"] == 0


def test_the_table_orders_rungs_by_the_declared_ladder(
    rungs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    out_dir = tmp_path / "out"
    monkeypatch.setattr(reporter, "OUT_DIR", out_dir)
    assert reporter.main([str(rungs["mini"]), str(rungs["nano"])]) == 0
    table = (out_dir / "ladder.txt").read_text()
    lines = table.splitlines()
    # nano is a lower rung than mini in the declared order.
    assert lines.index(next(line for line in lines if line.startswith("gpt-5-nano"))) < lines.index(
        next(line for line in lines if line.startswith("gpt-5-mini"))
    )
    assert "comparable only within one tokeniser family" in table
    csv_text = (out_dir / "ladder.csv").read_text()
    assert csv_text.splitlines()[1].startswith("gpt-5-nano,")
    # LF only: the csv module's default CRLF would make every rebuild of
    # the committed artifact show a phantom diff (found at the Stage 12
    # evidence commit, where git normalised the blob).
    assert "\r" not in (out_dir / "ladder.csv").read_bytes().decode()
    capsys.readouterr()


def test_one_directory_per_label_is_enforced(rungs: dict[str, Path]) -> None:
    with pytest.raises(SystemExit, match="one directory per model label"):
        reporter.main([str(rungs["mini"]), str(rungs["mini-older"])])


def test_the_scan_takes_the_newest_run_per_label(rungs: dict[str, Path]) -> None:
    scan_dir = rungs["mini"].parent
    chosen = reporter.newest_clean_runs(scan_dir)
    assert rungs["mini"] in chosen  # the 12:00 run, not the 11:00 one
    assert rungs["mini-older"] not in chosen
    assert rungs["nano"] in chosen


def test_a_pre_stage9_snapshot_reads_as_the_clean_condition(
    tmp_path: Path, tasks: list[dict]
) -> None:
    """The committed Stage 5 to 7 evidence predates failure_rate (Stage
    9), phantom_failure (Stage 11) and retrieval (Stage 12), so their
    snapshots lack those keys, and an absent knob IS the clean
    condition: the layer did not exist. Found live 2026-08-07 when the
    first real scan hit the committed Stage 7 repeats and crashed."""
    run_dir = build_run(
        tmp_path, "s2-gpt-5-mini-20260803-120000", "gpt-5-mini", solved_episode(tasks)
    )
    cfg = yaml.safe_load((run_dir / "run.config.yaml").read_text())
    for newer_key in ("failure_rate", "phantom_failure", "retrieval"):
        cfg.pop(newer_key)
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    assert reporter.load_run(run_dir)["label"] == "gpt-5-mini"
    assert reporter.newest_clean_runs(tmp_path) == [run_dir]


def test_injected_and_swapped_runs_are_refused_and_unscanned(
    tmp_path: Path, tasks: list[dict]
) -> None:
    phantom = build_run(
        tmp_path,
        "s2-gpt-5-mini-phantom-repeat1-20260807-120000",
        "gpt-5-mini",
        solved_episode(tasks),
        phantom_failure=True,
    )
    with pytest.raises(SystemExit, match="injection layer"):
        reporter.load_run(phantom)
    swapped = build_run(
        tmp_path,
        "s2-gpt-5-mini-retrieval-semantic-20260807-120000",
        "gpt-5-mini",
        [make_response(())],
        retrieval="semantic",
    )
    with pytest.raises(SystemExit, match="semantic retrieval arm"):
        reporter.load_run(swapped)
    assert reporter.newest_clean_runs(tmp_path) == []


def test_disagreeing_artifacts_are_refused(tmp_path: Path, tasks: list[dict]) -> None:
    run_dir = build_run(
        tmp_path, "s2-gpt-5-mini-20260807-120000", "gpt-5-mini", solved_episode(tasks)
    )
    (run_dir / "episodes.jsonl").write_text("")  # report.json still says one episode
    with pytest.raises(SystemExit, match="artifacts disagree"):
        reporter.load_run(run_dir)


def test_a_stamped_label_mismatch_is_refused(tmp_path: Path, tasks: list[dict]) -> None:
    run_dir = build_run(
        tmp_path, "s2-gpt-5-nano-20260807-120000", "gpt-5-nano", solved_episode(tasks)
    )
    cfg = yaml.safe_load((run_dir / "run.config.yaml").read_text())
    cfg["model_label"] = "gpt-5-mini"  # config edited after the fact
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=True))
    with pytest.raises(SystemExit, match="artifacts disagree"):
        reporter.load_run(run_dir)


def test_the_single_call_arms_are_not_ladder_rows(tmp_path: Path) -> None:
    cfg = RunConfig(system="s0", model_label="gpt-5-mini", limit=1, n_boot=50)
    run_dir = tmp_path / "s0-gpt-5-mini-20260807-120000"
    run_dir.mkdir()
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))
    run_tasks(cfg, resolve_model("gpt-5-mini"), FakeClient(responses=[make_response(())]), run_dir)
    with pytest.raises(SystemExit, match="the ladder is S2 only"):
        reporter.load_run(run_dir)


def test_no_successes_renders_without_dividing(rungs: dict[str, Path]) -> None:
    row = reporter._row(reporter.load_run(rungs["nano"]))
    assert row["cost_per_success_usd"] == "no successes"


def test_the_csv_publishes_portable_run_dirs() -> None:
    """The committed CSV must survive a clone: a run directory under the
    project is written relative to the project root, never as this
    machine's absolute path (the pre-fix artifact carried /home/...)."""
    inside = reporter.PROJECT_ROOT / "outputs" / "runs" / "s2-x-20260809-000000"
    assert reporter.portable_run_dir(inside) == "outputs/runs/s2-x-20260809-000000"
    outside = Path("/somewhere/else/run-dir")
    assert reporter.portable_run_dir(outside) == "/somewhere/else/run-dir"

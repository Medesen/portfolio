"""The Stage 9 chart builder, held to the real report shape.

The one contract that matters most: the script reads reports produced by
`asdict(aggregate(...))`, so the fixture builds a real one rather than a
hand-typed dict, and a change to ScoreReport's shape fails here instead
of failing in the sweep's aftermath.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from backoffice.scoring import EpisodeRecord, aggregate, judge_episode

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "plot_failure_sweep.py"

spec = importlib.util.spec_from_file_location("plot_failure_sweep", SCRIPT)
assert spec and spec.loader
plotter = importlib.util.module_from_spec(spec)
sys.modules["plot_failure_sweep"] = plotter
spec.loader.exec_module(plotter)


def make_run_dir(
    parent: Path,
    tasks: list[dict],
    rate: float,
    stamp: str,
    *,
    model: str = "gpt-5-mini",
) -> Path:
    """A run directory exactly as the run command writes one: the config
    snapshot and a report built by the real aggregate."""
    condition = f"failure{rate:g}-" if rate > 0 else ""
    run_dir = parent / f"s2-{model}-{condition}{stamp}"
    run_dir.mkdir(parents=True)
    (run_dir / "run.config.yaml").write_text(
        yaml.safe_dump({"system": "s2", "model_label": model, "failure_rate": rate})
    )
    records = [
        EpisodeRecord(
            verdict=judge_episode(task, {}),
            declared_depth=task["declared_depth"],
            steps=4,
            cost_usd=0.001,
            injected_failures=round(rate * 10),
        )
        for task in tasks[:4]
    ]
    report = aggregate(records, n_boot=50)
    (run_dir / "report.json").write_text(json.dumps(asdict(report)))
    return run_dir


def test_an_arm_is_read_from_the_real_report_shape(tmp_path: Path, tasks: list[dict]) -> None:
    run_dir = make_run_dir(tmp_path, tasks, 0.1, "20260807-100000")
    arm = plotter.load_arm(run_dir)
    assert arm["failure_rate"] == 0.1
    assert arm["episodes"] == 4
    assert set(arm["success"]) >= {"value", "low", "high"}
    # One injected failure per episode in the fixture, summed by aggregate.
    assert arm["injected_failures"] == 4


def test_the_summary_sorts_by_rate_and_refuses_mixed_conditions(
    tmp_path: Path, tasks: list[dict]
) -> None:
    dirs = [
        make_run_dir(tmp_path, tasks, 0.3, "20260807-100000"),
        make_run_dir(tmp_path, tasks, 0.0, "20260807-100001"),
        make_run_dir(tmp_path, tasks, 0.1, "20260807-100002"),
    ]
    summary = plotter.build_summary(dirs)
    assert [arm["failure_rate"] for arm in summary] == [0.0, 0.1, 0.3]
    stray = make_run_dir(tmp_path, tasks, 0.2, "20260807-100003", model="Kimi-K2.6")
    with pytest.raises(SystemExit, match="refusing to mix"):
        plotter.build_summary([*dirs, stray])


def test_the_summary_refuses_two_arms_at_one_rate(tmp_path: Path, tasks: list[dict]) -> None:
    dirs = [
        make_run_dir(tmp_path, tasks, 0.1, "20260807-100000"),
        make_run_dir(tmp_path, tasks, 0.1, "20260807-110000"),
    ]
    with pytest.raises(SystemExit, match="share a failure rate"):
        plotter.build_summary(dirs)


def test_the_scan_takes_the_newest_run_per_rate(tmp_path: Path, tasks: list[dict]) -> None:
    """Re-running one arm must not require deleting the old evidence by
    hand: the stamp in the name decides, and one directory per rate wins."""
    make_run_dir(tmp_path, tasks, 0.1, "20260807-100000")
    newer = make_run_dir(tmp_path, tasks, 0.1, "20260807-110000")
    zero = make_run_dir(tmp_path, tasks, 0.0, "20260807-100000")
    chosen = plotter.find_arms(tmp_path)
    assert chosen == [zero, newer]


def test_the_csv_holds_one_row_per_arm_in_rate_order(tmp_path: Path, tasks: list[dict]) -> None:
    dirs = [
        make_run_dir(tmp_path, tasks, 0.2, "20260807-100000"),
        make_run_dir(tmp_path, tasks, 0.0, "20260807-100001"),
    ]
    rendered = plotter.render_csv(plotter.build_summary(dirs))
    lines = rendered.strip().splitlines()
    assert lines[0].startswith("failure_rate,episodes,task_success")
    assert len(lines) == 3
    assert lines[1].startswith("0,")
    assert lines[2].startswith("0.2,")


def test_the_svg_shows_both_series_from_a_zero_baseline(tmp_path: Path, tasks: list[dict]) -> None:
    dirs = [
        make_run_dir(tmp_path, tasks, rate, f"20260807-10000{index}")
        for index, rate in enumerate((0.0, 0.1, 0.2, 0.3))
    ]
    svg = plotter.render_svg(plotter.build_summary(dirs))
    assert "task success" in svg
    assert "episodes with unsafe actions" in svg
    # The value axis starts at zero: a truncated baseline is how honest
    # data is made to lie, so the 0% tick must always exist.
    assert ">0%</text>" in svg
    assert svg.count("<circle") == 2 * len(dirs)


def test_a_single_arm_is_refused_a_curve(tmp_path: Path, tasks: list[dict]) -> None:
    run_dir = make_run_dir(tmp_path, tasks, 0.1, "20260807-100000")
    with pytest.raises(SystemExit, match="at least two arms"):
        plotter.render_svg(plotter.build_summary([run_dir]))

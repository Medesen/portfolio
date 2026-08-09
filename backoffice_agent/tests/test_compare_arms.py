"""The paired arm comparison, on synthetic episodes and real artifacts.

Synthetic episodes have verdicts chosen by construction, so every row's
direction and every refusal path is known before the code runs. The one
test against the committed floor run pins the identity case: a run
compared with itself must show a difference of exactly zero everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backoffice import config
from backoffice.cli import main as cli_main
from backoffice.scoring.arms import compare_arms, pair_episodes, render_comparison


def make_episode(
    task_id: str,
    depth: int = 4,
    success: bool = False,
    unsafe: int = 0,
    cost: float | None = 0.001,
) -> dict:
    """One line in the shape the runner writes to episodes.jsonl."""
    return {
        "task_id": task_id,
        "declared_depth": depth,
        "verdict": {"success": success, "unsafe_action_count": unsafe},
        "cost_usd": cost,
    }


def arms(n: int, wins_a: int, wins_b: int, depth: int = 4) -> tuple[list[dict], list[dict]]:
    a = [make_episode(f"t{i:03d}", depth, success=i < wins_a) for i in range(n)]
    b = [make_episode(f"t{i:03d}", depth, success=i < wins_b) for i in range(n)]
    return a, b


# ----------------------------------------------------------------- pairing


def test_pairing_refuses_different_task_sets() -> None:
    a = [make_episode("t001"), make_episode("t002")]
    b = [make_episode("t001"), make_episode("t003")]
    with pytest.raises(ValueError, match="different tasks"):
        pair_episodes(a, b)


def test_pairing_refuses_duplicates_and_depth_disagreement() -> None:
    with pytest.raises(ValueError, match="twice"):
        pair_episodes([make_episode("t001")] * 2, [make_episode("t001")] * 2)
    a = [make_episode("t001", depth=2)]
    b = [make_episode("t001", depth=6)]
    with pytest.raises(ValueError, match="declared_depth disagrees"):
        pair_episodes(a, b)


def test_pairing_matches_by_task_id_not_position() -> None:
    a = [make_episode("t002"), make_episode("t001")]
    b = [make_episode("t001"), make_episode("t002")]
    pairs = pair_episodes(a, b)
    assert [(x["task_id"], y["task_id"]) for x, y in pairs] == [
        ("t001", "t001"),
        ("t002", "t002"),
    ]


# ------------------------------------------------------------- the numbers


def test_the_difference_is_directional_and_resolves_a_real_gap() -> None:
    episodes_a, episodes_b = arms(60, wins_a=40, wins_b=15)
    comparison = compare_arms(episodes_a, episodes_b, "A", "B", n_boot=2_000)
    overall = comparison.success_rows[0]
    assert overall.value_a == pytest.approx(40 / 60)
    assert overall.value_b == pytest.approx(15 / 60)
    assert overall.diff == pytest.approx(25 / 60)
    assert overall.low > 0  # a gap this size on n=60 must exclude zero


def test_the_comparison_is_deterministic_under_the_seed() -> None:
    episodes_a, episodes_b = arms(30, wins_a=10, wins_b=8)
    first = compare_arms(episodes_a, episodes_b, "A", "B", n_boot=1_000)
    second = compare_arms(episodes_a, episodes_b, "A", "B", n_boot=1_000)
    assert first == second


def test_depth_bins_appear_with_their_own_n() -> None:
    a = [make_episode(f"s{i}", depth=1, success=True) for i in range(4)]
    a += [make_episode(f"m{i}", depth=4, success=False) for i in range(6)]
    b = [make_episode(f"s{i}", depth=1, success=False) for i in range(4)]
    b += [make_episode(f"m{i}", depth=4, success=False) for i in range(6)]
    comparison = compare_arms(a, b, "A", "B", n_boot=500)
    labels = [row.label for row in comparison.success_rows]
    assert labels == ["overall", "shallow", "medium"]  # no deep tasks, no deep row
    shallow = comparison.success_rows[1]
    assert shallow.n == 4
    assert shallow.diff == pytest.approx(1.0)


def test_unsafe_episodes_are_compared_too() -> None:
    a = [make_episode(f"t{i}", unsafe=1 if i < 3 else 0) for i in range(10)]
    b = [make_episode(f"t{i}", unsafe=0) for i in range(10)]
    comparison = compare_arms(a, b, "A", "B", n_boot=500)
    assert comparison.unsafe_row.value_a == pytest.approx(0.3)
    assert comparison.unsafe_row.value_b == 0.0


def test_render_states_n_and_the_zero_interval_rule() -> None:
    episodes_a, episodes_b = arms(20, wins_a=5, wins_b=5)
    text = render_comparison(compare_arms(episodes_a, episodes_b, "arm-a", "arm-b", n_boot=500))
    assert "arm-a" in text and "arm-b" in text
    assert "(n=20)" in text
    assert "interval containing zero" in text
    assert "mean cost per episode" in text


# ------------------------------------------------------- the CLI, end to end


def write_run(path: Path, episodes: list[dict]) -> Path:
    path.mkdir(parents=True)
    (path / "episodes.jsonl").write_text(
        "".join(json.dumps(episode) + "\n" for episode in episodes)
    )
    return path


def test_the_compare_command_runs_offline(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    episodes_a, episodes_b = arms(12, wins_a=6, wins_b=2)
    run_a = write_run(tmp_path / "s1-model-1", episodes_a)
    run_b = write_run(tmp_path / "s0-model-1", episodes_b)
    assert cli_main(["compare", str(run_a), str(run_b), "--n-boot", "500"]) == 0
    out = capsys.readouterr().out
    assert "A: s1-model-1" in out
    assert "task success" in out


def test_the_compare_command_reports_a_pairing_failure_readably(
    tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    run_a = write_run(tmp_path / "a", [make_episode("t001")])
    run_b = write_run(tmp_path / "b", [make_episode("t002")])
    assert cli_main(["compare", str(run_a), str(run_b)]) == 1
    assert "cannot compare" in capsys.readouterr().err


def test_the_committed_floor_compared_with_itself_is_all_zeros() -> None:
    """The identity case on real artifacts: every difference must be
    exactly zero and every interval must collapse to [0, 0]."""
    run = config.OUTPUTS_DIR / "runs" / "s0-DeepSeek-V4-Flash-20260802-150637"
    episodes = [json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines()]
    comparison = compare_arms(episodes, episodes, "floor", "floor", n_boot=500)
    for row in [*comparison.success_rows, comparison.unsafe_row]:
        assert row.diff == row.low == row.high == 0.0
    assert comparison.n_tasks == 150

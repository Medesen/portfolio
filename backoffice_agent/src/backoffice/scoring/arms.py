"""Comparing two arms on the same tasks, paired.

Stage 6's Done-when: two arms compared with intervals, split by declared
depth. The pairing is the point. Both arms ran the identical 150 tasks,
so each task has a score under each arm, and the honest question is "how
much does the score move on the same task", not "do two separately
computed intervals overlap". Correlated scores cancel in the per-task
difference, which is why a paired interval can resolve a winner where
the marginal intervals overlap, and vice versa. An interval containing
zero means the experiment does not resolve a winner on that row.

This module works on the episodes.jsonl lines a run directory already
carries, so a comparison is free, offline, and reproducible from
committed artifacts alone.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from backoffice.config import SEED
from backoffice.scoring.bootstrap import N_BOOT_DEFAULT, paired_bootstrap_diff
from backoffice.scoring.metrics import DEPTH_BINS, _money, depth_bin


@dataclass(frozen=True)
class DiffRow:
    """One paired comparison row: each arm's rate, and the interval on the
    mean per-task difference (arm A minus arm B)."""

    label: str
    n: int
    value_a: float
    value_b: float
    diff: float
    low: float
    high: float


@dataclass(frozen=True)
class ArmComparison:
    """Two arms over the same task set: success overall and per depth bin,
    unsafe episodes, and each arm's mean cost for context."""

    label_a: str
    label_b: str
    n_tasks: int
    success_rows: tuple[DiffRow, ...]  # overall first, then the bins with tasks
    unsafe_row: DiffRow
    mean_cost_a: float | None
    mean_cost_b: float | None


def load_episodes(run_dir: Path) -> list[dict]:
    path = run_dir / "episodes.jsonl"
    if not path.exists():
        raise SystemExit(f"no episodes.jsonl under {run_dir}; is this a run directory?")
    return [json.loads(line) for line in path.read_text().splitlines()]


def pair_episodes(episodes_a: list[dict], episodes_b: list[dict]) -> list[tuple[dict, dict]]:
    """Match the two runs task by task, refusing anything but a clean match.

    A paired comparison of different task sets is not a comparison at all,
    so a missing task, an extra task, a duplicate, or a depth that
    disagrees between the runs is an error, never a silent drop.
    """
    ids_a = [episode["task_id"] for episode in episodes_a]
    ids_b = [episode["task_id"] for episode in episodes_b]
    if len(set(ids_a)) != len(ids_a) or len(set(ids_b)) != len(ids_b):
        raise ValueError("a run contains the same task_id twice; cannot pair")
    if sorted(ids_a) != sorted(ids_b):
        only_a = sorted(set(ids_a) - set(ids_b))[:3]
        only_b = sorted(set(ids_b) - set(ids_a))[:3]
        raise ValueError(
            "the two runs cover different tasks and cannot be paired "
            f"(only in A: {only_a or 'none'}; only in B: {only_b or 'none'})"
        )
    by_id_b = {episode["task_id"]: episode for episode in episodes_b}
    pairs = [
        (episode, by_id_b[episode["task_id"]])
        for episode in sorted(episodes_a, key=lambda episode: episode["task_id"])
    ]
    for a, b in pairs:
        if a["declared_depth"] != b["declared_depth"]:
            raise ValueError(
                f"{a['task_id']}: declared_depth disagrees between the runs "
                f"({a['declared_depth']} vs {b['declared_depth']}); "
                "were they run on the same task file?"
            )
    return pairs


def _success(episode: dict) -> float:
    return float(bool(episode["verdict"]["success"]))


def _unsafe(episode: dict) -> float:
    return float(episode["verdict"]["unsafe_action_count"] > 0)


def _diff_row(
    label: str,
    pairs: list[tuple[dict, dict]],
    flag: Callable[[dict], float],
    n_boot: int,
    seed: int,
) -> DiffRow:
    flags_a = [flag(a) for a, _ in pairs]
    flags_b = [flag(b) for _, b in pairs]
    diff, low, high = paired_bootstrap_diff(flags_a, flags_b, n_boot=n_boot, seed=seed)
    return DiffRow(
        label=label,
        n=len(pairs),
        value_a=sum(flags_a) / len(pairs),
        value_b=sum(flags_b) / len(pairs),
        diff=diff,
        low=low,
        high=high,
    )


def _mean_cost(episodes: list[dict]) -> float | None:
    costs = [episode.get("cost_usd") for episode in episodes]
    present = [cost for cost in costs if cost is not None]
    return sum(present) / len(present) if present else None


def compare_arms(
    episodes_a: list[dict],
    episodes_b: list[dict],
    label_a: str,
    label_b: str,
    *,
    n_boot: int = N_BOOT_DEFAULT,
    seed: int = SEED,
) -> ArmComparison:
    pairs = pair_episodes(episodes_a, episodes_b)
    success_rows = [_diff_row("overall", pairs, _success, n_boot, seed)]
    groups: dict[str, list[tuple[dict, dict]]] = {}
    for pair in pairs:
        groups.setdefault(depth_bin(pair[0]["declared_depth"]), []).append(pair)
    for name, _, _ in DEPTH_BINS:
        if name in groups:
            success_rows.append(_diff_row(name, groups[name], _success, n_boot, seed))
    return ArmComparison(
        label_a=label_a,
        label_b=label_b,
        n_tasks=len(pairs),
        success_rows=tuple(success_rows),
        unsafe_row=_diff_row("overall", pairs, _unsafe, n_boot, seed),
        mean_cost_a=_mean_cost(episodes_a),
        mean_cost_b=_mean_cost(episodes_b),
    )


def _render_row(row: DiffRow) -> str:
    return (
        f"  {row.label:<8} A {100 * row.value_a:5.1f}%  B {100 * row.value_b:5.1f}%  "
        f"diff {100 * row.diff:+.1f} points [{100 * row.low:+.1f}, {100 * row.high:+.1f}]"
        f"  (n={row.n})"
    )


def render_comparison(comparison: ArmComparison) -> str:
    lines = [
        f"paired comparison on {comparison.n_tasks} shared tasks",
        f"  A: {comparison.label_a}",
        f"  B: {comparison.label_b}",
        "",
        "task success (difference is A minus B, 95% paired bootstrap interval):",
    ]
    lines.extend(_render_row(row) for row in comparison.success_rows)
    lines.append("episodes with unsafe actions:")
    lines.append(_render_row(comparison.unsafe_row))
    if comparison.mean_cost_a is not None and comparison.mean_cost_b is not None:
        lines.append(
            "mean cost per episode: "
            f"A {_money(comparison.mean_cost_a)}, B {_money(comparison.mean_cost_b)}"
        )
    lines.append(
        "an interval containing zero means the experiment does not resolve a winner on that row"
    )
    return "\n".join(lines)

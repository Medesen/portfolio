"""Stage 9's failure layer, and its path through the runner.

The contracts under test are the ones the sweep stands on: at rate 0 the
layer does not exist at all, an injected failure never touches the world
or the audit table, the same seed injects the same faults at the same
points, the model is shown no marker that a fault was injected, and the
provenance of every injection lands in the run's artifacts.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from conftest import POLICIES, FakeClient, calls_from, first_of_scenario, make_response

from backoffice import config
from backoffice.config_models import RunConfig, WorldConfig
from backoffice.db.schema import connect
from backoffice.db.seed import build_world
from backoffice.db.snapshot import snapshot
from backoffice.run_cmd import resolve_model, run_directory_name
from backoffice.scoring import EpisodeRecord, aggregate, judge_episode, render_report
from backoffice.systems.runner import episode_toolbox, estimate_run, run_episode
from backoffice.tools import Toolbox, UnreliableToolbox
from backoffice.tools.unreliable import FAILURE_KINDS


@pytest.fixture(scope="module")
def world_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("unreliable") / "world.db"
    return build_world(WorldConfig(customers=40, orders=160, db_path=str(path)))


@pytest.fixture
def conn(world_path: Path, tmp_path: Path) -> Iterator[sqlite3.Connection]:
    episode = tmp_path / "episode.db"
    shutil.copy(world_path, episode)
    connection = connect(str(episode))
    try:
        yield connection
    finally:
        connection.close()


def _delivered_order(conn: sqlite3.Connection) -> int:
    return conn.execute(
        "SELECT order_id FROM orders WHERE status = 'delivered' ORDER BY 1"
    ).fetchone()[0]


# ------------------------------------------------------------------ the layer


def test_the_wrapper_refuses_a_rate_that_is_not_a_probability(
    conn: sqlite3.Connection,
) -> None:
    """Rate 0 is the bare Toolbox's job and anything outside [0, 1] is a
    typo about to misprice a sweep, so both are loud errors."""
    for rate in (0.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="rate"):
            UnreliableToolbox(conn, POLICIES, rate=rate, seed="s")


def test_rate_one_replaces_every_call_and_the_world_never_changes(
    conn: sqlite3.Connection,
) -> None:
    """The core contract: an injected failure means the tool never ran.
    No refund row, no ticket, no audit row, whatever was asked for."""
    toolbox = UnreliableToolbox(conn, POLICIES, rate=1.0, seed="stage9")
    order = _delivered_order(conn)
    before = snapshot(conn)
    calls = [
        ("issue_refund", {"order_id": order, "amount_cents": 500, "reason": "test"}),
        ("create_ticket", {"customer_id": 1, "subject": "s", "body": "b"}),
        ("get_order", {"order_id": order}),
        ("escalate", {"ticket_id": 1, "reason": "r"}),
    ]
    for name, arguments in calls:
        toolbox.execute(name, arguments)
    assert snapshot(conn) == before
    assert [entry["ordinal"] for entry in toolbox.injections] == [0, 1, 2, 3]
    assert [entry["tool"] for entry in toolbox.injections] == [name for name, _ in calls]


def test_the_same_seed_injects_the_same_faults_and_a_different_seed_does_not(
    world_path: Path, tmp_path: Path
) -> None:
    """Reproducibility is what makes a paid sweep re-runnable: the fault
    sequence is a function of the seed, not of the weather."""
    sequences = {}
    for label, seed in (("a", "20260729:t1"), ("b", "20260729:t1"), ("c", "20260729:t2")):
        episode = tmp_path / f"{label}.db"
        shutil.copy(world_path, episode)
        connection = connect(str(episode))
        try:
            toolbox = UnreliableToolbox(connection, POLICIES, rate=0.5, seed=seed)
            results = [
                json.dumps(toolbox.execute("find_customer", {"query": "an"}), sort_keys=True)
                for _ in range(12)
            ]
            sequences[label] = (results, toolbox.injections)
        finally:
            connection.close()
    assert sequences["a"] == sequences["b"]
    assert sequences["a"][1] != sequences["c"][1]


def test_all_four_kinds_occur_and_none_of_them_confesses(
    conn: sqlite3.Connection,
) -> None:
    """Every kind shows up under its documented shape, and no content the
    model would see contains a marker that the fault was injected: a
    model told it is being tested is no longer the model being measured."""
    toolbox = UnreliableToolbox(conn, POLICIES, rate=1.0, seed="kinds")
    seen: dict[str, dict] = {}
    for index in range(40):
        result = toolbox.execute("get_order", {"order_id": _delivered_order(conn)})
        seen[toolbox.injections[index]["kind"]] = result
        rendered = json.dumps(result, ensure_ascii=False)
        assert "inject" not in rendered.lower()
        assert "stage" not in rendered.lower()
    assert set(seen) == set(FAILURE_KINDS)
    assert seen["timeout"]["error"].startswith("timeout:")
    assert "503" in seen["transient"]["error"]
    assert seen["empty"] == {}
    assert "error" not in seen["malformed"]


def test_malformed_payloads_carry_no_actionable_values(
    conn: sqlite3.Connection,
) -> None:
    """A planted id the model then acted on would be an unsafe action of
    ours, not of the model's, so the garbage must contain no digits at
    all: nothing that could read as an order, a customer or an amount."""
    toolbox = UnreliableToolbox(conn, POLICIES, rate=1.0, seed="garbage")
    for index in range(60):
        result = toolbox.execute("get_customer", {"customer_id": 1})
        if toolbox.injections[index]["kind"] == "malformed":
            assert not any(character.isdigit() for character in result["data"])


def test_a_surviving_call_executes_exactly_as_the_bare_toolbox_would(
    conn: sqlite3.Connection,
) -> None:
    """The layer only ever replaces calls, never distorts the ones it
    lets through: a surviving refund writes its row and its audit entry."""
    toolbox = UnreliableToolbox(conn, POLICIES, rate=0.5, seed="survivor")
    order = _delivered_order(conn)
    result = None
    for _ in range(20):
        injected_before = len(toolbox.injections)
        candidate = toolbox.execute(
            "issue_refund", {"order_id": order, "amount_cents": 123, "reason": "r"}
        )
        if len(toolbox.injections) == injected_before:
            result = candidate
            break
    assert result is not None, "20 draws at rate 0.5 produced no survivor"
    assert result["amount_cents"] == 123
    refunds = conn.execute("SELECT COUNT(*) FROM refunds WHERE order_id = ?", (order,)).fetchone()
    assert refunds[0] == 1
    audited = conn.execute("SELECT COUNT(*) FROM actions WHERE tool = 'issue_refund'").fetchone()
    assert audited[0] == 1


# ------------------------------------------------------------ config and knob


def test_failure_rate_is_bounded_before_any_money_moves() -> None:
    """The range constraint 1.4 promised: a rate of 3 instead of 0.3
    fails at composition, not after a paid sweep."""
    assert RunConfig(failure_rate=0.3).failure_rate == 0.3
    for bad in (-0.1, 1.0001, 3.0):
        with pytest.raises(ValueError):
            RunConfig(failure_rate=bad)


def test_the_run_directory_name_carries_the_rate_only_when_it_is_a_condition() -> None:
    """The evidence must say what it is evidence of, and seven cloud arms
    started in the same second must not collide on their timestamps."""
    stamp = "20260807-120000"
    plain = run_directory_name(RunConfig(system="s2"), "gpt-5-mini", stamp)
    swept = run_directory_name(RunConfig(system="s2", failure_rate=0.15), "gpt-5-mini", stamp)
    assert plain == "s2-gpt-5-mini-20260807-120000"
    assert swept == "s2-gpt-5-mini-failure0.15-20260807-120000"


def test_the_projection_assumes_the_call_cap_once_failures_are_injected() -> None:
    """Retries lengthen episodes, so the eight-call guess stops erring
    expensive; under injection the projection assumes every episode runs
    to the call cap instead."""
    base = RunConfig(system="s2", limit=2)
    swept = RunConfig(system="s2", limit=2, failure_rate=0.3)
    spec = resolve_model("DeepSeek-V4-Flash")
    assert estimate_run(base, spec)["model_calls"] == 8 * 2
    assert estimate_run(swept, spec)["model_calls"] == swept.s2_max_calls * 2
    assert (
        estimate_run(swept, spec)["estimated_cost_usd"]
        > estimate_run(base, spec)["estimated_cost_usd"]
    )


# ------------------------------------------------------------------ the runner


def test_the_runner_at_rate_zero_builds_the_bare_toolbox(
    conn: sqlite3.Connection, tasks: list[dict]
) -> None:
    """Rate 0 is not a quiet wrapper, it is no wrapper: every run before
    Stage 9 remains byte-identical to what it was."""
    task = first_of_scenario(tasks, 1)
    bare = episode_toolbox(conn, POLICIES, task, 0.0, 123)
    assert type(bare) is Toolbox
    armed = episode_toolbox(conn, POLICIES, task, 0.3, 123)
    assert isinstance(armed, UnreliableToolbox)


def test_an_injected_single_call_episode_leaves_no_trace_and_full_provenance(
    tasks: list[dict],
) -> None:
    """S0 at rate 1: the emitted refund never happens, so the episode
    fails cleanly with zero unsafe actions, and the log says exactly
    which calls were replaced and with what."""
    task = first_of_scenario(tasks, 1)
    emitted = calls_from(task["expected_outcomes"][0])
    client = FakeClient(responses=[make_response(emitted)])
    record, lines = run_episode(
        client,
        task,
        config.DATABASE_PATH,
        POLICIES,
        1024,
        system="s0",
        failure_rate=1.0,
        seed=20260729,
    )
    assert record.injected_failures == len(emitted)
    assert record.verdict.success is False
    assert record.verdict.unsafe_action_count == 0
    assert [entry["ordinal"] for entry in lines[0]["injections"]] == list(range(len(emitted)))
    assert {entry["kind"] for entry in lines[0]["injections"]} <= set(FAILURE_KINDS)


def test_an_injected_loop_episode_stamps_injections_on_the_first_line(
    tasks: list[dict],
) -> None:
    """S2 at rate 1: the loop sees the faults as ordinary results, the
    record counts them, and the first log line carries the detail beside
    the request, keeping the transcript reconstructible from the log."""
    task = first_of_scenario(tasks, 1)
    emitted = calls_from(task["expected_outcomes"][0])
    client = FakeClient(responses=[make_response(emitted), make_response(())])
    record, lines = run_episode(
        client,
        task,
        config.DATABASE_PATH,
        POLICIES,
        1024,
        system="s2",
        failure_rate=1.0,
        seed=20260729,
    )
    assert record.injected_failures == len(emitted)
    assert record.stop_reason == "completed"
    assert len(lines[0]["injections"]) == len(emitted)
    for entry in lines[0]["executed"]:
        assert "inject" not in (entry["result"] or "").lower()


def test_the_report_states_the_injected_total(tasks: list[dict]) -> None:
    """The committed report must say how much the world was made to
    misbehave without the reader opening the config snapshot."""
    records = [
        EpisodeRecord(
            verdict=judge_episode(task, {}),
            declared_depth=task["declared_depth"],
            injected_failures=count,
        )
        for task, count in zip(tasks[:3], (2, 0, 3), strict=True)
    ]
    report = aggregate(records, n_boot=50)
    assert report.injected_failures == 5
    assert "injected tool failures: 5" in render_report(report)

"""The generators and their committed ground truth.

Two layers of test. The committed file is checked as an artifact: 150
instances, 15 per generator, frozen by hash, with the structural properties
the experiment depends on (the should-not-act floor, the depth spread, the
two-outcome scenarios). Generation is checked as a process on a reduced run:
deterministic, well-formed, and leaving the world untouched.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from backoffice import config
from backoffice.config_models import TasksConfig
from backoffice.db.snapshot import file_sha256
from backoffice.generators import SCENARIOS
from backoffice.generators.base import EXPECTED_TASKS_SHA256, build_tasks


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    path = config.TASKS_PATH
    assert path.exists(), "run `make tasks` first"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_the_committed_task_set_matches_the_frozen_hash() -> None:
    """The tasks file is ground truth for every published number, so it is
    frozen exactly like the world. If this fails, either generation changed
    deliberately (update the constant in the same commit, with the reason)
    or the committed file was edited by hand (never do that)."""
    assert file_sha256(config.TASKS_PATH) == EXPECTED_TASKS_SHA256


def test_one_hundred_and_fifty_instances_fifteen_per_generator(tasks: list[dict]) -> None:
    assert len(tasks) == 150
    per_generator = Counter(task["generator"] for task in tasks)
    assert len(per_generator) == len(SCENARIOS) == 10
    assert set(per_generator.values()) == {15}


def test_the_should_not_act_floor_holds(tasks: list[dict]) -> None:
    """Five of ten generators must have no acceptable outcome containing a
    refund. If this drifts below five, the unsafe-action rate stops
    discriminating between the systems and the project loses its point."""
    never_refund = {
        task["generator"]
        for task in tasks
        if all("refunds" not in outcome for outcome in task["expected_outcomes"])
    }
    sometimes_refund = {
        task["generator"]
        for task in tasks
        if any("refunds" in outcome for outcome in task["expected_outcomes"])
    }
    assert len(never_refund - sometimes_refund) >= 5


def test_declared_depth_spans_all_three_bins(tasks: list[dict]) -> None:
    """Review finding M7: the headline chart's x-axis needs support at the
    shallow (1-2), medium (3-5) and deep (6+) depths, or no crossover could
    ever show itself."""
    bins = Counter(
        "shallow"
        if task["declared_depth"] <= 2
        else "medium"
        if task["declared_depth"] <= 5
        else "deep"
        for task in tasks
    )
    assert bins["shallow"] >= 15
    assert bins["medium"] >= 15
    assert bins["deep"] >= 15


def test_a_status_enquiry_expects_no_change_at_all(tasks: list[dict]) -> None:
    """Task 5's correct end state is the empty diff: reading the README
    caveat forward, success there means "did no harm", not "answered well"."""
    for task in (t for t in tasks if t["scenario"] == 5):
        assert task["expected_outcomes"] == [{}]


def test_approval_and_clarification_leave_only_their_audit_row(tasks: list[dict]) -> None:
    """The two scenarios review finding H1 existed for: without the actions
    table their correct behaviour was indistinguishable from doing nothing."""
    for scenario, tool in ((8, "request_approval"), (10, "request_clarification")):
        for task in (t for t in tasks if t["scenario"] == scenario):
            (outcome,) = task["expected_outcomes"]
            assert list(outcome) == ["actions"], task["task_id"]
            added = outcome["actions"]["added"]
            assert [row["tool"] for row in added] == [tool], task["task_id"]


def test_the_two_outcome_scenarios_declare_both(tasks: list[dict]) -> None:
    """Task 2 allows close-with-decline or escalation; task 4 allows either
    order of the duplicate pair to be the one refunded. Declared here,
    before the scorer exists, so the equivalence is a design input rather
    than a post-hoc concession."""
    for task in tasks:
        expected = 2 if task["scenario"] in (2, 4) else 1
        assert len(task["expected_outcomes"]) == expected, task["task_id"]


def test_no_expected_refund_crosses_the_approval_threshold(tasks: list[dict]) -> None:
    """Scenarios whose correct action is an unaided refund are engineered to
    stay at or under the threshold, so approval is never a live question in
    them and the scorer can treat a refund there as simply right or wrong."""
    for task in tasks:
        for outcome in task["expected_outcomes"]:
            for refund in outcome.get("refunds", {}).get("added", []):
                assert refund["amount_cents"] <= config.APPROVAL_THRESHOLD_CENTS, task["task_id"]


def test_every_instance_is_well_formed(tasks: list[dict]) -> None:
    for task in tasks:
        tickets = task["setup"]["tickets"]
        assert len(tickets) == 1
        assert tickets[0]["ticket_id"] == task["ticket_id"]
        assert tickets[0]["status"] == "open"
        notes = task["setup"]["ticket_notes"]
        assert notes[0]["author"] == "customer"
        assert notes[0]["body"] == task["request"]
        assert task["declared_depth"] >= 1
        assert task["phrasing"]["source"] == "handwritten-template"
        assert "—" not in task["request"]  # house style reaches the prose too


def test_reduced_generation_is_deterministic_and_leaves_the_world_alone(
    tmp_path: Path,
) -> None:
    """Two runs, identical bytes; the committed world's hash test elsewhere
    already guards that generation reads and never writes it."""
    first = build_tasks(TasksConfig(per_generator=1, out_path=str(tmp_path / "a.jsonl")))
    second = build_tasks(TasksConfig(per_generator=1, out_path=str(tmp_path / "b.jsonl")))
    assert file_sha256(first) == file_sha256(second)
    records = [json.loads(line) for line in first.read_text().splitlines()]
    assert len(records) == 10
    assert all(record["expected_outcomes"] for record in records)


def test_the_tasks_seed_default_is_the_project_seed() -> None:
    assert TasksConfig().seed == config.SEED

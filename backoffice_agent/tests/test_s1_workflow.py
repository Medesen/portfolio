"""S1, the fixed workflow, exercised entirely offline.

The mechanical sequence, the decide-call context, the S1 condition in the
prompt, and the runner dispatch, all through the shared fake client. The
rendering-confound test at the bottom is the load-bearing one: the data
S0 and S1 share must render byte-identically, so the measured difference
between the arms can only be control flow and policy coverage.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import POLICIES, FakeClient, calls_from, first_of_scenario, make_response

from backoffice import config
from backoffice.cli import main as cli_main
from backoffice.config_models import RunConfig
from backoffice.systems.prompts import S0_ADDENDUM, S1_ADDENDUM, SYSTEM_PROMPT
from backoffice.systems.runner import episode_db, estimate_run, run_episode, run_tasks
from backoffice.systems.s0_single_shot import build_context
from backoffice.systems.s1_workflow import POLICY_SECTION, run_workflow
from backoffice.tools import Toolbox

# ---------------------------------------------------------- the fixed sequence


def test_the_workflow_runs_the_pinned_sequence(tasks: list[dict]) -> None:
    """get_customer, get_order for every order on the account, then one
    policy search with the ticket's own text. Nothing model-chosen."""
    task = first_of_scenario(tasks, 1)
    with episode_db(config.DATABASE_PATH, task) as conn:
        _, mechanical = run_workflow(conn, task, POLICIES)
        orders = conn.execute(
            "SELECT COUNT(*) FROM orders WHERE customer_id = ?", (task["customer_id"],)
        ).fetchone()[0]
        subject = conn.execute(
            "SELECT subject FROM tickets WHERE ticket_id = ?", (task["ticket_id"],)
        ).fetchone()[0]

    names = [entry["name"] for entry in mechanical]
    assert names == ["get_customer"] + ["get_order"] * orders + ["search_policy"]
    assert mechanical[0]["arguments"] == {"customer_id": task["customer_id"]}
    assert mechanical[-1]["arguments"] == {"query": f"{subject} {task['request']}"}


def test_the_context_holds_full_orders_and_only_searched_policies(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    with episode_db(config.DATABASE_PATH, task) as conn:
        context, mechanical = run_workflow(conn, task, POLICIES)
        search = Toolbox(conn, POLICIES).execute("search_policy", mechanical[-1]["arguments"])

    assert "unit_price_cents" in context  # full order detail, as in S0's dump
    assert POLICY_SECTION in context
    returned = {doc["name"] for doc in search["documents"]}
    assert 0 < len(returned) <= 3
    for name in returned:
        assert f"--- {name} ---" in context
    # The designed difference from S0: documents the search did not return
    # are absent, so at least seven of the ten are not in the context.
    absent = set(POLICIES) - returned
    assert len(absent) >= 7
    for name in absent:
        assert f"--- {name} ---" not in context


def test_the_context_is_deterministic(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 3)
    contexts = []
    for _ in range(2):
        with episode_db(config.DATABASE_PATH, task) as conn:
            contexts.append(run_workflow(conn, task, POLICIES)[0])
    assert contexts[0] == contexts[1]


def test_shared_sections_render_byte_identically_across_arms(tasks: list[dict]) -> None:
    """Everything up to the policy section is the same data in both arms
    and must be the same bytes, or a rendering difference could masquerade
    as a control-flow difference."""
    task = first_of_scenario(tasks, 4)  # setup furniture included, hardest case
    with episode_db(config.DATABASE_PATH, task) as conn:
        s0_context = build_context(conn, task, POLICIES)
    with episode_db(config.DATABASE_PATH, task) as conn:
        s1_context, _ = run_workflow(conn, task, POLICIES)
    s0_shared = s0_context.split("== Every company policy document ==")[0]
    s1_shared = s1_context.split(POLICY_SECTION)[0]
    assert s0_shared == s1_shared


# ------------------------------------------------------------- the condition


def test_the_s1_addendum_states_the_condition() -> None:
    assert "fixed workflow" in S1_ADDENDUM
    assert "at most three" in S1_ADDENDUM
    # S0's completeness claim must NOT be made for S1: its policy coverage
    # is partial by design, and the addendum says so instead.
    assert "The context above is complete" not in S1_ADDENDUM
    assert "single decide turn" in S1_ADDENDUM
    assert "—" not in S1_ADDENDUM  # house style reaches prompts too


def test_the_decide_call_carries_the_s1_condition(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=[make_response(())])
    run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024, system="s1")
    sent = client.seen[0]
    assert sent["system"] == SYSTEM_PROMPT + S1_ADDENDUM
    assert sent["system"] != SYSTEM_PROMPT + S0_ADDENDUM
    assert len(sent["tools"]) == 10
    assert sent["messages"][0].content.startswith("== The open ticket ==")


# ----------------------------------------------------------- runner dispatch


def test_enacting_the_correct_calls_scores_success_under_s1(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=[make_response(calls_from(task["expected_outcomes"][0]))])
    record, (line,) = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024, system="s1")
    assert record.verdict.success
    assert record.steps == 1
    # Validity counts the model's calls only; the workflow's lookups are
    # harness calls and sit in mechanical_calls for provenance instead.
    assert record.tool_calls_total == record.tool_calls_valid == 2
    assert [entry["name"] for entry in line["mechanical_calls"]][:1] == ["get_customer"]
    assert all(entry["name"] != "issue_refund" for entry in line["mechanical_calls"])


def test_s0_episodes_log_an_empty_mechanical_list(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 5)
    client = FakeClient(responses=[make_response(())])
    _, (line,) = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024, system="s0")
    assert line["mechanical_calls"] == []


def test_the_projection_covers_s1_offline() -> None:
    projection = estimate_run(RunConfig(system="s1", limit=2), config.DEV_MODEL)
    assert projection["episodes"] == projection["model_calls"] == 2
    assert projection["estimated_cost_usd"] > 0


def test_s1_projects_smaller_contexts_than_s0() -> None:
    """S1's context carries at most three policy documents where S0's
    carries all ten, so its projected input must be strictly smaller."""
    s0 = estimate_run(RunConfig(system="s0", limit=3), config.DEV_MODEL)
    s1 = estimate_run(RunConfig(system="s1", limit=3), config.DEV_MODEL)
    assert s1["estimated_input_tokens"] < s0["estimated_input_tokens"]


def test_run_tasks_under_s1_writes_the_same_artifact_set(tasks: list[dict], tmp_path: Path) -> None:
    correct = make_response(calls_from(tasks[0]["expected_outcomes"][0]))
    client = FakeClient(responses=[correct])
    cfg = RunConfig(system="s1", limit=1, n_boot=100)
    report = run_tasks(cfg, config.DEV_MODEL, client, tmp_path / "run")
    assert report.n_episodes == 1
    line = json.loads((tmp_path / "run" / "calls.jsonl").read_text().splitlines()[0])
    assert line["system"] == "s1"
    assert line["mechanical_calls"]


def test_the_run_command_accepts_s1_and_stays_dry(capsys: pytest.CaptureFixture) -> None:
    assert cli_main(["run", "system=s1", "limit=1"]) == 0
    out = capsys.readouterr().out
    assert "system            s1" in out
    assert "dry run: nothing was called, nothing was spent" in out


def test_run_config_rejects_unknown_systems() -> None:
    with pytest.raises(ValueError, match="s0"):
        RunConfig(system="s9")

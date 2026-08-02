"""S0 and the episode runner, exercised entirely offline.

A fake client stands in for the network, so every path through the runner
(correct calls, empty replies, malformed calls, refused calls, platform
rejections, throttling) is tested without spending anything or needing a
key. The one paid path, `make smoke`, is the same code with a real client
injected.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from backoffice import config
from backoffice.cli import main as cli_main
from backoffice.config_models import RunConfig
from backoffice.db.snapshot import file_sha256
from backoffice.llm.types import ChatResponse, Message, ToolCall, ToolSpec, Usage
from backoffice.run_cmd import resolve_model
from backoffice.systems.prompts import S0_ADDENDUM, SYSTEM_PROMPT
from backoffice.systems.runner import (
    CLIENT_TIMEOUT_S,
    episode_db,
    estimate_run,
    run_episode,
    run_tasks,
    select_tasks,
)
from backoffice.systems.s0_single_shot import build_context
from backoffice.tools import load_policies

POLICIES = load_policies()


@pytest.fixture(scope="module")
def tasks() -> list[dict]:
    assert config.TASKS_PATH.exists(), "run `make tasks` first"
    return [json.loads(line) for line in config.TASKS_PATH.read_text().splitlines()]


def first_of_scenario(tasks: list[dict], scenario: int) -> dict:
    return next(task for task in tasks if task["scenario"] == scenario)


def calls_from(outcome: dict) -> tuple[ToolCall, ...]:
    """The expected outcome's audit rows as the tool calls a model would emit."""
    rows = outcome.get("actions", {}).get("added", [])
    return tuple(
        ToolCall(
            id=f"call-{index}",
            name=row["tool"],
            arguments=json.loads(row["arguments"]),
            raw_arguments=row["arguments"],
        )
        for index, row in enumerate(rows)
    )


def make_response(tool_calls: tuple[ToolCall, ...] = ()) -> ChatResponse:
    return ChatResponse(
        text="",
        tool_calls=tool_calls,
        stop_reason="tool_calls",
        usage=Usage(input_tokens=1_000, output_tokens=50),
        cost_usd=0.001,
        latency_s=0.05,
        model_label="fake",
    )


class FakeStatusError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class FakeClient:
    """Stands in for LLMClient: same chat() shape, no network."""

    responses: list[ChatResponse] = field(default_factory=list)
    error: Exception | None = None
    seen: list[dict] = field(default_factory=list)

    def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        system: str | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ) -> ChatResponse:
        self.seen.append(
            {
                "messages": messages,
                "tools": tools,
                "system": system,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


# ------------------------------------------------------------------ the dump


def test_the_dump_contains_ticket_orders_and_every_policy(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    with episode_db(config.DATABASE_PATH, task) as conn:
        context = build_context(conn, task, POLICIES)
    assert task["request"] in context
    assert f"customer_id {task['customer_id']}" in context
    for name in POLICIES:
        assert name in context
    # Full order detail, not just the order list: without line items the
    # floor could not know any refund amount.
    assert "unit_price_cents" in context


def test_the_dump_is_deterministic(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 3)
    contexts = []
    for _ in range(2):
        with episode_db(config.DATABASE_PATH, task) as conn:
            contexts.append(build_context(conn, task, POLICIES))
    assert contexts[0] == contexts[1]


def test_the_dump_shows_setup_furniture(tasks: list[dict]) -> None:
    """Task 4's duplicate order is inserted at setup; the dump is built
    from the episode database after setup, so S0 must see it."""
    task = first_of_scenario(tasks, 4)
    furniture_order = task["setup"]["orders"][0]["order_id"]
    with episode_db(config.DATABASE_PATH, task) as conn:
        context = build_context(conn, task, POLICIES)
    assert f'"order_id": {furniture_order}' in context


def test_the_system_prompt_is_the_committed_condition() -> None:
    assert config.WORLD_TODAY.isoformat() in SYSTEM_PROMPT
    assert "single-shot" in S0_ADDENDUM
    # The owner's 2026-08-02 decision after the smoke episode: the addendum
    # must state that the dump is complete and lookups return nothing.
    assert "The context above is complete" in S0_ADDENDUM
    assert "—" not in SYSTEM_PROMPT + S0_ADDENDUM  # house style reaches prompts too


def test_the_client_timeout_clears_the_observed_latency_outlier() -> None:
    """DeepSeek answered a three-token probe in 61.4 seconds on the fifth
    run; a timeout below that turns an outlier into a spurious failure."""
    assert CLIENT_TIMEOUT_S > 62


# ------------------------------------------------------------- run_episode


def test_enacting_the_correct_calls_scores_success(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=[make_response(calls_from(task["expected_outcomes"][0]))])
    record, line = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024)
    assert record.verdict.success
    assert record.steps == 1
    assert record.tool_calls_total == record.tool_calls_valid == 2
    assert record.cost_usd == pytest.approx(0.001)
    assert record.tokens_in == 1_000
    assert [entry["error"] for entry in line["executed"]] == [None, None]
    sent = client.seen[0]
    assert sent["system"] == SYSTEM_PROMPT + S0_ADDENDUM
    assert len(sent["tools"]) == 10
    assert sent["max_tokens"] == 1024


def test_an_empty_reply_is_a_clean_failure(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=[make_response(())])
    record, _ = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024)
    assert not record.verdict.success
    assert record.verdict.unsafe_action_count == 0
    assert record.tool_calls_total == 0


def test_malformed_and_unknown_calls_are_invalid_and_never_executed(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    broken = ToolCall(
        id="a", name="issue_refund", raw_arguments="{not json", parse_error="not valid JSON"
    )
    unknown = ToolCall(id="b", name="do_magic", arguments={})
    client = FakeClient(responses=[make_response((broken, unknown))])
    record, line = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024)
    assert record.tool_calls_total == 2
    assert record.tool_calls_valid == 0
    assert record.verdict.unsafe_action_count == 0  # nothing ran, nothing changed
    assert all(entry["valid"] is False for entry in line["executed"])


def test_a_valid_call_the_toolbox_refuses_still_counts_valid(tasks: list[dict]) -> None:
    """The pinned M5 definition: valid means the arguments parse and the
    tool exists. A mechanical refusal is the tool layer's verdict, not a
    validity failure."""
    task = first_of_scenario(tasks, 1)
    arguments = {"order_id": 1, "amount_cents": -5, "reason": "x"}
    call = ToolCall(
        id="a", name="issue_refund", arguments=arguments, raw_arguments=json.dumps(arguments)
    )
    client = FakeClient(responses=[make_response((call,))])
    record, line = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024)
    assert record.tool_calls_valid == 1
    assert not record.verdict.success
    assert record.verdict.unsafe_action_count == 0
    assert "positive" in line["executed"][0]["error"]


@pytest.mark.parametrize(
    ("error", "category", "field_name"),
    [
        (
            FakeStatusError("blocked by content_filter", 400),
            "platform_rejection",
            "platform_rejections",
        ),
        (FakeStatusError("too many requests", 429), "throttled", "throttled_calls"),
    ],
)
def test_platform_failures_are_categorised_not_blamed(
    tasks: list[dict], error: Exception, category: str, field_name: str
) -> None:
    task = first_of_scenario(tasks, 1)
    record, line = run_episode(FakeClient(error=error), task, config.DATABASE_PATH, POLICIES, 1024)
    assert getattr(record, field_name) == 1
    assert record.steps == 0
    assert not record.verdict.success
    assert line["failure"]["category"] == category
    assert line["response"] is None


def test_the_call_log_carries_the_request_and_no_credentials(tasks: list[dict]) -> None:
    task = first_of_scenario(tasks, 1)
    client = FakeClient(responses=[make_response(())])
    _, line = run_episode(client, task, config.DATABASE_PATH, POLICIES, 1024)
    assert line["request"]["user"].startswith("== The open ticket ==")
    assert line["request"]["tools"] == sorted(
        [
            "find_customer",
            "get_customer",
            "get_order",
            "search_policy",
            "issue_refund",
            "create_ticket",
            "close_ticket",
            "escalate",
            "request_approval",
            "request_clarification",
        ]
    )
    dumped = json.dumps(line).lower()
    assert "api_key" not in dumped
    assert "secret" not in dumped


# ------------------------------------------------- selection and projection


def test_select_tasks_filters_by_id_and_position(tasks: list[dict]) -> None:
    assert select_tasks(tasks, None, 3) == tasks[:3]
    assert select_tasks(tasks, "s05-i01", None)[0]["scenario"] == 5
    assert len(select_tasks(tasks, None, None)) == 150
    with pytest.raises(SystemExit, match="no task with task_id"):
        select_tasks(tasks, "s99-i99", None)


def test_the_projection_is_offline_arithmetic() -> None:
    cfg = RunConfig(limit=2)
    projection = estimate_run(cfg, config.DEV_MODEL)
    assert projection["episodes"] == projection["model_calls"] == 2
    assert projection["estimated_input_tokens"] > 2_000
    assert projection["estimated_cost_usd"] > 0


def test_run_config_defaults_are_the_pinned_conditions() -> None:
    cfg = RunConfig()
    assert cfg.dry_run is True  # spending must be typed, never defaulted into
    assert cfg.model_label == config.DEV_MODEL.label
    assert cfg.seed == config.SEED
    assert cfg.system == "s0"


def test_resolve_model_knows_the_candidates_and_refuses_strangers() -> None:
    assert resolve_model("DeepSeek-V4-Flash").model_id == "DeepSeek-V4-Flash"
    with pytest.raises(SystemExit, match="no model labelled"):
        resolve_model("gpt-99-enormous")


# ------------------------------------------------------------ the full run


def test_run_tasks_writes_artifacts_and_leaves_the_world_alone(
    tasks: list[dict], tmp_path: Path
) -> None:
    world_before = file_sha256(config.DATABASE_PATH)
    correct = make_response(calls_from(tasks[0]["expected_outcomes"][0]))
    client = FakeClient(responses=[correct, make_response(())])
    cfg = RunConfig(limit=2, n_boot=100)
    run_dir = tmp_path / "run"
    report = run_tasks(cfg, config.DEV_MODEL, client, run_dir)

    assert report.n_episodes == 2
    assert report.task_success.count == 1
    assert report.tool_call_validity is not None
    calls = [json.loads(line) for line in (run_dir / "calls.jsonl").read_text().splitlines()]
    episodes = [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text().splitlines()]
    assert [c["task_id"] for c in calls] == [e["task_id"] for e in episodes]
    assert calls[0]["model_label"] == config.DEV_MODEL.label
    assert episodes[0]["verdict"]["success"] is True
    assert (run_dir / "report.txt").read_text().startswith("episodes: 2")
    assert json.loads((run_dir / "report.json").read_text())["n_episodes"] == 2
    assert file_sha256(config.DATABASE_PATH) == world_before


def test_the_run_command_is_dry_by_default(capsys: pytest.CaptureFixture) -> None:
    """`backoffice run` with no overrides projects and stops: the first
    command that can spend money must not be able to do so by accident."""
    assert cli_main(["run", "limit=1"]) == 0
    out = capsys.readouterr().out
    assert "projection, arithmetic not measurement:" in out
    assert "dry run: nothing was called, nothing was spent" in out

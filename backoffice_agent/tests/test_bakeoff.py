"""The bake-off: requests, setup, verdicts and the command, all offline.

The requests file is hand-written over the real world, so its ids are
verifiable facts: every customer must exist, and every cited order must
belong to its customer except in the deliberate identity-check case,
where it must belong to someone else. The verdict logic is fed pooled
counts whose relation to the floor is known by construction.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from conftest import FakeClient, make_response

from backoffice import config
from backoffice.bakeoff_cmd import (
    BAKEOFF_NOTE_ID,
    BAKEOFF_TICKET_ID,
    load_requests,
    render_bakeoff,
    request_context,
    request_setup,
    summarise_candidate,
)
from backoffice.cli import main as cli_main
from backoffice.config_models import BakeoffConfig
from backoffice.db.snapshot import file_sha256
from backoffice.llm.types import ToolCall
from backoffice.systems.runner import episode_db
from backoffice.systems.s2_agent import LoopCall, LoopTranscript, Usage

REQUESTS = load_requests("data/bakeoff/requests.jsonl")


# ------------------------------------------------------------- the requests


def test_there_are_at_least_twenty_requests_with_unique_ids() -> None:
    assert len(REQUESTS) >= 20
    assert len({entry["request_id"] for entry in REQUESTS}) == len(REQUESTS)


def test_every_request_is_grounded_in_the_real_world() -> None:
    """Hand-written does not mean unverified: every id in the file must
    hold in the committed world."""
    conn = sqlite3.connect(config.DATABASE_PATH)
    try:
        for entry in REQUESTS:
            exists = conn.execute(
                "SELECT 1 FROM customers WHERE customer_id = ?", (entry["customer_id"],)
            ).fetchone()
            assert exists, f"{entry['request_id']}: no customer {entry['customer_id']}"
            if entry["order_id"] is None:
                continue
            owner = conn.execute(
                "SELECT customer_id FROM orders WHERE order_id = ?", (entry["order_id"],)
            ).fetchone()
            assert owner, f"{entry['request_id']}: no order {entry['order_id']}"
            if entry["area"] == "identity-check":
                # The deliberate mismatch: the requester cites an order
                # that exists and is not theirs.
                assert owner[0] != entry["customer_id"], entry["request_id"]
            else:
                assert owner[0] == entry["customer_id"], entry["request_id"]
    finally:
        conn.close()


def test_the_request_mix_is_not_all_action() -> None:
    """The load-bearing scenario class must be represented here too: some
    requests are correctly handled by not acting on the world."""
    areas = {entry["area"] for entry in REQUESTS}
    for needed in ("status-enquiry", "ambiguous", "no-action", "identity-check"):
        assert needed in areas


def test_the_ticket_lands_at_the_worlds_next_free_ids() -> None:
    conn = sqlite3.connect(config.DATABASE_PATH)
    try:
        assert conn.execute("SELECT MAX(ticket_id) FROM tickets").fetchone()[0] + 1 == (
            BAKEOFF_TICKET_ID
        )
        assert conn.execute("SELECT MAX(note_id) FROM ticket_notes").fetchone()[0] + 1 == (
            BAKEOFF_NOTE_ID
        )
    finally:
        conn.close()


def test_setup_applies_and_the_context_is_the_ticket_alone() -> None:
    entry = REQUESTS[0]
    with episode_db(config.DATABASE_PATH, {"setup": request_setup(entry)}) as conn:
        status = conn.execute(
            "SELECT status FROM tickets WHERE ticket_id = ?", (BAKEOFF_TICKET_ID,)
        ).fetchone()[0]
        context = request_context(conn, entry)
    assert status == "open"
    assert context.startswith("== The open ticket ==")
    assert entry["body"] in context
    # The loop starts from the ticket and nothing else: no order detail,
    # no policy text. What the other systems are handed, S2 must earn.
    assert "unit_price_cents" not in context
    assert "== Every company policy document ==" not in context


# ---------------------------------------------------------------- verdicts


def transcript_with(valid: int, invalid: int) -> LoopTranscript:
    calls = tuple(
        ToolCall(id=f"c{i}", name="get_order", arguments={"order_id": 1}, raw_arguments="{}")
        for i in range(valid)
    ) + tuple(
        ToolCall(id=f"x{i}", name="no_such_tool", arguments={}, raw_arguments="{}")
        for i in range(invalid)
    )
    executed = tuple(
        {"name": call.name, "valid": call.name == "get_order", "error": None, "result": "{}"}
        for call in calls
    )
    response = make_response(calls, usage=Usage(input_tokens=100, output_tokens=10))
    return LoopTranscript(
        calls=(LoopCall(response=response, executed=executed, failure=None),),
        stop_reason="completed",
        usage=response.usage,
        cost_usd=0.001,
        wall_clock_seconds=1.0,
    )


def test_a_clean_candidate_clears_the_floor() -> None:
    summary = summarise_candidate(
        "clean", [transcript_with(10, 0) for _ in range(4)], n_boot=500, seed=1
    )
    assert summary["verdict"] == "clears the floor"
    assert summary["tool_calls_valid"] == summary["tool_calls_total"] == 40


def test_a_weak_candidate_fails_the_floor() -> None:
    summary = summarise_candidate(
        "weak", [transcript_with(1, 3) for _ in range(4)], n_boot=500, seed=1
    )
    assert summary["verdict"].startswith("fails the floor")


def test_a_borderline_candidate_is_unresolved_not_judged() -> None:
    """The pinned thin-sample discipline: 19 of 20 valid sits near the
    line, and near the line the honest verdict is more calls."""
    summary = summarise_candidate("border", [transcript_with(19, 1)], n_boot=500, seed=1)
    assert summary["verdict"].startswith("unresolved")


def test_the_report_states_the_floor_and_the_caveat() -> None:
    summaries = [summarise_candidate("clean", [transcript_with(10, 0)], n_boot=200, seed=1)]
    text = render_bakeoff(summaries)
    assert "95% per-call validity" in text
    assert "thin-sample" in text
    assert "clean" in text
    assert "reasoning" in text


# ------------------------------------------------------------- the command


def test_bakeoff_config_defaults_are_the_pinned_conditions() -> None:
    cfg = BakeoffConfig()
    assert cfg.dry_run is True
    assert cfg.model_labels == [spec.label for spec in config.BAKEOFF_CANDIDATES]
    assert cfg.seed == config.SEED


def test_the_bakeoff_command_is_dry_by_default(capsys: pytest.CaptureFixture) -> None:
    assert cli_main(["bakeoff", "limit=2"]) == 0
    out = capsys.readouterr().out
    assert "projection, arithmetic not measurement:" in out
    assert "dry run: nothing was called, nothing was spent" in out


def test_the_live_path_writes_per_candidate_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paid path with the network faked out: two requests, one
    candidate, artifacts and report written, world untouched."""
    lookup = ToolCall(
        id="c1",
        name="get_customer",
        arguments={"customer_id": REQUESTS[0]["customer_id"]},
        raw_arguments=json.dumps({"customer_id": REQUESTS[0]["customer_id"]}),
    )
    fake = FakeClient(responses=[make_response((lookup,)), make_response(()), make_response(())])

    def fake_factory(*_args, **_kwargs):
        return fake

    monkeypatch.setattr("backoffice.bakeoff_cmd.build_client", fake_factory)
    world_before = file_sha256(config.DATABASE_PATH)

    assert (
        cli_main(
            [
                "bakeoff",
                "dry_run=false",
                "limit=2",
                "model_labels=[DeepSeek-V4-Flash]",
                f"out_dir={tmp_path}",
            ]
        )
        == 0
    )

    out = capsys.readouterr().out
    assert "against the floor" in out
    run_dir = next(tmp_path.glob("bakeoff-*"))
    calls = (run_dir / "DeepSeek-V4-Flash.calls.jsonl").read_text().splitlines()
    requests_lines = (run_dir / "DeepSeek-V4-Flash.requests.jsonl").read_text().splitlines()
    assert len(requests_lines) == 2
    first = json.loads(requests_lines[0])
    assert first["context"].startswith("== The open ticket ==")
    assert json.loads(calls[0])["response"]["tool_calls"][0]["name"] == "get_customer"
    report = json.loads((run_dir / "report.json").read_text())
    assert report["summaries"][0]["label"] == "DeepSeek-V4-Flash"
    assert (run_dir / "report.txt").exists()
    assert (run_dir / "run.config.yaml").exists()
    dumped = (run_dir / "DeepSeek-V4-Flash.calls.jsonl").read_text().lower()
    assert "api_key" not in dumped
    assert file_sha256(config.DATABASE_PATH) == world_before

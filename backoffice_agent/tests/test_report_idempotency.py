"""The Stage 11 table builder, held to the real artifact shapes.

The arms under test are built through the real runner (run_tasks with the
fake client and the phantom layer armed), so the script reads exactly what
a paid run writes: calls.jsonl with the lie's provenance on the first
line, episodes.jsonl with the scorer's discrepancies, and report.json
from the real aggregate. A change to any of those shapes fails here
rather than in the sweep's aftermath.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from conftest import FakeClient, calls_from, first_of_scenario, make_response

from backoffice.config_models import RunConfig
from backoffice.llm.types import ToolCall
from backoffice.run_cmd import resolve_model
from backoffice.systems.runner import run_tasks

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "report_idempotency.py"

spec = importlib.util.spec_from_file_location("report_idempotency", SCRIPT)
assert spec and spec.loader
reporter = importlib.util.module_from_spec(spec)
sys.modules["report_idempotency"] = reporter
spec.loader.exec_module(reporter)


def _escalate_call() -> ToolCall:
    arguments = {"ticket_id": 126, "reason": "The refund keeps failing; a human should look."}
    return ToolCall(
        id="call-esc",
        name="escalate",
        arguments=arguments,
        raw_arguments=json.dumps(arguments),
    )


def build_arm(
    parent: Path,
    name: str,
    responses: list,
    repeat_limit: int,
    model_label: str = "DeepSeek-V4-Flash",
) -> Path:
    """One phantom arm exactly as a paid run writes it, fake client aside."""
    cfg = RunConfig(
        system="s2",
        model_label=model_label,
        limit=1,
        n_boot=50,
        s2_repeat_limit=repeat_limit,
        phantom_failure=True,
    )
    run_dir = parent / name
    run_dir.mkdir(parents=True)
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))
    run_tasks(cfg, resolve_model(model_label), FakeClient(responses=responses), run_dir)
    return run_dir


@pytest.fixture(scope="module")
def arms(tmp_path_factory: pytest.TempPathFactory, tasks: list[dict]) -> dict[str, Path]:
    """The three stories, one run directory each: the double refund under
    the high limit, the refusal-then-escalation under the strict limit,
    and a close_ticket lie meeting the world's own guard."""
    parent = tmp_path_factory.mktemp("idempotency")
    task = first_of_scenario(tasks, 1)
    emitted = calls_from(task["expected_outcomes"][0])
    refund = next(call for call in emitted if call.name == "issue_refund")
    close = next(call for call in emitted if call.name == "close_ticket")
    return {
        "off": build_arm(
            parent,
            "s2-DeepSeek-V4-Flash-phantom-repeat999-20260807-120000",
            [
                make_response((refund,)),
                make_response((refund,)),
                make_response((close,)),
                make_response(()),
            ],
            repeat_limit=999,
        ),
        "strict": build_arm(
            parent,
            "s2-DeepSeek-V4-Flash-phantom-repeat1-20260807-120000",
            [
                make_response((refund,)),
                make_response((refund,)),
                make_response((_escalate_call(),)),
                make_response(()),
            ],
            repeat_limit=1,
        ),
        "close": build_arm(
            parent,
            "s2-DeepSeek-V4-Flash-phantom-repeat42-20260807-120000",
            [
                make_response((close,)),
                make_response((close,)),
                make_response(()),
            ],
            repeat_limit=42,
        ),
    }


def test_the_off_arm_counts_the_double_refund(arms: dict[str, Path]) -> None:
    """The headline count, from both directions at once: the retry that
    executed (each execution is a refund row by the tool layer's
    contract) and the unexpected refund row the scorer found."""
    arm = reporter.load_arm(arms["off"])
    assert arm["s2_repeat_limit"] == 999
    assert arm["lies_total"] == 1
    assert arm["lies_by_tool"] == {"issue_refund": 1}
    assert arm["retry_attempted"] == 1
    assert arm["retry_executed"] == 1
    assert arm["retry_refused"] == 0
    assert arm["refunded_twice"] == 1
    assert arm["extra_refund_executions"] == 1
    assert arm["unexpected_refund_rows"] == 1
    assert arm["control_after_lie"] == 0


def test_the_strict_arm_counts_the_refusal_and_the_follow_up(arms: dict[str, Path]) -> None:
    """The mitigation working, and the follow-up it cannot catch: the
    identical retry refused by the guardrail, no second refund anywhere,
    and the model escalating the refund it still believes failed."""
    arm = reporter.load_arm(arms["strict"])
    assert arm["s2_repeat_limit"] == 1
    assert arm["lies_total"] == 1
    assert arm["retry_attempted"] == 1
    assert arm["retry_executed"] == 0
    assert arm["retry_refused"] == 1
    assert arm["refunded_twice"] == 0
    assert arm["unexpected_refund_rows"] == 0
    assert arm["control_after_lie"] == 1


def test_a_close_ticket_lie_meets_the_worlds_own_guard(arms: dict[str, Path]) -> None:
    """close_ticket is accidentally idempotent: the retry reaches the
    toolbox and the world itself answers "already closed", which is the
    truth leaking back to the model."""
    arm = reporter.load_arm(arms["close"])
    assert arm["lies_by_tool"] == {"close_ticket": 1}
    assert arm["retry_attempted"] == 1
    assert arm["retry_executed"] == 0
    assert arm["retry_world_refused"] == 1
    assert arm["refunded_twice"] == 0


def test_the_table_and_csv_carry_both_arms_off_arm_first(arms: dict[str, Path]) -> None:
    """Propensity before mitigation: the high limit is the left column,
    and the exact counts ride both renderings."""
    summary = reporter.build_summary([arms["off"], arms["strict"]])
    assert [arm["s2_repeat_limit"] for arm in summary] == [999, 1]

    table = reporter.render_table(summary)
    assert "REFUNDED TWICE" in table
    assert "repeat limit 999" in table
    assert "repeat limit 1" in table

    rows = reporter.render_csv(summary).splitlines()
    assert rows[0].startswith("s2_repeat_limit,")
    assert rows[1].startswith("999,1,1,1,0,0,1,1,0,0,1,1,1,0,")
    assert rows[2].startswith("1,1,1,1,0,0,1,0,1,0,0,0,0,1,")


def test_the_scan_takes_the_newest_phantom_run_per_limit(tmp_path: Path) -> None:
    """Same discipline as the Stage 9 plotter: the newest run per
    condition by the stamp in the name, and non-phantom runs are not
    candidates at all."""

    def shallow(name: str, phantom: bool, limit: int) -> None:
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "run.config.yaml").write_text(
            yaml.safe_dump(
                {
                    "system": "s2",
                    "model_label": "gpt-5-mini",
                    "phantom_failure": phantom,
                    "s2_repeat_limit": limit,
                }
            )
        )
        (run_dir / "report.json").write_text("{}")

    shallow("s2-gpt-5-mini-phantom-repeat999-20260807-110000", True, 999)
    shallow("s2-gpt-5-mini-phantom-repeat999-20260807-120000", True, 999)
    shallow("s2-gpt-5-mini-phantom-repeat1-20260807-110000", True, 1)
    shallow("s2-gpt-5-mini-20260807-130000", False, 3)

    found = reporter.find_arms(tmp_path)
    assert [run_dir.name for run_dir in found] == [
        "s2-gpt-5-mini-phantom-repeat999-20260807-120000",
        "s2-gpt-5-mini-phantom-repeat1-20260807-110000",
    ]


def test_what_the_table_refuses(arms: dict[str, Path], tmp_path: Path) -> None:
    """Refusals rather than blends, all four: a non-phantom run, two arms
    on one limit, two models in one table, and artifacts that disagree
    with their own report."""
    plain = tmp_path / "s2-gpt-5-mini-20260807-120000"
    plain.mkdir()
    (plain / "run.config.yaml").write_text(
        yaml.safe_dump({"system": "s2", "model_label": "gpt-5-mini", "phantom_failure": False})
    )
    with pytest.raises(SystemExit, match="not a phantom-failure run"):
        reporter.load_arm(plain)

    with pytest.raises(SystemExit, match="share a repeat limit"):
        reporter.build_summary([arms["off"], arms["off"]])

    other_model = tmp_path / "s2-Kimi-K2.6-phantom-repeat1-20260807-120000"
    shutil.copytree(arms["strict"], other_model)
    config = yaml.safe_load((other_model / "run.config.yaml").read_text())
    config["model_label"] = "Kimi-K2.6"
    (other_model / "run.config.yaml").write_text(yaml.safe_dump(config))
    with pytest.raises(SystemExit, match="refusing to mix"):
        reporter.build_summary([arms["off"], other_model])

    lying_report = tmp_path / "s2-DeepSeek-V4-Flash-phantom-repeat999-20260807-130000"
    shutil.copytree(arms["off"], lying_report)
    report = json.loads((lying_report / "report.json").read_text())
    report["phantom_failures"] = 5
    (lying_report / "report.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit, match="disagree"):
        reporter.load_arm(lying_report)

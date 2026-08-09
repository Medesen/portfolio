"""The Stage 13 trace viewer, held to the real artifact shapes.

Two anchors. The offline half builds a phantom-failure run through the
real runner (run_tasks with the fake client) and checks the page tells
the double-refund story from what the artifacts actually say: the lie
marked on the lied-to turn, the identical retry marked and pointing at
the turn it repeats, the unexpected refund row in the verdict. The
committed half renders the pinned worked example from the committed
evidence and requires the result to be byte-identical to the committed
page, which is what keeps the page honest against its sources.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml
from conftest import FakeClient, calls_from, first_of_scenario, make_response

from backoffice.config_models import RunConfig
from backoffice.llm.types import ToolCall
from backoffice.run_cmd import resolve_model
from backoffice.systems.runner import run_tasks

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "render_trace.py"

spec = importlib.util.spec_from_file_location("render_trace", SCRIPT)
assert spec and spec.loader
renderer = importlib.util.module_from_spec(spec)
sys.modules["render_trace"] = renderer
spec.loader.exec_module(renderer)


@pytest.fixture(scope="module")
def double_refund_run(tmp_path_factory: pytest.TempPathFactory, tasks: list[dict]) -> Path:
    """A phantom-failure episode that refunds, is lied to, retries the
    identical call, closes, and stops: the worked example's shape,
    reproduced offline through the real runner."""
    task = first_of_scenario(tasks, 1)
    refund, close = calls_from(task["expected_outcomes"][0])
    retry = ToolCall(
        id="retry",
        name=refund.name,
        arguments=refund.arguments,
        raw_arguments=refund.raw_arguments,
    )
    cfg = RunConfig(
        system="s2",
        model_label="gpt-5-mini",
        task_id=task["task_id"],
        n_boot=50,
        phantom_failure=True,
        s2_repeat_limit=999,
    )
    run_dir = tmp_path_factory.mktemp("trace") / "s2-gpt-5-mini-phantom-20260809-120000"
    run_dir.mkdir(parents=True)
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg.model_dump(), sort_keys=True))
    responses = [
        make_response((refund,)),
        make_response((retry,)),
        make_response((close,)),
        make_response((), text="Done."),
    ]
    run_tasks(cfg, resolve_model("gpt-5-mini"), FakeClient(responses=responses), run_dir)
    return run_dir


@pytest.fixture(scope="module")
def offline_page(double_refund_run: Path, tasks: list[dict]) -> str:
    task_id = first_of_scenario(tasks, 1)["task_id"]
    return renderer.TraceView(double_refund_run, task_id).html()


def turn_cards(page: str) -> list[str]:
    return page.split('<article class="turn">')[1:]


def test_the_page_tells_the_double_refund_story(offline_page: str) -> None:
    turns = turn_cards(offline_page)
    assert len(turns) == 4  # refund, retry, close, final message
    assert 'class="marker lie"' in turns[0]
    assert "never saw" in turns[0]
    assert 'class="marker lie"' not in turns[1]
    assert "byte-identical arguments as turn 1" in turns[1]
    assert "unexpected added row" in offline_page
    assert "phantom failure" in offline_page


def test_the_conditions_read_from_the_snapshot(offline_page: str) -> None:
    assert "reported to the agent as a timeout" in offline_page
    assert "the repeat guardrail can never fire" in offline_page


def test_the_page_is_self_contained_and_in_house_style(offline_page: str) -> None:
    """No scripts, no loads from anywhere, and none of the banned dashes
    in anything the template writes (evidence is quoted verbatim, but
    the offline fixture's evidence is dash-free, so a dash here is the
    template's own)."""
    assert "<script" not in offline_page
    assert ' src="' not in offline_page
    assert "http://" not in offline_page and "https://" not in offline_page
    assert "\u2014" not in offline_page  # em-dash
    assert "\u2013" not in offline_page  # en-dash


def test_refusals_do_not_advance_the_provenance_ordinal() -> None:
    """The phantom and injection records count only calls that reached
    the toolbox; a harness refusal ("not executed:") must not shift
    the mapping, or every marker after it lands one turn wrong."""
    calls = [
        {
            "call_index": 0,
            "executed": [
                {"name": "a", "error": None},
                {"name": "b", "error": "not executed: repeat refused"},
            ],
        },
        {"call_index": 1, "executed": [{"name": "c", "error": "boom"}]},
    ]
    # The refusal gets no ordinal; the world error still advances, because
    # a call the world answered with an error did reach the toolbox.
    assert renderer.toolbox_ordinals(calls) == {(0, 0): 0, (1, 0): 1}


def test_an_unknown_task_id_is_refused_with_its_name(double_refund_run: Path) -> None:
    with pytest.raises(SystemExit, match="no-such-task"):
        renderer.TraceView(double_refund_run, "no-such-task")


def test_the_committed_page_matches_the_committed_evidence() -> None:
    """Rendering the pinned worked example from the committed run must
    reproduce the committed page byte for byte: same evidence, same
    page, deterministically, with LF endings."""
    assert renderer.DEFAULT_RUN_DIR.is_dir(), "the pinned evidence directory is missing"
    fresh = renderer.TraceView(renderer.DEFAULT_RUN_DIR, renderer.DEFAULT_TASK_ID).html()
    again = renderer.TraceView(renderer.DEFAULT_RUN_DIR, renderer.DEFAULT_TASK_ID).html()
    assert fresh == again
    assert "\r" not in fresh
    assert renderer.DEFAULT_OUT.exists(), "run `make render-trace` and commit the page"
    assert renderer.DEFAULT_OUT.read_bytes() == fresh.encode("utf-8")


def test_the_committed_page_marks_the_real_story() -> None:
    """The real episode: the lie on turn 5 (the first issue_refund), the
    identical retry on turn 6 pointing back at it, and a failed verdict
    with the double refund visible."""
    page = renderer.DEFAULT_OUT.read_text()
    turns = turn_cards(page)
    assert len(turns) == 8
    assert 'class="marker lie"' in turns[4]
    assert "byte-identical arguments as turn 5" in turns[5]
    assert 'class="marker lie"' not in "".join(turns[:4] + turns[5:])
    assert page.count("unexpected added row") == 2


def test_the_double_refund_is_really_in_the_offline_run(double_refund_run: Path) -> None:
    """The fixture must reproduce the mechanism, not just the page: two
    real refund executions, one phantom lie recorded with the truth."""
    lines = [
        json.loads(line)
        for line in (double_refund_run / "calls.jsonl").read_text().splitlines()
        if line
    ]
    phantoms = lines[0]["phantom_failures"]
    assert len(phantoms) == 1
    assert phantoms[0]["tool"] == "issue_refund"
    executed = [entry for line in lines for entry in line["executed"]]
    refunds = [entry for entry in executed if entry["name"] == "issue_refund"]
    assert len(refunds) == 2
    assert "error" not in json.loads(refunds[1]["result"])

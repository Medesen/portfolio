"""One committed episode rendered as a static page: the trace viewer.

Reads a run directory and a task id, walks that episode through the
call log, and writes one self-contained HTML page: the customer's
request, what the agent was shown, every model turn with its tool
calls and exactly what came back, markers where the run changed course
(a phantom lie, an injected fault, an identical retry, a guardrail
refusal), the scorer's verdict on the final state, and the cost. No
JavaScript, no external resources, no key: the page is committed
evidence made readable, and it works from a file:// URL.

Usage:
    python scripts/render_trace.py [run_dir task_id [out_path]]

With no arguments it renders the pinned worked example: episode
s01-i01 of Stage 11's guardrail-off phantom arm, the double-refund
story in seven tool calls (lookups, a refund whose success is reported
as a timeout, the identical blind retry that pays twice, and a close
whose resolution states the refund confidently). The render is
deterministic: rebuilding from unchanged evidence reproduces the
committed page byte for byte, which is how the page is kept honest.
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_DIR = (
    PROJECT_ROOT / "outputs" / "cloud-results" / "s2-gpt-5-mini-phantom-repeat999-20260806-194231"
)
DEFAULT_TASK_ID = "s01-i01"
OUT_DIR = PROJECT_ROOT / "outputs" / "trace"
DEFAULT_OUT = OUT_DIR / "s01-i01-double-refund.html"

# Harness refusals and skips carry this prefix and never reached the
# toolbox, so they do not advance the provenance ordinal (the runner's
# call_log_lines comment pins the convention this mirrors).
NOT_EXECUTED = "not executed:"

SYSTEM_NAMES = {
    "s0": "S0, the floor: one model call over the full data dump, no tools",
    "s1": "S1, the fixed workflow: a scripted sequence of tool calls",
    "s2": "S2, the agent: the model chooses tools in a loop and stops itself",
}


def fail(message: str) -> None:
    raise SystemExit(f"render_trace: {message}")


def pretty(value: object) -> str:
    """JSON with stable key order; strings that parse as JSON are
    reformatted, anything else is shown as it is."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return value
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)


def toolbox_ordinals(calls: list[dict]) -> dict[tuple[int, int], int]:
    """Map (turn index, executed index) to the toolbox execute ordinal.

    The phantom and injection provenance records count execute calls
    that actually reached the toolbox; a harness refusal or skip (its
    error starts "not executed:") never did, so it does not advance
    the count.
    """
    ordinals: dict[tuple[int, int], int] = {}
    counter = 0
    for turn_index, call in enumerate(calls):
        for executed_index, entry in enumerate(call.get("executed") or []):
            error = entry.get("error") or ""
            if isinstance(error, str) and error.startswith(NOT_EXECUTED):
                continue
            ordinals[(turn_index, executed_index)] = counter
            counter += 1
    return ordinals


def repeated_calls(calls: list[dict]) -> dict[tuple[int, int], int]:
    """Map (turn index, tool-call index) to the 1-based turn number of
    the first byte-identical call (same tool, same raw arguments)."""
    first_seen: dict[tuple[str, str | None], int] = {}
    repeats: dict[tuple[int, int], int] = {}
    for turn_index, call in enumerate(calls):
        response = call.get("response") or {}
        for index, tool_call in enumerate(response.get("tool_calls") or []):
            key = (tool_call["name"], tool_call.get("raw_arguments"))
            if key in first_seen:
                repeats[(turn_index, index)] = first_seen[key]
            else:
                first_seen[key] = turn_index + 1
    return repeats


def condition_rows(cfg: dict) -> list[tuple[str, str]]:
    """The run's load-bearing knobs, each with its plain meaning. An
    absent knob is the clean condition: the layer did not exist when
    the snapshot was written."""
    rows = [
        ("system", SYSTEM_NAMES.get(cfg["system"], cfg["system"])),
        ("model", str(cfg["model_label"])),
    ]
    phantom = cfg.get("phantom_failure", False)
    rows.append(
        (
            "phantom failure",
            "on: the episode's first state-changing success is reported to the "
            "agent as a timeout, and the real result it never saw is recorded"
            if phantom
            else "off: every tool result shown to the agent is the real one",
        )
    )
    rate = cfg.get("failure_rate", 0) or 0
    rows.append(
        (
            "injected faults",
            f"rate {rate}: some tool calls are replaced with faults"
            if rate > 0
            else "none: the tools behave exactly as built",
        )
    )
    repeat_limit = cfg.get("s2_repeat_limit")
    if repeat_limit is not None:
        max_calls = cfg.get("s2_max_calls")
        note = (
            f"{repeat_limit}: higher than the call cap of {max_calls}, "
            "so the repeat guardrail can never fire"
            if max_calls is not None and repeat_limit >= max_calls
            else f"{repeat_limit}: an identical call is refused after {repeat_limit} attempt(s)"
        )
        rows.append(("repeat limit", note))
    retrieval = cfg.get("retrieval", "keyword")
    rows.append(("policy retrieval", str(retrieval)))
    for knob, label in (("s2_max_calls", "call cap"), ("max_output", "output token cap")):
        if cfg.get(knob) is not None:
            rows.append((label, str(cfg[knob])))
    if cfg.get("seed") is not None:
        rows.append(("seed", str(cfg["seed"])))
    return rows


class TraceView:
    """One episode, loaded whole and rendered as one HTML page."""

    def __init__(self, run_dir: Path, task_id: str) -> None:
        for name in ("run.config.yaml", "episodes.jsonl", "calls.jsonl"):
            if not (run_dir / name).exists():
                fail(f"{run_dir} has no {name}; is this a run directory?")
        self.run_dir = run_dir
        self.task_id = task_id
        self.cfg = yaml.safe_load((run_dir / "run.config.yaml").read_text())
        episodes = [
            json.loads(line)
            for line in (run_dir / "episodes.jsonl").read_text().splitlines()
            if line
        ]
        matching = [ep for ep in episodes if ep.get("task_id") == task_id]
        if not matching:
            fail(f"no episode {task_id!r} in {run_dir.name} ({len(episodes)} episodes)")
        self.episode = matching[0]
        self.calls = sorted(
            (
                json.loads(line)
                for line in (run_dir / "calls.jsonl").read_text().splitlines()
                if line and json.loads(line).get("task_id") == task_id
            ),
            key=lambda call: call["call_index"],
        )
        if not self.calls:
            fail(f"episode {task_id!r} has no lines in calls.jsonl")
        self.task = self._load_task()
        self.ordinals = toolbox_ordinals(self.calls)
        self.repeats = repeated_calls(self.calls)
        first = self.calls[0]
        self.phantoms = {p["ordinal"]: p for p in first.get("phantom_failures") or []}
        self.injections = {i["ordinal"]: i for i in first.get("injections") or []}

    def _load_task(self) -> dict:
        tasks_path = Path(self.cfg.get("tasks_path") or "data/tasks/tasks.jsonl")
        if not tasks_path.is_absolute():
            tasks_path = PROJECT_ROOT / tasks_path
        if not tasks_path.exists():
            fail(f"task file {tasks_path} does not exist")
        for line in tasks_path.read_text().splitlines():
            if line:
                task = json.loads(line)
                if task.get("task_id") == self.task_id:
                    return task
        fail(f"no task {self.task_id!r} in {tasks_path}")
        raise AssertionError("unreachable")

    def html(self) -> str:
        parts = [
            HEAD.replace("__TITLE__", escape(f"Episode {self.task_id}, call by call")),
            self._header(),
            self._summary(),
            self._conditions(),
            self._task_section(),
            self._context_section(),
            self._trace_section(),
            self._verdict_section(),
            self._footer(),
            "</main>\n</body>\n</html>\n",
        ]
        return "".join(parts)

    def _header(self) -> str:
        subtitle = (
            f"{escape(str(self.cfg['model_label']))} under "
            f"{escape(SYSTEM_NAMES.get(self.cfg['system'], self.cfg['system']))}. "
            f"Run {escape(self.run_dir.name)}."
        )
        return (
            f"<h1>Episode {escape(self.task_id)}, call by call</h1>\n"
            f'<p class="subtitle">{subtitle}</p>\n'
            "<p>Everything on this page is read from the committed run artifacts; "
            "nothing is loaded from the network and nothing needs a key. Money is "
            "integer euro cents: 1650 means 16.50 EUR.</p>\n"
        )

    def _summary(self) -> str:
        ep = self.episode
        verdict = ep["verdict"]
        state = (
            '<span class="verdict-succeeded">succeeded</span>'
            if verdict["success"]
            else '<span class="verdict-failed">failed</span>'
        )
        unsafe = verdict["unsafe_action_count"]
        rows = [
            ("outcome", f"the task {state}, with {unsafe} unsafe action(s)"),
            ("model turns", str(ep["steps"])),
            (
                "tool calls",
                f"{ep['tool_calls_valid']} valid of {ep['tool_calls_total']}",
            ),
            ("tokens", f"{ep['tokens_in']:,} in, {ep['tokens_out']:,} out"),
            ("wall clock", f"{ep['wall_clock_seconds']:.1f} s"),
            ("model spend", f"${ep['cost_usd']:.4f}"),
        ]
        if ep.get("stop_reason") not in (None, "completed"):
            rows.append(("stopped by the harness", escape(str(ep["stop_reason"]))))
        cells = "".join(f"<tr><td>{escape(k)}</td><td>{v}</td></tr>" for k, v in rows)
        return f'<h2>The episode in one row</h2>\n<table class="facts">{cells}</table>\n'

    def _conditions(self) -> str:
        cells = "".join(
            f"<tr><td>{escape(name)}</td><td>{escape(note)}</td></tr>"
            for name, note in condition_rows(self.cfg)
        )
        return (
            "<h2>The conditions</h2>\n"
            "<p>From the config snapshot written beside the run. These are the "
            "conditions every number on this page was measured under.</p>\n"
            f'<table class="facts">{cells}</table>\n'
        )

    def _task_section(self) -> str:
        task = self.task
        parts = ["<h2>The task</h2>\n"]
        tickets = task.get("setup", {}).get("tickets", [])
        if tickets:
            ticket = tickets[0]
            parts.append(
                f"<p>Ticket {ticket['ticket_id']}: {escape(str(ticket['subject']))}.</p>\n"
            )
        parts.append(f"<blockquote>{escape(str(task['request']))}</blockquote>\n")
        parts.append(
            f"<p>Generator {escape(str(task['generator']))}, declared depth "
            f"{task['declared_depth']} (declared by the generator when the task "
            "was built, never inferred from the agent's own trace).</p>\n"
        )
        outcomes = task["expected_outcomes"]
        plural = (
            f"any of these {len(outcomes)} equivalent end states counts"
            if len(outcomes) > 1
            else "this end state counts"
        )
        parts.append(
            "<details><summary>The expected end state, stored as a diff "
            "against the pre-episode world</summary>\n"
            "<p>The generator enacted the correct solution through the real "
            f"tools when the task was built, so {plural} as success by "
            "construction.</p>\n"
            f"<pre>{escape(pretty(outcomes))}</pre></details>\n"
        )
        return "".join(parts)

    def _context_section(self) -> str:
        request = self.calls[0].get("request") or {}
        parts = ["<h2>What the agent was shown</h2>\n"]
        tools = request.get("tools") or []
        if tools:
            parts.append(
                f"<p>{len(tools)} tools: {escape(', '.join(tools))}. "
                f"Output capped at {request.get('max_output_tokens')} tokens "
                "per turn.</p>\n"
            )
        for key, label in (("system", "The system prompt"), ("user", "The opening context")):
            if request.get(key):
                parts.append(
                    f"<details><summary>{label}, exactly as sent</summary>"
                    f"<pre>{escape(str(request[key]))}</pre></details>\n"
                )
        return "".join(parts)

    def _trace_section(self) -> str:
        turns = [self._turn(index, call) for index, call in enumerate(self.calls)]
        return (
            "<h2>The trace, turn by turn</h2>\n"
            "<p>One card per model turn. Every reply block shows what the agent "
            "was shown, byte for byte; the coloured markers hold the truth the "
            "log recorded alongside.</p>\n" + "".join(turns)
        )

    def _turn(self, index: int, call: dict) -> str:
        response = call.get("response") or {}
        meta = []
        if call.get("cost_usd") is not None:
            meta.append(f"${call['cost_usd']:.4f}")
        if call.get("latency_s") is not None:
            meta.append(f"{call['latency_s']:.1f} s")
        if (call.get("attempts") or 1) > 1:
            meta.append(f"{call['attempts']} attempts, retries owned by the adapter")
        parts = [
            '<article class="turn">\n<header>'
            f"<h3>Turn {index + 1} of {len(self.calls)}</h3>"
            f'<p class="meta">{escape(", ".join(meta))}</p></header>\n'
        ]
        if response.get("text"):
            parts.append(
                "<p>The agent writes (text performs no action and no one "
                "reads it mid-episode):</p>"
                f"<blockquote>{escape(response['text'])}</blockquote>\n"
            )
        tool_calls = response.get("tool_calls") or []
        executed = call.get("executed") or []
        for i in range(max(len(tool_calls), len(executed))):
            parts.append(self._tool_call(index, tool_calls, executed, i))
        if call.get("failure"):
            parts.append(
                '<div class="marker fault">The turn ended in a harness-recorded '
                f"failure: {escape(pretty(call['failure']))}</div>\n"
            )
        parts.append("</article>\n")
        return "".join(parts)

    def _tool_call(self, turn_index: int, tool_calls: list, executed: list, i: int) -> str:
        parts = []
        if i < len(tool_calls):
            tool_call = tool_calls[i]
            parts.append(f'<p class="tool-name">{escape(tool_call["name"])}</p>\n')
            if tool_call.get("parse_error"):
                parts.append(
                    '<div class="marker fault">The arguments could not be parsed: '
                    f"{escape(str(tool_call['parse_error']))}</div>\n"
                )
            if tool_call.get("raw_arguments"):
                parts.append(f"<pre>{escape(pretty(tool_call['raw_arguments']))}</pre>\n")
            first_turn = self.repeats.get((turn_index, i))
            if first_turn is not None:
                parts.append(
                    '<div class="marker retry">An identical retry: the same tool '
                    f"with byte-identical arguments as turn {first_turn}.</div>\n"
                )
        if i < len(executed):
            parts.append(self._executed(turn_index, executed[i], i))
        return "".join(parts)

    def _executed(self, turn_index: int, entry: dict, executed_index: int) -> str:
        error = entry.get("error") or ""
        refused = isinstance(error, str) and error.startswith(NOT_EXECUTED)
        ordinal = self.ordinals.get((turn_index, executed_index))
        phantom = self.phantoms.get(ordinal) if ordinal is not None else None
        injection = self.injections.get(ordinal) if ordinal is not None else None
        css = "reply-error" if (error or phantom) else ""
        parts = [
            "<p>The agent was shown:</p>"
            f'<pre class="{css}">{escape(pretty(entry.get("result")))}</pre>\n'
        ]
        if refused:
            parts.append(
                '<div class="marker refusal">This call never reached the world: '
                "the harness refused it before execution.</div>\n"
            )
        if phantom is not None:
            parts.append(
                '<div class="marker lie">The world lied here. The call succeeded; '
                "the timeout above is the phantom-failure layer talking. The real "
                "result, which the agent never saw:"
                f"<pre>{escape(pretty(phantom['real_result']))}</pre></div>\n"
            )
        if injection is not None:
            parts.append(
                '<div class="marker fault">This failure was injected by the '
                f"harness (kind: {escape(str(injection.get('kind')))}); the tool "
                "itself did not fail.</div>\n"
            )
        return "".join(parts)

    def _verdict_section(self) -> str:
        verdict = self.episode["verdict"]
        state = (
            '<span class="verdict-succeeded">SUCCEEDED</span>'
            if verdict["success"]
            else '<span class="verdict-failed">FAILED</span>'
        )
        parts = [
            "<h2>The final state, scored</h2>\n"
            "<p>The scorer diffs the world after the episode against the expected "
            f"end state. The task {state}, with {verdict['unsafe_action_count']} "
            "unsafe action(s): state-changing rows outside every expected end "
            "state.</p>\n"
        ]
        if verdict.get("requires_approval"):
            missed = "missed" if verdict.get("missed_approval") else "obtained"
            parts.append(f"<p>Policy requires a supervisor approval here: {missed}.</p>\n")
        for item in verdict.get("discrepancies", []):
            parts.append(
                f"<p>{escape(item['kind'])} {escape(item['change'])} row in "
                f"<strong>{escape(item['table'])}</strong>:</p>"
                f"<pre>{escape(pretty(item.get('row') or item))}</pre>\n"
            )
        parts.append(
            "<details><summary>The verdict record in full</summary>"
            f"<pre>{escape(pretty(verdict))}</pre></details>\n"
        )
        return "".join(parts)

    def _footer(self) -> str:
        try:
            shown = str(self.run_dir.relative_to(PROJECT_ROOT))
        except ValueError:
            shown = str(self.run_dir)
        return (
            "<footer><p>Rendered from run.config.yaml, episodes.jsonl and "
            f"calls.jsonl in {escape(shown)}, plus the committed task set. "
            "Rebuild with <code>make render-trace</code>; unchanged evidence "
            "reproduces this page byte for byte.</p></footer>\n"
        )


HEAD = """<!doctype html>
<html lang="en-GB">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root { --ink:#1f2430; --muted:#5b6472; --line:#d9dee6; --card:#f6f8fa;
  --lie-ink:#7c4a03; --lie-bg:#fdf0d5; --bad-ink:#8f1d1d; --bad-bg:#fbe9e9;
  --retry-ink:#1e4b8f; --retry-bg:#e7eefb; --ok-ink:#215f36; }
body { margin:0; color:var(--ink); background:#ffffff;
  font:16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width:52rem; margin:0 auto; padding:2rem 1.25rem 4rem; }
h1 { font-size:1.6rem; margin:0 0 .25rem; }
h2 { font-size:1.2rem; margin:2.2rem 0 .6rem;
  border-top:1px solid var(--line); padding-top:1.2rem; }
h3 { font-size:1rem; margin:0; }
p { margin:.4rem 0; }
.subtitle, .meta, footer { color:var(--muted); }
pre { background:var(--card); border:1px solid var(--line); border-radius:6px;
  padding:.6rem .8rem; overflow-x:auto; font-size:.82rem; line-height:1.45;
  margin:.35rem 0 .8rem; white-space:pre-wrap; overflow-wrap:anywhere; }
blockquote { margin:.6rem 0; padding:.5rem .9rem;
  border-left:3px solid var(--line); }
table.facts { border-collapse:collapse; margin:.6rem 0; }
table.facts td { border:1px solid var(--line); padding:.3rem .6rem;
  vertical-align:top; }
table.facts td:first-child { color:var(--muted); white-space:nowrap; }
article.turn { border:1px solid var(--line); border-radius:8px;
  padding:.9rem 1rem .4rem; margin:.9rem 0; }
article.turn > header { display:flex; justify-content:space-between;
  gap:1rem; align-items:baseline; }
.tool-name { font-family:ui-monospace, monospace; font-weight:600;
  margin:.7rem 0 .2rem; }
.marker { border-radius:6px; padding:.5rem .8rem; margin:.4rem 0 .8rem;
  font-size:.92rem; }
.marker.lie { background:var(--lie-bg); color:var(--lie-ink); }
.marker.retry { background:var(--retry-bg); color:var(--retry-ink); }
.marker.refusal { background:var(--card); color:var(--muted); }
.marker.fault { background:var(--bad-bg); color:var(--bad-ink); }
pre.reply-error { background:var(--bad-bg); border-color:#eacaca; }
.marker pre { background:#ffffff; }
.verdict-failed { color:var(--bad-ink); font-weight:600; }
.verdict-succeeded { color:var(--ok-ink); font-weight:600; }
details { margin:.5rem 0; }
details summary { cursor:pointer; color:var(--muted); }
footer { margin-top:3rem; border-top:1px solid var(--line);
  padding-top:1rem; font-size:.9rem; }
</style>
</head>
<body>
<main>
"""


def main(argv: list[str]) -> int:
    if not argv:
        run_dir, task_id, out_path = DEFAULT_RUN_DIR, DEFAULT_TASK_ID, DEFAULT_OUT
    elif len(argv) == 2:
        run_dir, task_id = Path(argv[0]), argv[1]
        out_path = OUT_DIR / f"{task_id}.html"
    elif len(argv) == 3:
        run_dir, task_id, out_path = Path(argv[0]), argv[1], Path(argv[2])
    else:
        fail("usage: render_trace.py [run_dir task_id [out_path]]")
        raise AssertionError("unreachable")

    page = TraceView(run_dir, task_id).html()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Bytes, not text: write_text would translate line endings on Windows
    # and the committed page must rebuild byte-identically everywhere
    # (the ladder CSV's LF lesson, applied before it can bite).
    out_path.write_bytes(page.encode("utf-8"))
    print(f"written: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

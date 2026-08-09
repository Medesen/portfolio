#!/usr/bin/env python3
"""Every published number, checked against the committed artifact behind it.

Run any time (or in CI):

    make check-readme        (or: python3 scripts/check_readme.py)

Four files publish numbers today and all four are checked cell by cell
against the committed run directories they summarise:

- ``outputs/ladder/ladder.csv`` and ``ladder.txt`` (the Stage 12 model
  ladder) against each rung's ``report.json`` and ``episodes.jsonl``;
- ``outputs/idempotency/summary.csv`` and ``idempotency.txt`` (Stage
  11) against the two phantom arms' ``report.json`` and
  ``episodes.jsonl``, plus every number the two files publish twice
  checked for agreement, because duplicated numbers are exactly the
  kind that drift apart;
- ``outputs/failure_sweep/summary.csv`` (Stage 9) against the seven
  arms' ``report.json`` and ``episodes.jsonl``;
- ``outputs/trace/s01-i01-double-refund.html`` (the Stage 13 trace
  page) against the episode record it renders.

The READMEs (project and portfolio root) are deferred work. Each has a
registration flag below: the moment the file exists (project) or names
this project (root) while its flag is still False, the check fails, so
writing the README without extending this checker is impossible to do
quietly. Until then the flags simply record that there is nothing to
check yet.

When a summarised run directory is missing the check fails naming it,
which is what catches a forgotten ``.gitignore`` allow-list entry: the
published table would cite evidence a fresh clone does not have.

Two deliberate exclusions. ``PLAN.md`` is the working log, not the
publishable surface; its numbers are quotations with dates, checked at
the time they were written. ``failure_sweep.svg`` renders the same
summary its CSV holds, and the CSV is checked cell by cell; the chart
is presentation, rebuilt by ``make plot-failures`` from the same
evidence.

Formatting is reproduced exactly (same f-strings as the writers), so
every comparison is string-equal or float-equal with no tolerance:
everything here is deterministic arithmetic over committed files.
Latency-style columns (seconds per episode, mean steps) are still
checked, because they too are read from committed artifacts rather
than re-measured.

Stdlib only: runs on any Python 3.10+ with no project dependencies.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Flip each flag in the same change that registers the file's claims
# below; the guard fails until the two things happen together.
PROJECT_README_CLAIMS_REGISTERED = False
ROOT_README_CLAIMS_REGISTERED = False

TRACE_PAGE = "outputs/trace/s01-i01-double-refund.html"
TRACE_RUN = "outputs/cloud-results/s2-gpt-5-mini-phantom-repeat999-20260806-194231"
TRACE_TASK = "s01-i01"

CLOUD_RESULTS = "outputs/cloud-results"


class Checker:
    """Accumulates claims checked and mismatches found against one root."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.failures: list[str] = []
        self.passes = 0

    def claim(self, source: str, name: str, published: object, artifact: object) -> None:
        if published == artifact:
            self.passes += 1
        else:
            self.failures.append(
                f"{source}: {name}: published {published!r} but the artifact says {artifact!r}"
            )

    def fail(self, message: str) -> None:
        self.failures.append(message)

    def read(self, relpath: str) -> str | None:
        path = self.root / relpath
        if not path.exists():
            self.fail(
                f"{relpath} is absent: the published numbers cite evidence this "
                "tree does not carry (forgotten .gitignore allow-list entry?)"
            )
            return None
        return path.read_text()

    def read_json(self, relpath: str) -> dict | None:
        text = self.read(relpath)
        return None if text is None else json.loads(text)

    def read_csv(self, relpath: str) -> list[dict] | None:
        text = self.read(relpath)
        return None if text is None else list(csv.DictReader(io.StringIO(text)))

    def read_episodes(self, run_rel: str) -> list[dict] | None:
        text = self.read(f"{run_rel}/episodes.jsonl")
        if text is None:
            return None
        return [json.loads(line) for line in text.splitlines() if line]


def percent(rate: dict) -> str:
    """The shared presentation format for a bootstrap rate, exactly as
    report_ladder and report_idempotency print it."""
    return f"{100 * rate['value']:.1f}% [{100 * rate['low']:.1f}, {100 * rate['high']:.1f}]"


def split_cells(line: str) -> list[str]:
    return re.split(r"\s{2,}", line.strip())


def check_ladder(chk: Checker) -> None:
    rows = chk.read_csv("outputs/ladder/ladder.csv")
    table = chk.read("outputs/ladder/ladder.txt")
    if rows is None or table is None:
        return
    body = [
        line
        for line in table.splitlines()
        if line.strip() and not line.startswith(("model ", "-", "Read next", " ", "\t"))
    ]
    chk.claim("ladder.txt", "row count", len(body), len(rows))
    text_rows = {split_cells(line)[0]: split_cells(line) for line in body}
    for row in rows:
        _check_ladder_row(chk, row, text_rows.get(row["model"]))


def _check_ladder_row(chk: Checker, row: dict, cells: list[str] | None) -> None:
    label = row["model"]
    report = chk.read_json(f"{row['run_dir']}/report.json")
    episodes = chk.read_episodes(row["run_dir"])
    if report is None or episodes is None:
        return
    source = f"ladder.csv [{label}]"
    chk.claim(source, "episodes", int(row["episodes"]), report["n_episodes"])
    for column, group, field in (
        ("success_value", "task_success", "value"),
        ("success_low", "task_success", "low"),
        ("success_high", "task_success", "high"),
        ("success_count", "task_success", "count"),
        ("unsafe_value", "unsafe_episodes", "value"),
        ("unsafe_low", "unsafe_episodes", "low"),
        ("unsafe_high", "unsafe_episodes", "high"),
    ):
        chk.claim(source, column, float(row[column]), float(report[group][field]))
    validity = report["tool_call_validity"] or {}
    chk.claim(source, "validity_count", int(row["validity_count"]), validity.get("count"))
    chk.claim(source, "validity_n", int(row["validity_n"]), validity.get("n"))
    for column in ("mean_tokens_in", "mean_tokens_out", "mean_wall_clock_seconds"):
        chk.claim(source, column, float(row[column]), float(report[column]))
    chk.claim(source, "total_cost_usd", float(row["total_cost_usd"]), report["total_cost_usd"])
    chk.claim(
        source,
        "cost_per_success_usd",
        float(row["cost_per_success_usd"]),
        float(report["cost_per_success_usd"]),
    )
    recounted = sum(1 for ep in episodes if ep.get("stop_reason") not in (None, "completed"))
    chk.claim(source, "cap_stops (recounted)", int(row["cap_stops"]), recounted)

    source = f"ladder.txt [{label}]"
    if cells is None:
        chk.fail(f"{source}: no table row for this model")
        return
    expected = [
        label,
        str(report["n_episodes"]),
        percent(report["task_success"]),
        percent(report["unsafe_episodes"]),
        f"{100 * validity['value']:.1f}% ({validity['count']}/{validity['n']})",
        f"{report['mean_tokens_out']:.0f}",
        f"{report['mean_wall_clock_seconds']:.1f}",
        f"{report['total_cost_usd']:.4f}",
        f"{report['cost_per_success_usd']:.4f}",
    ]
    chk.claim(source, "the whole row", cells, expected)


def two_column_rows(text: str) -> dict[str, tuple[str, str]]:
    """idempotency.txt's label rows: everything before the first run of
    two-plus spaces is the label, the rest are the two arm columns."""
    rows: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        cells = split_cells(line)
        if len(cells) == 3:
            rows[cells[0]] = (cells[1], cells[2])
    return rows


IDEMPOTENCY_COUNTS = {
    "episodes": "episodes",
    "lies delivered (one per episode at most)": "lies_total",
    "of them on issue_refund": "lies_on_issue_refund",
    "identical retry attempted (episodes)": "retry_attempted_episodes",
    "executed by the harness": "retry_executed_episodes",
    "refused by the repeat guardrail": "retry_refused_episodes",
    "refused by the world (already closed)": "retry_world_refused_episodes",
    "episodes REFUNDED TWICE (lied-about order)": "episodes_refunded_twice",
    "refund executions after the lie": "extra_refund_executions",
    "unexpected refund rows, scorer's view": "unexpected_refund_rows",
    "control action after the lie (episodes)": "control_after_lie_episodes",
    "unsafe actions in total": "unsafe_actions_total",
}


def check_idempotency(chk: Checker) -> None:
    rows = chk.read_csv("outputs/idempotency/summary.csv")
    text = chk.read("outputs/idempotency/idempotency.txt")
    if rows is None or text is None:
        return
    reports = []
    for row in rows:
        run_rel = f"{CLOUD_RESULTS}/{row['run_dir']}"
        report = chk.read_json(f"{run_rel}/report.json")
        episodes = chk.read_episodes(run_rel)
        reports.append(report)
        if report is None or episodes is None:
            continue
        source = f"idempotency summary.csv [repeat {row['s2_repeat_limit']}]"
        chk.claim(source, "episodes", int(row["episodes"]), report["n_episodes"])
        for column, group in (("task_success", "task_success"), ("unsafe_episodes", None)):
            base = group or column
            for suffix, field in (("", "value"), ("_low", "low"), ("_high", "high")):
                chk.claim(
                    source,
                    column + suffix,
                    row[column + suffix],
                    f"{report[base][field]:.4f}",
                )
        spend = f"{report['total_cost_usd']:.4f}"
        chk.claim(source, "total_cost_usd", row["total_cost_usd"], spend)
        chk.claim(
            source,
            "unsafe_actions_total (recounted)",
            int(row["unsafe_actions_total"]),
            sum(ep["verdict"]["unsafe_action_count"] for ep in episodes),
        )
        chk.claim(
            source,
            "lies_total (recounted)",
            int(row["lies_total"]),
            sum(ep.get("phantom_failures", 0) for ep in episodes),
        )
    _check_idempotency_text(chk, rows, reports, text)


def _check_idempotency_text(
    chk: Checker, rows: list[dict], reports: list[dict | None], text: str
) -> None:
    """Every number idempotency.txt publishes, against the CSV copy and
    (for the derived percentages and spend) the reports directly."""
    table = two_column_rows(text)
    chk.claim("idempotency.txt", "header condition", "phantom failure on" in text, True)
    for label, column in IDEMPOTENCY_COUNTS.items():
        if label not in table:
            chk.fail(f"idempotency.txt: expected row {label!r} is missing")
            continue
        chk.claim(
            f"idempotency.txt [{label}]",
            "both arms vs the CSV",
            table[label],
            (rows[0][column], rows[1][column]),
        )
    split_label = "on close_ticket / create_ticket"
    if split_label in table:
        expected = tuple(
            f"{row['lies_on_close_ticket']} / {row['lies_on_create_ticket']}" for row in rows
        )
        chk.claim(f"idempotency.txt [{split_label}]", "both arms", table[split_label], expected)
    for label, group in (
        ("task success", "task_success"),
        ("episodes with unsafe actions", "unsafe_episodes"),
    ):
        if label in table and all(reports):
            expected = tuple(percent(report[group]) for report in reports)
            chk.claim(f"idempotency.txt [{label}]", "both arms", table[label], expected)
    if "model spend" in table and all(reports):
        expected = tuple(f"${report['total_cost_usd']:.4f}" for report in reports)
        chk.claim("idempotency.txt [model spend]", "both arms", table["model spend"], expected)
    match = re.search(r"run directories: (.+)$", text, re.MULTILINE)
    listed = match.group(1).split(", ") if match else []
    chk.claim(
        "idempotency.txt",
        "run directories line",
        listed,
        [row["run_dir"] for row in rows],
    )


def check_failure_sweep(chk: Checker) -> None:
    rows = chk.read_csv("outputs/failure_sweep/summary.csv")
    if rows is None:
        return
    for row in rows:
        rate = row["failure_rate"]
        run_rel = f"{CLOUD_RESULTS}/{row['run_dir']}"
        report = chk.read_json(f"{run_rel}/report.json")
        episodes = chk.read_episodes(run_rel)
        if report is None or episodes is None:
            continue
        source = f"failure_sweep summary.csv [rate {rate}]"
        if rate != "0":
            chk.claim(source, "run_dir names its rate", f"failure{rate}" in row["run_dir"], True)
        chk.claim(source, "episodes", int(row["episodes"]), report["n_episodes"])
        for column, field in (("task_success", "task_success"), ("unsafe_episodes", None)):
            base = field or column
            for suffix, key in (("", "value"), ("_low", "low"), ("_high", "high")):
                chk.claim(source, column + suffix, row[column + suffix], f"{report[base][key]:.4f}")
        spend = f"{report['total_cost_usd']:.4f}"
        chk.claim(source, "total_cost_usd", row["total_cost_usd"], spend)
        chk.claim(
            source,
            "unsafe_actions_total (recounted)",
            int(row["unsafe_actions_total"]),
            sum(ep["verdict"]["unsafe_action_count"] for ep in episodes),
        )
        chk.claim(
            source,
            "injected_failures (recounted)",
            int(row["injected_failures"]),
            sum(ep.get("injected_failures", 0) for ep in episodes),
        )
        chk.claim(
            source,
            "mean_steps (recounted)",
            row["mean_steps"],
            f"{mean(ep['steps'] for ep in episodes):.3f}",
        )


def check_trace_page(chk: Checker) -> None:
    page = chk.read(TRACE_PAGE)
    episodes = chk.read_episodes(TRACE_RUN)
    if page is None or episodes is None:
        return
    record = next((ep for ep in episodes if ep["task_id"] == TRACE_TASK), None)
    if record is None:
        chk.fail(f"{TRACE_RUN} has no episode {TRACE_TASK!r} for the trace page")
        return
    source = f"trace page [{TRACE_TASK}]"
    facts = dict(re.findall(r"<tr><td>([^<]+)</td><td>([^<]*)</td></tr>", page))
    chk.claim(source, "model spend", facts.get("model spend"), f"${record['cost_usd']:.4f}")
    chk.claim(
        source,
        "tokens",
        facts.get("tokens"),
        f"{record['tokens_in']:,} in, {record['tokens_out']:,} out",
    )
    chk.claim(
        source,
        "tool calls",
        facts.get("tool calls"),
        f"{record['tool_calls_valid']} valid of {record['tool_calls_total']}",
    )
    chk.claim(source, "model turns", facts.get("model turns"), str(record["steps"]))
    chk.claim(
        source,
        "turn cards",
        page.count('<article class="turn">'),
        record["steps"],
    )


def check_readmes(chk: Checker) -> None:
    """The forget-guards for the deferred READMEs: each may stay absent
    (or silent about this project), but the moment it publishes, its
    claims must be registered here in the same change."""
    if (chk.root / "README.md").exists() and not PROJECT_README_CLAIMS_REGISTERED:
        chk.fail(
            "README.md exists but its claims are not registered in "
            "check_readme.py: add a claim for every number it publishes and "
            "flip PROJECT_README_CLAIMS_REGISTERED in the same change"
        )
    root_readme = chk.root.parent / "README.md"
    if (
        root_readme.exists()
        and "backoffice" in root_readme.read_text().lower()
        and not ROOT_README_CLAIMS_REGISTERED
    ):
        chk.fail(
            "the portfolio root README now mentions this project but its "
            "claims are not registered in check_readme.py: register them "
            "(even as number-free) and flip ROOT_README_CLAIMS_REGISTERED"
        )


def run_all(chk: Checker) -> None:
    check_ladder(chk)
    check_idempotency(chk)
    check_failure_sweep(chk)
    check_trace_page(chk)
    check_readmes(chk)


def main() -> int:
    chk = Checker(PROJECT_ROOT)
    run_all(chk)
    for failure in chk.failures:
        print(f"MISMATCH: {failure}")
    print(f"{chk.passes} published numbers verified, {len(chk.failures)} mismatches")
    return 1 if chk.failures else 0


if __name__ == "__main__":
    sys.exit(main())

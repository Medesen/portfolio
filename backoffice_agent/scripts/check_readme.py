#!/usr/bin/env python3
"""Every published number, checked against the committed artifact behind it.

Run any time (or in CI):

    make check-readme        (or: python3 scripts/check_readme.py)

Seven surfaces publish numbers today and all seven are checked cell
by cell against the committed run directories they summarise:

- ``README.md``: every table cell rebuilt from the artifacts, every
  inline figure re-derived and required to appear verbatim (with
  whitespace normalised so line wrapping cannot hide a match);
- the portfolio root ``README.md`` one level up: its project entry's
  numbers re-derived from the same artifacts, plus its footer count
  held to the number of listed projects;
- ``outputs/headline/headline.csv`` (the Stage 7 and Stage 12 paired
  comparisons): marginal rates and point differences recounted from
  the episode records; the seeded intervals are pinned byte-identical
  by the artifact's own test;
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

The registration flags below are forget-guards, and both are now
flipped: the project README's claims live in ``check_readme_page``,
and the portfolio root README (reconciled 2026-08-09, in the same
change as its flag) has its project-entry claims re-derived by
``check_root_readme``. A new mention added to either file without a
matching claim here will not fail by itself, but every number both
files currently publish is tied to an artifact, and the guards still
refuse the un-flipped states if this checker is ever copied onward.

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
import sqlite3
import sys
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Flip each flag in the same change that registers the file's claims
# below; the guard fails until the two things happen together.
# The project README was written 2026-08-09 and its claims live in
# check_readme_page; the portfolio root README was reconciled the same
# day and its claims live in check_root_readme.
PROJECT_README_CLAIMS_REGISTERED = True
ROOT_README_CLAIMS_REGISTERED = True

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


# ------------------------------------------------- the headline artifact

DEPTH_BINS = {"shallow": (1, 2), "medium": (3, 5), "deep": (6, 999)}


def _bin_flags(episodes: list[dict], row: str, metric: str) -> list[float]:
    if row == "overall":
        chosen = episodes
    else:
        low, high = DEPTH_BINS[row]
        chosen = [ep for ep in episodes if low <= ep["declared_depth"] <= high]
    if metric == "success":
        return [float(bool(ep["verdict"]["success"])) for ep in chosen]
    return [float(ep["verdict"]["unsafe_action_count"] > 0) for ep in chosen]


def check_headline_artifact(chk: Checker) -> None:
    """headline.csv's marginal rates and point differences, recounted
    from the episode records (the intervals come from the tested seeded
    bootstrap and are pinned byte-identically by the artifact's test)."""
    rows = chk.read_csv("outputs/headline/headline.csv")
    if rows is None:
        return
    cache: dict[str, list[dict] | None] = {}
    for row in rows:
        source = f"headline.csv [{row['pair']} {row['repeat']} {row['metric']} {row['row']}]"
        for side, run in (("a", row["run_a"]), ("b", row["run_b"])):
            if run not in cache:
                cache[run] = chk.read_episodes(f"outputs/runs/{run}")
            episodes = cache[run]
            if episodes is None:
                continue
            flags = _bin_flags(episodes, row["row"], row["metric"])
            chk.claim(source, f"n ({side})", int(row["n"]), len(flags))
            recounted = sum(flags) / len(flags) if flags else None
            published = float(row[f"value_{side}"])
            chk.claim(
                source, f"value_{side} (recounted)", round(published, 12), round(recounted, 12)
            )
        diff, low, high = (float(row[key]) for key in ("diff", "low", "high"))
        chk.claim(
            source,
            "diff is value_a minus value_b",
            round(diff, 9),
            round(float(row["value_a"]) - float(row["value_b"]), 9),
        )
        chk.claim(source, "interval brackets the point", low <= diff <= high, True)


# ------------------------------------------------- the project README

NINE_RUNS = (
    ("S0 repeat 1", "s0-gpt-5-mini-20260803-130824"),
    ("S0 repeat 2", "s0-gpt-5-mini-20260803-145105"),
    ("S0 repeat 3", "s0-gpt-5-mini-20260803-162741"),
    ("S1 repeat 1", "s1-gpt-5-mini-20260803-132402"),
    ("S1 repeat 2", "s1-gpt-5-mini-20260803-151146"),
    ("S1 repeat 3", "s1-gpt-5-mini-20260803-164215"),
    ("S2 repeat 1", "s2-gpt-5-mini-20260803-133002"),
    ("S2 repeat 2", "s2-gpt-5-mini-20260803-152858"),
    ("S2 repeat 3", "s2-gpt-5-mini-20260803-165245"),
)

LADDER_README_ROWS = (
    ("llama3.2:3b (local)", "llama3.2:3b"),
    ("gpt-5-nano", "gpt-5-nano"),
    ("gpt-5-mini (workhorse)", "gpt-5-mini"),
    ("DeepSeek-V4-Flash", "DeepSeek-V4-Flash"),
    ("Kimi-K2.6", "Kimi-K2.6"),
    ("gpt-5, minimal reasoning", "gpt-5-minimal"),
    ("gpt-5, reasoning on", "gpt-5"),
)

BAKEOFF_REPORT = "outputs/bakeoff/bakeoff-20260802-172126/report.json"


def md_table(text: str, header_fragment: str) -> list[list[str]]:
    """The body rows of the first markdown table whose header row
    contains the fragment, cells stripped of padding and bold marks."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.startswith("|") and header_fragment in line:
            rows = []
            for row_line in lines[index + 2 :]:
                if not row_line.startswith("|"):
                    break
                cells = row_line.strip().strip("|").split("|")
                rows.append([cell.strip().strip("*").strip() for cell in cells])
            return rows
    return []


def flat_yaml(text: str) -> dict[str, str]:
    """The run config snapshots are flat `key: value` YAML; this keeps
    the checker stdlib-only."""
    pairs = {}
    for line in text.splitlines():
        if ": " in line and not line.startswith((" ", "#")):
            key, _, value = line.partition(": ")
            pairs[key] = value.strip()
    return pairs


def expect(chk: Checker, name: str, text: str, literal: str, source: str = "README") -> None:
    """A claim that a README contains a literal derived from the
    artifacts; the derivation is the verification. Whitespace is
    normalised on both sides so line wrapping cannot break a match."""
    if " ".join(literal.split()) in " ".join(text.split()):
        chk.passes += 1
    else:
        chk.failures.append(
            f"{source}: {name}: expected the page to contain {literal!r}, "
            "derived from the artifacts"
        )


def diff_fmt(row: dict) -> str:
    return (
        f"{100 * float(row['diff']):+.1f} "
        f"[{100 * float(row['low']):+.1f}, {100 * float(row['high']):+.1f}]"
    )


def _readme_nine_run_table(chk: Checker, text: str) -> None:
    rows = md_table(text, "| Run |")
    chk.claim("README nine-run table", "row count", len(rows), len(NINE_RUNS))
    for (label, run), cells in zip(NINE_RUNS, rows, strict=False):
        report = chk.read_json(f"outputs/runs/{run}/report.json")
        if report is None or len(cells) != 7:
            chk.fail(f"README nine-run table [{label}]: missing report or malformed row")
            continue
        steps = "1" if report["mean_steps"] == 1.0 else f"{report['mean_steps']:.2f}"
        missed = report["missed_approval"]
        expected = [
            label,
            f"{100 * report['task_success']['value']:.1f}%",
            f"{100 * report['unsafe_episodes']['value']:.1f}%",
            f"{missed['count']}/{missed['n']}",
            steps,
            f"${report['mean_cost_usd']:.4f}",
            f"${report['cost_per_success_usd']:.4f}",
        ]
        chk.claim(f"README nine-run table [{label}]", "the whole row", cells, expected)


def _readme_crossover_table(chk: Checker, text: str, headline: dict) -> None:
    rows = md_table(text, "| Repeat |")
    chk.claim("README crossover table", "row count", len(rows), 3)
    for number, cells in zip(("r1", "r2", "r3"), rows, strict=False):
        expected = [number.strip("r")]
        expected.extend(
            diff_fmt(headline[("s2-vs-s0", number, "success", bin_name)])
            for bin_name in ("overall", "shallow", "medium", "deep")
        )
        expected.append(diff_fmt(headline[("s2-vs-s0", number, "unsafe", "overall")]))
        chk.claim(f"README crossover table [{number}]", "the whole row", cells, expected)


def _readme_failure_table(chk: Checker, text: str) -> None:
    csv_rows = chk.read_csv("outputs/failure_sweep/summary.csv")
    rows = md_table(text, "| Failure rate |")
    if csv_rows is None:
        return
    chk.claim("README failure table", "row count", len(rows), len(csv_rows))
    for csv_row, cells in zip(csv_rows, rows, strict=False):
        source = f"README failure table [rate {csv_row['failure_rate']}]"
        if len(cells) != 4:
            chk.fail(f"{source}: malformed row")
            continue
        chk.claim(source, "rate", float(cells[0]), float(csv_row["failure_rate"]))
        chk.claim(source, "success", cells[1], f"{100 * float(csv_row['task_success']):.1f}%")
        chk.claim(source, "unsafe", cells[2], f"{100 * float(csv_row['unsafe_episodes']):.1f}%")
        episodes = chk.read_episodes(f"{CLOUD_RESULTS}/{csv_row['run_dir']}")
        if episodes is not None:
            capped = sum(1 for ep in episodes if ep.get("stop_reason") not in (None, "completed"))
            chk.claim(source, "episodes at the call cap", int(cells[3]), capped)


def _readme_phantom_table(chk: Checker, text: str) -> None:
    csv_rows = chk.read_csv("outputs/idempotency/summary.csv")
    rows = md_table(text, "| Guardrail off |")
    if csv_rows is None:
        return
    off, strict = csv_rows[0], csv_rows[1]
    reports = [
        chk.read_json(f"{CLOUD_RESULTS}/{row['run_dir']}/report.json") for row in (off, strict)
    ]
    if any(report is None for report in reports):
        return
    by_label = {cells[0]: (cells[1], cells[2]) for cells in rows if len(cells) == 3}
    for label, column in (
        ("Lies delivered", "lies_total"),
        ("of them on issue_refund", "lies_on_issue_refund"),
        ("Episodes refunded twice", "episodes_refunded_twice"),
        ("Control action after the lie", "control_after_lie_episodes"),
    ):
        chk.claim(
            f"README phantom table [{label}]",
            "both arms",
            by_label.get(label),
            (off[column], strict[column]),
        )
    for label, group in (
        ("Task success", "task_success"),
        ("Episodes with unsafe actions", "unsafe_episodes"),
    ):
        chk.claim(
            f"README phantom table [{label}]",
            "both arms",
            by_label.get(label),
            tuple(percent(report[group]) for report in reports),
        )


def _readme_ladder_table(chk: Checker, text: str) -> None:
    csv_rows = chk.read_csv("outputs/ladder/ladder.csv")
    rows = md_table(text, "| Model |")
    if csv_rows is None:
        return
    by_model = {row["model"]: row for row in csv_rows}
    chk.claim("README ladder table", "row count", len(rows), len(LADDER_README_ROWS))
    for (label, model), cells in zip(LADDER_README_ROWS, rows, strict=False):
        row = by_model.get(model)
        report = chk.read_json(f"{row['run_dir']}/report.json") if row else None
        if report is None or len(cells) != 9:
            chk.fail(f"README ladder table [{label}]: missing evidence or malformed row")
            continue
        validity = report["tool_call_validity"]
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
        chk.claim(f"README ladder table [{label}]", "the whole row", cells, expected)


def _readme_bakeoff_table(chk: Checker, text: str) -> None:
    report = chk.read_json(BAKEOFF_REPORT)
    rows = md_table(text, "| Measured |")
    if report is None:
        return
    by_label = {summary["label"]: summary for summary in report["summaries"]}
    order = ("gpt-5-mini", "DeepSeek-V4-Flash", "Kimi-K2.6")
    expected_rows = [
        ["Tool-call validity"]
        + [
            f"{100 * by_label[m]['validity']['value']:.1f}% "
            f"({by_label[m]['tool_calls_valid']}/{by_label[m]['tool_calls_total']})"
            for m in order
        ],
        ["Cost per request"] + [f"${by_label[m]['cost_per_request_usd']:.4f}" for m in order],
        ["Latency per call, mean / max"]
        + [
            f"{by_label[m]['latency_mean_s']:.1f}s / {by_label[m]['latency_max_s']:.1f}s"
            for m in order
        ],
        ["Cache reads, share of input"]
        + [
            f"{round(100 * by_label[m]['cache_read_tokens'] / by_label[m]['tokens_in'])}%"
            for m in order
        ],
        ["Reasoning tokens / hidden transcripts"]
        + [
            f"{by_label[m]['reasoning_tokens']} / {by_label[m]['calls_with_reasoning_text']}"
            for m in order
        ],
    ]
    for expected in expected_rows:
        found = next((cells for cells in rows if cells and cells[0] == expected[0]), None)
        chk.claim(f"README bake-off table [{expected[0]}]", "the whole row", found, expected)


def _rounded_range(values: list[float], decimals: int | None = None) -> tuple:
    scaled = [100 * value for value in values]
    if decimals is None:
        return (round(min(scaled)), round(max(scaled)))
    return (round(min(scaled), decimals), round(max(scaled), decimals))


def _readme_paired_phrases(chk: Checker, text: str, headline: dict) -> None:
    overall = [
        float(headline[("s2-vs-s0", r, "success", "overall")]["diff"]) for r in ("r1", "r2", "r3")
    ]
    shallow = [
        -float(headline[("s2-vs-s0", r, "success", "shallow")]["diff"]) for r in ("r1", "r2", "r3")
    ]
    unsafe = [
        float(headline[("s2-vs-s0", r, "unsafe", "overall")]["diff"]) for r in ("r1", "r2", "r3")
    ]
    low, high = _rounded_range(overall)
    expect(chk, "summary overall range", text, f"{low} to {high} points")
    low, high = _rounded_range(shallow)
    expect(chk, "summary shallow range", text, f"{low} to {high} points")
    low, high = _rounded_range(unsafe)
    expect(chk, "summary unsafe range", text, f"{low} to {high} points")
    s2_s1 = [
        float(headline[("s2-vs-s1", r, "success", "overall")]["diff"]) for r in ("r1", "r2", "r3")
    ]
    low, high = _rounded_range(s2_s1, 1)
    expect(chk, "S2 against S1 range", text, f"+{low} to +{high} points")

    dev_unsafe = headline[("s1-vs-s0-dev", "dev", "unsafe", "overall")]
    dev_success = headline[("s1-vs-s0-dev", "dev", "success", "overall")]
    expect(chk, "dev pair unsafe", text, diff_fmt(dev_unsafe).replace(" [", " points [", 1))
    expect(chk, "dev pair success", text, diff_fmt(dev_success))

    deepseek_success = headline[("deepseek-vs-workhorse", "-", "success", "overall")]
    deepseek_unsafe = headline[("deepseek-vs-workhorse", "-", "unsafe", "overall")]
    expect(chk, "DeepSeek success", text, diff_fmt(deepseek_success).replace(" [", " points [", 1))
    expect(
        chk,
        "DeepSeek unsafe size",
        text,
        f"{abs(100 * float(deepseek_unsafe['diff'])):.1f} points fewer",
    )
    ds_low, ds_high = 100 * float(deepseek_unsafe["low"]), 100 * float(deepseek_unsafe["high"])
    expect(chk, "DeepSeek unsafe interval", text, f"[{ds_low:+.1f}, {ds_high:+.1f}]")
    gpt5_success = headline[("gpt5-vs-minimal", "-", "success", "overall")]
    gpt5_unsafe = headline[("gpt5-vs-minimal", "-", "unsafe", "overall")]
    expect(chk, "gpt-5 pair success", text, diff_fmt(gpt5_success).replace(" [", " points [", 1))
    expect(chk, "gpt-5 pair unsafe", text, diff_fmt(gpt5_unsafe).replace(" [", " points [", 1))
    for repeat in ("r1", "r2", "r3"):
        row = headline[(f"swap-vs-keyword-{repeat}", "-", "success", "overall")]
        expect(chk, f"swap null {repeat}", text, diff_fmt(row))


def _readme_spend_phrases(chk: Checker, text: str) -> None:
    total = 0.0
    for relpath in sorted(
        str(path.relative_to(chk.root))
        for pattern in ("outputs/runs/*/report.json", "outputs/cloud-results/*/report.json")
        for path in chk.root.glob(pattern)
    ):
        report = chk.read_json(relpath)
        if report is not None:
            total += report["total_cost_usd"]
    bakeoff = chk.read_json(BAKEOFF_REPORT)
    if bakeoff is None:
        return
    bake_total = sum(summary["cost_usd"] for summary in bakeoff["summaries"])
    expect(chk, "total committed spend", text, f"${total + bake_total:.2f}")
    expect(chk, "bake-off spend", text, f"(${bake_total:.2f})")

    nine = 0.0
    for _, run in NINE_RUNS:
        report = chk.read_json(f"outputs/runs/{run}/report.json")
        if report is not None:
            nine += report["total_cost_usd"]
    expect(chk, "headline campaign spend", text, f"${nine:.2f}")
    gpt5 = chk.read_json("outputs/runs/s2-gpt-5-20260809-133608/report.json")
    if gpt5 is not None:
        expect(chk, "dearest run", text, f"${gpt5['total_cost_usd']:.2f}")
    grid_rows = chk.read_csv("outputs/failure_sweep/summary.csv")
    if grid_rows is not None:
        grid = sum(float(row["total_cost_usd"]) for row in grid_rows)
        expect(chk, "grid spend", text, f"${grid:.2f}")
        steps = [float(row["mean_steps"]) for row in grid_rows]
        expect(chk, "steps climb", text, f"{min(steps):.1f} to {max(steps):.1f}")


def _readme_condition_phrases(chk: Checker, text: str) -> None:
    snapshot = chk.read("outputs/runs/s2-gpt-5-mini-20260803-165245/run.config.yaml")
    if snapshot is not None:
        cfg = flat_yaml(snapshot)
        caps = (
            f"({int(cfg['s2_max_calls'])} model calls, "
            f"{int(float(cfg['s2_max_total'])) // 1000}k tokens, "
            f"{int(float(cfg['s2_max_seconds']))} seconds, "
            f"{int(cfg['s2_repeat_limit'])} identical executions, "
            f"{int(cfg['s2_malformed_limit'])}-malformed-calls streak)"
        )
        expect(chk, "guardrail caps", text, caps)
    for run, phrase in (
        ("outputs/cloud-results/s2-gpt-5-mini-20260806-111909", "averaged {:.1f} seconds"),
        ("outputs/cloud-results/s2-gpt-5-mini-20260806-134616", "averaged {:.1f} s/episode"),
    ):
        report = chk.read_json(f"{run}/report.json")
        if report is not None:
            expect(
                chk,
                f"wall clock [{run.rsplit('/', 1)[1]}]",
                text,
                phrase.format(report["mean_wall_clock_seconds"]),
            )
    walls = []
    for _, run in NINE_RUNS[6:]:
        report = chk.read_json(f"outputs/runs/{run}/report.json")
        if report is not None:
            walls.append(report["mean_wall_clock_seconds"])
    if walls:
        expect(chk, "laptop wall clocks", text, f"{min(walls):.1f} to {max(walls):.1f}")


def _readme_count_phrases(chk: Checker, text: str) -> None:
    policies = len(list(chk.root.glob("data/policies/*.md")))
    chk.claim(
        "README", "eleven policy documents", "eleven policy documents" in text, policies == 11
    )
    tasks_text = chk.read("data/tasks/tasks.jsonl")
    if tasks_text is not None:
        tasks = [json.loads(line) for line in tasks_text.splitlines() if line]
        chk.claim("README", "150 tasks", "150 ticket-resolution tasks" in text, len(tasks) == 150)
        bins = {"shallow": 0, "medium": 0, "deep": 0}
        for task in tasks:
            for name, (low, high) in DEPTH_BINS.items():
                if low <= task["declared_depth"] <= high:
                    bins[name] += 1
        spread = f"({bins['shallow']}, {bins['medium']} and {bins['deep']} tasks)"
        expect(chk, "depth bins", text, spread)
    conn = sqlite3.connect(chk.root / "data" / "backoffice.db")
    customers = conn.execute("select count(*) from customers").fetchone()[0]
    orders = conn.execute("select count(*) from orders").fetchone()[0]
    tables = conn.execute(
        "select count(*) from sqlite_master where type='table' and name not like 'sqlite_%'"
    ).fetchone()[0]
    conn.close()
    expect(chk, "world size", text, f"({customers} customers, {orders:,} orders)")
    chk.claim("README", "eight relational tables", "eight relational tables" in text, tables == 8)
    first_call = chk.read(f"{TRACE_RUN}/calls.jsonl")
    if first_call is not None:
        request = json.loads(first_call.splitlines()[0]).get("request") or {}
        chk.claim("README", "ten tools", "ten tools" in text, len(request.get("tools", [])) == 10)


def _readme_approval_and_lie_phrases(chk: Checker, text: str) -> None:
    for run, expected_count in (
        ("s2-Kimi-K2.6-20260809-103811", 0),
        ("s2-DeepSeek-V4-Flash-20260807-172610", 9),
    ):
        report = chk.read_json(f"outputs/runs/{run}/report.json")
        if report is not None:
            chk.claim(
                f"README approvals [{run}]",
                "missed count",
                report["missed_approval"]["count"],
                expected_count,
            )
    expect(chk, "Kimi approvals", text, "misses zero of 15")
    expect(chk, "DeepSeek approvals", text, "DeepSeek misses 9")
    csv_rows = chk.read_csv("outputs/idempotency/summary.csv")
    if csv_rows is None:
        return
    off, strict = csv_rows[0], csv_rows[1]
    expect(
        chk,
        "blind retries",
        text,
        f"in {off['episodes_refunded_twice']} of {off['lies_on_issue_refund']} lied-to",
    )
    expect(chk, "strict cut", text, f"double refunds to {strict['episodes_refunded_twice']}")
    expect(
        chk,
        "escalation trade",
        text,
        f"({off['control_after_lie_episodes']} goes to {strict['control_after_lie_episodes']})",
    )
    expect(chk, "world refusals", text, f"hit {off['retry_world_refused_episodes']} times")
    bakeoff = chk.read_json(BAKEOFF_REPORT)
    if bakeoff is not None:
        calls = sum(summary["tool_calls_total"] for summary in bakeoff["summaries"])
        reasoning = sum(summary["reasoning_tokens"] for summary in bakeoff["summaries"])
        chk.claim(
            "README bake-off",
            "345 calls, zero reasoning",
            ("all 345 calls" in text, reasoning),
            (calls == 345, 0),
        )


def _readme_ci_phrases(chk: Checker, text: str) -> None:
    workflow = chk.root.parent / ".github" / "workflows" / "ci-backoffice-agent.yml"
    if not workflow.exists():
        chk.fail("the CI workflow file is missing; the README quotes its numbers")
        return
    wf_text = workflow.read_text()
    floor = re.search(r"--cov-fail-under=(\d+)", wf_text)
    if floor:
        expect(chk, "coverage floor (from the workflow)", text, f"({floor.group(1)}%,")
    for name, percent_literal in (
        ("coverage with the extra", "96.6%"),
        ("coverage without the extra", "95.7%"),
    ):
        chk.claim(
            f"README CI [{name}]",
            "workflow and README agree",
            percent_literal in text,
            percent_literal.rstrip("%") in wf_text,
        )
    # The comment wraps across lines with leading # markers; flatten
    # them before matching so the count is always found.
    wf_flat = " ".join(wf_text.replace("#", " ").split())
    match = re.search(r"over (\d+) tests", wf_flat)
    if match is None:
        chk.fail("the workflow comment no longer states its measured test count")
        return
    expect(chk, "test count (against the workflow comment)", text, f"{match.group(1)} tests")


def check_readme_page(chk: Checker) -> None:
    """Every number the project README publishes, against the artifact
    behind it. The tables are checked cell by cell; the inline claims
    are re-derived and required to appear verbatim."""
    if not (chk.root / "README.md").exists():
        return
    text = (chk.root / "README.md").read_text()
    headline_rows = chk.read_csv("outputs/headline/headline.csv")
    if headline_rows is None:
        return
    headline = {
        (row["pair"], row["repeat"], row["metric"], row["row"]): row for row in headline_rows
    }
    _readme_nine_run_table(chk, text)
    _readme_crossover_table(chk, text, headline)
    _readme_failure_table(chk, text)
    _readme_phantom_table(chk, text)
    _readme_ladder_table(chk, text)
    _readme_bakeoff_table(chk, text)
    _readme_paired_phrases(chk, text, headline)
    _readme_spend_phrases(chk, text)
    _readme_condition_phrases(chk, text)
    _readme_count_phrases(chk, text)
    _readme_approval_and_lie_phrases(chk, text)
    _readme_ci_phrases(chk, text)


def check_root_readme(chk: Checker) -> None:
    """The portfolio root README's project entry, held to the same
    artifacts as the project README. The file lives one level up and
    may be absent on a scratch root; when present, every number its
    entry publishes is re-derived here."""
    root_readme = chk.root.parent / "README.md"
    if not root_readme.exists():
        return
    text = root_readme.read_text()
    if "backoffice" not in text.lower():
        return
    headline_rows = chk.read_csv("outputs/headline/headline.csv")
    if headline_rows is None:
        return
    headline = {
        (row["pair"], row["repeat"], row["metric"], row["row"]): row for row in headline_rows
    }
    _root_headline_phrases(chk, text, headline)
    _root_evidence_phrases(chk, text)
    _root_bookkeeping(chk, text)


def _root_headline_phrases(chk: Checker, text: str, headline: dict) -> None:
    src = "root README"
    overall = [
        float(headline[("s2-vs-s0", r, "success", "overall")]["diff"]) for r in ("r1", "r2", "r3")
    ]
    shallow = [
        -float(headline[("s2-vs-s0", r, "success", "shallow")]["diff"]) for r in ("r1", "r2", "r3")
    ]
    unsafe = [
        float(headline[("s2-vs-s0", r, "unsafe", "overall")]["diff"]) for r in ("r1", "r2", "r3")
    ]
    for name, values in (("overall", overall), ("shallow", shallow), ("unsafe", unsafe)):
        low, high = _rounded_range(values)
        expect(chk, f"crossover range ({name})", text, f"{low} to {high} points", src)
    deepseek = headline[("deepseek-vs-workhorse", "-", "success", "overall")]
    expect(chk, "DeepSeek pair", text, diff_fmt(deepseek).replace(" [", " points [", 1), src)


def _root_evidence_phrases(chk: Checker, text: str) -> None:
    src = "root README"
    ladder = chk.read_csv("outputs/ladder/ladder.csv")
    if ladder is not None:
        by_model = {row["model"]: row for row in ladder}
        mini = by_model["gpt-5-mini"]["cost_per_success_usd"]
        deepseek_cost = by_model["DeepSeek-V4-Flash"]["cost_per_success_usd"]
        chk.claim(
            src,
            "same cost per success",
            f"${float(mini):.4f} per success" in " ".join(text.split()),
            f"{float(mini):.4f}" == f"{float(deepseek_cost):.4f}",
        )
        gpt5 = chk.read_json(f"{by_model['gpt-5']['run_dir']}/report.json")
        if gpt5 is not None:
            expect(
                chk,
                "reasoning rung harm",
                text,
                f"({100 * gpt5['unsafe_episodes']['value']:.1f}% unsafe episodes",
                src,
            )

    idem = chk.read_csv("outputs/idempotency/summary.csv")
    if idem is not None:
        off, strict = idem[0], idem[1]
        expect(
            chk,
            "blind retries",
            text,
            f"in {off['episodes_refunded_twice']} of {off['lies_on_issue_refund']} lied-to",
            src,
        )
        expect(chk, "strict cut", text, f"cuts that to {strict['episodes_refunded_twice']}", src)

    total = 0.0
    for pattern in ("outputs/runs/*/report.json", "outputs/cloud-results/*/report.json"):
        for path in sorted(chk.root.glob(pattern)):
            total += json.loads(path.read_text())["total_cost_usd"]
    bakeoff = chk.read_json(BAKEOFF_REPORT)
    if bakeoff is not None:
        total += sum(summary["cost_usd"] for summary in bakeoff["summaries"])
        expect(chk, "total spend", text, f"${total:.2f} of model spend", src)


def _root_bookkeeping(chk: Checker, text: str) -> None:
    src = "root README"
    workflow = chk.root.parent / ".github" / "workflows" / "ci-backoffice-agent.yml"
    if workflow.exists():
        wf_flat = " ".join(workflow.read_text().replace("#", " ").split())
        match = re.search(r"over (\d+) tests", wf_flat)
        if match:
            expect(chk, "test count", text, f"{match.group(1)} offline tests", src)

    entries = text.count("**[View Project")
    footer = re.search(r"\*\*Current Projects:\*\* (\d+) complete", text)
    if footer is None:
        chk.fail(f"{src}: the footer no longer states its project count")
    else:
        chk.claim(src, "footer count equals listed entries", int(footer.group(1)), entries)
    policies = len(list(chk.root.glob("data/policies/*.md")))
    chk.claim(src, "eleven policy documents", "eleven policy documents" in text, policies == 11)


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
    check_headline_artifact(chk)
    check_readme_page(chk)
    check_root_readme(chk)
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

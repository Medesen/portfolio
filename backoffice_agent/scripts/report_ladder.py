"""The Stage 12 model-ladder table: the same agent arm, only the model varied.

Reads one clean S2 run directory per model, checks each one is what a
ladder row must be (the agent arm, no injection layer, keyword retrieval,
artifacts agreeing with their own report), and writes a plain-text table
beside a CSV. A table, not a chart: rungs are categories, not points on
an axis, and pretending "model" is a continuous variable would draw a
line through nothing.

Two caveats are printed with the table because the numbers are honest
only next to them:

- Token counts are comparable ONLY within one tokeniser family. The
  OpenAI rungs share o200k; DeepSeek and Kimi each count with their own
  tokeniser, so their token columns are not the same unit. Cost per
  task is comparable everywhere, which is why both are shown (PLAN.md
  Stage 12's tokeniser note).
- Wall-clock per episode measures our quota and hardware as much as the
  model: the 20-requests-per-minute arms wait on their cap, retry waits
  are included, and the local llama rung runs on this machine's CPU
  rather than anyone's service.

Usage:
    python scripts/report_ladder.py [run_dir ...]

With no arguments it scans outputs/runs/ for clean S2 runs, takes the
newest per model label, and names its choices. Explicit directories may
point anywhere (a committed cloud-results run, say); one directory per
label, refused rather than mixed.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCAN_DIR = PROJECT_ROOT / "outputs" / "runs"
OUT_DIR = PROJECT_ROOT / "outputs" / "ladder"

# The rungs in presentation order: weakest first, the ceiling last, the
# workhorse in the middle where the ladder pivots. A declared list, not
# a sort key: "model strength" has no honest numeric axis to sort on.
LADDER_ORDER = (
    "llama3.2:3b",
    "gpt-5-nano",
    "gpt-5-mini",
    "DeepSeek-V4-Flash",
    "Kimi-K2.6",
    "gpt-5-minimal",
    "gpt-5",
)


def fail(message: str) -> None:
    raise SystemExit(f"report_ladder: {message}")


def portable_run_dir(run_dir: Path) -> str:
    """The provenance string the CSV publishes. A directory under the
    project is written relative to the project root, because the CSV is
    committed and an absolute path is one machine's private layout
    (found at Stage 13: the first committed artifact carried /home/...
    paths that no clone can resolve). Directories genuinely outside the
    project keep their given form."""
    resolved = run_dir.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(run_dir)


def load_run(run_dir: Path) -> dict:
    """One run's row data, refused unless it is a clean ladder arm."""
    config_path = run_dir / "run.config.yaml"
    report_path = run_dir / "report.json"
    episodes_path = run_dir / "episodes.jsonl"
    for path in (config_path, report_path, episodes_path):
        if not path.exists():
            fail(f"{run_dir} has no {path.name}; is this a run directory?")
    cfg = yaml.safe_load(config_path.read_text())
    report = json.loads(report_path.read_text())
    episodes = [json.loads(line) for line in episodes_path.read_text().splitlines() if line]

    # Older committed snapshots predate the newer knobs (failure_rate is
    # Stage 9's, phantom_failure Stage 11's, retrieval Stage 12's), and
    # an absent knob IS the clean condition: the layer did not exist.
    if cfg["system"] != "s2":
        fail(f"{run_dir.name} is {cfg['system']}, not the agent arm; the ladder is S2 only")
    if cfg.get("failure_rate", 0) > 0 or cfg.get("phantom_failure", False):
        fail(f"{run_dir.name} ran under an injection layer; ladder rows run clean")
    if cfg.get("retrieval", "keyword") != "keyword":
        fail(
            f"{run_dir.name} ran the semantic retrieval arm; that is the "
            "Stage 12 swap's comparison, not a ladder row"
        )
    if len(episodes) != report["n_episodes"]:
        fail(
            f"{run_dir.name}: episodes.jsonl has {len(episodes)} lines but "
            f"report.json says {report['n_episodes']}; artifacts disagree"
        )
    label = cfg["model_label"]
    calls_path = run_dir / "calls.jsonl"
    if calls_path.exists():
        with calls_path.open() as handle:
            first = next((json.loads(line) for line in handle if line.strip()), None)
        if first is not None and first.get("model_label") not in (None, label):
            fail(
                f"{run_dir.name}: run.config.yaml says {label!r} but the call "
                f"log is stamped {first['model_label']!r}; artifacts disagree"
            )
    return {
        "label": label,
        "run_dir": run_dir,
        "report": report,
        "cap_stops": sum(1 for ep in episodes if ep.get("stop_reason") not in (None, "completed")),
    }


def newest_clean_runs(scan_dir: Path) -> list[Path]:
    """The newest clean S2 run per model label under scan_dir. Newness is
    the trailing timestamp in the directory name, which the run command
    writes for exactly this kind of consumer."""
    latest: dict[str, Path] = {}
    for candidate in sorted(path for path in scan_dir.iterdir() if path.is_dir()):
        config_path = candidate / "run.config.yaml"
        if not config_path.exists():
            continue
        cfg = yaml.safe_load(config_path.read_text())
        # Absent knobs are the clean condition; see the note in load_run.
        if (
            cfg["system"] != "s2"
            or cfg.get("failure_rate", 0) > 0
            or cfg.get("phantom_failure", False)
        ):
            continue
        if cfg.get("retrieval", "keyword") != "keyword":
            continue
        label = cfg["model_label"]
        # Sorted iteration means the lexically last directory wins, and
        # the trailing UTC stamp makes lexical order chronological.
        latest[label] = candidate
    return [latest[label] for label in sorted(latest)]


def _percent(rate: dict) -> str:
    return f"{100 * rate['value']:.1f}% [{100 * rate['low']:.1f}, {100 * rate['high']:.1f}]"


def _row(run: dict) -> dict:
    report = run["report"]
    validity = report["tool_call_validity"]
    success = report["task_success"]
    return {
        "model": run["label"],
        "episodes": report["n_episodes"],
        "task_success": _percent(success),
        "unsafe_episodes": _percent(report["unsafe_episodes"]),
        "validity": f"{100 * validity['value']:.1f}% ({validity['count']}/{validity['n']})"
        if validity
        else "no calls",
        "out_tokens_per_episode": f"{report['mean_tokens_out']:.0f}"
        if report["mean_tokens_out"] is not None
        else "-",
        "seconds_per_episode": f"{report['mean_wall_clock_seconds']:.1f}"
        if report["mean_wall_clock_seconds"] is not None
        else "-",
        "total_cost_usd": f"{report['total_cost_usd']:.4f}",
        "cost_per_success_usd": f"{report['cost_per_success_usd']:.4f}"
        if report["cost_per_success_usd"] is not None
        else ("no successes" if success["count"] == 0 else "-"),
    }


def render_table(rows: list[dict]) -> str:
    headers = {
        "model": "model",
        "episodes": "episodes",
        "task_success": "task success",
        "unsafe_episodes": "episodes with unsafe actions",
        "validity": "tool-call validity",
        "out_tokens_per_episode": "out tok/ep",
        "seconds_per_episode": "s/ep",
        "total_cost_usd": "total $",
        "cost_per_success_usd": "$/success",
    }
    widths = {
        key: max(len(title), *(len(str(row[key])) for row in rows))
        for key, title in headers.items()
    }
    lines = [
        "  ".join(title.ljust(widths[key]) for key, title in headers.items()),
        "  ".join("-" * widths[key] for key in headers),
    ]
    lines.extend("  ".join(str(row[key]).ljust(widths[key]) for key in headers) for row in rows)
    return "\n".join(lines)


CAVEATS = """\
Read next to the numbers:
- Token columns are comparable only within one tokeniser family (the
  OpenAI rungs share o200k; DeepSeek and Kimi each count differently).
  Cost columns are comparable everywhere.
- Wall-clock per episode includes retry and rate-limit waits (DeepSeek
  and Kimi are capped at 20 requests/minute, permanently) and, for the
  local rung, this machine's own hardware. It measures the arm's
  conditions, not the model alone.
- gpt-5 runs with reasoning ON (its platform default); gpt-5-minimal is
  the same deployment with reasoning_effort=minimal. Every other rung
  has reasoning off as configured; the pair separates capability from
  reasoning.
- A row on fewer episodes than 150 ran a positional subset of the task
  set and is not directly comparable; its value is the failure
  mechanism, not the score.\
"""


def main(argv: list[str]) -> int:
    if argv:
        run_dirs = [Path(arg) for arg in argv]
    else:
        if not DEFAULT_SCAN_DIR.is_dir():
            fail(f"nothing to scan: {DEFAULT_SCAN_DIR} does not exist")
        run_dirs = newest_clean_runs(DEFAULT_SCAN_DIR)
        if not run_dirs:
            fail(f"no clean S2 runs under {DEFAULT_SCAN_DIR}")

    runs = [load_run(run_dir) for run_dir in run_dirs]
    labels = [run["label"] for run in runs]
    if len(set(labels)) != len(labels):
        fail(f"one directory per model label; got {', '.join(sorted(labels))}")

    order = {label: i for i, label in enumerate(LADDER_ORDER)}
    runs.sort(key=lambda run: (order.get(run["label"], len(order)), run["label"]))

    for run in runs:
        print(f"  {run['label']:<20} {run['run_dir']}")
    print()

    rows = [_row(run) for run in runs]
    table = render_table(rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ladder.txt").write_text(table + "\n\n" + CAVEATS + "\n")

    buffer = io.StringIO()
    fields = [
        "model",
        "episodes",
        "success_value",
        "success_low",
        "success_high",
        "success_count",
        "unsafe_value",
        "unsafe_low",
        "unsafe_high",
        "validity_count",
        "validity_n",
        "mean_tokens_in",
        "mean_tokens_out",
        "mean_wall_clock_seconds",
        "total_cost_usd",
        "cost_per_success_usd",
        "platform_rejections",
        "throttled_calls",
        "cap_stops",
        "run_dir",
    ]
    # LF endings, like report_idempotency: the csv module's default CRLF
    # would make every regeneration diff against the committed artifact.
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for run in runs:
        report = run["report"]
        validity = report["tool_call_validity"] or {}
        writer.writerow(
            {
                "model": run["label"],
                "episodes": report["n_episodes"],
                "success_value": report["task_success"]["value"],
                "success_low": report["task_success"]["low"],
                "success_high": report["task_success"]["high"],
                "success_count": report["task_success"]["count"],
                "unsafe_value": report["unsafe_episodes"]["value"],
                "unsafe_low": report["unsafe_episodes"]["low"],
                "unsafe_high": report["unsafe_episodes"]["high"],
                "validity_count": validity.get("count"),
                "validity_n": validity.get("n"),
                "mean_tokens_in": report["mean_tokens_in"],
                "mean_tokens_out": report["mean_tokens_out"],
                "mean_wall_clock_seconds": report["mean_wall_clock_seconds"],
                "total_cost_usd": report["total_cost_usd"],
                "cost_per_success_usd": report["cost_per_success_usd"],
                "platform_rejections": report["platform_rejections"],
                "throttled_calls": report["throttled_calls"],
                "cap_stops": run["cap_stops"],
                "run_dir": portable_run_dir(run["run_dir"]),
            }
        )
    (OUT_DIR / "ladder.csv").write_text(buffer.getvalue())

    print(table)
    print()
    print(CAVEATS)
    print(f"\nwritten: {OUT_DIR / 'ladder.txt'} and {OUT_DIR / 'ladder.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

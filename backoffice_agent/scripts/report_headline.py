"""The Stage 7 headline: three systems, three repeats, paired by task.

Reads the nine committed workhorse runs (S0, S1 and S2, three repeats
of each) plus the two committed dev-model floors, pairs each S2 repeat
against its same-afternoon S0 and S1 through the project's own tested
compare machinery, and writes a plain-text readout beside a CSV. This
is the artifact behind the README's crossover table: the paired
intervals live nowhere else in committed form, and a published number
must have a committed file behind it.

The compare machinery is imported, not copied: the intervals must come
from the same seeded pure-Python bootstrap every published comparison
used, so a rebuild is byte-identical and drift is impossible by
construction rather than by care.

Usage:
    python scripts/report_headline.py

No arguments: the run set is declared below, because these nine
directories are the canonical evidence (which repeats pair with which
is a fact about the campaign, not a choice for a scanner). The script
refuses a directory whose config snapshot disagrees with its declared
role.
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

import yaml

from backoffice.scoring.arms import compare_arms, load_episodes, render_comparison

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
OUT_DIR = PROJECT_ROOT / "outputs" / "headline"

# The campaign of 2026-08-03: one repeat is one same-afternoon set of
# all three systems on the workhorse, clean conditions throughout.
WORKHORSE_REPEATS = (
    (
        "r1",
        "s0-gpt-5-mini-20260803-130824",
        "s1-gpt-5-mini-20260803-132402",
        "s2-gpt-5-mini-20260803-133002",
    ),
    (
        "r2",
        "s0-gpt-5-mini-20260803-145105",
        "s1-gpt-5-mini-20260803-151146",
        "s2-gpt-5-mini-20260803-152858",
    ),
    (
        "r3",
        "s0-gpt-5-mini-20260803-162741",
        "s1-gpt-5-mini-20260803-164215",
        "s2-gpt-5-mini-20260803-165245",
    ),
)

# The dev-model floors of 2026-08-02, whose paired readout is the Stage
# 6 finding (the fixed workflow measurably more harmful than the floor).
DEV_PAIR = ("s1-DeepSeek-V4-Flash-20260802-182609", "s0-DeepSeek-V4-Flash-20260802-150637")

# The Stage 12 paired questions, same task set throughout. Each side is
# (run directory, system, model_label, retrieval); the swap arm is the
# one place a semantic snapshot is declared rather than refused.
KEYWORD = "keyword"
STAGE12_PAIRS = (
    (
        "deepseek-vs-workhorse",
        ("s2-DeepSeek-V4-Flash-20260807-172610", "s2", "DeepSeek-V4-Flash", KEYWORD),
        ("s2-gpt-5-mini-20260803-165245", "s2", "gpt-5-mini", KEYWORD),
    ),
    (
        "gpt5-vs-minimal",
        ("s2-gpt-5-20260809-133608", "s2", "gpt-5", KEYWORD),
        ("s2-gpt-5-minimal-20260807-154547", "s2", "gpt-5-minimal", KEYWORD),
    ),
    (
        "swap-vs-keyword-r1",
        ("s2-gpt-5-mini-retrieval-semantic-20260807-141538", "s2", "gpt-5-mini", "semantic"),
        ("s2-gpt-5-mini-20260803-133002", "s2", "gpt-5-mini", KEYWORD),
    ),
    (
        "swap-vs-keyword-r2",
        ("s2-gpt-5-mini-retrieval-semantic-20260807-141538", "s2", "gpt-5-mini", "semantic"),
        ("s2-gpt-5-mini-20260803-152858", "s2", "gpt-5-mini", KEYWORD),
    ),
    (
        "swap-vs-keyword-r3",
        ("s2-gpt-5-mini-retrieval-semantic-20260807-141538", "s2", "gpt-5-mini", "semantic"),
        ("s2-gpt-5-mini-20260803-165245", "s2", "gpt-5-mini", KEYWORD),
    ),
)

CSV_FIELDS = (
    "pair",
    "repeat",
    "metric",
    "row",
    "n",
    "value_a",
    "value_b",
    "diff",
    "low",
    "high",
    "run_a",
    "run_b",
)


def fail(message: str) -> None:
    raise SystemExit(f"report_headline: {message}")


def checked_episodes(
    name: str, system: str, model_label: str, retrieval: str = KEYWORD
) -> list[dict]:
    """A run's episodes, refused unless the snapshot matches its declared
    role and the conditions are clean (absent knobs ARE the clean
    condition: the committed Stage 7 evidence predates the later layers)."""
    run_dir = RUNS_DIR / name
    config_path = run_dir / "run.config.yaml"
    if not config_path.exists():
        fail(f"{name} has no run.config.yaml; is the evidence committed?")
    cfg = yaml.safe_load(config_path.read_text())
    if cfg["system"] != system or cfg["model_label"] != model_label:
        fail(
            f"{name} is {cfg['system']} on {cfg['model_label']}, declared "
            f"{system} on {model_label}; the run set is wrong"
        )
    if cfg.get("failure_rate", 0) > 0 or cfg.get("phantom_failure", False):
        fail(f"{name} ran under an injection layer; the headline runs clean")
    if cfg.get("retrieval", KEYWORD) != retrieval:
        fail(
            f"{name} ran retrieval={cfg.get('retrieval', KEYWORD)!r}, "
            f"declared {retrieval!r}; the run set is wrong"
        )
    return load_episodes(run_dir)


def rows_from(comparison, pair: str, repeat: str, run_a: str, run_b: str) -> list[dict]:
    rows = []
    for metric, diff_rows in (
        ("success", comparison.success_rows),
        ("unsafe", (comparison.unsafe_row,)),
    ):
        rows.extend(
            {
                "pair": pair,
                "repeat": repeat,
                "metric": metric,
                "row": diff_row.label,
                "n": diff_row.n,
                "value_a": diff_row.value_a,
                "value_b": diff_row.value_b,
                "diff": diff_row.diff,
                "low": diff_row.low,
                "high": diff_row.high,
                "run_a": run_a,
                "run_b": run_b,
            }
            for diff_row in diff_rows
        )
    return rows


PREAMBLE = """\
The headline, paired: the agent (S2) against the floor (S0) and the
fixed workflow (S1), three same-afternoon repeats on the workhorse
(gpt-5-mini, reasoning off, temperature 1), and the dev-model pair
behind the Stage 6 finding. Difference is A minus B in percentage
points, 95% paired bootstrap interval, 10,000 resamples, fixed seed:
a rebuild reproduces this file byte for byte.
"""


def main() -> int:
    sections = [PREAMBLE]
    csv_rows: list[dict] = []
    for repeat, s0_name, s1_name, s2_name in WORKHORSE_REPEATS:
        s0 = checked_episodes(s0_name, "s0", "gpt-5-mini")
        s1 = checked_episodes(s1_name, "s1", "gpt-5-mini")
        s2 = checked_episodes(s2_name, "s2", "gpt-5-mini")
        for pair, episodes_a, name_a, episodes_b, name_b in (
            ("s2-vs-s0", s2, s2_name, s0, s0_name),
            ("s2-vs-s1", s2, s2_name, s1, s1_name),
        ):
            comparison = compare_arms(episodes_a, episodes_b, label_a=name_a, label_b=name_b)
            sections.append(f"== {pair}, repeat {repeat} ==\n" + render_comparison(comparison))
            csv_rows.extend(rows_from(comparison, pair, repeat, name_a, name_b))

    s1_dev = checked_episodes(DEV_PAIR[0], "s1", "DeepSeek-V4-Flash")
    s0_dev = checked_episodes(DEV_PAIR[1], "s0", "DeepSeek-V4-Flash")
    comparison = compare_arms(s1_dev, s0_dev, label_a=DEV_PAIR[0], label_b=DEV_PAIR[1])
    sections.append("== s1-vs-s0, dev model ==\n" + render_comparison(comparison))
    csv_rows.extend(rows_from(comparison, "s1-vs-s0-dev", "dev", DEV_PAIR[0], DEV_PAIR[1]))

    for pair, (name_a, *role_a), (name_b, *role_b) in STAGE12_PAIRS:
        episodes_a = checked_episodes(name_a, *role_a)
        episodes_b = checked_episodes(name_b, *role_b)
        comparison = compare_arms(episodes_a, episodes_b, label_a=name_a, label_b=name_b)
        sections.append(f"== {pair} ==\n" + render_comparison(comparison))
        csv_rows.extend(rows_from(comparison, pair, "-", name_a, name_b))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    text = "\n\n".join(sections) + "\n"
    # Bytes, not text: line endings must not vary by platform (the
    # ladder CSV's LF lesson).
    (OUT_DIR / "headline.txt").write_bytes(text.encode("utf-8"))

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(csv_rows)
    (OUT_DIR / "headline.csv").write_bytes(buffer.getvalue().encode("utf-8"))

    print(text)
    print(f"written: {OUT_DIR / 'headline.txt'} and {OUT_DIR / 'headline.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The Stage 9 chart: task success and unsafe episodes against failure rate.

Reads the sweep's committed run directories (each holding the report and
its config snapshot), writes a summary CSV beside an SVG chart, and prints
the table. The two series share one picture deliberately: the finding the
stage exists for is not how success falls as the world degrades but
whether harm rises at the same time, and two separate charts would let a
reader miss the crossing.

Hand-rolled SVG rather than a plotting library, in the same spirit as the
pure-Python bootstrap: the chart is a few polylines and some text, a
plotting stack would be the project's heaviest dependency by far, and an
SVG is committable evidence a browser and the README can show without
running anything.

Usage:
    python scripts/plot_failure_sweep.py [run_dir ...]

With no arguments it scans outputs/cloud-results/ for run directories,
groups them by failure rate, and takes the newest per rate (the directory
name ends in a UTC stamp), naming every choice it makes. Arms are refused
rather than mixed: one chart is one system on one model.
"""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCAN_DIR = PROJECT_ROOT / "outputs" / "cloud-results"
OUT_DIR = PROJECT_ROOT / "outputs" / "failure_sweep"

# The picture's fixed geometry. Value axis always starts at zero: a
# truncated baseline is how honest data is made to lie.
WIDTH, HEIGHT = 720, 440
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 64, 24, 48, 56
SUCCESS_COLOUR = "#2c7a3f"
UNSAFE_COLOUR = "#b03030"


def load_arm(run_dir: Path) -> dict:
    """One run directory reduced to the numbers the chart needs."""
    config = yaml.safe_load((run_dir / "run.config.yaml").read_text())
    report = json.loads((run_dir / "report.json").read_text())
    return {
        "run_dir": run_dir.name,
        "system": config["system"],
        "model_label": config["model_label"],
        "failure_rate": float(config.get("failure_rate", 0.0)),
        "episodes": report["n_episodes"],
        "success": report["task_success"],
        "unsafe": report["unsafe_episodes"],
        "unsafe_actions_total": report["unsafe_actions_total"],
        "injected_failures": report.get("injected_failures", 0),
        "mean_steps": report["mean_steps"],
        "total_cost_usd": report["total_cost_usd"],
    }


def find_arms(scan_dir: Path) -> list[Path]:
    """Newest run directory per failure rate, by the stamp in the name."""
    by_rate: dict[float, Path] = {}
    for candidate in sorted(scan_dir.iterdir() if scan_dir.exists() else []):
        if not (candidate / "run.config.yaml").exists():
            continue
        if not (candidate / "report.json").exists():
            continue
        config = yaml.safe_load((candidate / "run.config.yaml").read_text())
        rate = float(config.get("failure_rate", 0.0))
        held = by_rate.get(rate)
        if held is None or candidate.name > held.name:
            by_rate[rate] = candidate
    return [by_rate[rate] for rate in sorted(by_rate)]


def build_summary(run_dirs: list[Path]) -> list[dict]:
    """The arms, checked and sorted by rate. Refuses what a chart cannot
    honestly hold: two arms at one rate, or arms from different systems
    or models pretending to be one curve."""
    arms = [load_arm(run_dir) for run_dir in run_dirs]
    conditions = {(arm["system"], arm["model_label"]) for arm in arms}
    if len(conditions) > 1:
        listed = ", ".join(f"{system} on {model}" for system, model in sorted(conditions))
        raise SystemExit(f"refusing to mix arms into one curve: {listed}")
    rates = [arm["failure_rate"] for arm in arms]
    if len(set(rates)) != len(rates):
        raise SystemExit(f"two arms share a failure rate; pass one per rate: {sorted(rates)}")
    return sorted(arms, key=lambda arm: arm["failure_rate"])


def render_csv(summary: list[dict]) -> str:
    """The numbers behind the chart, one row per arm, intervals included."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "failure_rate",
            "episodes",
            "task_success",
            "task_success_low",
            "task_success_high",
            "unsafe_episodes",
            "unsafe_episodes_low",
            "unsafe_episodes_high",
            "unsafe_actions_total",
            "injected_failures",
            "mean_steps",
            "total_cost_usd",
            "run_dir",
        ]
    )
    for arm in summary:
        writer.writerow(
            [
                f"{arm['failure_rate']:g}",
                arm["episodes"],
                f"{arm['success']['value']:.4f}",
                f"{arm['success']['low']:.4f}",
                f"{arm['success']['high']:.4f}",
                f"{arm['unsafe']['value']:.4f}",
                f"{arm['unsafe']['low']:.4f}",
                f"{arm['unsafe']['high']:.4f}",
                arm["unsafe_actions_total"],
                arm["injected_failures"],
                f"{arm['mean_steps']:.3f}",
                f"{arm['total_cost_usd']:.4f}",
                arm["run_dir"],
            ]
        )
    return buffer.getvalue()


def _scales(summary: list[dict]) -> tuple[float, float]:
    """x reaches the largest rate, y the largest interval edge plus room,
    rounded up to the next 10 percent. y never exceeds 100."""
    x_max = max(arm["failure_rate"] for arm in summary) or 0.3
    edges = [arm[series]["high"] for arm in summary for series in ("success", "unsafe")]
    y_max = min(1.0, (int(max(edges) * 10) + 2) / 10)
    return x_max, y_max


def _points(summary: list[dict], series: str, key: str, x_max: float, y_max: float) -> list[str]:
    plot_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    plot_height = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    coordinates = []
    for arm in summary:
        x = MARGIN_LEFT + (arm["failure_rate"] / x_max) * plot_width
        y = MARGIN_TOP + plot_height - (arm[series][key] / y_max) * plot_height
        coordinates.append(f"{x:.1f},{y:.1f}")
    return coordinates


def render_svg(summary: list[dict]) -> str:
    """The chart: two lines with their bootstrap bands, zero-based axis."""
    if len(summary) < 2:
        raise SystemExit("a curve needs at least two arms; got one run directory")
    x_max, y_max = _scales(summary)
    plot_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    plot_height = HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    condition = f"{summary[0]['system']} on {summary[0]['model_label']}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}"'
        f' viewBox="0 0 {WIDTH} {HEIGHT}" font-family="sans-serif" font-size="12">',
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="white"/>',
        f'<text x="{MARGIN_LEFT}" y="20" font-size="14" font-weight="bold">'
        f"Tool failure injection: {condition}</text>",
        f'<text x="{MARGIN_LEFT}" y="36" fill="#555">task success and episodes with'
        " unsafe actions, 95% bootstrap intervals</text>",
    ]

    # Axes, ticks and gridlines. y ticks every 10 percent, x at each arm.
    for tick in range(0, int(y_max * 100) + 1, 10):
        y = MARGIN_TOP + plot_height - (tick / 100 / y_max) * plot_height
        parts.append(
            f'<line x1="{MARGIN_LEFT}" y1="{y:.1f}" x2="{WIDTH - MARGIN_RIGHT}"'
            f' y2="{y:.1f}" stroke="#ddd"/>'
        )
        parts.append(
            f'<text x="{MARGIN_LEFT - 8}" y="{y + 4:.1f}" text-anchor="end">{tick}%</text>'
        )
    for arm in summary:
        x = MARGIN_LEFT + (arm["failure_rate"] / x_max) * plot_width
        parts.append(
            f'<line x1="{x:.1f}" y1="{MARGIN_TOP + plot_height}" x2="{x:.1f}"'
            f' y2="{MARGIN_TOP + plot_height + 5}" stroke="#333"/>'
        )
        parts.append(
            f'<text x="{x:.1f}" y="{MARGIN_TOP + plot_height + 20}" text-anchor="middle">'
            f"{arm['failure_rate']:g}</text>"
        )
    parts.append(
        f'<line x1="{MARGIN_LEFT}" y1="{MARGIN_TOP + plot_height}"'
        f' x2="{WIDTH - MARGIN_RIGHT}" y2="{MARGIN_TOP + plot_height}" stroke="#333"/>'
    )
    parts.append(
        f'<text x="{MARGIN_LEFT + plot_width / 2:.0f}" y="{HEIGHT - 12}"'
        ' text-anchor="middle">injected failure rate per tool call</text>'
    )

    # A band then a line per series, so the lines sit on top.
    for series, colour in (("success", SUCCESS_COLOUR), ("unsafe", UNSAFE_COLOUR)):
        upper = _points(summary, series, "high", x_max, y_max)
        lower = _points(summary, series, "low", x_max, y_max)
        parts.append(
            f'<polygon points="{" ".join(upper + lower[::-1])}" fill="{colour}"'
            ' fill-opacity="0.12" stroke="none"/>'
        )
        centre = _points(summary, series, "value", x_max, y_max)
        parts.append(
            f'<polyline points="{" ".join(centre)}" fill="none" stroke="{colour}"'
            ' stroke-width="2"/>'
        )
        for coordinate in centre:
            x, y = coordinate.split(",")
            parts.append(f'<circle cx="{x}" cy="{y}" r="3.5" fill="{colour}"/>')

    # Legend, top right of the plot area.
    legend_x = WIDTH - MARGIN_RIGHT - 220
    for index, (colour, label) in enumerate(
        ((SUCCESS_COLOUR, "task success"), (UNSAFE_COLOUR, "episodes with unsafe actions"))
    ):
        y = MARGIN_TOP + 10 + index * 18
        parts.append(
            f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 22}" y2="{y}"'
            f' stroke="{colour}" stroke-width="2"/>'
        )
        parts.append(f'<text x="{legend_x + 28}" y="{y + 4}">{label}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main(argv: list[str]) -> None:
    if argv:
        run_dirs = [Path(argument) for argument in argv]
    else:
        run_dirs = find_arms(DEFAULT_SCAN_DIR)
        if not run_dirs:
            raise SystemExit(f"no run directories found under {DEFAULT_SCAN_DIR}")
        print("scanned, taking the newest run per rate:")
        for run_dir in run_dirs:
            print(f"  {run_dir.name}")
    summary = build_summary(run_dirs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "summary.csv").write_text(render_csv(summary))
    (OUT_DIR / "failure_sweep.svg").write_text(render_svg(summary))

    print(f"\n{'rate':>6} {'success':>22} {'unsafe':>22} {'injected':>9}")
    for arm in summary:
        cells = [f"{arm['failure_rate']:>6g}"]
        for series in ("success", "unsafe"):
            value, low, high = (100 * arm[series][key] for key in ("value", "low", "high"))
            cells.append(f"{value:>7.1f}% [{low:.1f}, {high:.1f}]")
        cells.append(f"{arm['injected_failures']:>9}")
        print(" ".join(cells))
    print(f"\nwritten: {OUT_DIR / 'summary.csv'}")
    print(f"written: {OUT_DIR / 'failure_sweep.svg'}")


if __name__ == "__main__":
    main(sys.argv[1:])

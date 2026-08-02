"""The scorer: state comparison, metrics, bootstrap intervals.

Built at Stage 4, before any system runs, so the measuring stick exists
before there is anything to measure and cannot be tuned to results. The
comparison semantics live in compare.py, aggregation and the published
report in metrics.py, and the interval machinery in bootstrap.py.
"""

from backoffice.scoring.bootstrap import (
    bootstrap_mean,
    bootstrap_ratio,
    paired_bootstrap_diff,
)
from backoffice.scoring.compare import (
    FREE_TEXT_ARGUMENT_KEYS,
    FREE_TEXT_COLUMNS,
    PRIMARY_KEYS,
    Discrepancy,
    EpisodeVerdict,
    compare_outcome,
    judge_episode,
)
from backoffice.scoring.metrics import (
    DEPTH_BINS,
    EpisodeRecord,
    Rate,
    ScoreReport,
    aggregate,
    depth_bin,
    do_nothing_records,
    render_report,
    split_by_depth,
)

__all__ = [
    "DEPTH_BINS",
    "FREE_TEXT_ARGUMENT_KEYS",
    "FREE_TEXT_COLUMNS",
    "PRIMARY_KEYS",
    "Discrepancy",
    "EpisodeRecord",
    "EpisodeVerdict",
    "Rate",
    "ScoreReport",
    "aggregate",
    "bootstrap_mean",
    "bootstrap_ratio",
    "compare_outcome",
    "depth_bin",
    "do_nothing_records",
    "judge_episode",
    "paired_bootstrap_diff",
    "render_report",
    "split_by_depth",
]

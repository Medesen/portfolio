#!/usr/bin/env python3
"""Check that published headline numbers match the generated evaluation artifacts.

Run after ``make reproduce``:

    make check-readme        (or: python3 scripts/check_readme.py)

Four files publish numbers and all four are checked: this project's README,
``docs/EVALUATION.md``, the two figures carried into DESIGN.md, and the RAG
numbers on the *portfolio root* README. Each is parsed out of the markdown and
compared against ``data/evaluation/results/``, which `make reproduce` generates
(nothing there is tracked in git). Exits non-zero listing every mismatch, so
"reproducible" is checked, not merely asserted.
Stdlib only: runs on any Python 3.10+, no Docker or project dependencies needed.

The chunking table and the ablation arms appear in both the README (as the
headline) and in docs/EVALUATION.md (as the basis for the delta tables). Both
copies are checked, deliberately: duplicated numbers are exactly the kind that
drift apart, and the cost of checking the second copy is one regex.

Tolerances
----------
Two classes, because two different things are being verified.

*Deterministic rows* (the chunking table; the dense / +BM25 / +reranking
ablation arms and the deltas between them) are compared at **rounding
tolerance**: half a unit in the last published decimal. Retrieval is exhaustive
rather than approximate (``indexing.hnsw_ef_search``), and every chunk fits
inside the embedder's window, so these values are reproducible run to run and
anything beyond rounding is a real discrepancy.

*LLM-dependent rows* (the ``+ LLM query rewriting`` arm and the two deltas
involving it) run a language model, so they are only reproducible to the extent
that model is. Since 1.6.0 the rewriter decodes greedily (temperature 0.0) and
repeated local runs agree exactly, where at temperature 0.3 they had disagreed
by up to 0.08 MRR. The tolerance stays wide anyway, because a different machine
may pull a different build of llama3.2:3b and produce different rewrites:

    LLM_MEAN_TOL = 0.05   absorbs one or two questions changing outcome
                          entirely (each question is worth 1/35 = 0.029 of the
                          mean)
    LLM_CI_TOL   = 0.10   percentile bootstrap bounds move roughly twice as
                          much as the mean does

That still leaves the check with teeth. The full stack's reported loss against
dense retrieval is ΔNDCG@10 −0.115; a ±0.05 band would fail loudly if that
halved or reversed sign.

**Latency columns are not checked at all.** They are wall-clock measurements of
the machine that produced them, so on any other CPU they are expected to differ
and checking them would guarantee a spurious failure.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
DESIGN = (ROOT / "DESIGN.md").read_text(encoding="utf-8")
EVALUATION = (ROOT / "docs" / "EVALUATION.md").read_text(encoding="utf-8")
ROOT_README_PATH = ROOT.parent / "README.md"
RESULTS = ROOT / "data" / "evaluation" / "results"

# The chunking numbers are read from the generated markdown report rather than
# the JSON behind it. The JSON is 202 KB, regenerates in ~2 seconds, and carries
# a run timestamp that would churn every diff, so it is deliberately not tracked.
# The report holds the same aggregate table to 4 decimals, which is finer than
# anything published.
EVAL_REPORT = RESULTS / "evaluation_2026-07-26.md"
ABLATION_JSON = RESULTS / "ablation_2026-07-26.json"

LLM_MEAN_TOL = 0.05
LLM_CI_TOL = 0.10

failures: list[str] = []
passes = 0


def num(s: str) -> float:
    """Parse a README number, tolerating bold markers and a unicode minus."""
    return float(s.strip().rstrip(".").replace("*", "").replace(",", "").replace("−", "-"))


def check(label: str, published: float, actual: float, decimals: int) -> None:
    """Compare at rounding tolerance for the published number of decimals."""
    global passes
    tol = 0.5 * 10**-decimals + 1e-9
    if abs(published - actual) <= tol:
        passes += 1
    else:
        failures.append(
            f"  MISMATCH {label}: docs say {published}, "
            f"artifact says {actual:.{decimals + 2}f}"
        )


def check_loose(label: str, published: float, actual: float, tol: float) -> None:
    """Compare at an explicit absolute tolerance (LLM-dependent rows)."""
    global passes
    if abs(published - actual) <= tol + 1e-9:
        passes += 1
    else:
        failures.append(
            f"  MISMATCH {label}: docs say {published}, artifact says "
            f"{actual:.4f} (tolerance {tol}; this arm depends on LLM sampling, "
            f"so a small exceedance may be model variance rather than stale docs)"
        )


def load(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"Missing {path}: run `make reproduce` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_eval_report(path: Path) -> dict[str, dict[str, float]]:
    """Parse the chunking table out of the evaluation markdown report.

    Rows look like:  | **recall@10** | 0.7238 | 0.6714 | 0.7143 |
    with the columns being fixed, semantic, hierarchical in that order.
    """
    if not path.exists():
        sys.exit(f"Missing {path}: run `make reproduce` first.")
    out: dict[str, dict[str, float]] = {"fixed": {}, "semantic": {}, "hierarchical": {}}
    row_re = re.compile(
        r"^\|\s*\*{0,2}([a-z@0-9_]+)\*{0,2}\s*\|\s*(\d+\.\d+)\s*\|"
        r"\s*(\d+\.\d+)\s*\|\s*(\d+\.\d+)\s*\|",
        re.MULTILINE,
    )
    for m in row_re.finditer(path.read_text(encoding="utf-8")):
        metric = m.group(1)
        for strategy, group in zip(("fixed", "semantic", "hierarchical"), (2, 3, 4)):
            # The report repeats metrics in per-category sections further down;
            # the first (overall) occurrence is the one the README publishes.
            out[strategy].setdefault(metric, float(m.group(group)))
    if not out["fixed"]:
        sys.exit(f"Could not parse the chunking table out of {path}")
    return out


def find(pattern: str, text: str, label: str) -> re.Match | None:
    m = re.search(pattern, text)
    if not m:
        failures.append(f"  NOT FOUND: {label}")
    return m


def phrase(pattern: str) -> str:
    """Make a prose pattern insensitive to where the markdown happens to wrap.

    Every literal run of whitespace becomes ``\\s+``. Without this, reflowing a
    paragraph breaks the check with NOT FOUND rather than a mismatch, which
    reads like a missing claim when nothing has actually changed. Capture groups
    contain no spaces, so they pass through untouched.
    """
    return r"\s+".join(pattern.split())


def main() -> None:
    strat_metrics = load_eval_report(EVAL_REPORT)
    ab = load(ABLATION_JSON)
    arms = ab["summary"]["arms"]
    deltas = ab["summary"]["deltas"]

    # ---------------------------------------------------------------- chunking
    # README:     | Fixed | 0.63 | **0.72** | 0.77 | **0.64** | **0.58** |
    # EVALUATION: the same, plus topic_coverage and a chunk count.
    #
    # Chunk counts are not checked: they come from the index build rather than
    # the evaluation artifacts, so there is nothing here to compare them with.
    # docs/EVALUATION.md says as much where it lists them.
    CHUNK_COLS = ["recall@5", "recall@10", "recall@20", "mrr", "ndcg@10"]
    for source, text, cols in (
        ("README", README, CHUNK_COLS),
        ("EVALUATION", EVALUATION, CHUNK_COLS + ["topic_coverage"]),
    ):
        for label, key in (("Fixed", "fixed"), ("Semantic", "semantic"),
                           ("Hierarchical", "hierarchical")):
            row = find(
                rf"\|\s*\*{{0,2}}{label}\*{{0,2}}\s*\|"
                + r"".join([r"\s*\*{0,2}(\d+\.\d+)\*{0,2}\s*\|"] * len(cols)),
                text, f"{source} chunking row {label}",
            )
            if row:
                for i, metric in enumerate(cols, start=1):
                    # Quoted to 3 decimals: several between-strategy gaps are
                    # smaller than 0.01, so two decimals would hide them.
                    check(f"{source} chunking {label} {metric}", num(row.group(i)),
                          strat_metrics[key][metric], 3)

    # Key Finding line
    m = find(phrase(r"\*\*Key Finding:\*\*.*?Recall@10: (\d+\.\d+), MRR: (\d+\.\d+)"),
             README, "Key Finding line")
    if m:
        check("Key Finding recall@10", num(m.group(1)), strat_metrics["semantic"]["recall@10"], 2)
        check("Key Finding mrr", num(m.group(2)), strat_metrics["semantic"]["mrr"], 2)

    # Interview/FAQ restatement
    m = find(phrase(r"Semantic chunking won with Recall@10 of (\d+\.\d+), MRR of "
                    r"(\d+\.\d+), and NDCG@10 of (\d+\.\d+)"),
             README, "FAQ restatement of chunking result")
    if m:
        for i, metric in enumerate(("recall@10", "mrr", "ndcg@10"), start=1):
            check(f"FAQ {metric}", num(m.group(i)), strat_metrics["semantic"][metric], 2)

    # FAQ's semantic-vs-fixed gap sentence
    m = find(phrase(r"\((\d+\.\d+) vs (\d+\.\d+) Recall@10 against semantic and fixed\)"),
             README, "FAQ semantic-vs-fixed gap")
    if m:
        check("FAQ gap semantic", num(m.group(1)), strat_metrics["semantic"]["recall@10"], 2)
        check("FAQ gap fixed", num(m.group(2)), strat_metrics["fixed"]["recall@10"], 2)

    # ---------------------------------------------------------------- ablation
    ARM_ROWS = {
        r"Dense semantic-only \(shipped default\)": ("dense", False),
        r"\+ BM25 fusion \(RRF\)": ("hybrid", False),
        r"\+ cross-encoder reranking": ("hybrid_rerank", False),
        r"\+ LLM query rewriting": ("full_stack", True),
    }
    # Bold markers may wrap the number alone or the whole cell including the CI.
    cell = (r"\s*\*{0,2}([−+-]?\d+\.\d+)\*{0,2}\s*\[\s*([−+-]?\d+\.\d+),\s*"
            r"([−+-]?\d+\.\d+)\s*\]\*{0,2}\s*\|")
    for source, text in (("README", README), ("EVALUATION", EVALUATION)):
        for pattern, (arm, is_llm) in ARM_ROWS.items():
            row = find(rf"\|\s*{pattern}\s*\|" + cell * 3, text,
                       f"{source} ablation row {arm}")
            if not row:
                continue
            for i, metric in enumerate(("recall@10", "mrr", "ndcg@10")):
                mean = num(row.group(1 + i * 3))
                lo, hi = num(row.group(2 + i * 3)), num(row.group(3 + i * 3))
                a = arms[arm][metric]
                lbl = f"{source} ablation {arm} {metric}"
                if is_llm:
                    check_loose(lbl, mean, a["mean"], LLM_MEAN_TOL)
                    check_loose(f"{lbl} CI-lo", lo, a["ci95"][0], LLM_CI_TOL)
                    check_loose(f"{lbl} CI-hi", hi, a["ci95"][1], LLM_CI_TOL)
                else:
                    check(lbl, mean, a["mean"], 3)
                    check(f"{lbl} CI-lo", lo, a["ci95"][0], 3)
                    check(f"{lbl} CI-hi", hi, a["ci95"][1], 3)

    # ------------------------------------------------------------------ deltas
    DELTA_ROWS = {
        r"BM25 fusion": ("hybrid - dense", False),
        r"Cross-encoder reranking": ("hybrid_rerank - hybrid", False),
        r"LLM query rewriting": ("full_stack - hybrid_rerank", True),
        r"Hybrid \+ reranking vs dense": ("hybrid_rerank - dense", False),
        r"Full stack vs dense": ("full_stack - dense", True),
    }
    # The delta tables live only in docs/EVALUATION.md; the README states the two
    # significant cumulative results in prose instead (checked further down).
    for pattern, (key, is_llm) in DELTA_ROWS.items():
        row = find(rf"\|\s*{pattern}\s*\|" + cell * 3, EVALUATION, f"delta row '{key}'")
        if not row:
            continue
        for i, metric in enumerate(("recall@10", "mrr", "ndcg@10")):
            mean = num(row.group(1 + i * 3))
            lo, hi = num(row.group(2 + i * 3)), num(row.group(3 + i * 3))
            d = deltas[key][metric]
            if is_llm:
                check_loose(f"EVALUATION delta {key} {metric}", mean, d["mean"],
                            LLM_MEAN_TOL)
                check_loose(f"EVALUATION delta {key} {metric} CI-lo", lo, d["ci95"][0],
                            LLM_CI_TOL)
                check_loose(f"EVALUATION delta {key} {metric} CI-hi", hi, d["ci95"][1],
                            LLM_CI_TOL)
            else:
                check(f"EVALUATION delta {key} {metric}", mean, d["mean"], 3)
                check(f"EVALUATION delta {key} {metric} CI-lo", lo, d["ci95"][0], 3)
                check(f"EVALUATION delta {key} {metric} CI-hi", hi, d["ci95"][1], 3)

    # ------------------------------------------------------------ prose claims
    rr = deltas["hybrid_rerank - hybrid"]
    cumulative = deltas["hybrid_rerank - dense"]

    # Both files make this claim: the README because it is the finding that
    # flipped two defaults, EVALUATION because it is the punchline of the
    # cumulative table above it.
    for source, text in (("README", README), ("EVALUATION", EVALUATION)):
        m = find(phrase(r"hybrid-plus-reranking path loses (\d+\.\d+) Recall@10 against "
                        r"dense alone, and the full stack loses (\d+\.\d+) NDCG@10"),
                 text, f"{source} cumulative-loss prose claim")
        if m:
            check(f"{source} prose cumulative recall@10", -num(m.group(1)),
                  cumulative["recall@10"]["mean"], 3)
            check_loose(f"{source} prose full-stack ndcg@10", -num(m.group(2)),
                        deltas["full_stack - dense"]["ndcg@10"]["mean"], LLM_MEAN_TOL)

    # The cross-check that the two harnesses agree: the ablation's dense arm and
    # the chunking table's semantic row are the same configuration, so the same
    # number has to come out of both artifacts.
    m = find(phrase(r"dense arm reproduces the chunking table's semantic row exactly "
                    r"\((\d+\.\d+) in both places\)"),
             EVALUATION, "dense-equals-chunking claim")
    if m:
        check("dense arm equals chunking semantic", num(m.group(1)),
              arms["dense"]["recall@10"]["mean"], 3)
        check("chunking semantic equals dense arm", num(m.group(1)),
              strat_metrics["semantic"]["recall@10"], 3)

    # ------------------------------------------------------------- DESIGN.md
    m = find(phrase(r"reranking's measured effect is ([−+-]?\d+\.\d+) MRR "
                    r"\[([−+-]?\d+\.\d+), ([−+-]?\d+\.\d+)\] and ([−+-]?\d+\.\d+) "
                    r"NDCG@10 \[([−+-]?\d+\.\d+), ([−+-]?\d+\.\d+)\]"),
             DESIGN, "DESIGN.md reranking numbers")
    if m:
        check("DESIGN reranking MRR", num(m.group(1)), rr["mrr"]["mean"], 3)
        check("DESIGN reranking MRR CI-lo", num(m.group(2)), rr["mrr"]["ci95"][0], 3)
        check("DESIGN reranking MRR CI-hi", num(m.group(3)), rr["mrr"]["ci95"][1], 3)
        check("DESIGN reranking NDCG", num(m.group(4)), rr["ndcg@10"]["mean"], 3)
        check("DESIGN reranking NDCG CI-lo", num(m.group(5)), rr["ndcg@10"]["ci95"][0], 3)
        check("DESIGN reranking NDCG CI-hi", num(m.group(6)), rr["ndcg@10"]["ci95"][1], 3)

    m = find(phrase(r"hybrid-plus-reranking path loses (\d+\.\d+) Recall@10 against "
                    r"plain dense"),
             DESIGN, "DESIGN.md cumulative claim")
    if m:
        check("DESIGN cumulative recall@10", -num(m.group(1)),
              cumulative["recall@10"]["mean"], 3)

    # --------------------------------------------------------- root README
    if ROOT_README_PATH.exists():
        root = ROOT_README_PATH.read_text(encoding="utf-8")
        m = find(phrase(r"Semantic chunking achieved the highest retrieval performance "
                        r"\(Recall@10: (\d+\.\d+), MRR: (\d+\.\d+)\)"),
                 root, "root README RAG headline")
        if m:
            check("root recall@10", num(m.group(1)), strat_metrics["semantic"]["recall@10"], 2)
            check("root mrr", num(m.group(2)), strat_metrics["semantic"]["mrr"], 2)
    else:
        failures.append(f"  NOT FOUND: root README at {ROOT_README_PATH}")

    # ------------------------------------------------------------------ report
    if failures:
        print(f"check-readme: {passes} OK, {len(failures)} PROBLEM(S)\n")
        print("\n".join(failures))
        sys.exit(1)
    print(f"check-readme: all {passes} published numbers match the generated artifacts.")


if __name__ == "__main__":
    main()

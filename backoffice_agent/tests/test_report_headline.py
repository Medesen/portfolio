"""The Stage 7 headline artifact, held to the committed evidence.

The strong pin is byte-equality: rebuilding the paired tables from the
committed nine-run campaign must reproduce the committed artifact
exactly, seeded bootstrap and all. The refusal tests keep the declared
run set honest: a directory whose config snapshot disagrees with its
declared role is refused, never quietly blended in.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "report_headline.py"

spec = importlib.util.spec_from_file_location("report_headline", SCRIPT)
assert spec and spec.loader
reporter = importlib.util.module_from_spec(spec)
sys.modules["report_headline"] = reporter
spec.loader.exec_module(reporter)


def test_the_committed_headline_matches_a_fresh_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Same evidence, same seed, same bytes: the committed artifact must
    be exactly what the committed runs produce, with LF endings."""
    monkeypatch.setattr(reporter, "OUT_DIR", tmp_path)
    assert reporter.main() == 0
    capsys.readouterr()
    for name in ("headline.txt", "headline.csv"):
        fresh = (tmp_path / name).read_bytes()
        assert b"\r" not in fresh
        committed = reporter.PROJECT_ROOT / "outputs" / "headline" / name
        assert committed.exists(), "run `make report-headline` and commit the artifact"
        assert committed.read_bytes() == fresh


def fake_run(parent: Path, name: str, **cfg_overrides) -> Path:
    run_dir = parent / name
    run_dir.mkdir(parents=True)
    cfg = {"system": "s2", "model_label": "gpt-5-mini", **cfg_overrides}
    (run_dir / "run.config.yaml").write_text(yaml.safe_dump(cfg))
    (run_dir / "episodes.jsonl").write_text("")
    return run_dir


def test_a_misdeclared_run_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter, "RUNS_DIR", tmp_path)
    fake_run(tmp_path, "s2-gpt-5-mini-20260803-000000")
    with pytest.raises(SystemExit, match="the run set is wrong"):
        reporter.checked_episodes("s2-gpt-5-mini-20260803-000000", "s0", "gpt-5-mini")


def test_an_injected_run_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reporter, "RUNS_DIR", tmp_path)
    fake_run(tmp_path, "s2-gpt-5-mini-20260803-000001", phantom_failure=True)
    with pytest.raises(SystemExit, match="injection layer"):
        reporter.checked_episodes("s2-gpt-5-mini-20260803-000001", "s2", "gpt-5-mini")


def test_the_declared_campaign_names_only_committed_runs() -> None:
    """Every directory the artifact is built from must exist in the
    tree, or a fresh clone cannot rebuild what the README quotes."""
    names = [name for repeat in reporter.WORKHORSE_REPEATS for name in repeat[1:]]
    names.extend(reporter.DEV_PAIR)
    for name in names:
        assert (reporter.RUNS_DIR / name / "episodes.jsonl").exists(), name

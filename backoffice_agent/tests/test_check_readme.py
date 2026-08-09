"""check_readme, proven to have teeth.

The positive half runs every check against the real committed tree and
requires zero mismatches (the same gate CI runs). The negative half
copies the minimal evidence set into a scratch root, perturbs a single
digit, and confirms the check fails: a checker that cannot fail is
documentation wearing a test's clothes.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_readme.py"

spec = importlib.util.spec_from_file_location("check_readme", SCRIPT)
assert spec and spec.loader
checker = importlib.util.module_from_spec(spec)
sys.modules["check_readme"] = checker
spec.loader.exec_module(checker)


def ladder_tree(tmp_path: Path) -> Path:
    """The minimal file set the ladder check reads, copied from the real
    committed tree into a scratch root the tests may damage."""
    root = tmp_path / "scratch"
    for rel in ("outputs/ladder/ladder.txt", "outputs/ladder/ladder.csv"):
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(checker.PROJECT_ROOT / rel, target)
    csv_text = (root / "outputs/ladder/ladder.csv").read_text()
    for line in csv_text.splitlines()[1:]:
        run_rel = line.rsplit(",", 1)[1]
        for name in ("report.json", "episodes.jsonl"):
            target = root / run_rel / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(checker.PROJECT_ROOT / run_rel / name, target)
    return root


def test_the_committed_tree_verifies_clean() -> None:
    """The live gate: every published number in the tree matches the
    committed artifact behind it, and there are enough claims for the
    check to mean something (the README's registration among them)."""
    chk = checker.Checker(checker.PROJECT_ROOT)
    checker.run_all(chk)
    assert chk.failures == []
    assert chk.passes > 600
    assert checker.PROJECT_README_CLAIMS_REGISTERED  # flipped with the README


def test_a_single_perturbed_digit_fails_the_check(tmp_path: Path) -> None:
    """The required negative: one digit changed in a published table is
    caught and named."""
    root = ladder_tree(tmp_path)
    table = root / "outputs/ladder/ladder.txt"
    text = table.read_text()
    assert text.count("70.0%") == 1  # DeepSeek's task success
    table.write_text(text.replace("70.0%", "71.0%"))
    chk = checker.Checker(root)
    checker.check_ladder(chk)
    assert any("ladder.txt [DeepSeek-V4-Flash]" in failure for failure in chk.failures)


def test_the_unperturbed_copy_passes_the_same_check(tmp_path: Path) -> None:
    """The control for the negative test: the same scratch tree passes
    untouched, so the failure above is the digit's doing."""
    chk = checker.Checker(ladder_tree(tmp_path))
    checker.check_ladder(chk)
    assert chk.failures == []


def test_missing_evidence_is_named_not_skipped(tmp_path: Path) -> None:
    """A published table citing a run directory the tree does not carry
    (the forgotten allow-list case) fails loudly with the path."""
    root = ladder_tree(tmp_path)
    victim = root / "outputs/runs/s2-gpt-5-20260809-133608/report.json"
    victim.unlink()
    chk = checker.Checker(root)
    checker.check_ladder(chk)
    assert any(
        "absent" in failure and "s2-gpt-5-20260809-133608" in failure for failure in chk.failures
    )


def test_a_readme_without_registered_claims_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The forget-guard, exercised at the un-flipped setting it guarded
    until the README landed: a README with no registered claims fails.
    The real flag is True now (the README exists and its claims live in
    check_readme_page); the guard logic itself must keep working for
    the day the checker is copied to a sibling project."""
    monkeypatch.setattr(checker, "PROJECT_README_CLAIMS_REGISTERED", False)
    root = tmp_path / "scratch2"
    root.mkdir()
    (root / "README.md").write_text("# backoffice agent\nTask success 70%.\n")
    chk = checker.Checker(root)
    checker.check_readmes(chk)
    assert any("PROJECT_README_CLAIMS_REGISTERED" in failure for failure in chk.failures)


def test_a_root_readme_mention_without_claims_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same guard for the portfolio root README, exercised at the
    un-flipped setting it held until the reconciliation of 2026-08-09
    registered the root entry's claims and flipped the flag."""
    monkeypatch.setattr(checker, "ROOT_README_CLAIMS_REGISTERED", False)
    parent = tmp_path / "portfolio"
    root = parent / "project"
    root.mkdir(parents=True)
    (parent / "README.md").write_text("Projects: backoffice_agent, others.\n")
    chk = checker.Checker(root)
    checker.check_readmes(chk)
    assert any("ROOT_README_CLAIMS_REGISTERED" in failure for failure in chk.failures)


def test_absent_readmes_are_not_a_failure(tmp_path: Path) -> None:
    root = tmp_path / "bare"
    root.mkdir()
    chk = checker.Checker(root)
    checker.check_readmes(chk)
    assert chk.failures == []


@pytest.mark.parametrize("artifact", ["ladder.txt", "ladder.csv"])
def test_the_ladder_artifacts_are_lf_only(artifact: str) -> None:
    """The committed artifacts must not regrow CRLF endings (the Stage
    12 lesson, pinned where the checker's own inputs are read)."""
    assert b"\r" not in (checker.PROJECT_ROOT / "outputs/ladder" / artifact).read_bytes()

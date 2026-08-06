"""The doctor command.

Worth testing rather than eyeballing, because its whole job is to tell a broken
setup apart from a broken idea before any money is spent. If it were wrong,
it would be wrong at exactly the moment somebody is trying to work out why
nothing works.
"""

from __future__ import annotations

import importlib
import sys

import pytest

from backoffice import config
from backoffice.cli import main

FAKE_KEY = "sk-ant-" + "api03-x7Kd9mQ2vL4nR8tP1wZ6yB3cF5hJ0aS"


@pytest.fixture
def no_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("ANTHROPIC_API_KEY", "AZURE_FOUNDRY_API_KEY", "AZURE_FOUNDRY_RESOURCE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("BACKOFFICE_LLM_BACKEND", raising=False)


@pytest.mark.usefixtures("no_credentials")
def test_doctor_succeeds_with_nothing_configured(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """It must work before setup exists, or it cannot diagnose that state.

    The missing path is created deliberately by pointing one constant at a
    location that cannot exist. The first version asserted on the real
    outputs/ directory being absent, which held right up until the first
    smoke run created it (2026-08-02): a test must not depend on which
    stages have run on this machine.
    """
    monkeypatch.setattr(config, "OUTPUTS_DIR", config.PROJECT_ROOT / "does-not-exist")
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "not built yet" in out
    # The workhorse is configuration, not disk state, so it reports its
    # 2026-08-02 choice even on a machine where nothing has been built.
    assert "workhorse model   gpt-5-mini" in out


@pytest.mark.usefixtures("no_credentials")
def test_doctor_reports_presence_and_never_the_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A diagnostic that prints part of a key ends up pasted into a bug report."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out

    assert "ANTHROPIC_API_KEY            set" in out
    assert FAKE_KEY not in out
    for fragment in ("sk-ant", "x7Kd9mQ2", FAKE_KEY[-8:]):
        assert fragment not in out


@pytest.mark.usefixtures("no_credentials")
def test_doctor_resolves_every_candidate_through_the_real_factory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """So broken wiring surfaces here rather than halfway through a paid run."""
    main(["doctor"])
    out = capsys.readouterr().out
    for candidate in config.BAKEOFF_CANDIDATES:
        assert candidate.label in out
    # All three candidates resolve through the OpenAI-protocol adapter. The
    # Anthropic adapter no longer serves any configured model (the dev route
    # moved to Foundry, 2026-07-31) and is exercised in test_llm.py instead.
    assert "OpenAICompatibleClient" in out
    assert "UNRESOLVED" not in out
    assert "dev model" in out
    assert config.DEV_MODEL.label in out


@pytest.mark.usefixtures("no_credentials")
def test_doctor_reports_the_verification_state(capsys: pytest.CaptureFixture[str]) -> None:
    """The line between wire-verified fact and open assumption moved four
    times in one day. Doctor states where it stands, so a reader does not
    have to reconstruct it from probe transcripts."""
    main(["doctor"])
    assert "confirmed on the wire" in capsys.readouterr().out


@pytest.mark.usefixtures("no_credentials")
def test_a_bad_backend_in_the_environment_exits_nonzero_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A config tool should not greet you with a stack trace."""
    monkeypatch.setenv("BACKOFFICE_LLM_BACKEND", "openrouter")
    assert main(["doctor"]) == 1
    assert "configuration error" in capsys.readouterr().err


def test_version_is_reported() -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0


def test_an_unknown_command_is_refused() -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["teleport"])
    assert exit_info.value.code != 0


@pytest.mark.usefixtures("no_credentials")
def test_doctor_still_prints_a_table_when_one_candidate_is_unwireable(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Doctor is what you run when things are broken, so it has to survive
    being broken. A crash here would hide every other row."""

    def explode(*_args, **_kwargs):
        raise ValueError("no adapter for that")

    monkeypatch.setattr("backoffice.cli.build_client", explode)
    assert main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "UNRESOLVED" in out
    assert out.count("UNRESOLVED") == len(config.BAKEOFF_CANDIDATES)


# --- the Hydra command router -----------------------------------------------


def test_a_hydra_command_swaps_argv_for_hydra_and_restores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hydra reads sys.argv directly rather than taking arguments, so the
    router hands it everything after the command name and must put the
    original back afterwards, or the second command in one process would see
    the first command's arguments."""
    seen: dict[str, list[str]] = {}

    class FakeCommandModule:
        @staticmethod
        def main() -> None:
            seen["argv"] = list(sys.argv)

    original_argv = list(sys.argv)
    monkeypatch.setattr(importlib, "import_module", lambda _name: FakeCommandModule)
    assert main(["data", "seed=123", "customers=50"]) == 0
    assert seen["argv"][1:] == ["seed=123", "customers=50"]
    assert sys.argv == original_argv


def test_the_data_command_builds_a_world_end_to_end(
    tmp_path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Stage 1's Done-when, taken literally: `backoffice data seed=123
    customers=50` runs through Hydra, and the output names the database, its
    config snapshot and its content hash."""
    db_path = tmp_path / "cli.db"
    assert main(["data", "seed=123", "customers=50", "orders=80", f"db_path={db_path}"]) == 0
    out = capsys.readouterr().out
    assert "world built" in out
    assert "content sha256" in out
    assert db_path.exists()
    assert db_path.with_name(db_path.name + ".config.yaml").exists()

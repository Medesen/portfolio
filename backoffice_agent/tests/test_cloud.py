"""The results exit path: run artifacts up to Blob Storage.

Entirely offline: a fake container client records what would be uploaded,
which pins the blob naming (run-directory prefix) and the idempotent
overwrite without touching Azure.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backoffice.cli import main as cli_main
from backoffice.cloud import upload_run


class FakeContainerClient:
    def __init__(self) -> None:
        self.blobs: dict[str, bytes] = {}
        self.overwrites: list[bool] = []

    def upload_blob(self, name: str, data: Any, overwrite: bool) -> None:
        self.blobs[name] = data.read()
        self.overwrites.append(overwrite)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "s2-gpt-5-mini-20260803-999999"
    (directory / "nested").mkdir(parents=True)
    (directory / "report.txt").write_text("episodes: 2")
    (directory / "nested" / "calls.jsonl").write_text('{"call": 1}\n')
    return directory


def test_every_file_uploads_under_the_run_directory_prefix(run_dir: Path) -> None:
    """The prefix is what keeps nine committed runs apart in one container,
    exactly as outputs/runs/ keeps them apart on disk."""
    fake = FakeContainerClient()
    names = upload_run(run_dir, "https://example.blob.core.windows.net/runs", fake)
    assert names == [
        "s2-gpt-5-mini-20260803-999999/nested/calls.jsonl",
        "s2-gpt-5-mini-20260803-999999/report.txt",
    ]
    assert fake.blobs["s2-gpt-5-mini-20260803-999999/report.txt"] == b"episodes: 2"


def test_uploads_overwrite_so_a_retried_job_is_idempotent(run_dir: Path) -> None:
    """A job that dies between blobs is simply re-run; the second pass must
    replace, never collide."""
    fake = FakeContainerClient()
    upload_run(run_dir, "https://example.blob.core.windows.net/runs", fake)
    assert fake.overwrites and all(fake.overwrites)


def test_the_upload_command_refuses_plainly_without_a_destination(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], run_dir: Path
) -> None:
    # An empty string reads as unset, and (unlike deleting the variable) the
    # emptiness survives a real .env on the machine: load_dotenv never
    # overrides a variable that already exists.
    monkeypatch.setenv("AZURE_RESULTS_CONTAINER_URL", "")
    assert cli_main(["upload", str(run_dir)]) == 1
    assert "AZURE_RESULTS_CONTAINER_URL" in capsys.readouterr().err


def test_the_upload_command_wires_settings_to_the_uploader(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], run_dir: Path
) -> None:
    monkeypatch.setenv("AZURE_RESULTS_CONTAINER_URL", "https://example.blob.core.windows.net/runs")
    seen: dict[str, Any] = {}

    def fake_upload(run_directory: Path, url: str) -> list[str]:
        seen["run_dir"] = run_directory
        seen["url"] = url
        return ["a/report.txt"]

    monkeypatch.setattr("backoffice.cli.upload_run", fake_upload)
    assert cli_main(["upload", str(run_dir)]) == 0
    assert seen["run_dir"] == run_dir
    assert seen["url"].endswith("/runs")
    assert "uploaded a/report.txt" in capsys.readouterr().out


def test_a_missing_run_directory_is_refused(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setenv("AZURE_RESULTS_CONTAINER_URL", "https://example.blob.core.windows.net/runs")
    assert cli_main(["upload", str(tmp_path / "absent")]) == 1
    assert "not a run directory" in capsys.readouterr().err

"""The secret checker is only worth having if it catches things.

Every key-shaped string below is assembled at runtime from fragments, so that
no line of this file matches the patterns it is testing. That is not
decoration. Written as plain literals, this file trips the checker on four
lines, and the obvious fix is four allowlist markers, which quietly excuses the
one file whose job is to prove the checker works. The checker caught exactly
that while this file was being staged.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_no_secrets.py"

spec = importlib.util.spec_from_file_location("check_no_secrets", SCRIPT)
assert spec and spec.loader
checker = importlib.util.module_from_spec(spec)
sys.modules["check_no_secrets"] = checker
spec.loader.exec_module(checker)


CREDENTIALS = [
    pytest.param('key = "sk-ant-' + "api03-" + 'x7Kd9mQ2vL4nR8tP1wZ6yB3cF5hJ0aS"', id="anthropic"),
    pytest.param('key = "sk-' + "proj-" + '9Fh2Kd8Lm4Nq7Rt1Vx5Zb3Cy6Ge0Ja"', id="openai"),
    pytest.param('key = "AIza' + "Sy" + 'D9fK2mL8nQ4rT7vX1zB5cH3jN6pW0aE"', id="google"),
    # The one a probe caught: an underscore is a word character, so a leading
    # \b in the pattern refused to match inside a screaming-snake variable name,
    # which is the shape of every credential name this project uses.
    pytest.param(
        'AZURE_FOUNDRY_API_KEY = "' + "8f3a9b2c7d1e4f6a0b5c8d2e9f3a7b1c" + '"',
        id="underscored-name",
    ),
    pytest.param(
        "ANTHROPIC_API_KEY=" + "aB3xK9mQ7pL2nR8tV4wZ6yC1dF5gH0j", id="unquoted-dotenv-shape"
    ),
    pytest.param('password: "' + 'hunter2IsNotEnough7chars"', id="password"),
    pytest.param("-----BEGIN RSA " + "PRIVATE KEY-----", id="private-key-block"),
]

DECOYS = [
    pytest.param("safe_token = request_id_context.set(request_id)", id="identifier-named-token"),
    pytest.param('api_key = os.environ["ANTHROPIC_API_KEY"]', id="read-from-environment"),
    pytest.param('secret = "REPLACE_WITH_YOUR_REAL_KEY"', id="screaming-snake-placeholder"),
    pytest.param('service_token = "your-secret-token"', id="placeholder-word"),
    pytest.param("self.api_key = settings.anthropic_api_key", id="attribute-access"),
    pytest.param("token = 42", id="short-value"),
    # A value followed by "(" is a call, not a literal. Both shapes below are
    # Stage 8's keyless credential object, flagged by the hook 2026-08-06.
    pytest.param("self._credential = DefaultAzureCredential()", id="constructor-call"),
    pytest.param("upload(url, credential=DefaultAzureCredential())", id="constructor-as-keyword"),
]


@pytest.mark.parametrize("line", CREDENTIALS)
def test_credentials_are_caught(line: str) -> None:
    assert checker.scan_text(line), f"missed a credential: {line}"


@pytest.mark.parametrize("line", DECOYS)
def test_decoys_are_ignored(line: str) -> None:
    assert not checker.scan_text(line), f"false positive: {line}"


def test_allowlist_marker_suppresses_a_hit() -> None:
    line = 'key = "sk-ant-' + "api03-" + 'x7Kd9mQ2vL4nR8tP1wZ6yB3cF5hJ0aS"'
    assert checker.scan_text(line)
    assert not checker.scan_text(f"{line}  # {checker.ALLOWLIST_MARKER}")


@pytest.mark.parametrize(
    "path",
    [".env", "backoffice_agent/.env", "backoffice_agent/.env.local", ".env.production"],
)
def test_environment_files_are_refused_by_name(path: str, tmp_path: Path) -> None:
    problems = checker.check_paths([path], tmp_path)
    assert any("must never be committed" in p for p in problems)


def test_env_example_is_allowed(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("ANTHROPIC_API_KEY=\n", encoding="utf-8")
    assert checker.check_paths([".env.example"], tmp_path) == []


def test_the_repository_is_currently_clean() -> None:
    """Guards against a credential arriving through a path the hook missed.

    The hook only sees staged changes, so anything committed with --no-verify,
    merged in, or added before the hook was installed would slip past it. This
    walks every tracked file instead.
    """
    root = checker.repo_root()
    problems = checker.check_paths(checker.tracked_files(), root)
    assert problems == [], "tracked files contain something credential-shaped:\n" + "\n".join(
        problems
    )

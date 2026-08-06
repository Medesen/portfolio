#!/usr/bin/env python3
"""Refuse to commit anything that looks like a credential.

Why this exists. A key committed even once to a public repository is
compromised permanently: deleting the file removes it from the working tree
but leaves the value in the git history, where anyone with the clone can read
it back out. Rotating the key is then the only real fix. The cheap defence is
to never let it in, so this runs before the commit rather than after.

Two ways to run it:

    scripts/check_no_secrets.py           scan the staged changes (the hook)
    scripts/check_no_secrets.py --all     scan every tracked file in the repo

Install the git hook that calls it with scripts/install_hooks.sh.

Escape hatch. A line ending in the marker below is skipped, so a file that
legitimately needs to show a key-shaped string (documentation of a format, a
test fixture) can say so. Using it leaves the marker visible in the diff,
which is the point: an exception you can see is safer than a check you turned
off.

    some_key = "sk-ant-EXAMPLE"  # pragma: allowlist secret
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ALLOWLIST_MARKER = "pragma: allowlist secret"

# Each entry is (human-readable name, pattern). Patterns are deliberately
# shaped around real credential formats rather than "long random-looking
# string", because the second kind matches git SHAs, base64 test fixtures and
# hashes, and a check that cries wolf gets switched off within a week.
PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Anthropic API key", re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")),
    ("OpenAI API key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_\-]{32,}")),
    ("Google API key", re.compile(r"AIza[A-Za-z0-9_\-]{30,}")),
    ("private key block", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "Azure storage connection string",
        # The marker is needed because this pattern matches its own source.
        re.compile(
            r"(?i)DefaultEndpointsProtocol=.{0,200}?AccountKey="  # pragma: allowlist secret
        ),
    ),
]

# Anything assigned to a credential-shaped name. Kept separate from PATTERNS
# because matching the name alone is far too noisy: `token = make_token(req)`
# is not a secret. The value has to survive two further filters below.
#
# Note there is no \b at the front. An underscore counts as a word character,
# so a leading \b refuses to match inside AZURE_FOUNDRY_API_KEY, which is the
# exact shape of every variable name this project uses. A probe caught that.
#
# The trailing lookahead refuses a value followed by "(": that is a call,
# not a literal (credential=DefaultAzureCredential() is Stage 8's keyless
# story, and this hook flagged it 2026-08-06). The lookahead also refuses
# the value class's own characters, or backtracking would shorten the match
# by one and sneak past the parenthesis test.
CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|passwd|credential)\b"
    r"\s*[:=]\s*[\"']?([A-Za-z0-9/+_\-]{16,})(?![A-Za-z0-9/+_\-(])"
)

# Values that shout that they are not real. Real credentials are randomly
# generated, so they do not contain English words and are not screaming snake
# case. Screaming snake case alone is enough: YOUR_ACTUAL_TOKEN is a template,
# never a key.
PLACEHOLDER = re.compile(
    r"(?i)your|replace|placeholder|changeme|change_me|example|dummy|redacted"
    r"|insert|xxx|\.\.\."
)
SCREAMING_SNAKE = re.compile(r"^[A-Z0-9_\-]+$")


def looks_random(value: str) -> bool:
    """True if a string has the shape of a generated credential.

    The test is deliberately crude: real keys mix letters with digits, or are
    long and mixed case. Identifiers that happen to sit next to the word
    `token` are neither, which is what this exists to filter out.
    """
    has_digit = any(c.isdigit() for c in value)
    has_alpha = any(c.isalpha() for c in value)
    mixed_case = value != value.lower() and value != value.upper()
    return (has_digit and has_alpha) or (mixed_case and len(value) >= 20)


def is_credential_value(value: str) -> bool:
    if PLACEHOLDER.search(value) or SCREAMING_SNAKE.match(value):
        return False
    return looks_random(value)


# Filenames that must never be staged at all, whatever is inside them.
FORBIDDEN_PATHS: list[tuple[str, re.Pattern[str]]] = [
    ("environment file", re.compile(r"(^|/)\.env$")),
    ("environment file", re.compile(r"(^|/)\.env\.(?!example$)[^/]+$")),
]

# Binary and vendored content is skipped: scanning it is slow and every hit is
# a false positive.
SKIP_SUFFIXES = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".ico",
    ".pdf",
    ".zip",
    ".gz",
    ".tar",
    ".whl",
    ".so",
    ".pyc",
    ".db",
    ".sqlite",
    ".sqlite3",
    ".parquet",
    ".npy",
}
SKIP_DIR_PARTS = {".git", "node_modules", ".venv", "__pycache__", "corpus"}


def _git(*args: str) -> str:
    """Run a git command from the repository root and return its output."""
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def repo_root() -> Path:
    return Path(_git("rev-parse", "--show-toplevel").strip())


def staged_files() -> list[str]:
    """Paths staged for commit, excluding deletions."""
    out = _git("diff", "--cached", "--name-only", "--diff-filter=ACM")
    return [line for line in out.splitlines() if line]


def tracked_files() -> list[str]:
    return [line for line in _git("ls-files").splitlines() if line]


def should_skip(path: str) -> bool:
    p = Path(path)
    if p.suffix.lower() in SKIP_SUFFIXES:
        return True
    return any(part in SKIP_DIR_PARTS for part in p.parts)


def scan_text(text: str) -> list[tuple[int, str, str]]:
    """Return (line number, pattern name, the offending line) for each hit."""
    hits: list[tuple[int, str, str]] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if ALLOWLIST_MARKER in line:
            continue
        matched = False
        for name, pattern in PATTERNS:
            if pattern.search(line):
                hits.append((lineno, name, line.strip()))
                matched = True
                break
        if matched:
            continue
        assignment = CREDENTIAL_ASSIGNMENT.search(line)
        if assignment and is_credential_value(assignment.group(2)):
            hits.append((lineno, "credential assignment", line.strip()))
    return hits


def check_paths(paths: list[str], root: Path) -> list[str]:
    """Check a list of repo-relative paths. Returns human-readable problems."""
    problems: list[str] = []

    for path in paths:
        for name, pattern in FORBIDDEN_PATHS:
            if pattern.search(path):
                problems.append(f"{path}: {name} must never be committed")

    for path in paths:
        if should_skip(path):
            continue
        full = root / path
        if not full.is_file():
            continue
        try:
            text = full.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, name, line in scan_text(text):
            snippet = line if len(line) <= 100 else line[:97] + "..."
            problems.append(f"{path}:{lineno}: looks like a {name}: {snippet}")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all",
        action="store_true",
        help="scan every tracked file instead of only the staged changes",
    )
    args = parser.parse_args()

    root = repo_root()
    paths = tracked_files() if args.all else staged_files()
    problems = check_paths(paths, root)

    if not problems:
        return 0

    print("Commit refused: something in here looks like a credential.\n", file=sys.stderr)
    for problem in problems:
        print(f"  {problem}", file=sys.stderr)
    print(
        "\nIf this is a false positive, append this marker to the line:\n"
        f"    # {ALLOWLIST_MARKER}\n"
        "If it is a real key: do not commit it, and rotate it if it has ever\n"
        "been pushed anywhere.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())

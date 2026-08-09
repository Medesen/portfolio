"""Measure the full world dump's size in tokens, under a candidate tokeniser.

Why this exists (plan review, finding H5): the plan claims the world is too
big to hand to a model whole, which is what forces selective lookup through
tools. On 256k-token context windows "does not fit" is probably false, so the
honest, checkable form of the claim is a number: this many tokens to dump the
whole database, against this cost and latency per call. The README states the
measured number; this script is how it was produced and how a sceptic
reproduces it.

The tokeniser is o200k_base, the encoding gpt-5-mini bills by, because it is
the one candidate tokeniser with a public offline implementation (tiktoken).
DeepSeek's and Kimi's tokenisers differ, so the number is indicative for
them, not exact; the point is the order of magnitude.

Needs the dev extra (tiktoken) and, on first run only, network access to
fetch the encoding's vocabulary file, which tiktoken then caches locally.

Usage: .venv/bin/python scripts/measure_dump_tokens.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from backoffice import config
from backoffice.db.schema import connect
from backoffice.db.snapshot import canonical_dump


def main() -> int:
    try:
        import tiktoken  # noqa: PLC0415
    except ImportError:
        print("tiktoken is not installed; run  make setup  (it is in the dev extra)")
        return 1

    if not config.DATABASE_PATH.exists():
        print("no database; run  make data  first")
        return 1

    encoding = tiktoken.get_encoding("o200k_base")

    conn = connect(str(config.DATABASE_PATH))
    try:
        dump = canonical_dump(conn)
    finally:
        conn.close()
    dump_tokens = len(encoding.encode(dump))

    policy_text = "\n\n".join(path.read_text() for path in sorted(config.POLICIES_DIR.glob("*.md")))
    policy_tokens = len(encoding.encode(policy_text))

    print("Token counts under o200k_base (gpt-5-mini's encoding):")
    print(f"  full database dump   {dump_tokens:>9,} tokens  ({len(dump):,} characters)")
    print(f"  all policy documents {policy_tokens:>9,} tokens")
    print(f"  together             {dump_tokens + policy_tokens:>9,} tokens")
    print()
    per_mtok = config.DEV_MODEL.input_price_per_mtok
    cost = (dump_tokens + policy_tokens) / 1_000_000 * per_mtok
    print(
        f"Sending that on every call of an eight-call episode, at the cheapest\n"
        f"candidate's input rate (${per_mtok}/Mtok), would cost about\n"
        f"${cost * 8:.2f} per episode before any output tokens. That, not context\n"
        f"length, is what makes selective lookup through tools the only sane\n"
        f"design, and it is the number the README should state."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

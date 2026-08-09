"""One real call to each deployed candidate, to settle the last two assumptions.

Everything else about the candidates has been verified from catalogues and
pricing pages. Two facts can only come from the wire:

  Which protocol Foundry actually serves DeepSeek-V4-Flash and Kimi-K2.6
  over. The catalogue's `format` field names the publisher, not the protocol.
  Config assumes both speak the OpenAI protocol; one successful round trip
  through our own adapter settles it.

  Whether any candidate does internal reasoning by default, which the design
  forbids in the workhorse (PLAN.md 1.2). The neutral ChatResponse drops
  provider-specific fields on purpose, so a second, raw call reads the wire
  reply directly and reports anything reasoning-shaped: hidden thinking text,
  a reasoning token count, or far more billed output than visible text.

Where a model reasons by default and its publisher documents an off switch,
the probe tries the switch as one further call, because whether Foundry's
gateway forwards a non-standard body field is again something only the wire
can answer. See SWITCH_TRIALS below.

This script spends real money: two tiny calls per candidate, plus one per
documented off-switch trial, a fraction of a cent in total, and it prints the
measured cost of every call. It needs
AZURE_FOUNDRY_RESOURCE and AZURE_FOUNDRY_API_KEY, from the environment or
from .env. It is run by hand, on purpose; no Makefile target calls it.
"""

from __future__ import annotations

import sys
from typing import Any

from backoffice import config
from backoffice.config_models import ModelSpec
from backoffice.llm import build_client
from backoffice.llm.types import Message, Role, Usage

PROMPT = "Reply with exactly one word: pong"
MAX_TOKENS = 256

# Keys of the wire message that carry no reasoning evidence. Anything else
# that comes back non-empty is printed, because unexpected fields are exactly
# what this probe exists to see.
EXPECTED_MESSAGE_KEYS = frozenset(
    {"role", "content", "tool_calls", "refusal", "annotations", "audio", "function_call"}
)

# Off switches to try against models that reason by default, one extra call
# each. Parameter names come from the publisher's own documentation, never
# guessed: Moonshot's platform docs give `"thinking": {"type": "disabled"}`
# for kimi-k2.6 (platform.kimi.ai, read 2026-07-30). Whether Foundry's
# gateway forwards a non-standard body field is exactly what only the wire
# can answer. Non-standard fields must travel inside the SDK's extra_body,
# or the client rejects them before any network call is made.
SWITCH_TRIALS: dict[str, list[dict[str, Any]]] = {
    "Kimi-K2.6": [
        # Moonshot's documented switch. Foundry's gateway rejected it on
        # 2026-07-30, "Unrecognized request argument supplied: thinking".
        # Kept so the record of what was tried stays runnable.
        {"extra_body": {"thinking": {"type": "disabled"}}},
        # reasoning_effort travels through the gateway to Kimi's serving
        # stack (SGLang, named in a traceback), which rejected the OpenAI
        # vocabulary "minimal" while naming its own: none, low, medium,
        # high, max. VERIFIED 2026-07-30: with "none", reasoning_content
        # disappears and the reply bills 3 output tokens against 84 at
        # defaults. Now the setting in Kimi's extra_params; kept here as
        # the runnable record.
        {"reasoning_effort": "none"},
    ],
}


def probe(candidate: ModelSpec) -> float:
    client = build_client(candidate, config.load_settings())
    print(f"== {candidate.label}")
    print(f"   adapter     {type(client).__name__}")
    total = 0.0

    # Call one, through our own adapter, with the candidate's extra_params
    # applied: our configured experimental conditions. If this returns a
    # sensible reply, the deployment answers the protocol config claims it
    # speaks. A failure here is a finding, so the raw call below still runs.
    try:
        response = client.chat([Message(role=Role.USER, content=PROMPT)], max_tokens=MAX_TOKENS)
    except Exception as exc:  # the error text is the data, keep going
        print(f"   adapter call FAILED  {type(exc).__name__}: {exc}")
    else:
        usage = response.usage
        total += response.cost_usd
        print(f"   reply       {response.text!r}")
        print(f"   stop        {response.stop_reason}")
        print(
            f"   tokens      in={usage.input_tokens} cached={usage.cache_read_tokens} "
            f"out={usage.output_tokens}"
        )
        print(f"   cost        ${response.cost_usd:.6f}   latency {response.latency_s:.2f}s")

    # Call two, raw, at platform defaults with none of our extra_params. The
    # reasoning evidence lives in the provider-specific fields the neutral
    # types deliberately drop, and the gap between this call's billed output
    # and call one's shows what our configured conditions actually changed.
    total += raw_call(client, candidate, "raw call at platform defaults", {})

    # Then any documented off switch, tried on the same wire. A 400 means
    # the gateway rejects the field; reasoning content still present means
    # it ignores the field; absence means the switch works.
    for trial in SWITCH_TRIALS.get(candidate.label, []):
        try:
            total += raw_call(client, candidate, f"switch trial {trial}", trial)
        except Exception as exc:  # a rejection is an answer too
            print(f"   -- switch trial {trial}")
            print(f"   FAILED      {type(exc).__name__}: {exc}")
    return total


def raw_call(client: Any, candidate: ModelSpec, heading: str, extra: dict[str, Any]) -> float:
    """One raw call, reported in full. Returns its measured cost."""
    raw = client.client.chat.completions.create(
        model=candidate.model_id,
        messages=[{"role": "user", "content": PROMPT}],
        max_completion_tokens=MAX_TOKENS,
        **extra,
    )
    dumped = raw.model_dump()
    message = dumped["choices"][0]["message"]
    raw_usage = dumped.get("usage") or {}

    extras = {k: v for k, v in message.items() if k not in EXPECTED_MESSAGE_KEYS and v}
    details = raw_usage.get("completion_tokens_details") or {}
    visible_chars = len(message.get("content") or "")
    billed_out = raw_usage.get("completion_tokens", 0) or 0
    reasoning_tokens = details.get("reasoning_tokens") or 0

    print(f"   -- {heading}")
    print(f"   raw extras  {extras or 'none'}")
    print(f"   out detail  {details or 'none'}")
    print(f"   visible     {visible_chars} reply chars against {billed_out} billed output tokens")

    reasoning_shaped = reasoning_tokens > 0 or any(
        "reason" in key or "think" in key for key in extras
    )
    verdict = "EVIDENCE SEEN, read the lines above" if reasoning_shaped else "none seen"
    print(f"   reasoning   {verdict}")

    cached = (raw_usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return candidate.cost_usd(
        Usage(
            input_tokens=max((raw_usage.get("prompt_tokens", 0) or 0) - cached, 0),
            output_tokens=billed_out,
            cache_read_tokens=cached,
        )
    )


def main() -> int:
    # With no arguments: the three bake-off candidates, the original
    # campaign. With label arguments: exactly those models, which is how
    # Stage 12's new deployments get their switches verified before any
    # arm spends real money (e.g. `probe_models.py gpt-5 gpt-5-minimal
    # gpt-5-nano` checks default reasoning, the minimal switch, and the
    # nano deployment in one sitting).
    known = {spec.label: spec for spec in (*config.BAKEOFF_CANDIDATES, *config.LADDER_MODELS)}
    labels = sys.argv[1:]
    unknown = [label for label in labels if label not in known]
    if unknown:
        print(f"unknown label(s): {', '.join(unknown)}. Known: {', '.join(sorted(known))}")
        return 2
    specs = [known[label] for label in labels] if labels else list(config.BAKEOFF_CANDIDATES)
    total = 0.0
    failures = 0
    for candidate in specs:
        try:
            total += probe(candidate)
        except Exception as exc:  # a failing probe is the finding, keep going
            failures += 1
            print(f"   FAILED      {type(exc).__name__}: {exc}")
        print()
    print(f"total measured spend: ${total:.6f}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

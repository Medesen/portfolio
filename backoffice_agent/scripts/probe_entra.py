"""Does the OpenAI-protocol route accept an Entra ID token instead of a key?

Stage 8 wants the Azure job to authenticate with a token obtained through its
managed identity, so the job never handles an API key at all. That was
verified on 2026-07-29 for the Anthropic SDK route, which no configured model
uses. All three candidates speak the OpenAI protocol at `.../openai/v1` on an
AIServices resource, and whether THAT route accepts Entra ID tokens, for the
Azure OpenAI model and for the partner models alike, has never been checked
(plan review finding M2). This probe answers it: one minimal call per
deployment, authenticated with a token where the key would normally go.

The call goes through the raw SDK client rather than our adapter, on purpose:
the adapter refuses to start without AZURE_FOUNDRY_API_KEY, by design, and
the probe's whole question is the route with no key at all. The OpenAI SDK
sends whatever is passed as `api_key` in an `Authorization: Bearer` header,
which is exactly how an Entra ID token is presented.

The token comes from the shell's `az login` identity, is held in memory, and
is never printed and never written anywhere. Three outcomes are possible per
deployment, and the probe says which it saw:

  accepted   - a reply came back: the route takes tokens for this deployment.
  role gap   - HTTP 401/403 with wording about permissions or roles: the
               route understood the token but this identity lacks a
               data-plane role on the resource. That is an authorisation
               gap on our side, not a refusal of the mechanism. Grant the
               role and re-run.
  no tokens  - HTTP 401 rejecting the credential itself: this deployment
               does not take Entra ID tokens, and the job's fallback design
               (the managed identity reading the key from Key Vault) stands.

This script spends real money: one tiny call per candidate, a fraction of a
cent in total, and it prints the measured cost of every call. It needs
AZURE_FOUNDRY_RESOURCE (from the environment or .env; the key is not needed)
and a shell that is logged in with `az login`. It is run by hand, on purpose;
no Makefile target calls it.

RUN BY THE OWNER 2026-08-03, after a one-time grant of "Cognitive Services
User" to their identity (Owner alone is control-plane and carries no
data-plane rights): all three deployments ACCEPTED the token, $0.000056
total. So the job authenticates with its managed identity end to end, no
key and no Key Vault anywhere. PLAN.md's Stage 8 build record carries the
verdict; this script stays the runnable form of the check.
"""

from __future__ import annotations

import json
import subprocess
import sys

from openai import OpenAI

from backoffice import config
from backoffice.config_models import ModelSpec
from backoffice.llm.types import Usage

PROMPT = "Reply with exactly one word: pong"
MAX_TOKENS = 256
CALL_TIMEOUT_S = 120.0

# The audience Azure expects for its AI services data plane. A token minted
# for this scope is what a managed identity would present from inside the
# Container Apps job; the probe presents one minted from the owner's own
# `az login` identity, which answers the same protocol question.
ENTRA_SCOPE = "https://cognitiveservices.azure.com/.default"

# Wording that distinguishes "you lack a role" from "tokens are not taken
# here". Azure's authorisation failures name the missing permission or the
# principal; a rejection of the mechanism talks about the credential itself.
ROLE_GAP_MARKERS = ("permission", "authoriz", "authoris", "role", "principal", "rbac")


def entra_token() -> str:
    """One token from the shell's az login identity, held in memory only."""
    try:
        completed = subprocess.run(
            ["az", "account", "get-access-token", "--scope", ENTRA_SCOPE, "--output", "json"],
            capture_output=True,
            text=True,
            check=True,
        )
    except FileNotFoundError:
        sys.exit("az is not on PATH; the probe needs a shell with an az login identity.")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"az could not mint a token (is this shell logged in?): {exc.stderr.strip()}")
    return json.loads(completed.stdout)["accessToken"]


def interpret(status: int | None, text: str) -> str:
    """The plain-language reading of a refusal, printed beside it."""
    lowered = text.lower()
    if status in (401, 403) and any(marker in lowered for marker in ROLE_GAP_MARKERS):
        return (
            "role gap: the route understood the token but this identity lacks a"
            " data-plane role on the resource. Grant 'Cognitive Services User' and"
            " re-run (assignments can take a few minutes to propagate)."
        )
    if status == 401:
        return (
            "no tokens: the route rejected the credential itself, so this deployment"
            " does not take Entra ID tokens. The Key Vault fallback stands."
        )
    return "not an authentication verdict; read the detail line above."


def probe(client: OpenAI, candidate: ModelSpec) -> tuple[bool, float]:
    """One call under the candidate's configured conditions. Returns
    (token accepted, measured cost)."""
    print(f"== {candidate.label}")
    try:
        response = client.chat.completions.create(
            model=candidate.model_id,
            messages=[{"role": "user", "content": PROMPT}],
            max_completion_tokens=MAX_TOKENS,
            **(candidate.extra_params or {}),
        )
    except Exception as exc:  # the error text is the data, keep going
        status = getattr(exc, "status_code", None)
        print(f"   REFUSED     {type(exc).__name__} (HTTP {status})")
        print(f"   detail      {exc}")
        print(f"   reading     {interpret(status, str(exc))}")
        return False, 0.0

    message = response.choices[0].message
    raw_usage = response.usage
    prompt_tokens = getattr(raw_usage, "prompt_tokens", 0) or 0
    details = getattr(raw_usage, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
    cost = candidate.cost_usd(
        Usage(
            input_tokens=max(prompt_tokens - cached, 0),
            output_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
            cache_read_tokens=cached,
        )
    )
    print(f"   ACCEPTED    reply {(message.content or '')!r}")
    print(f"   cost        ${cost:.6f}")
    return True, cost


def main() -> int:
    settings = config.load_settings()
    base_url = settings.foundry_openai_base_url
    if not base_url:
        sys.exit("AZURE_FOUNDRY_RESOURCE is not set, so there is no route to probe.")
    print(f"probing {base_url} with an Entra ID token in place of the key\n")

    client = OpenAI(
        api_key=entra_token(),
        base_url=base_url,
        max_retries=0,  # a refusal is the finding; retrying it would only blur the reading
        timeout=CALL_TIMEOUT_S,
    )

    verdicts: dict[str, bool] = {}
    total = 0.0
    for candidate in config.BAKEOFF_CANDIDATES:
        accepted, cost = probe(client, candidate)
        verdicts[candidate.label] = accepted
        total += cost
        print()

    print("verdicts, for PLAN.md's Stage 8 record (write them there before the Bicep):")
    for label, accepted in verdicts.items():
        print(f"   {label:<18} {'token accepted' if accepted else 'refused, see reading above'}")
    print(f"total measured spend: ${total:.6f}")
    return 0 if all(verdicts.values()) else 1


if __name__ == "__main__":
    sys.exit(main())

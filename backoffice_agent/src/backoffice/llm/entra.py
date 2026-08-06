"""Entra ID tokens for the Foundry route, minted on demand and cached.

Stage 8's probe (scripts/probe_entra.py, run by the owner 2026-08-03,
$0.000056) proved all three deployments accept an Entra ID token where the
key would normally go. So the Azure job authenticates through its managed
identity and never handles a key at all; this module is the runtime half of
that finding.

Two facts shape the design:

  Tokens expire, roughly hourly, and a full sweep runs longer than that.
  So the token cannot be minted once at client construction. It is re-read
  before every model call and refreshed when close to expiry.

  Minting is not always cheap. Inside the job, the managed identity
  endpoint answers in milliseconds. On a laptop, DefaultAzureCredential
  falls through to the Azure CLI, which shells out to `az` on every
  get_token call and costs a second or more. The cache below is what makes
  the laptop path usable: one shell-out per hour rather than one per call.

azure-identity arrives with the project's [azure] extra and is imported
lazily, on first use, because everything else here must keep working
without it.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

# The audience Azure expects for its AI services data plane; the same scope
# the probe used. A token for this scope is what the resource's RBAC checks,
# so the identity presenting it needs a data-plane role there ("Cognitive
# Services User"; Owner alone is control-plane and does not suffice, found
# 2026-08-03).
ENTRA_SCOPE = "https://cognitiveservices.azure.com/.default"

# Refresh when the token is this close to expiry. Azure's own SDKs refresh
# inside five minutes; matching them means a token can never expire in the
# middle of a retry loop's backoff waits.
REFRESH_MARGIN_S = 300.0


class TokenSource:
    """A cached Entra ID token, refreshed near expiry.

    The credential is anything with azure-identity's get_token shape. None
    means DefaultAzureCredential, built lazily on first use: the managed
    identity inside the job, the az login identity on a laptop, with no
    code difference between them.
    """

    def __init__(self, credential: Any = None, *, clock: Callable[[], float] = time.time) -> None:
        self._credential = credential
        self._clock = clock
        self._token = ""
        self._expires_at = 0.0

    def token(self) -> str:
        if not self._token or self._clock() >= self._expires_at - REFRESH_MARGIN_S:
            if self._credential is None:  # pragma: no cover - needs a real Azure identity
                try:
                    from azure.identity import DefaultAzureCredential  # noqa: PLC0415
                except ImportError as exc:
                    raise RuntimeError(
                        "token authentication needs the azure extra: pip install -e '.[azure]'"
                    ) from exc
                self._credential = DefaultAzureCredential()
            minted = self._credential.get_token(ENTRA_SCOPE)
            self._token = minted.token
            self._expires_at = float(minted.expires_on)
        return self._token

"""The M6 outcome categories for a call the platform refused to serve.

A content-filter rejection is neither a model failure nor a task failure,
and HTTP 429 is a property of our quota; both are reported beside the
headline numbers rather than inside them. Classification reads the
exception's status code and text rather than importing provider exception
types, so the callers stay provider-neutral.

This lives in the llm package rather than in the episode runner because
both the runner and the agent loop classify these, and the loop must not
import the runner (the runner imports the loop). Moved here at Stage 7,
when that import would otherwise have become a cycle.
"""

from __future__ import annotations

# The phrasings the platforms use when they refuse a prompt on content
# grounds. Grown from observation, never guessed: "usage policy" and
# "invalid_prompt" were added 2026-08-03 after a real rejection (run
# s2-gpt-5-mini-20260803-152858, episode s09-i13: HTTP 400, "your prompt
# was flagged as potentially violating our usage policy", code
# invalid_prompt) fell into the plain error bucket and the report
# printed "platform rejections: 0" for a run that had one.
REJECTION_MARKERS = (
    "content_filter",
    "content filter",
    "responsible ai",
    "usage policy",
    "invalid_prompt",
)


def classify_failure(exc: Exception) -> str:
    """Which M6 category a platform failure falls in: throttled,
    platform_rejection, or plain error."""
    if getattr(exc, "status_code", None) == 429:
        return "throttled"
    text = str(exc).lower()
    if any(marker in text for marker in REJECTION_MARKERS):
        return "platform_rejection"
    return "error"

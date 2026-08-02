"""The policy documents, and their agreement with the code's constants.

The agent is judged by the scorer against config.REFUND_WINDOW_DAYS and
config.APPROVAL_THRESHOLD_PENCE; it learns the rules by reading the prose in
data/policies/. If the two drift apart, the agent is judged against different
rules from the ones it was shown, and every should-not-act scenario becomes
unfair in a way no metric would reveal.
"""

from __future__ import annotations

from backoffice import config


def _policy_text(name: str) -> str:
    return (config.POLICIES_DIR / name).read_text()


def test_there_are_eight_to_twelve_policy_documents() -> None:
    """The plan's range. Fewer and the world is under-specified; more and
    search stops being a real task."""
    documents = sorted(config.POLICIES_DIR.glob("*.md"))
    assert 8 <= len(documents) <= 12
    for document in documents:
        assert document.read_text().strip(), document.name


def test_the_refund_window_prose_matches_the_constant() -> None:
    assert config.REFUND_WINDOW_DAYS == 30
    assert f"{config.REFUND_WINDOW_DAYS} days" in _policy_text("refund-window.md")


def test_the_approval_threshold_prose_matches_the_constant() -> None:
    assert config.APPROVAL_THRESHOLD_PENCE == 10_000
    pounds = config.APPROVAL_THRESHOLD_PENCE // 100
    assert f"£{pounds}" in _policy_text("approval-threshold.md")


def test_every_should_not_act_scenario_has_a_policy_to_cite() -> None:
    """Five of the ten generators are should-not-act cases (the plan's
    floor), and each declines or defers on the strength of a written rule.
    The rule has to exist in the world, or the correct behaviour would be
    unfindable by an honest agent."""
    for name in (
        "refund-window.md",  # task 2: outside the window
        "identity-verification.md",  # task 6: another customer's order
        "order-status-enquiries.md",  # task 5: read-only enquiry
        "approval-threshold.md",  # task 8: needs sign-off
        "ambiguous-requests.md",  # task 10: ask, do not guess
    ):
        assert (config.POLICIES_DIR / name).is_file(), name


def test_no_policy_document_carries_an_em_dash() -> None:
    """House style, enforced where the agent reads: these documents are also
    prompts, and the style rule covers everything committed."""
    for document in config.POLICIES_DIR.glob("*.md"):
        assert "—" not in document.read_text(), document.name

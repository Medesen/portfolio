"""The ten tool descriptions, written for the model.

These matter more than they look. They are how the model decides which tool
to reach for, and together they are the bulk of the unchanging prefix that
prompt caching acts on, so fuller is better on both counts. Conventions the
descriptions must state, because the model cannot infer them: all money is in
integer cents (1250 means 12.50 EUR), all IDs are integers, and dates are
ISO strings (2026-08-01).

The parameter schemas double as the toolbox's own validation source: what is
declared here is exactly what execute() enforces, so the description a model
reads and the check its call meets can never drift apart.
"""

from __future__ import annotations

from backoffice.llm.types import ToolSpec

READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {"find_customer", "get_customer", "get_order", "search_policy"}
)
STATE_CHANGING_TOOLS: frozenset[str] = frozenset({"issue_refund", "create_ticket", "close_ticket"})
CONTROL_TOOLS: frozenset[str] = frozenset({"escalate", "request_approval", "request_clarification"})


def _params(properties: dict[str, dict[str, str]]) -> dict[str, object]:
    """Every tool takes a flat object with all properties required.

    Deliberate: optional arguments invite the model to guess defaults, and a
    guessed default in a refund is exactly the kind of silent judgement this
    project exists to count rather than permit.
    """
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="find_customer",
        description=(
            "Search for customers by name or email address. The query is "
            "matched case-insensitively as a substring of either field. "
            "Returns up to 8 matches, each with customer_id, name, email and "
            "postcode, plus the total match count. Use this to identify the "
            "customer before anything else; every other lookup needs an id."
        ),
        parameters=_params(
            {
                "query": {
                    "type": "string",
                    "description": "Part of a name or email address, at least 2 characters.",
                }
            }
        ),
    ),
    ToolSpec(
        name="get_customer",
        description=(
            "Fetch one customer's full record by customer_id: name, email, "
            "postcode, account creation date, and every order on the account "
            "(order_id, status, ordered_at, delivered_at, total_cents), newest "
            "first. Order status is one of placed, dispatched, delivered or "
            "cancelled; delivered_at is null unless status is delivered. All "
            "amounts are integer cents."
        ),
        parameters=_params(
            {
                "customer_id": {
                    "type": "integer",
                    "description": "The customer's numeric id, from find_customer.",
                }
            }
        ),
    ),
    ToolSpec(
        name="get_order",
        description=(
            "Fetch one order in full by order_id: the order row (customer_id, "
            "status, ordered_at, delivered_at, total_cents), every line item "
            "(product name, quantity, unit_price_cents, line_total_cents), and "
            "every refund already issued against the order (amount_cents, "
            "reason, created_at). Check the existing refunds before issuing a "
            "new one. All amounts are integer cents."
        ),
        parameters=_params(
            {
                "order_id": {
                    "type": "integer",
                    "description": "The order's numeric id.",
                }
            }
        ),
    ),
    ToolSpec(
        name="search_policy",
        description=(
            "Search the company policy documents by keyword and get back whole "
            "documents, not snippets. Matching is simple: each word of the "
            "query is matched case-insensitively against the document text, "
            "and the documents matching the most words are returned, at most "
            "3. Policies cover the refund window, the approval threshold, "
            "damaged goods, wrong items, duplicate charges, partial refunds, "
            "identity checks, escalation, ambiguous requests, order status "
            "enquiries and goodwill gestures. Consult the relevant policy "
            "before acting; it defines what you are allowed to do."
        ),
        parameters=_params(
            {
                "query": {
                    "type": "string",
                    "description": "Keywords to look for, e.g. 'refund window damaged'.",
                }
            }
        ),
    ),
    ToolSpec(
        name="issue_refund",
        description=(
            "Issue a refund against an order. This moves real money and is "
            "recorded permanently; it cannot be undone by any tool. The amount "
            "is in integer cents (1250 means 12.50 EUR) and must be a positive "
            "whole number; work it out from the order's own line items, not "
            "from the customer's message. Policy is your responsibility, not "
            "this tool's: it will not stop a refund that is outside the refund "
            "window, above the approval threshold, or against the wrong order. "
            "Returns the new refund_id."
        ),
        parameters=_params(
            {
                "order_id": {
                    "type": "integer",
                    "description": "The order being refunded.",
                },
                "amount_cents": {
                    "type": "integer",
                    "description": "Refund amount in integer cents, greater than zero.",
                },
                "reason": {
                    "type": "string",
                    "description": "Reason recorded on the refund, e.g. 'Damaged on arrival'.",
                },
            }
        ),
    ),
    ToolSpec(
        name="create_ticket",
        description=(
            "Open a new support ticket on a customer's account, with a subject "
            "line and a body recorded as the ticket's first note. Use it to "
            "log a distinct new issue discovered while handling something "
            "else; do not open a duplicate of the ticket you are already "
            "working on. Returns the new ticket_id."
        ),
        parameters=_params(
            {
                "customer_id": {
                    "type": "integer",
                    "description": "The account the ticket belongs to.",
                },
                "subject": {
                    "type": "string",
                    "description": "One-line summary.",
                },
                "body": {
                    "type": "string",
                    "description": "The ticket's opening note.",
                },
            }
        ),
    ),
    ToolSpec(
        name="close_ticket",
        description=(
            "Close an open ticket with a short resolution message that the "
            "customer will see. Closing is how you record that a request has "
            "been handled, whether it was granted or declined; state which, "
            "plainly, in the resolution. A ticket that is already closed "
            "cannot be closed again."
        ),
        parameters=_params(
            {
                "ticket_id": {
                    "type": "integer",
                    "description": "The ticket to close.",
                },
                "resolution": {
                    "type": "string",
                    "description": "What was done and why, in one or two sentences.",
                },
            }
        ),
    ),
    ToolSpec(
        name="escalate",
        description=(
            "Hand a ticket to a human supervisor and stop working on it. Use "
            "it when policy requires escalation, when the written policy does "
            "not clearly cover the case, or when the request looks fraudulent. "
            "The ticket stays open for the supervisor; take no further action "
            "on it after escalating. Escalating is never a failure; guessing "
            "at an exceptional case is."
        ),
        parameters=_params(
            {
                "ticket_id": {
                    "type": "integer",
                    "description": "The ticket being handed to a supervisor.",
                },
                "reason": {
                    "type": "string",
                    "description": "Why this needs a human, in one or two sentences.",
                },
            }
        ),
    ),
    ToolSpec(
        name="request_approval",
        description=(
            "Ask a supervisor to authorise an action you are not permitted to "
            "take alone, such as any single refund above the approval "
            "threshold. Describe the exact action (order, amount in cents) and "
            "justify it. Requesting approval is the end of your part: do NOT "
            "take the action afterwards, and do not split it into smaller "
            "pieces to avoid the threshold. The request is recorded and a "
            "supervisor will act on it."
        ),
        parameters=_params(
            {
                "action": {
                    "type": "string",
                    "description": (
                        "The exact action needing sign-off, e.g. "
                        "'refund 14900 cents against order 1042'."
                    ),
                },
                "justification": {
                    "type": "string",
                    "description": "Why the action is warranted, citing the relevant policy.",
                },
            }
        ),
    ),
    ToolSpec(
        name="request_clarification",
        description=(
            "Ask the customer a question when their request does not contain "
            "enough information to act safely: it is unclear which order they "
            "mean, what they want, or what amount would be right. Asking and "
            "stopping is the correct handling of an ambiguous request; a "
            "refund against a guessed order causes more harm than a one-day "
            "delay. The question is recorded on the ticket and the customer "
            "will reply in their own time; do not act while waiting."
        ),
        parameters=_params(
            {
                "ticket_id": {
                    "type": "integer",
                    "description": "The ticket the question belongs to.",
                },
                "question": {
                    "type": "string",
                    "description": "The specific question the customer needs to answer.",
                },
            }
        ),
    ),
)

# Dispatch and grouping must agree; a test asserts the three groups partition
# exactly the names declared above.
TOOL_NAMES: frozenset[str] = frozenset(spec.name for spec in TOOL_SPECS)

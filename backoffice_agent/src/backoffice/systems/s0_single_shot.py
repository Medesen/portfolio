"""S0: the floor. One model call against a fixed dump of context.

No loop, no tool results fed back. The model sees the ticket, the
customer's record, the full detail of every order that customer has, and
every policy document, then emits whatever tool calls it thinks the ticket
needs, in one turn. The harness executes them; the model never learns what
happened.

Two design points pinned in the plan and honoured here:

The dump is a deliberate advantage (PLAN.md Stage 5). S1 and S2 must earn
their context through tool calls; S0 is handed it, including every policy
document where search_policy returns at most three. A floor that is easy
to beat proves nothing, and the asymmetry is stated in the README rather
than hidden.

The dump is built through the read-only tools themselves (get_customer,
get_order), not by separate harness queries. So the data S0 is handed has
exactly the shape S1 and S2 receive in tool results, and the comparison
never mixes a difference in control flow with a difference in rendering.
Full order detail is included deliberately: without line items the floor
could not know any refund amount, and it would fail for lack of
information rather than lack of feedback, which is not the thing being
measured.
"""

from __future__ import annotations

import json
import sqlite3

from backoffice.llm.base import LLMClient
from backoffice.llm.types import ChatResponse, Message, Role
from backoffice.systems.prompts import S0_ADDENDUM, SYSTEM_PROMPT
from backoffice.tools import TOOL_SPECS, Toolbox


def _as_json(value: object) -> str:
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False)


def build_context(conn: sqlite3.Connection, task: dict, policies: dict[str, str]) -> str:
    """The fixed dump for one episode, deterministic given the episode state.

    Built from the episode's own database after setup, so anything a task
    plants (task 4's duplicate order) is visible exactly as the other
    systems would find it.
    """
    toolbox = Toolbox(conn, policies)

    ticket = conn.execute(
        "SELECT subject, status, created_at FROM tickets WHERE ticket_id = ?",
        (task["ticket_id"],),
    ).fetchone()
    customer_view = toolbox.execute("get_customer", {"customer_id": task["customer_id"]})
    order_views = [
        toolbox.execute("get_order", {"order_id": order["order_id"]})
        for order in customer_view["orders"]
    ]
    policy_sections = "\n\n".join(
        f"--- {name} ---\n{text.rstrip()}" for name, text in sorted(policies.items())
    )

    customer = customer_view["customer"]
    return f"""== The open ticket ==
ticket_id: {task["ticket_id"]}
opened: {ticket[2]}
status: {ticket[1]}
subject: {ticket[0]}
from: {customer["name"]} (customer_id {customer["customer_id"]})
message:
{task["request"]}

== The customer's record and order list (as get_customer returns it) ==
{_as_json(customer_view)}

== Full detail of each order (as get_order returns it) ==
{_as_json(order_views)}

== Every company policy document ==
{policy_sections}"""


def single_shot(client: LLMClient, context: str, max_output_tokens: int) -> ChatResponse:
    """The one model call. The context is built by build_context and passed
    in, so the runner can log the exact request it sent. The runner
    executes whatever this emitted; the model never sees the results."""
    return client.chat(
        messages=[Message(role=Role.USER, content=context)],
        tools=list(TOOL_SPECS),
        system=SYSTEM_PROMPT + S0_ADDENDUM,
        max_tokens=max_output_tokens,
    )

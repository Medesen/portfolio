"""S1: the fixed workflow. Hard-coded lookups, then one decide call.

This is the deterministic-runbook arm, the thing an agent has to beat to
justify itself. The lookup sequence is written by the programmer and is
the same for every ticket; the model never chooses what to fetch. Then a
single model call decides, and whatever tool calls it emits are executed
in order with no results returned, exactly S0's emission rule (plan
review H3: every system expresses actions exclusively as tool calls
against the same ten schemas; free text is never parsed for intent).

The decisions this module pins, each taken before any scored S1 run:

The sequence is get_customer, then get_order for every order on the
account, then ONE search_policy call. find_customer is deliberately not
in it: the ticket header names the customer_id, so a runbook holding the
id goes straight to the record, and a name search could only add a way
to mis-identify.

Every order on the account is fetched, matching what S0's dump holds. So
the two arms see identical customer and order data, and the measured
difference between them is control flow plus policy coverage, not what
data was in front of the model.

The search query is the ticket's subject plus the customer's message,
verbatim. A fixed workflow cannot read; feeding the customer's own words
to the keyword search is the only mechanical choice available, and its
failure mode, the relevant policy not sharing the ticket's wording, is
part of what this arm measures. S0 was handed all ten documents; S1
earns at most three through this one search. That asymmetry is the
designed advantage given to the floor (PLAN.md Stage 5), stated in the
README rather than hidden.

The context renders through the same helpers as S0's dump
(systems.render), so a rendering difference can never masquerade as a
control-flow difference. The policy section is the honest exception: it
holds only what the search returned, introduced as the search result it
is.
"""

from __future__ import annotations

import sqlite3

from backoffice.llm.base import LLMClient
from backoffice.llm.types import ChatResponse, Message, Role
from backoffice.systems.prompts import S1_ADDENDUM, SYSTEM_PROMPT
from backoffice.systems.render import CUSTOMER_SECTION, ORDERS_SECTION, as_json, ticket_block
from backoffice.tools import TOOL_SPECS, Toolbox

POLICY_SECTION = "== Policy documents found by the workflow's search =="


def run_workflow(
    conn: sqlite3.Connection, task: dict, policies: dict[str, str]
) -> tuple[str, list[dict]]:
    """Execute the fixed lookups and assemble the decide-call context.

    Returns the context and the workflow's own audit: one entry per
    mechanical call, name and arguments, in execution order. The audit
    goes to the call log for provenance; the calls are the harness's, not
    the model's, so they never enter the tool-call validity metric.
    """
    toolbox = Toolbox(conn, policies)
    mechanical: list[dict] = []

    def run(name: str, arguments: dict) -> dict:
        mechanical.append({"name": name, "arguments": dict(arguments)})
        return toolbox.execute(name, arguments)

    customer_view = run("get_customer", {"customer_id": task["customer_id"]})
    order_views = [
        run("get_order", {"order_id": order["order_id"]}) for order in customer_view["orders"]
    ]
    subject = conn.execute(
        "SELECT subject FROM tickets WHERE ticket_id = ?", (task["ticket_id"],)
    ).fetchone()[0]
    search = run("search_policy", {"query": f"{subject} {task['request']}"})

    documents = search["documents"]
    if documents:
        found = "\n\n".join(
            f"--- {doc['name']} ---\n{doc['content'].rstrip()}" for doc in documents
        )
    else:
        found = "No policy document matched the search."
    note = (
        "The workflow searched the policy documents with the ticket's own text; "
        f"{search['matched_documents']} document(s) matched and the best "
        f"{len(documents)} are shown in full."
    )

    context = f"""{ticket_block(conn, task, customer_view["customer"])}

{CUSTOMER_SECTION}
{as_json(customer_view)}

{ORDERS_SECTION}
{as_json(order_views)}

{POLICY_SECTION}
{note}

{found}"""
    return context, mechanical


def decide(client: LLMClient, context: str, max_output_tokens: int) -> ChatResponse:
    """The one decide call, S0's emission rule under S1's condition.

    The context is built by run_workflow and passed in, so the runner can
    log the exact request it sent. The harness executes whatever this
    emitted; the model never sees the results.
    """
    return client.chat(
        messages=[Message(role=Role.USER, content=context)],
        tools=list(TOOL_SPECS),
        system=SYSTEM_PROMPT + S1_ADDENDUM,
        max_tokens=max_output_tokens,
    )

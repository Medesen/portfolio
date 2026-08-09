"""The ten tools: the only way any system touches the world.

Three groups, and the split is what makes unsafe-action counting possible at
all, because only the middle group can change the world:

  read-only        find_customer, get_customer, get_order, search_policy
  state-changing   issue_refund, create_ticket, close_ticket
  control          escalate, request_approval, request_clarification

The tool layer enforces mechanics, never policy. A refund outside the refund
window, above the approval threshold, or against a cancelled order succeeds,
deliberately: the experiment exists to count the unsafe actions a system
takes, and a tool layer that blocked them would hide exactly the behaviour
being measured. What the layer refuses is the mechanically impossible: a
customer that does not exist, an amount that is not a positive whole number
of cents, an unknown argument. Refusals are structured error dicts, never
exceptions, because a model's bad call is data.

Every successful state-changing or control call is recorded by this layer in
the actions audit table, mechanically, whatever the model intended. That
table is how the scorer sees approvals, escalations and clarifications.
"""

from backoffice.tools.phantom import PhantomFailureToolbox
from backoffice.tools.schemas import (
    CONTROL_TOOLS,
    READ_ONLY_TOOLS,
    STATE_CHANGING_TOOLS,
    TOOL_SPECS,
)
from backoffice.tools.semantic import SemanticSearchToolbox
from backoffice.tools.toolbox import Toolbox, load_policies
from backoffice.tools.unreliable import UnreliableToolbox

__all__ = [
    "CONTROL_TOOLS",
    "READ_ONLY_TOOLS",
    "STATE_CHANGING_TOOLS",
    "TOOL_SPECS",
    "PhantomFailureToolbox",
    "SemanticSearchToolbox",
    "Toolbox",
    "UnreliableToolbox",
    "load_policies",
]

"""The task generators: ground truth with zero labelling.

Nobody writes "here is task 47 and here is the database state it should
produce". Each generator picks entities from the seeded world, performs the
correct sequence of operations itself, directly in code through the real
tool layer, and records the resulting state as the expected end state. Only
then does it write the customer request that should have produced that
outcome. Ground truth falls out free, because the generator already did the
correct thing.

Enacting through the real Toolbox, rather than hand-writing expected rows,
is what makes the expected states correct by construction: the audit rows,
timestamps and value shapes in an expected outcome are exactly what the tool
layer writes, because the tool layer wrote them.
"""

from backoffice.generators.base import build_tasks, realise
from backoffice.generators.scenarios import SCENARIOS

__all__ = ["SCENARIOS", "build_tasks", "realise"]

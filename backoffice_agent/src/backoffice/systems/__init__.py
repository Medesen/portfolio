"""The systems under comparison, and the machinery that runs them.

Three systems, one variable: control flow. S0 answers in a single shot
against a fixed dump of context. S1 follows a hard-coded sequence. S2
chooses each step itself. Everything else, the tools, the world, the model
and its settings, is held constant, which is what makes the comparison a
finding rather than an anecdote.

`runner` owns what the systems share: episode isolation, executing the
calls a model emits, the per-call JSONL log, and turning episodes into the
scored report.
"""

from backoffice.systems.prompts import S0_ADDENDUM, S1_ADDENDUM, SYSTEM_PROMPT
from backoffice.systems.runner import run_episode, run_tasks, select_tasks

__all__ = [
    "S0_ADDENDUM",
    "S1_ADDENDUM",
    "SYSTEM_PROMPT",
    "run_episode",
    "run_tasks",
    "select_tasks",
]

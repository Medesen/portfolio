"""backoffice: where does autonomy pay for itself, and where does it become a liability?

Three systems of increasing autonomy operate a simulated e-commerce back office
through the same nine tools, against the same task set, scored the same way.
Only the control flow differs, which is what isolates the effect of autonomy:

    S0  one model call against a fixed context dump, no loop
    S1  a hard-coded sequence written by the programmer
    S2  the model chooses each tool, sees the result, and decides when to stop

Scoring inspects the database after the episode rather than reading what the
system said. The refund either exists, for the right amount, against the right
order, or it does not.
"""

__version__ = "0.1.0"

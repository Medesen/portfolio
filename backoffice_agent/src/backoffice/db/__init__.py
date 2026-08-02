"""The world: schema, deterministic seeding, and state snapshots.

The database is the ground truth for the whole experiment. Systems are scored
on what they did to it, never on what they said, so everything in this package
is built for one property above all others: the same inputs produce exactly
the same world, every time, on every machine.
"""

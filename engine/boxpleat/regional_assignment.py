"""PROXY: bounded, grouped assignment on immutable regional pleat support.

This opt-in research module is a new local-constraint method, not the
unpublished COrigami solver.  It never reads solved references, chooses a
target-specific polarity, changes crease support, or certifies global validity.
The first candidate must be serialized and checked by an independent reader.
"""

from __future__ import annotations

class AssignmentError(ValueError):
    def __init__(self, stage: str, detail: str):
        self.stage, self.detail = stage, detail
        super().__init__(f"{stage}: {detail}")

"""PROXY: optional one-call exact local-choice and affine-closure assignment.

Z3 is imported only on this explicit backend path. Existing Fraction closure,
row replay and independently serialized physical checks remain authoritative.
"""

from __future__ import annotations

from .regional_assignment import AssignmentError

def _load_z3():
    try:
        import z3
    except ImportError as exc:
        raise AssignmentError("setup", "pinned z3-solver 5.1.0 is required") from exc
    return z3

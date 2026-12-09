from __future__ import annotations

from dataclasses import asdict, dataclass, field

from functools import lru_cache

import math

import time

from typing import Any, Literal

LayerConstraintType = Literal[
    "taco_taco",
    "taco_tortilla",
    "tortilla_tortilla",
    "transitivity",
    "vertex_local",
    "packet_side",
]

LayerAssignment = Literal[1, 2]

LayerPair = tuple[int, int]

class _LayerSearchDeadline(Exception):
    pass

@dataclass(frozen=True)
class LayerConstraint:
    type: LayerConstraintType
    faces: tuple[int, ...]
    valid_states: tuple[tuple[LayerAssignment, ...], ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"type": self.type, "faces": list(self.faces)}
        if self.valid_states is not None:
            result["valid_states"] = [list(state) for state in self.valid_states]
        return result

@dataclass(frozen=True)
class LayerSolveResult:
    solved: bool
    status: str
    orders: dict[LayerPair, LayerAssignment] = field(default_factory=dict)
    conflict: dict[str, Any] | None = None
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["orders"] = {f"{left}:{right}": value for (left, right), value in sorted(self.orders.items())}
        return data

PAIR_MAPS: dict[LayerConstraintType, tuple[tuple[int, int], ...]] = {
    # Flat-Folder convention. Assignment 1 means the first face in the pair is
    # above the second; assignment 2 means the second is above the first.
    "taco_taco": ((0, 2), (1, 3), (1, 2), (0, 3), (0, 1), (2, 3)),
    "taco_tortilla": ((0, 2), (0, 1), (1, 2)),
    "tortilla_tortilla": ((0, 2), (1, 3)),
    "transitivity": ((0, 1), (1, 2), (2, 0)),
}

VALID_LAYER_STATES: dict[LayerConstraintType, frozenset[tuple[LayerAssignment, ...]]] = {
    "taco_taco": frozenset(
        tuple(int(char) for char in state)
        for state in (
            "111112",
            "111121",
            "111222",
            "112111",
            "121112",
            "121222",
            "122111",
            "122212",
            "211121",
            "211222",
            "212111",
            "212221",
            "221222",
            "222111",
            "222212",
            "222221",
        )
    ),
    "taco_tortilla": frozenset(tuple(int(char) for char in state) for state in ("112", "121", "212", "221")),
    "tortilla_tortilla": frozenset(tuple(int(char) for char in state) for state in ("11", "22")),
    "transitivity": frozenset(tuple(int(char) for char in state) for state in ("112", "121", "122", "211", "212", "221")),
}

def solve_layer_constraints(
    *,
    face_count: int,
    overlap_pairs: list[LayerPair],
    constraints: list[LayerConstraint],
    fixed_orders: dict[LayerPair, LayerAssignment] | None = None,
    preferred_orders: dict[LayerPair, LayerAssignment] | None = None,
    max_variables: int = 64,
    explain_infeasible: bool = False,
    milp_time_limit_seconds: float = 30.0,
    use_rank_milp: bool = False,
    use_rank_z3: bool = False,
    z3_resource_limit: int = 10_000_000,
) -> LayerSolveResult:
    """Solve Flat-Folder-style layer-order constraints.

    This is geometry-agnostic. It assumes the caller has already generated the
    face-order variables and taco/tortilla/transitivity constraints. Unknown
    assignments are searched with pruning against the Flat-Folder valid-state
    tables. The opt-in rank Z3 mode searches a complete face order without the
    legacy component-size cap. Its time budget includes encoding and replay;
    preferences are unused because it seeks feasibility rather than an optimum.
    """

    time_limit = float(milp_time_limit_seconds)
    if not math.isfinite(time_limit) or time_limit <= 0.0:
        raise ValueError("milp_time_limit_seconds must be finite and positive")
    deadline = time.monotonic() + time_limit if use_rank_z3 else None
    if use_rank_z3 and (int(z3_resource_limit) != z3_resource_limit or z3_resource_limit <= 0):
        raise ValueError("z3_resource_limit must be a positive integer")
    variable_set: set[LayerPair] = {_canonical_pair(pair) for pair in overlap_pairs}
    for constraint in constraints:
        if deadline is not None and time.monotonic() >= deadline:
            return LayerSolveResult(False, "unknown", conflict={"reason": "native_layer_deadline"})
        try:
            for pair in _constraint_pairs(constraint):
                variable_set.add(_canonical_pair(pair))
        except ValueError as exc:
            return LayerSolveResult(
                solved=False,
                status="invalid_constraint",
                conflict={"constraint": constraint.to_dict(), "message": str(exc)},
            )
    variables = sorted(variable_set)
    assignments: dict[LayerPair, LayerAssignment] = {}
    for raw_pair, raw_value in (fixed_orders or {}).items():
        pair = _canonical_pair(raw_pair)
        value = _canonical_assignment(raw_pair, int(raw_value))
        if pair in assignments and assignments[pair] != value:
            return LayerSolveResult(
                solved=False,
                status="infeasible",
                conflict={"reason": "conflicting_fixed_order", "pair": list(pair)},
                stats={"variable_count": len(variables), "constraint_count": len(constraints)},
            )
        assignments[pair] = value
        variable_set.add(pair)
    preferences: dict[LayerPair, LayerAssignment] = {}
    for raw_pair, raw_value in (preferred_orders or {}).items():
        pair = _canonical_pair(raw_pair)
        preferences[pair] = _canonical_assignment(raw_pair, int(raw_value))
    variables = sorted(variable_set)
    # Native ranks already impose an acyclic order on every pair. Expanding
    # those same transitivity triples into Python incidence sets and a
    # propagation queue is redundant; retain them in the original list for
    # the independent replay after model extraction. Other backends still
    # need their local-table propagation.
    propagation_constraints = constraints
    if use_rank_z3:
        propagation_constraints = []
        for constraint in constraints:
            if deadline is not None and time.monotonic() >= deadline:
                return LayerSolveResult(False, "unknown", conflict={"reason": "native_layer_deadline"})
            if constraint.type == "transitivity":
                if constraint.valid_states is not None:
                    _valid_states(constraint)  # Preserve canonical-table validation.
            else:
                propagation_constraints.append(constraint)
    try:
        propagation = _propagate_forced_orders(
            propagation_constraints, assignments, deadline_monotonic=deadline,
            compile_canonical_tables=use_rank_z3)
    except _LayerSearchDeadline:
        return LayerSolveResult(False, "unknown", conflict={"reason": "native_layer_deadline"})
    if not propagation[0]:
        conflict = propagation[2]
        if use_rank_z3 and conflict is not None and "constraint_index" in conflict:
            # Propagation sees only hazards, but diagnostics index the full
            # caller-supplied list. Do this translation only on rejection.
            hazard_index = int(conflict["constraint_index"])
            for original_index, constraint in enumerate(constraints):
                if constraint.type == "transitivity":
                    continue
                if hazard_index == 0:
                    conflict["constraint_index"] = original_index
                    break
                hazard_index -= 1
        if explain_infeasible and not use_rank_z3:
            conflict = _infeasible_core_conflict(
                propagation[5],
                fixed_orders=assignments,
                search_conflict=conflict,
            )
        return LayerSolveResult(
            solved=False,
            status="infeasible",
            conflict=conflict,
            stats={
                "variable_count": len(variables),
                "constraint_count": len(constraints),
                **propagation[3],
            },
        )
    assignments = propagation[1]
    assignment_sources = propagation[4]
    if use_rank_z3:
        assert deadline is not None
        result = _solve_layer_orders_rank_z3(
            face_count=int(face_count), variables=variables, constraints=constraints,
            initial_assignments=assignments, deadline_monotonic=deadline,
            resource_limit=int(z3_resource_limit),
        )
        return LayerSolveResult(
            solved=result.solved, status=result.status, orders=result.orders,
            conflict=result.conflict, stats={**propagation[3], **result.stats},
        )
    unresolved_variables = [pair for pair in variables if pair not in assignments]
    components = _constraint_components(unresolved_variables, constraints)
    max_component_variables = max((len(component_variables) for component_variables, _ in components), default=0)
    if max_component_variables > int(max_variables):
        return LayerSolveResult(
            solved=False,
            status="unknown",
            conflict={
                "reason": "component_variable_count_exceeds_bound",
                "variable_count": len(variables),
                "component_variable_count": max_component_variables,
                "max_variables": int(max_variables),
            },
            stats={
                "variable_count": len(variables),
                "component_count": len(components),
                **propagation[3],
            },
        )

    if use_rank_milp and unresolved_variables:
        return _solve_layer_orders_rank_milp(
            face_count=int(face_count),
            variables=variables,
            constraints=constraints,
            initial_assignments=assignments,
            preferred_orders=preferences,
            milp_time_limit_seconds=time_limit,
        )

    if not components:
        return LayerSolveResult(
            solved=True,
            status="feasible",
            orders=assignments,
            stats={
                "variable_count": len(variables),
                "constraint_count": len(constraints),
                "component_count": 0,
                "max_component_variables": 0,
                "nodes": 0,
                "backtracks": 0,
                **propagation[3],
            },
        )

    if len(components) > 1:
        combined_orders = dict(assignments)
        total_stats = {
            "variable_count": len(variables),
            "constraint_count": len(constraints),
            "component_count": len(components),
            "max_component_variables": max_component_variables,
            "nodes": 0,
            "backtracks": 0,
            **propagation[3],
        }
        for component_index, (component_variables, component_constraints) in enumerate(components):
            component_result = _search_layer_orders(
                component_variables,
                component_constraints,
                assignments,
                initial_assignment_sources=assignment_sources,
                preferred_orders=preferences,
                explain_infeasible=explain_infeasible,
                milp_time_limit_seconds=time_limit,
            )
            total_stats["nodes"] += int(component_result.stats.get("nodes", 0))
            total_stats["backtracks"] += int(component_result.stats.get("backtracks", 0))
            if not component_result.solved:
                return LayerSolveResult(
                    solved=False,
                    status=component_result.status,
                    conflict={
                        "reason": "component_infeasible",
                        "component_index": component_index,
                        "component_variable_count": len(component_variables),
                        "component_constraint_count": len(component_constraints),
                        "component_conflict": component_result.conflict,
                    },
                    stats=total_stats,
                )
            combined_orders.update(component_result.orders)
        return LayerSolveResult(solved=True, status="feasible", orders=combined_orders, stats=total_stats)

    return _search_layer_orders(
        variables,
        constraints,
        assignments,
        initial_assignment_sources=assignment_sources,
        preferred_orders=preferences,
        explain_infeasible=explain_infeasible,
        milp_time_limit_seconds=time_limit,
    )

def _search_layer_orders(
    variables: list[LayerPair],
    constraints: list[LayerConstraint],
    initial_assignments: dict[LayerPair, LayerAssignment],
    *,
    initial_assignment_sources: dict[LayerPair, set[LayerConstraint]] | None = None,
    preferred_orders: dict[LayerPair, LayerAssignment] | None = None,
    explain_infeasible: bool = False,
    milp_time_limit_seconds: float = 30.0,
) -> LayerSolveResult:
    unresolved = [pair for pair in variables if pair not in initial_assignments]
    if len(unresolved) >= 20:
        return _solve_layer_orders_milp(
            variables,
            constraints,
            initial_assignments,
            preferred_orders=preferred_orders,
            milp_time_limit_seconds=milp_time_limit_seconds,
        )
    ordered_variables = _ordered_variables(variables, constraints, initial_assignments)
    stats = {"variable_count": len(variables), "constraint_count": len(constraints), "nodes": 0, "backtracks": 0}

    def search(
        index: int,
        current: dict[LayerPair, LayerAssignment],
        current_sources: dict[LayerPair, set[LayerConstraint]],
    ) -> tuple[
        dict[LayerPair, LayerAssignment] | None,
        set[LayerConstraint],
        dict[str, Any] | None,
    ]:
        stats["nodes"] += 1
        propagation = _propagate_forced_orders(
            constraints,
            current,
            initial_assignment_sources=current_sources,
        )
        stats["propagation_round_count"] = stats.get("propagation_round_count", 0) + propagation[3]["propagation_round_count"]
        stats["propagated_order_count"] = stats.get("propagated_order_count", 0) + propagation[3]["propagated_order_count"]
        if not propagation[0]:
            return None, propagation[5], propagation[2]
        current = propagation[1]
        current_sources = propagation[4]
        while index < len(ordered_variables) and ordered_variables[index] in current:
            index += 1
        if index >= len(ordered_variables):
            return current, set(), None
        pair = ordered_variables[index]
        branch_conflicts: list[dict[str, Any]] = []
        combined_core: set[LayerConstraint] = set()
        preferred = (preferred_orders or {}).get(pair)
        branch_values = (preferred, 3 - preferred) if preferred in {1, 2} else (1, 2)
        for value in branch_values:
            child = dict(current)
            child[pair] = value
            child_sources = {key: set(source) for key, source in current_sources.items()}
            child_sources[pair] = set()
            solved, conflict_core, conflict = search(index + 1, child, child_sources)
            if solved is not None:
                return solved, set(), None
            combined_core.update(conflict_core)
            branch_conflicts.append(
                {
                    "assignment": int(value),
                    "conflict": conflict,
                }
            )
            stats["backtracks"] += 1
        return (
            None,
            combined_core,
            {
                "reason": "both_pair_orders_infeasible",
                "decision_pair": list(pair),
                "branches": branch_conflicts,
            },
        )

    solved, conflict_core, search_conflict = search(
        0,
        dict(initial_assignments),
        {
            pair: set(source)
            for pair, source in (initial_assignment_sources or {}).items()
        },
    )
    if solved is None:
        conflict = None
        if explain_infeasible:
            conflict = _infeasible_core_conflict(
                conflict_core,
                fixed_orders=initial_assignments,
                search_conflict=search_conflict,
            )
        return LayerSolveResult(solved=False, status="infeasible", conflict=conflict, stats=stats)
    return LayerSolveResult(solved=True, status="feasible", orders=solved, stats=stats)

def _solve_layer_orders_milp(
    variables: list[LayerPair],
    constraints: list[LayerConstraint],
    initial_assignments: dict[LayerPair, LayerAssignment],
    *,
    preferred_orders: dict[LayerPair, LayerAssignment] | None = None,
    milp_time_limit_seconds: float = 30.0,
) -> LayerSolveResult:
    """Solve a large valid-state component exactly with SciPy/HiGHS."""

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    pairs = sorted(
        set(variables)
        | set(initial_assignments)
        | {
            _canonical_pair(pair)
            for constraint in constraints
            for pair in _constraint_pairs(constraint)
        }
    )
    pair_index = {pair: index for index, pair in enumerate(pairs)}
    selector_offsets: list[tuple[int, tuple[tuple[LayerAssignment, ...], ...]]] = []
    variable_count = len(pairs)
    for constraint in constraints:
        states = _valid_states(constraint)
        selector_offsets.append((variable_count, states))
        variable_count += len(states)

    objective = np.zeros(variable_count, dtype=np.float64)
    for pair, value in (preferred_orders or {}).items():
        canonical = _canonical_pair(pair)
        index = pair_index.get(canonical)
        if index is None:
            continue
        preferred = _canonical_assignment(pair, int(value))
        objective[index] = -1.0 if preferred == 1 else 1.0

    lower = np.zeros(variable_count, dtype=np.float64)
    upper = np.ones(variable_count, dtype=np.float64)
    for pair, value in initial_assignments.items():
        canonical = _canonical_pair(pair)
        assignment = _canonical_assignment(pair, int(value))
        fixed = 1.0 if assignment == 1 else 0.0
        lower[pair_index[canonical]] = fixed
        upper[pair_index[canonical]] = fixed

    rows: list[dict[int, float]] = []
    row_lower: list[float] = []
    row_upper: list[float] = []
    for constraint, (offset, states) in zip(constraints, selector_offsets, strict=True):
        rows.append({offset + index: 1.0 for index in range(len(states))})
        row_lower.append(1.0)
        row_upper.append(1.0)
        for position, raw_pair in enumerate(_constraint_pairs(constraint)):
            pair = _canonical_pair(raw_pair)
            row = {pair_index[pair]: 1.0}
            for state_index, state in enumerate(states):
                canonical_value = _canonical_assignment(raw_pair, int(state[position]))
                if canonical_value == 1:
                    row[offset + state_index] = -1.0
            rows.append(row)
            row_lower.append(0.0)
            row_upper.append(0.0)

    matrix = lil_matrix((len(rows), variable_count), dtype=np.float64)
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            matrix[row_index, column] = value
    result = milp(
        c=objective,
        integrality=np.ones(variable_count, dtype=np.int8),
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsr(), row_lower, row_upper),
        options={"presolve": True, "time_limit": float(milp_time_limit_seconds)},
    )
    stats = {
        "backend": "scipy_highs_milp",
        "variable_count": len(pairs),
        "selector_variable_count": variable_count - len(pairs),
        "constraint_count": len(constraints),
        "nodes": int(getattr(result, "mip_node_count", 0) or 0),
        "backtracks": 0,
        "time_limit_seconds": float(milp_time_limit_seconds),
    }
    if result.status == 2:
        return LayerSolveResult(solved=False, status="infeasible", stats=stats)
    if result.status != 0 or result.x is None:
        return LayerSolveResult(
            solved=False,
            status="unknown",
            conflict={"reason": "milp_not_solved", "status": int(result.status)},
            stats=stats,
        )

    orders: dict[LayerPair, LayerAssignment] = {
        pair: (1 if float(result.x[index]) >= 0.5 else 2)
        for pair, index in pair_index.items()
    }
    for constraint in constraints:
        state = tuple(
            _canonical_assignment(raw_pair, int(orders[_canonical_pair(raw_pair)]))
            for raw_pair in _constraint_pairs(constraint)
        )
        if state not in _valid_states(constraint):
            return LayerSolveResult(
                solved=False,
                status="unknown",
                conflict={"reason": "milp_solution_failed_valid_state_check"},
                stats=stats,
            )
    return LayerSolveResult(solved=True, status="feasible", orders=orders, stats=stats)

def _solve_layer_orders_rank_milp(
    *,
    face_count: int,
    variables: list[LayerPair],
    constraints: list[LayerConstraint],
    initial_assignments: dict[LayerPair, LayerAssignment],
    preferred_orders: dict[LayerPair, LayerAssignment] | None = None,
    milp_time_limit_seconds: float = 30.0,
) -> LayerSolveResult:
    """Solve one total facet order without selector-expanding transitivity triples."""

    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    pairs = sorted(
        set(variables)
        | set(initial_assignments)
        | {
            _canonical_pair(pair)
            for constraint in constraints
            for pair in _constraint_pairs(constraint)
        }
    )
    pair_index = {pair: index for index, pair in enumerate(pairs)}
    hazard_constraints = [constraint for constraint in constraints if constraint.type != "transitivity"]
    selector_offsets: list[tuple[int, tuple[tuple[LayerAssignment, ...], ...]]] = []
    variable_count = len(pairs)
    for constraint in hazard_constraints:
        states = _valid_states(constraint)
        selector_offsets.append((variable_count, states))
        variable_count += len(states)
    rank_offset = variable_count
    variable_count += int(face_count)

    objective = np.zeros(variable_count, dtype=np.float64)
    for pair, value in (preferred_orders or {}).items():
        canonical = _canonical_pair(pair)
        index = pair_index.get(canonical)
        if index is None:
            continue
        preferred = _canonical_assignment(pair, int(value))
        objective[index] = -1.0 if preferred == 1 else 1.0

    lower = np.zeros(variable_count, dtype=np.float64)
    upper = np.ones(variable_count, dtype=np.float64)
    upper[rank_offset:] = max(0, int(face_count) - 1)
    for pair, value in initial_assignments.items():
        canonical = _canonical_pair(pair)
        assignment = _canonical_assignment(pair, int(value))
        fixed = 1.0 if assignment == 1 else 0.0
        lower[pair_index[canonical]] = fixed
        upper[pair_index[canonical]] = fixed

    rows: list[dict[int, float]] = []
    row_lower: list[float] = []
    row_upper: list[float] = []
    for constraint, (offset, states) in zip(
        hazard_constraints,
        selector_offsets,
        strict=True,
    ):
        rows.append({offset + index: 1.0 for index in range(len(states))})
        row_lower.append(1.0)
        row_upper.append(1.0)
        for position, raw_pair in enumerate(_constraint_pairs(constraint)):
            pair = _canonical_pair(raw_pair)
            row = {pair_index[pair]: 1.0}
            for state_index, state in enumerate(states):
                canonical_value = _canonical_assignment(raw_pair, int(state[position]))
                if canonical_value == 1:
                    row[offset + state_index] = -1.0
            rows.append(row)
            row_lower.append(0.0)
            row_upper.append(0.0)

    # Assignment 1 means canonical pair left is above right. Continuous ranks
    # are sufficient: every selected pair differs by at least one, so the
    # resulting directed comparison graph is acyclic and can be topologically
    # completed for faces that never overlap.
    big_m = float(max(1, int(face_count)))
    for left, right in pairs:
        pair_column = pair_index[(left, right)]
        left_rank = rank_offset + int(left)
        right_rank = rank_offset + int(right)
        rows.append({left_rank: 1.0, right_rank: -1.0, pair_column: -big_m})
        row_lower.append(1.0 - big_m)
        row_upper.append(np.inf)
        rows.append({right_rank: 1.0, left_rank: -1.0, pair_column: big_m})
        row_lower.append(1.0)
        row_upper.append(np.inf)

    matrix = lil_matrix((len(rows), variable_count), dtype=np.float64)
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            matrix[row_index, column] = value
    integrality = np.zeros(variable_count, dtype=np.int8)
    integrality[:rank_offset] = 1
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(matrix.tocsr(), row_lower, row_upper),
        options={"presolve": True, "time_limit": float(milp_time_limit_seconds)},
    )
    stats = {
        "backend": "scipy_highs_rank_order_milp",
        "pair_variable_count": len(pairs),
        "selector_variable_count": rank_offset - len(pairs),
        "rank_variable_count": int(face_count),
        "transitivity_selector_variable_count": 0,
        "hazard_constraint_count": len(hazard_constraints),
        "transitivity_constraint_count": sum(
            constraint.type == "transitivity" for constraint in constraints
        ),
        "nodes": int(getattr(result, "mip_node_count", 0) or 0),
        "time_limit_seconds": float(milp_time_limit_seconds),
    }
    if result.status == 2:
        return LayerSolveResult(solved=False, status="infeasible", stats=stats)
    if result.status != 0 or result.x is None:
        return LayerSolveResult(
            solved=False,
            status="unknown",
            conflict={"reason": "rank_milp_not_solved", "status": int(result.status)},
            stats=stats,
        )

    orders = {
        pair: (1 if float(result.x[index]) >= 0.5 else 2)
        for pair, index in pair_index.items()
    }
    for constraint in constraints:
        state = tuple(
            _canonical_assignment(raw_pair, int(orders[_canonical_pair(raw_pair)]))
            for raw_pair in _constraint_pairs(constraint)
        )
        if state not in _valid_states(constraint):
            return LayerSolveResult(
                solved=False,
                status="unknown",
                conflict={"reason": "rank_milp_solution_failed_valid_state_check"},
                stats=stats,
            )
    stats["maximum_rank_fractionality"] = max(
        abs(float(value) - round(float(value))) for value in result.x[rank_offset:]
    ) if face_count else 0.0
    return LayerSolveResult(solved=True, status="feasible", orders=orders, stats=stats)

def _solve_layer_orders_rank_z3(
    *,
    face_count: int,
    variables: list[LayerPair],
    constraints: list[LayerConstraint],
    initial_assignments: dict[LayerPair, LayerAssignment],
    deadline_monotonic: float,
    resource_limit: int,
) -> LayerSolveResult:
    """Find a complete face order in process, then replay the original tables.

    Strict integer ranks imply every transitivity triple. Only unresolved
    non-transitivity tables enter the formula; no contact or fixed order is
    relaxed. A solver resource stop or incomplete replay returns unknown.
    """
    from .regional_assignment_exact import _load_z3

    stats: dict[str, Any] = {
        "backend": "z3_rank_order", "variable_count": len(variables),
        "unresolved_variable_count": len(variables) - len(initial_assignments),
        "constraint_count": len(constraints), "rank_variable_count": face_count,
        "resource_limit": resource_limit, "check_calls": 0,
        "encoded_hazard_constraint_count": 0,
        "transitivity_constraint_count": sum(c.type == "transitivity" for c in constraints),
    }

    def unknown(reason: str) -> LayerSolveResult:
        return LayerSolveResult(False, "unknown", conflict={"reason": reason}, stats=stats)

    def check_deadline() -> None:
        if time.monotonic() >= deadline_monotonic:
            raise _LayerSearchDeadline

    if face_count < 0 or any(a < 0 or b >= face_count for a, b in variables):
        return LayerSolveResult(False, "invalid_constraint", conflict={"reason": "face_out_of_range"}, stats=stats)
    try:
        check_deadline()
        z3 = _load_z3()
        context = z3.Context()
        solver = z3.SolverFor("QF_IDL", ctx=context)
        solver.set(rlimit=resource_limit, random_seed=0)
        stats["runtime_version"] = z3.get_full_version()
        ranks = [z3.Int(f"layer_rank_{face}", ctx=context) for face in range(face_count)]
        for rank in ranks:
            check_deadline()
            solver.add(rank >= 0, rank < face_count)
        symbols = {}
        for pair in variables:
            check_deadline()
            left, right = pair
            fixed = initial_assignments.get(pair)
            if fixed is not None:
                solver.add(ranks[left] > ranks[right] if fixed == 1 else ranks[right] > ranks[left])
            else:
                # Use the rank comparison itself as the table literal. A
                # strict comparison in either direction is still required,
                # so ties cannot change a table when extracting the order.
                symbol = ranks[left] > ranks[right]
                symbols[pair] = symbol
                solver.add(ranks[left] != ranks[right])
        for constraint in constraints:
            check_deadline()
            if constraint.type == "transitivity":
                continue
            raw_pairs = _constraint_pairs(constraint)
            if all(_canonical_pair(pair) in initial_assignments for pair in raw_pairs):
                continue  # Already checked by propagation; checked again below.
            terms = []
            for state in _constraint_valid_states(constraint, initial_assignments):
                literals = []
                for pair, value in zip(raw_pairs, state, strict=True):
                    canonical = _canonical_pair(pair)
                    if canonical in initial_assignments:
                        continue
                    symbol = symbols[canonical]
                    literals.append(symbol if _canonical_assignment(pair, value) == 1 else z3.Not(symbol))
                terms.append(z3.And(*literals) if literals else z3.BoolVal(True, ctx=context))
            solver.add(z3.Or(*terms) if terms else z3.BoolVal(False, ctx=context))
            stats["encoded_hazard_constraint_count"] += 1
        check_deadline()
        remaining_ms = int((deadline_monotonic - time.monotonic()) * 1000)
        if remaining_ms <= 0:
            return unknown("native_layer_deadline")
        solver.set(timeout=remaining_ms)
        stats["internal_timeout_ms"] = remaining_ms
        stats["check_calls"] = 1
        raw = solver.check()
        stats["raw_status"] = str(raw)
        stats["solver_statistics"] = {key: solver.statistics().get_key_value(key)
                                      for key in solver.statistics().keys()}
        if raw == z3.unsat:
            return LayerSolveResult(False, "infeasible", stats=stats)
        if raw != z3.sat:
            stats["reason_unknown"] = solver.reason_unknown()
            return unknown("native_layer_solver_unknown")
        check_deadline()
        model = solver.model()
        values = [model.eval(rank, model_completion=False) for rank in ranks]
        if any(not z3.is_int_value(value) for value in values):
            return unknown("native_layer_incomplete_rank_model")
        face_order = sorted(range(face_count), key=lambda face: (-values[face].as_long(), face))
        positions = {face: index for index, face in enumerate(face_order)}
        orders = {pair: (1 if positions[pair[0]] < positions[pair[1]] else 2) for pair in variables}
        # Check the extracted total order, rather than trusting solver symbols
        # or replaying only the reduced formula.
        for pair, value in initial_assignments.items():
            check_deadline()
            if orders.get(pair) != value:
                return unknown("native_layer_fixed_order_replay_failed")
        for constraint in constraints:
            check_deadline()
            state = tuple(_relative_assignment(pair, orders[_canonical_pair(pair)])
                          for pair in _constraint_pairs(constraint))
            if state not in _valid_states(constraint):
                return unknown("native_layer_valid_state_replay_failed")
        stats.update(face_order_above_to_below=face_order,
                     replayed_constraint_count=len(constraints),
                     replayed_fixed_and_propagated_order_count=len(initial_assignments))
        return LayerSolveResult(True, "feasible", orders=orders, stats=stats)
    except _LayerSearchDeadline:
        return unknown("native_layer_deadline")

@lru_cache(maxsize=4096)
def _canonical_table_implications(
    constraint_type: LayerConstraintType, partial_code: int,
) -> tuple[tuple[int, LayerAssignment], ...] | None:
    """Native canonical-table implications for a base-three partial state.

    Zero means unassigned. This small lookup is shared by geometrically
    different constraints; face identities and pair directions stay in the
    caller. Repeated pairs and explicit tables use the general evaluator.
    """
    partial = []
    for _ in PAIR_MAPS[constraint_type]:
        partial.append(partial_code % 3)
        partial_code //= 3
    candidates = [state for state in VALID_LAYER_STATES[constraint_type]
                  if all(value == 0 or value == state[index]
                         for index, value in enumerate(partial))]
    if not candidates:
        return None
    return tuple((index, candidates[0][index]) for index in range(len(partial))
                 if partial[index] == 0
                 and all(state[index] == candidates[0][index] for state in candidates))

def _propagate_forced_orders(
    constraints: list[LayerConstraint],
    initial_assignments: dict[LayerPair, LayerAssignment],
    *,
    initial_assignment_sources: dict[LayerPair, set[LayerConstraint]] | None = None,
    deadline_monotonic: float | None = None,
    compile_canonical_tables: bool = False,
) -> tuple[
    bool,
    dict[LayerPair, LayerAssignment],
    dict[str, Any] | None,
    dict[str, int],
    dict[LayerPair, set[LayerConstraint]],
    set[LayerConstraint],
]:
    assignments = dict(initial_assignments)
    assignment_sources = {
        pair: set(source)
        for pair, source in (initial_assignment_sources or {}).items()
    }
    incidence: dict[LayerPair, set[int]] = {}
    # Only the rank path omits exhaustive transitivity. Keep the legacy
    # propagator from retaining prepared rows for potentially huge ledgers.
    prepared = [] if compile_canonical_tables else None
    for index, constraint in enumerate(constraints):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise _LayerSearchDeadline
        pairs = _constraint_pairs(constraint)
        canonical_pairs = tuple(_canonical_pair(pair) for pair in pairs)
        if prepared is not None:
            reverse = tuple(pair[0] > pair[1] for pair in pairs)
            canonical_table = (constraint.type in PAIR_MAPS
                               and constraint.valid_states is None
                               and len(set(canonical_pairs)) == len(canonical_pairs))
            prepared.append((pairs, canonical_pairs, reverse, canonical_table))
        for pair in canonical_pairs:
            incidence.setdefault(pair, set()).add(index)

    queue = list(range(len(constraints)))
    queued = set(queue)
    cursor = 0
    propagated = 0
    while cursor < len(queue):
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise _LayerSearchDeadline
        constraint_index = queue[cursor]
        cursor += 1
        queued.discard(constraint_index)
        constraint = constraints[constraint_index]
        if prepared is None:
            pairs = _constraint_pairs(constraint)
            canonical_pairs = tuple(_canonical_pair(pair) for pair in pairs)
            reverse = tuple(pair[0] > pair[1] for pair in pairs)
            canonical_table = False
        else:
            pairs, canonical_pairs, reverse, canonical_table = prepared[constraint_index]
        if canonical_table:
            code, multiplier = 0, 1
            for pair, flipped in zip(canonical_pairs, reverse, strict=True):
                value = assignments.get(pair, 0)
                code += (3 - value if value and flipped else value) * multiplier
                multiplier *= 3
            implied = _canonical_table_implications(constraint.type, code)
        else:
            candidates = _constraint_valid_states(constraint, assignments)
            implied = None if not candidates else tuple(
                (pair_index, next(iter(values)))
                for pair_index in range(len(pairs))
                if len(values := {state[pair_index] for state in candidates}) == 1)
        if implied is None:
            core = {constraint}
            fixed_pairs: list[list[int]] = []
            for canonical in canonical_pairs:
                source = assignment_sources.get(canonical, set())
                core.update(source)
                if canonical in assignments and not source:
                    fixed_pairs.append(list(canonical))
            return (
                False,
                assignments,
                {
                    "constraint": constraint.to_dict(),
                    "constraint_index": constraint_index,
                    "reason": "fixed_orders_violate_constraint",
                    "fixed_or_decision_pairs": fixed_pairs,
                },
                {"propagation_round_count": cursor, "propagated_order_count": propagated},
                assignment_sources,
                core,
            )
        for pair_index, value in implied:
            canonical = canonical_pairs[pair_index]
            if canonical in assignments:
                continue
            assignments[canonical] = 3 - value if reverse[pair_index] else value
            source = {constraint}
            for related_pair in canonical_pairs:
                source.update(assignment_sources.get(related_pair, set()))
            assignment_sources[canonical] = source
            propagated += 1
            for affected in incidence.get(canonical, set()):
                if affected not in queued:
                    queue.append(affected)
                    queued.add(affected)
    return (
        True,
        assignments,
        None,
        {"propagation_round_count": cursor, "propagated_order_count": propagated},
        assignment_sources,
        set(),
    )

def _infeasible_core_conflict(
    raw_core: set[LayerConstraint],
    *,
    fixed_orders: dict[LayerPair, LayerAssignment],
    search_conflict: dict[str, Any] | None,
) -> dict[str, Any]:
    core = _irreducible_infeasible_core(raw_core, fixed_orders=fixed_orders)
    face_ids = sorted({int(face) for constraint in core for face in constraint.faces})
    return {
        "reason": "irreducible_infeasible_constraint_core",
        "constraint_core": [constraint.to_dict() for constraint in core],
        "constraint_core_size": len(core),
        "face_ids": face_ids,
        "face_count": len(face_ids),
        "irreducible_by_single_constraint_deletion": True,
        "raw_provenance_constraint_count": len(raw_core),
        "search_conflict": search_conflict,
    }

def _irreducible_infeasible_core(
    raw_core: set[LayerConstraint],
    *,
    fixed_orders: dict[LayerPair, LayerAssignment],
) -> list[LayerConstraint]:
    core = sorted(raw_core, key=_constraint_sort_key)
    if not core:
        return []
    index = 0
    while index < len(core):
        trial = core[:index] + core[index + 1 :]
        if trial and _constraint_set_infeasible(trial, fixed_orders=fixed_orders):
            core = trial
            continue
        index += 1
    return core

def _constraint_set_infeasible(
    constraints: list[LayerConstraint],
    *,
    fixed_orders: dict[LayerPair, LayerAssignment],
) -> bool:
    variables = sorted(
        {
            _canonical_pair(pair)
            for constraint in constraints
            for pair in _constraint_pairs(constraint)
        }
        | {_canonical_pair(pair) for pair in fixed_orders}
    )
    result = _search_layer_orders(
        variables,
        constraints,
        fixed_orders,
        explain_infeasible=False,
    )
    return not result.solved

def _constraint_sort_key(constraint: LayerConstraint) -> tuple[str, tuple[int, ...]]:
    return constraint.type, constraint.faces

def _constraint_valid_states(
    constraint: LayerConstraint,
    assignments: dict[LayerPair, LayerAssignment],
) -> list[tuple[LayerAssignment, ...]]:
    pairs = _constraint_pairs(constraint)
    candidates: list[tuple[LayerAssignment, ...]] = []
    for state in _valid_states(constraint):
        internal: dict[LayerPair, LayerAssignment] = {}
        valid = True
        for pair, relative_value in zip(pairs, state, strict=True):
            canonical = _canonical_pair(pair)
            canonical_value = _canonical_assignment(pair, relative_value)
            if canonical in internal and internal[canonical] != canonical_value:
                valid = False
                break
            if canonical in assignments and assignments[canonical] != canonical_value:
                valid = False
                break
            internal[canonical] = canonical_value
        if valid:
            candidates.append(state)
    return candidates

def _constraint_components(
    variables: list[LayerPair],
    constraints: list[LayerConstraint],
) -> list[tuple[list[LayerPair], list[LayerConstraint]]]:
    variable_set = {_canonical_pair(pair) for pair in variables}
    adjacency: dict[LayerPair, set[LayerPair]] = {pair: set() for pair in variable_set}
    constraint_pairs: list[tuple[LayerConstraint, list[LayerPair]]] = []
    for constraint in constraints:
        pairs = [_canonical_pair(pair) for pair in _constraint_pairs(constraint)]
        pairs = [pair for pair in pairs if pair in variable_set]
        constraint_pairs.append((constraint, pairs))
        for left_idx, left in enumerate(pairs):
            adjacency.setdefault(left, set())
            for right in pairs[left_idx + 1 :]:
                adjacency.setdefault(right, set())
                adjacency[left].add(right)
                adjacency[right].add(left)

    components: list[tuple[list[LayerPair], list[LayerConstraint]]] = []
    seen: set[LayerPair] = set()
    for root in sorted(variable_set):
        if root in seen:
            continue
        stack = [root]
        members: set[LayerPair] = set()
        while stack:
            pair = stack.pop()
            if pair in members:
                continue
            members.add(pair)
            stack.extend(sorted(adjacency.get(pair, set()) - members))
        seen |= members
        member_constraints = [
            constraint for constraint, pairs in constraint_pairs if any(pair in members for pair in pairs)
        ]
        components.append((sorted(members), member_constraints))
    return components

def _ordered_variables(
    variables: list[LayerPair],
    constraints: list[LayerConstraint],
    assignments: dict[LayerPair, LayerAssignment],
) -> list[LayerPair]:
    incidence = {pair: 0 for pair in variables}
    for constraint in constraints:
        for pair in _constraint_pairs(constraint):
            incidence[_canonical_pair(pair)] = incidence.get(_canonical_pair(pair), 0) + 1
    return sorted(variables, key=lambda pair: (pair in assignments, -incidence.get(pair, 0), pair))

def _constraint_pairs(constraint: LayerConstraint) -> list[LayerPair]:
    if constraint.type in {"vertex_local", "packet_side"}:
        minimum_face_entries = 8 if constraint.type == "vertex_local" else 4
        if len(constraint.faces) < minimum_face_entries or len(constraint.faces) % 2:
            raise ValueError(
                f"{constraint.type} constraint requires at least "
                f"{minimum_face_entries // 2} face pairs"
            )
        return [
            (int(constraint.faces[index]), int(constraint.faces[index + 1]))
            for index in range(0, len(constraint.faces), 2)
        ]
    if constraint.type not in PAIR_MAPS:
        raise ValueError(f"Unsupported layer constraint type: {constraint.type}")
    face_indices = PAIR_MAPS[constraint.type]
    if len(constraint.faces) <= max(max(pair) for pair in face_indices):
        raise ValueError(f"Constraint {constraint.type} has too few faces")
    return [(int(constraint.faces[left]), int(constraint.faces[right])) for left, right in face_indices]

def _valid_states(
    constraint: LayerConstraint,
) -> tuple[tuple[LayerAssignment, ...], ...]:
    if constraint.type in {"vertex_local", "packet_side"}:
        states = constraint.valid_states or ()
        pair_count = len(_constraint_pairs(constraint))
        if not states:
            raise ValueError(
                f"{constraint.type} constraint requires explicit valid states"
            )
        if any(
            len(state) != pair_count or any(value not in {1, 2} for value in state)
            for state in states
        ):
            raise ValueError(
                f"{constraint.type} constraint has an invalid state table"
            )
        return tuple(sorted(set(states)))
    if constraint.valid_states is not None:
        raise ValueError(f"{constraint.type} uses the canonical valid-state table")
    return tuple(sorted(VALID_LAYER_STATES[constraint.type]))

def _canonical_pair(pair: LayerPair) -> LayerPair:
    left, right = int(pair[0]), int(pair[1])
    if left == right:
        raise ValueError("Layer-order pair must contain two distinct faces")
    return (left, right) if left < right else (right, left)

def _canonical_assignment(pair: LayerPair, assignment: int) -> LayerAssignment:
    if assignment not in {1, 2}:
        raise ValueError("Layer-order assignment must be 1 or 2")
    left, right = int(pair[0]), int(pair[1])
    if left < right:
        return assignment  # type: ignore[return-value]
    return (2 if assignment == 1 else 1)  # type: ignore[return-value]

def _relative_assignment(pair: LayerPair, canonical_assignment: LayerAssignment) -> LayerAssignment:
    left, right = int(pair[0]), int(pair[1])
    if left < right:
        return canonical_assignment
    return (2 if canonical_assignment == 1 else 1)  # type: ignore[return-value]

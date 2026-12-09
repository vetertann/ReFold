from __future__ import annotations

from collections import deque

from dataclasses import asdict, dataclass, field

from itertools import combinations

import math

import struct

import time

from typing import Any

from boxpleat.layer_certificate import (
    check_layer_order_certificate,
    certificate_ledger,
    make_layer_certificate,
    verify_layer_certificate,
)

from boxpleat.layer_order import LayerConstraint, LayerSolveResult, solve_layer_constraints

from boxpleat.ownership_census import cycle_facet_owner_map, summarize_cycle_ownership

ACTIVE_OR_CREASE_ASSIGNMENTS = {"M", "V", "F", "U"}

ACTIVE_MV_ASSIGNMENTS = {"M", "V"}

MAX_LAYER_COMPONENT_VARIABLES = 64

MAX_COMPRESSED_DUPLICATE_POLYGONS = 16

MAX_LAYER_INDEX_CELLS = 262_144

Affine2D = tuple[float, float, float, float, float, float]

class _LayerGeometryDeadline(Exception):
    pass

@dataclass(frozen=True)
class VertexKawasakiResidual:
    vertex: int
    degree: int
    residual_deg: float
    alternating_sum_a_deg: float
    alternating_sum_b_deg: float
    sector_angles_deg: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(frozen=True)
class KawasakiReport:
    valid: bool
    worst_residual_deg: float
    checked_vertex_count: int
    failing_vertex_count: int
    skipped_boundary_vertex_count: int
    skipped_low_degree_vertex_count: int
    odd_degree_vertex_count: int
    threshold_deg: float | None
    vertices: list[VertexKawasakiResidual] = field(default_factory=list)
    failing_vertices: list[VertexKawasakiResidual] = field(default_factory=list)
    odd_degree_vertices: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["vertices"] = [vertex.to_dict() for vertex in self.vertices]
        data["failing_vertices"] = [vertex.to_dict() for vertex in self.failing_vertices]
        return data

@dataclass(frozen=True)
class VertexMaekawaBalance:
    vertex: int
    mountain_count: int
    valley_count: int
    unknown_count: int
    active_degree: int
    balance: int
    valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(frozen=True)
class VertexCrimpResult:
    vertex: int
    active_degree: int
    valid: bool
    sector_angles_deg: list[float] = field(default_factory=list)
    assignments: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(frozen=True)
class FlatFoldReport:
    valid: bool
    check: str
    checked_vertex_count: int
    failing_vertex_count: int
    skipped_vertex_count: int
    metrics: dict[str, Any] = field(default_factory=dict)
    vertices: list[dict[str, Any]] = field(default_factory=list)
    failing_vertices: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

@dataclass(frozen=True)
class GlobalReport:
    valid: bool
    status: str
    face_count: int
    constraint_count: int
    layer_order: list[int] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def _to_owned_dict(self) -> dict[str, Any]:
        """Materialize an unretained temporary report without copying its payload.

        The caller takes ownership of the nested values and must discard this
        report. Existing callers that retain a report use the independent
        public ``to_dict()`` instead.
        """
        return {
            "valid": self.valid,
            "status": self.status,
            "face_count": self.face_count,
            "constraint_count": self.constraint_count,
            "layer_order": self.layer_order,
            "conflicts": self.conflicts,
            "metrics": self.metrics,
        }

def kawasaki(p: Any, tol_deg: float = 1e-6) -> FlatFoldReport:
    report = kawasaki_report(_as_fold(p), threshold_deg=float(tol_deg))
    failing = [item.to_dict() for item in report.failing_vertices]
    errors: list[dict[str, Any]] = []
    if report.odd_degree_vertices:
        errors.append(
            {
                "code": "E_FF_KAWASAKI_ODD_DEGREE",
                "message": f"{len(report.odd_degree_vertices)} interior vertices have odd crease degree.",
                "vertex_ids": list(report.odd_degree_vertices),
            }
        )
    if failing:
        errors.append(
            {
                "code": "E_FF_KAWASAKI",
                "message": f"Worst Kawasaki residual is {report.worst_residual_deg:.6f} deg.",
                "worst_residual_deg": report.worst_residual_deg,
            }
        )
    return FlatFoldReport(
        valid=bool(report.valid),
        check="kawasaki",
        checked_vertex_count=report.checked_vertex_count,
        failing_vertex_count=report.failing_vertex_count + report.odd_degree_vertex_count,
        skipped_vertex_count=report.skipped_boundary_vertex_count + report.skipped_low_degree_vertex_count,
        metrics={
            "worst_residual_deg": report.worst_residual_deg,
            "threshold_deg": report.threshold_deg,
            "odd_degree_vertex_count": report.odd_degree_vertex_count,
        },
        vertices=[item.to_dict() for item in report.vertices],
        failing_vertices=failing,
        errors=errors,
    )

def maekawa(p: Any) -> FlatFoldReport:
    pattern_fold = _as_fold(p)
    vertices = pattern_fold.get("vertices_coords", [])
    edges = pattern_fold.get("edges_vertices", [])
    assignments = pattern_fold.get("edges_assignment", [])
    if not isinstance(vertices, list) or not isinstance(edges, list):
        return FlatFoldReport(
            valid=False,
            check="maekawa",
            checked_vertex_count=0,
            failing_vertex_count=0,
            skipped_vertex_count=0,
            errors=[{"code": "E_FF_INPUT", "message": "FOLD payload is missing vertices or edges."}],
        )
    if not isinstance(assignments, list) or len(assignments) != len(edges):
        assignments = ["U"] * len(edges)

    points = [_point2(vertex) for vertex in vertices]
    boundary = _boundary_vertices(points, pattern_fold)
    incident: dict[int, list[str]] = {idx: [] for idx, point in enumerate(points) if point is not None and idx not in boundary}
    for edge, assignment in zip(edges, assignments, strict=False):
        if not _valid_edge(edge, len(points)):
            continue
        value = str(assignment or "U").upper()
        if value not in ACTIVE_MV_ASSIGNMENTS and value != "U":
            continue
        a, b = int(edge[0]), int(edge[1])
        if a in incident:
            incident[a].append(value)
        if b in incident:
            incident[b].append(value)

    checked: list[VertexMaekawaBalance] = []
    failing: list[VertexMaekawaBalance] = []
    skipped = 0
    for vertex_id, values in incident.items():
        active_degree = len(values)
        if active_degree < 4:
            skipped += 1
            continue
        mountain = values.count("M")
        valley = values.count("V")
        unknown = values.count("U")
        valid = unknown == 0 and active_degree % 2 == 0 and abs(mountain - valley) == 2
        balance = mountain - valley
        record = VertexMaekawaBalance(
            vertex=vertex_id,
            mountain_count=mountain,
            valley_count=valley,
            unknown_count=unknown,
            active_degree=active_degree,
            balance=balance,
            valid=valid,
        )
        checked.append(record)
        if not valid:
            failing.append(record)

    errors = []
    if failing:
        errors.append(
            {
                "code": "E_FF_MAEKAWA",
                "message": f"{len(failing)} interior vertices violate Maekawa balance.",
                "vertex_ids": [item.vertex for item in failing[:12]],
            }
        )
    return FlatFoldReport(
        valid=not failing,
        check="maekawa",
        checked_vertex_count=len(checked),
        failing_vertex_count=len(failing),
        skipped_vertex_count=skipped + len(boundary),
        metrics={"failing_vertex_count": len(failing)},
        vertices=[item.to_dict() for item in checked],
        failing_vertices=[item.to_dict() for item in failing],
        errors=errors,
    )

def crimping(p: Any, tol_deg: float = 1e-6) -> FlatFoldReport:
    pattern_fold = _as_fold(p)
    vertices = pattern_fold.get("vertices_coords", [])
    edges = pattern_fold.get("edges_vertices", [])
    assignments = pattern_fold.get("edges_assignment", [])
    if not isinstance(vertices, list) or not isinstance(edges, list):
        return FlatFoldReport(
            valid=False,
            check="crimping",
            checked_vertex_count=0,
            failing_vertex_count=0,
            skipped_vertex_count=0,
            errors=[{"code": "E_FF_INPUT", "message": "FOLD payload is missing vertices or edges."}],
        )
    if not isinstance(assignments, list) or len(assignments) != len(edges):
        assignments = ["U"] * len(edges)

    points = [_point2(vertex) for vertex in vertices]
    boundary = _boundary_vertices(points, pattern_fold)
    incident: dict[int, list[tuple[float, str]]] = {
        idx: [] for idx, point in enumerate(points) if point is not None and idx not in boundary
    }
    for edge, assignment in zip(edges, assignments, strict=False):
        if not _valid_edge(edge, len(points)):
            continue
        value = str(assignment or "U").upper()
        if value not in ACTIVE_MV_ASSIGNMENTS and value != "U":
            continue
        a, b = int(edge[0]), int(edge[1])
        point_a = points[a]
        point_b = points[b]
        if point_a is None or point_b is None:
            continue
        ax, ay = point_a
        bx, by = point_b
        if a in incident:
            incident[a].append((_normalize_angle(math.atan2(by - ay, bx - ax)), value))
        if b in incident:
            incident[b].append((_normalize_angle(math.atan2(ay - by, ax - bx)), value))

    checked: list[VertexCrimpResult] = []
    failing: list[VertexCrimpResult] = []
    skipped = 0
    for vertex_id, creases in incident.items():
        if len(creases) < 4:
            skipped += 1
            continue
        ordered = sorted(creases, key=lambda item: item[0])
        if any(assignment == "U" for _, assignment in ordered):
            record = VertexCrimpResult(
                vertex=vertex_id,
                active_degree=len(ordered),
                valid=False,
                assignments=[assignment for _, assignment in ordered],
                reason="unknown_mv_assignment",
            )
            checked.append(record)
            failing.append(record)
            continue
        sectors = _vertex_crimp_sectors(ordered)
        reduction = _crimp_reduce(sectors, tol_deg=tol_deg)
        record = VertexCrimpResult(
            vertex=vertex_id,
            active_degree=len(ordered),
            valid=bool(reduction["valid"]),
            sector_angles_deg=[float(sector["theta"]) for sector in sectors],
            assignments=[assignment for _, assignment in ordered],
            reason=str(reduction["reason"]),
        )
        checked.append(record)
        if not record.valid:
            failing.append(record)

    errors = []
    if failing:
        errors.append(
            {
                "code": "E_FF_CRIMP",
                "message": f"{len(failing)} interior vertices fail the crimping local flat-foldability test.",
                "vertex_ids": [item.vertex for item in failing[:12]],
            }
        )
    return FlatFoldReport(
        valid=not failing,
        check="crimping",
        checked_vertex_count=len(checked),
        failing_vertex_count=len(failing),
        skipped_vertex_count=skipped + len(boundary),
        metrics={"failing_vertex_count": len(failing)},
        vertices=[item.to_dict() for item in checked],
        failing_vertices=[item.to_dict() for item in failing],
        errors=errors,
    )

def _vertex_crimp_sectors(ordered_creases: list[tuple[float, str]]) -> list[dict[str, Any]]:
    sectors: list[dict[str, Any]] = []
    for idx, (angle, assignment) in enumerate(ordered_creases):
        next_angle, next_assignment = ordered_creases[(idx + 1) % len(ordered_creases)]
        theta = next_angle - angle
        if idx == len(ordered_creases) - 1:
            theta += math.tau
        sectors.append({"theta": math.degrees(theta), "left": assignment, "right": next_assignment})
    return sectors

def _crimp_reduce(vertex_sectors: list[dict[str, Any]], *, tol_deg: float) -> dict[str, Any]:
    if len(vertex_sectors) < 2:
        return {"valid": False, "reason": "too_few_sectors", "remaining_sector_count": len(vertex_sectors)}

    active: list[dict[str, Any]] = []
    for sector in vertex_sectors:
        left = str(sector.get("left", "")).upper()
        right = str(sector.get("right", "")).upper()
        if left not in ACTIVE_MV_ASSIGNMENTS or right not in ACTIVE_MV_ASSIGNMENTS:
            return {"valid": False, "reason": "non_mv_boundary", "remaining_sector_count": len(active)}
        try:
            theta = float(sector.get("theta", 0.0))
        except (TypeError, ValueError):
            return {"valid": False, "reason": "invalid_sector_angle", "remaining_sector_count": len(active)}
        if theta < -float(tol_deg):
            return {"valid": False, "reason": "negative_sector_angle", "remaining_sector_count": len(active)}
        active.append({"theta": max(theta, 0.0), "left": left, "right": right})

    def is_local_min(index: int) -> bool:
        if not active:
            return False
        sector = active[index]
        if sector["left"] == sector["right"]:
            return False
        prev_sector = active[(index - 1) % len(active)]
        next_sector = active[(index + 1) % len(active)]
        return bool(
            sector["theta"] <= prev_sector["theta"] + float(tol_deg)
            and sector["theta"] <= next_sector["theta"] + float(tol_deg)
        )

    step_count = 0
    while len(active) > 2:
        candidates = [idx for idx in range(len(active)) if is_local_min(idx)]
        if not candidates:
            break
        index = candidates[0]
        step_count += 1
        left_index = (index - 1) % len(active)
        right_index = (index + 1) % len(active)
        if left_index == right_index:
            break
        left_sector = active[left_index]
        sector = active[index]
        right_sector = active[right_index]
        merged_theta = float(left_sector["theta"]) - float(sector["theta"]) + float(right_sector["theta"])
        if merged_theta < -float(tol_deg):
            return {
                "valid": False,
                "reason": "negative_merged_sector_angle",
                "remaining_sector_count": len(active),
                "step_count": step_count,
            }
        left_sector["theta"] = max(merged_theta, 0.0)
        left_sector["right"] = right_sector["right"]
        remove_indices = {index, right_index}
        active = [item for item_idx, item in enumerate(active) if item_idx not in remove_indices]
        if not active:
            break

    if len(active) == 2:
        remaining = [str(value) for sector in active for value in (sector["left"], sector["right"])]
        valid = bool(remaining and all(value == remaining[0] for value in remaining))
        return {
            "valid": valid,
            "reason": "reduced_to_identical_pair" if valid else "remaining_creases_not_identical",
            "remaining_sector_count": len(active),
            "step_count": step_count,
        }
    return {
        "valid": False,
        "reason": "no_reducible_local_minimum",
        "remaining_sector_count": len(active),
        "step_count": step_count,
    }

def _realized_state_kawasaki(
    pattern_fold: dict[str, Any], folded_positions: Any, *, tol_deg: float
) -> FlatFoldReport:
    """Replace only the angular predicate using measured, rigid face maps.

    M/V signs are deliberately irrelevant here so order-first may use its
    provisional all-M assignment. Maekawa/crimping still run on final signs in
    ``local_flat_foldable``. The diagnostic never rewrites the source topology.
    """
    # The diagnostic imports the legacy residual function from this module.
    from boxpleat.flat_subdivision_diagnostic import diagnose_active_rays

    evidence_tol = 1e-8
    errors: list[dict[str, Any]] = []
    diagnostic: dict[str, Any] = {}
    try:
        if folded_positions is None:
            raise ValueError("Realized-state mode requires measured folded positions or face occurrences")
        if not math.isfinite(float(tol_deg)) or float(tol_deg) < 0:
            raise ValueError("Realized-state angular tolerance must be finite and nonnegative")
        diagnostic = diagnose_active_rays(
            pattern_fold, folded_positions, tol=evidence_tol,
            angle_tol_deg=evidence_tol, threshold_deg=float(tol_deg),
        )
    except (TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
        errors.append({"code": "E_FF_REALIZED_WITNESS", "message": str(exc)})

    if diagnostic:
        if not diagnostic["necessary_condition_pass"]:
            errors.append({
                "code": "E_FF_REALIZED_ACTIVE_RAYS",
                "message": "Measured active rays are incompatible, unresolved or nonrigid.",
                "vertex_ids": diagnostic["active_ray_failures"],
                "unresolved_edges": diagnostic["unresolved_edges"],
                "nonrigid_faces": diagnostic["nonrigid_faces"],
            })
        for row in diagnostic["edge_details"]:
            if row["assignment"] not in ACTIVE_MV_ASSIGNMENTS:
                continue
            angle = row["declared_angle_deg"]
            half_turn = (
                isinstance(angle, (int, float)) and not isinstance(angle, bool)
                and math.isfinite(angle) and abs(abs(angle) - 180.0) <= evidence_tol
            )
            parity = (
                len(row["adjacent_faces"]) == 2
                and row.get("half_turn_map_delta", math.inf) <= evidence_tol
                and row.get("max_fit_residual", math.inf) <= evidence_tol
                and row.get("max_metric_residual", math.inf) <= evidence_tol
            )
            if not half_turn or not parity:
                errors.append({
                    "code": "E_FF_REALIZED_ACTIVE_PARITY", "edge_id": row["edge"],
                    "message": "An active crease lacks a declared half-turn or measured reflection parity.",
                    "declared_half_turn": half_turn, "measured_reflection_parity": parity,
                    "half_turn_map_delta": row.get("half_turn_map_delta"),
                })
    checked = [row for row in diagnostic.get("vertices", []) if not row["boundary"]]
    failures = [row for row in checked if row["status"] != "satisfied"]
    return FlatFoldReport(
        valid=not errors, check="realized_state_kawasaki",
        checked_vertex_count=len(checked), failing_vertex_count=len(failures),
        skipped_vertex_count=len(diagnostic.get("vertices", [])) - len(checked),
        metrics={"realized_state": True, "geometry_tolerance": evidence_tol,
                 "angle_evidence_tolerance_deg": evidence_tol, "threshold_deg": tol_deg,
                 "active_ray_diagnostic": diagnostic},
        vertices=checked, failing_vertices=failures, errors=errors,
    )

def local_flat_foldable(
    p: Any, tol_deg: float = 1e-6, *,
    realized_state: bool = False, folded_positions: Any = None,
) -> FlatFoldReport:
    """Check local validity; opt-in realized mode requires measured geometry.

    Only Kawasaki's angular rays change in realized mode. Full topology,
    Maekawa and crimping retain their existing checks and source assignments.
    """
    pattern_fold = _as_fold(p)
    topology_errors = _active_mv_face_topology_errors(pattern_fold)
    kawasaki_result = (
        _realized_state_kawasaki(pattern_fold, folded_positions, tol_deg=tol_deg)
        if realized_state else kawasaki(pattern_fold, tol_deg=tol_deg)
    )
    maekawa_result = maekawa(pattern_fold)
    crimping_result = crimping(pattern_fold, tol_deg=tol_deg)
    errors = (
        list(topology_errors)
        + list(kawasaki_result.errors)
        + list(maekawa_result.errors)
        + list(crimping_result.errors)
    )
    return FlatFoldReport(
        valid=bool(
            not topology_errors
            and kawasaki_result.valid
            and maekawa_result.valid
            and crimping_result.valid
        ),
        check="local_flat_foldable",
        checked_vertex_count=max(
            kawasaki_result.checked_vertex_count,
            maekawa_result.checked_vertex_count,
            crimping_result.checked_vertex_count,
        ),
        failing_vertex_count=(
            kawasaki_result.failing_vertex_count
            + maekawa_result.failing_vertex_count
            + crimping_result.failing_vertex_count
        ),
        skipped_vertex_count=max(
            kawasaki_result.skipped_vertex_count,
            maekawa_result.skipped_vertex_count,
            crimping_result.skipped_vertex_count,
        ),
        metrics={
            "active_mv_face_topology": {
                "valid": not topology_errors,
                "error_count": len(topology_errors),
            },
            "kawasaki": kawasaki_result.to_dict(),
            "maekawa": maekawa_result.to_dict(),
            "crimping": crimping_result.to_dict(),
        },
        vertices=[],
        failing_vertices=(
            list(kawasaki_result.failing_vertices)
            + list(maekawa_result.failing_vertices)
            + list(crimping_result.failing_vertices)
        ),
        errors=errors,
    )

def _active_mv_face_topology_errors(pattern_fold: dict[str, Any]) -> list[dict[str, Any]]:
    """Reject active creases that are absent from the exported face complex."""

    faces = pattern_fold.get("faces_vertices", [])
    edges = pattern_fold.get("edges_vertices", [])
    assignments = pattern_fold.get("edges_assignment", [])
    if not isinstance(faces, list) or not faces:
        return []
    if not isinstance(edges, list) or not isinstance(assignments, list):
        return []

    face_incidence: dict[tuple[int, int], set[int]] = {}
    for face_id, face in enumerate(faces):
        if not isinstance(face, (list, tuple)) or len(face) < 3:
            continue
        vertices = [int(vertex) for vertex in face if isinstance(vertex, int)]
        for left, right in zip(vertices, vertices[1:] + vertices[:1], strict=False):
            face_incidence.setdefault(tuple(sorted((left, right))), set()).add(int(face_id))

    errors: list[dict[str, Any]] = []
    for edge_id, edge in enumerate(edges):
        assignment = str(assignments[edge_id] if edge_id < len(assignments) else "U").upper()
        if assignment not in ACTIVE_MV_ASSIGNMENTS or not _valid_edge(
            edge,
            len(pattern_fold.get("vertices_coords", []) or []),
        ):
            continue
        edge_key = tuple(sorted((int(edge[0]), int(edge[1]))))
        incident_faces = sorted(face_incidence.get(edge_key, set()))
        if len(incident_faces) == 2:
            continue
        errors.append(
            {
                "type": "active_mv_not_face_boundary",
                "edge_id": int(edge_id),
                "edge": list(edge_key),
                "assignment": assignment,
                "incident_face_count": len(incident_faces),
                "incident_faces": incident_faces,
            }
        )
    return errors

def global_flat_foldable(
    p: Any,
    *,
    max_face_count: int = 512,
    tol: float = 1e-6,
    max_layer_component_variables: int | None = None,
    max_layer_overlap_pairs: int | None = None,
    face_transform_trace_max_states: int = 20_000,
    use_rank_layer_solver: bool = False,
    realized_state: bool = False,
    folded_positions: Any = None,
    include_certificate_inputs: bool = False,
    use_native_layer_solver: bool = False,
    layer_solver_deadline_monotonic: float | None = None,
    certificate_mode: str = "exhaustive",
    saved_layer_order: list[int] | None = None,
) -> GlobalReport:
    if certificate_mode not in {"exhaustive", "compact"}:
        raise ValueError("Unknown layer certificate mode")
    if certificate_mode == "compact" and not use_native_layer_solver:
        raise ValueError("Compact layer certificates require the native rank solver")
    if saved_layer_order is not None and certificate_mode != "compact":
        raise ValueError("Saved layer orders require complete compact input regeneration")
    pattern_fold = _as_fold(p)
    faces = pattern_fold.get("faces_vertices", [])
    if not isinstance(faces, list):
        faces = []
    face_count = len(faces)
    if face_count > int(max_face_count):
        return GlobalReport(
            valid=False,
            status="unknown",
            face_count=face_count,
            constraint_count=0,
            metrics={"reason": "face_count_exceeds_bound", "max_face_count": int(max_face_count)},
        )

    local_options = (
        {"realized_state": True, "folded_positions": folded_positions}
        if realized_state else {}
    )
    local = local_flat_foldable(
        pattern_fold, tol_deg=math.degrees(tol) if tol < 0.1 else tol, **local_options
    )
    if not local.valid:
        return GlobalReport(
            valid=False,
            status="infeasible",
            face_count=face_count,
            constraint_count=0,
            conflicts=[{"type": "local_flat_foldability", "errors": local.errors}],
            metrics={"local": local.to_dict()},
        )
    if face_count <= 1:
        layer_order = list(range(face_count)) if saved_layer_order is None else saved_layer_order
        compact_inputs = {}
        if certificate_mode == "compact":
            compact_inputs = _compact_certificate_inputs(
                pattern_fold, layer_order, overlap_pairs=[], fixed_orders=[], constraints=[]
            )
            certificate = verify_layer_certificate(
                pattern_fold, compact_inputs["certificate_compact"],
                expected_ledger=compact_inputs["certificate_trusted_ledger"],
            )
        else:
            certificate = check_layer_order_certificate(pattern_fold, layer_order)
        return GlobalReport(
            valid=bool(certificate["valid"]),
            status=("feasible" if certificate["valid"] else
                    "unknown" if saved_layer_order is not None else "infeasible"),
            face_count=face_count,
            constraint_count=0,
            layer_order=layer_order if certificate["valid"] else [],
            conflicts=(
                []
                if certificate["valid"]
                else [{"type": "layer_order_certificate_invalid", "certificate": certificate}]
            ),
            metrics={
                "layer_order_solved": bool(certificate["valid"]),
                "method": "trivial_layer_order",
                "layer_order_certificate": certificate,
                **({"layer_order_search_performed": False} if saved_layer_order is not None else {}),
                **({**compact_inputs, "certificate_inputs_included": True}
                   if include_certificate_inputs and certificate_mode == "compact" else {}),
                **({"certificate_inputs_included": True,
                    "certificate_pair_orders": [], "certificate_constraints": []}
                   if include_certificate_inputs and certificate_mode == "exhaustive" else {}),
            },
        )

    graph = _face_adjacency(pattern_fold)
    if graph["unknown_constraints"]:
        return GlobalReport(
            valid=False,
            status="unknown",
            face_count=face_count,
            constraint_count=len(graph["constraints"]),
            conflicts=graph["unknown_constraints"],
            metrics={"reason": "unknown_assignments"},
        )

    transforms: dict[int, Affine2D] = {}
    conflicts: list[dict[str, Any]] = []
    component_count = 0
    for root_face in range(face_count):
        if root_face in transforms:
            continue
        component_count += 1
        transforms[root_face] = _identity_affine()
        queue = [root_face]
        while queue:
            face_id = queue.pop(0)
            current = transforms[face_id]
            for constraint in graph["by_face"].get(face_id, []):
                other = int(constraint["right"] if constraint["left"] == face_id else constraint["left"])
                edge = constraint["edge"]
                assignment = constraint["assignment"]
                relation = _identity_affine() if assignment == "F" else _reflection_affine(edge[0], edge[1])
                expected = _compose_affine(current, relation)
                existing = transforms.get(other)
                if existing is None:
                    transforms[other] = expected
                    queue.append(other)
                elif not _affine_close(existing, expected, tol=tol):
                    cycle = _face_transform_cycle_trace(
                        pattern_fold,
                        graph,
                        conflict_constraint=constraint,
                        start_face=face_id,
                        other_face=other,
                        tol=tol,
                        max_states=int(face_transform_trace_max_states),
                    )
                    conflicts.append(
                        {
                            "type": "face_transform_inconsistent",
                            "faces": [face_id, other],
                            "edge": [list(edge[0]), list(edge[1])],
                            "assignment": assignment,
                            "cycle": cycle,
                        }
                    )
    if conflicts:
        from boxpleat.three_invariant import (
            annotate_cycles_with_three_invariants,
            three_invariant_report,
        )

        invariant_report = three_invariant_report(
            pattern_fold,
            transforms=transforms,
            tol=float(tol),
        )
        annotate_cycles_with_three_invariants(conflicts, invariant_report)
        return GlobalReport(
            valid=False,
            status="infeasible",
            face_count=face_count,
            constraint_count=len(graph["constraints"]),
            conflicts=conflicts,
            metrics={
                "assigned_transform_count": len(transforms),
                "component_count": component_count,
                "three_invariant_summary": invariant_report["summary"],
            },
        )
    layer_solution = _solve_nonoverlap_layer_order(
        pattern_fold,
        transforms,
        graph,
        tol=tol,
        max_layer_component_variables=(
            MAX_LAYER_COMPONENT_VARIABLES
            if max_layer_component_variables is None
            else int(max_layer_component_variables)
        ),
        max_layer_overlap_pairs=max_layer_overlap_pairs,
        use_rank_milp=bool(use_rank_layer_solver),
        use_native_layer_solver=bool(use_native_layer_solver),
        layer_solver_deadline_monotonic=layer_solver_deadline_monotonic,
        certificate_mode=certificate_mode,
        saved_layer_order=saved_layer_order,
    )
    if layer_solution["solved"]:
        layer_order = list(layer_solution["layer_order"])
        if certificate_mode == "compact":
            certificate = verify_layer_certificate(
                pattern_fold, layer_solution.get("certificate_compact", {}),
                expected_ledger=layer_solution.get("certificate_trusted_ledger"),
            )
        else:
            certificate = check_layer_order_certificate(
                pattern_fold,
                layer_order,
                pair_orders=layer_solution.get("certificate_pair_orders", []),
                constraints=layer_solution.get("certificate_constraints", []),
            )
        if not certificate["valid"]:
            return GlobalReport(
                valid=False,
                status="unknown" if saved_layer_order is not None else "infeasible",
                face_count=face_count,
                constraint_count=len(graph["constraints"]),
                conflicts=[{"type": "layer_order_certificate_invalid", "certificate": certificate}],
                metrics={
                    "assigned_transform_count": len(transforms),
                    "component_count": component_count,
                    "method": "face_transform_closure_nonoverlap_layer_order",
                    "layer_order_solved": False,
                    "layer_order_certificate": certificate,
                    **dict(layer_solution["metrics"]),
                    **({"layer_order_reason": "saved_layer_order_rejected"}
                       if saved_layer_order is not None else {}),
                    **(_diagnostic_certificate_inputs(layer_solution)
                       if include_certificate_inputs else {}),
                },
            )
        return GlobalReport(
            valid=True,
            status="feasible",
            face_count=face_count,
            constraint_count=len(graph["constraints"]),
            layer_order=layer_order,
            metrics={
                "assigned_transform_count": len(transforms),
                "component_count": component_count,
                "method": "face_transform_closure_nonoverlap_layer_order",
                "layer_order_solved": True,
                "layer_order_certificate": certificate,
                **dict(layer_solution["metrics"]),
                **(_diagnostic_certificate_inputs(layer_solution)
                   if include_certificate_inputs else {}),
            },
        )
    layer_solver_status = str(layer_solution.get("metrics", {}).get("layer_solver_status", "unknown"))
    proved_infeasible = layer_solver_status == "infeasible"
    layer_conflict = layer_solution.get("metrics", {}).get("layer_solver_conflict")
    return GlobalReport(
        valid=False,
        status="infeasible" if proved_infeasible else "unknown",
        face_count=face_count,
        constraint_count=len(graph["constraints"]),
        layer_order=[],
        conflicts=(
            [{"type": "layer_order_infeasible", "conflict": layer_conflict}]
            if proved_infeasible
            else []
        ),
        metrics={
            "assigned_transform_count": len(transforms),
            "component_count": component_count,
            "method": "face_transform_consistency",
            "layer_order_solved": False,
            "layer_order_note": (
                "Layer-order constraints are infeasible."
                if proved_infeasible
                else "Layer-order feasibility is not solved; this is only a necessary closure check."
            ),
            **dict(layer_solution["metrics"]),
        },
    )

def _diagnostic_certificate_inputs(layer_solution: dict[str, Any]) -> dict[str, Any]:
    """Move checked inputs from the local solver result into its final report.

    ``global_flat_foldable`` owns the temporary result and no longer needs these
    payloads after checking them. Never synthesize missing certificate inputs.
    """
    names = (("certificate_compact", "certificate_trusted_ledger")
             if "certificate_compact" in layer_solution else
             ("certificate_pair_orders", "certificate_constraints"))
    included = all(name in layer_solution for name in names)
    return {"certificate_inputs_included": included,
            **{name: layer_solution.pop(name) for name in names if name in layer_solution}}

def _as_fold(p: Any) -> dict[str, Any]:
    if isinstance(p, dict):
        return p
    if all(hasattr(p, attr) for attr in ("vertices", "edges", "assignment")):
        n = int(getattr(p, "n", 1) or 1)
        raw_vertices = list(getattr(p, "vertices"))
        vertices: list[list[float]] = []
        for vertex in raw_vertices:
            if not isinstance(vertex, (list, tuple)) or len(vertex) < 2:
                raise ValueError("Pattern vertices must be coordinate pairs")
            x = float(vertex[0])
            y = float(vertex[1])
            if abs(x) > 1.0 or abs(y) > 1.0 or float(x).is_integer() and float(y).is_integer():
                vertices.append([x / n, y / n])
            else:
                vertices.append([x, y])
        return {
            "vertices_coords": vertices,
            "edges_vertices": [[int(a), int(b)] for a, b in getattr(p, "edges")],
            "edges_assignment": [str(value).upper() for value in getattr(p, "assignment")],
            "faces_vertices": [list(face) for face in (getattr(p, "faces", None) or [])],
            "metadata": dict(getattr(p, "metadata", {}) or {}),
        }
    raise TypeError("Expected a FOLD dict or GridCreasePattern-like object")

def _face_adjacency(pattern_fold: dict[str, Any]) -> dict[str, Any]:
    vertices = pattern_fold.get("vertices_coords", [])
    edges = pattern_fold.get("edges_vertices", [])
    assignments = pattern_fold.get("edges_assignment", [])
    faces = pattern_fold.get("faces_vertices", [])
    if not isinstance(vertices, list) or not isinstance(edges, list) or not isinstance(faces, list):
        return {"constraints": [], "by_face": {}, "unknown_constraints": [{"type": "invalid_fold"}]}
    if not isinstance(assignments, list) or len(assignments) != len(edges):
        assignments = ["U"] * len(edges)

    points = [_point2(vertex) for vertex in vertices]
    assignment_by_edge: dict[tuple[int, int], str] = {}
    for edge, assignment in zip(edges, assignments, strict=False):
        if _valid_edge(edge, len(vertices)):
            assignment_by_edge[tuple(sorted((int(edge[0]), int(edge[1]))))] = str(assignment or "U").upper()

    face_by_edge: dict[tuple[int, int], list[int]] = {}
    for face_id, face in enumerate(faces):
        if not isinstance(face, (list, tuple)) or len(face) < 3:
            continue
        face_vertices = [int(vertex_id) for vertex_id in face if isinstance(vertex_id, int)]
        for left, right in zip(face_vertices, face_vertices[1:] + face_vertices[:1], strict=False):
            key = tuple(sorted((left, right)))
            face_by_edge.setdefault(key, []).append(face_id)

    constraints: list[dict[str, Any]] = []
    by_face: dict[int, list[dict[str, Any]]] = {}
    unknown_constraints: list[dict[str, Any]] = []
    for edge_key, face_ids in face_by_edge.items():
        if len(face_ids) < 2:
            continue
        if len(face_ids) > 2:
            unknown_constraints.append({"type": "non_manifold_edge", "edge": list(edge_key), "faces": face_ids})
            continue
        assignment = assignment_by_edge.get(edge_key, "U")
        if assignment == "B":
            continue
        if assignment == "U":
            unknown_constraints.append({"type": "unknown_assignment", "edge": list(edge_key), "faces": face_ids})
            continue
        if assignment not in {"M", "V", "F"}:
            unknown_constraints.append({"type": "unsupported_assignment", "edge": list(edge_key), "assignment": assignment})
            continue
        p0 = points[edge_key[0]]
        p1 = points[edge_key[1]]
        if p0 is None or p1 is None:
            unknown_constraints.append({"type": "invalid_edge_points", "edge": list(edge_key)})
            continue
        constraint = {
            "left": int(face_ids[0]),
            "right": int(face_ids[1]),
            "edge": (p0, p1),
            "assignment": assignment,
        }
        constraints.append(constraint)
        by_face.setdefault(int(face_ids[0]), []).append(constraint)
        by_face.setdefault(int(face_ids[1]), []).append(constraint)
    return {"constraints": constraints, "by_face": by_face, "unknown_constraints": unknown_constraints}

def _face_transform_cycle_trace(
    pattern_fold: dict[str, Any],
    graph: dict[str, Any],
    *,
    conflict_constraint: dict[str, Any],
    start_face: int,
    other_face: int,
    tol: float,
    max_states: int = 20_000,
) -> dict[str, Any]:
    """Return the shortest face chain that is transform-inconsistent with the conflict edge."""

    owners = _semantic_face_owner_labels(pattern_fold)
    path, transform_inconsistent = _shortest_transform_inconsistent_constraint_path(
        graph,
        int(start_face),
        int(other_face),
        excluded_constraint=conflict_constraint,
        owners=owners,
        conflict_relation=_constraint_relation(conflict_constraint),
        tol=float(tol),
        max_states=int(max_states),
    )
    if not path:
        path = _shortest_constraint_path(
            graph,
            int(start_face),
            int(other_face),
            excluded_constraint=conflict_constraint,
            owners=owners,
        )
        transform_inconsistent = False
    steps = list(path)
    steps.append(_constraint_step(conflict_constraint, int(other_face), int(start_face), owners, closing=True))
    face_chain = [int(start_face)]
    for step in steps:
        face_chain.append(int(step["to_face"]))
    cycle = {
        "type": "face_transform_cycle",
        "minimal_for_conflicting_edge": bool(transform_inconsistent),
        "transform_inconsistent_path": bool(transform_inconsistent),
        "cycle_face_count": max(0, len(face_chain) - 1),
        "faces": [
            {
                "face": int(face_id),
                "owner": owners.get(int(face_id), "filler"),
            }
            for face_id in face_chain
        ],
        "steps": steps,
        "owner_sequence": [owners.get(int(face_id), "filler") for face_id in face_chain],
    }
    cycle["facet_owner_map"] = cycle_facet_owner_map(cycle)
    cycle["ownership_census"] = summarize_cycle_ownership(cycle)
    return cycle

def _shortest_transform_inconsistent_constraint_path(
    graph: dict[str, Any],
    start_face: int,
    goal_face: int,
    *,
    excluded_constraint: dict[str, Any],
    owners: dict[int, str],
    conflict_relation: Affine2D,
    tol: float,
    max_states: int = 20_000,
    max_depth: int = 64,
) -> tuple[list[dict[str, Any]], bool]:
    if int(start_face) == int(goal_face):
        return [], not _affine_close(_identity_affine(), conflict_relation, tol=tol)
    states: list[tuple[int, Affine2D, int | None, dict[str, Any] | None, int]] = [
        (int(start_face), _identity_affine(), None, None, 0)
    ]
    queue: deque[int] = deque([0])
    state_count = 0
    while queue and state_count < int(max_states):
        state_index = queue.popleft()
        face_id, relation_to_face, _parent, _step, depth = states[state_index]
        state_count += 1
        if int(depth) >= int(max_depth):
            continue
        for constraint in graph.get("by_face", {}).get(face_id, []):
            if constraint is excluded_constraint:
                continue
            other = int(constraint["right"] if constraint["left"] == face_id else constraint["left"])
            if _state_path_contains_face(states, state_index, other):
                continue
            next_relation = _compose_affine(relation_to_face, _constraint_relation(constraint))
            step = _constraint_step(constraint, int(face_id), other, owners, closing=False)
            next_state_index = len(states)
            states.append((other, next_relation, state_index, step, int(depth) + 1))
            if other == int(goal_face):
                if not _affine_close(next_relation, conflict_relation, tol=tol):
                    return _reconstruct_constraint_path(states, next_state_index), True
                continue
            queue.append(next_state_index)
    return [], False

def _state_path_contains_face(
    states: list[tuple[int, Affine2D, int | None, dict[str, Any] | None, int]],
    state_index: int,
    face_id: int,
) -> bool:
    current: int | None = int(state_index)
    while current is not None:
        state_face, _relation, parent, _step, _depth = states[current]
        if int(state_face) == int(face_id):
            return True
        current = parent
    return False

def _reconstruct_constraint_path(
    states: list[tuple[int, Affine2D, int | None, dict[str, Any] | None, int]],
    state_index: int,
) -> list[dict[str, Any]]:
    steps: list[dict[str, Any]] = []
    current: int | None = int(state_index)
    while current is not None:
        _face, _relation, parent, step, _depth = states[current]
        if step is not None:
            steps.append(step)
        current = parent
    steps.reverse()
    return steps

def _constraint_relation(constraint: dict[str, Any]) -> Affine2D:
    assignment = str(constraint.get("assignment", "U")).upper()
    if assignment == "F":
        return _identity_affine()
    edge = constraint.get("edge", ((0.0, 0.0), (0.0, 0.0)))
    return _reflection_affine(edge[0], edge[1])

def _shortest_constraint_path(
    graph: dict[str, Any],
    start_face: int,
    goal_face: int,
    *,
    excluded_constraint: dict[str, Any],
    owners: dict[int, str],
) -> list[dict[str, Any]]:
    if int(start_face) == int(goal_face):
        return []
    queue: deque[tuple[int, list[dict[str, Any]]]] = deque([(int(start_face), [])])
    seen = {int(start_face)}
    while queue:
        face_id, path = queue.popleft()
        for constraint in graph.get("by_face", {}).get(face_id, []):
            if constraint is excluded_constraint:
                continue
            other = int(constraint["right"] if constraint["left"] == face_id else constraint["left"])
            if other in seen:
                continue
            step = _constraint_step(constraint, int(face_id), other, owners, closing=False)
            next_path = [*path, step]
            if other == int(goal_face):
                return next_path
            seen.add(other)
            queue.append((other, next_path))
    return []

def _constraint_step(
    constraint: dict[str, Any],
    from_face: int,
    to_face: int,
    owners: dict[int, str],
    *,
    closing: bool,
) -> dict[str, Any]:
    edge = constraint.get("edge", ((0.0, 0.0), (0.0, 0.0)))
    return {
        "from_face": int(from_face),
        "to_face": int(to_face),
        "from_owner": owners.get(int(from_face), "filler"),
        "to_owner": owners.get(int(to_face), "filler"),
        "edge": [list(edge[0]), list(edge[1])],
        "assignment": str(constraint.get("assignment")),
        "closing_conflict_edge": bool(closing),
    }

def _semantic_face_owner_labels(pattern_fold: dict[str, Any]) -> dict[int, str]:
    faces = pattern_fold.get("faces_vertices", [])
    face_count = len(faces) if isinstance(faces, list) else 0
    owners: list[set[str]] = [set() for _ in range(face_count)]
    metadata = pattern_fold.get("metadata", {}) if isinstance(pattern_fold.get("metadata"), dict) else {}

    explicit = metadata.get("semantic_face_owners") or metadata.get("face_owners")
    if isinstance(explicit, dict):
        for raw_face, raw_owner in explicit.items():
            try:
                face_id = int(raw_face)
            except (TypeError, ValueError):
                continue
            if 0 <= face_id < face_count and raw_owner:
                owners[face_id].add(str(raw_owner))
    elif isinstance(explicit, list):
        for face_id, raw_owner in enumerate(explicit[:face_count]):
            if raw_owner:
                owners[face_id].add(str(raw_owner))

    specs = metadata.get("semantic_flap_map")
    if not isinstance(specs, list):
        specs = metadata.get("semantic_leaf_map")
    edge_faces = _edge_faces_by_id(pattern_fold)
    if isinstance(specs, list):
        for index, raw_spec in enumerate(specs):
            if not isinstance(raw_spec, dict):
                continue
            part = str(raw_spec.get("part") or raw_spec.get("name") or f"flap_{index}")
            moving = _int_id_set(raw_spec.get("moving_face_ids"), upper_bound=face_count)
            for face_id in moving:
                owners[face_id].add(f"{part}:flap")
            for edge_id in _int_id_set(raw_spec.get("support_edge_ids"), upper_bound=len(edge_faces)):
                for face_id in edge_faces.get(edge_id, []):
                    if face_id not in moving and 0 <= face_id < face_count:
                        owners[face_id].add(f"{part}:support")
            for edge_id in _int_id_set(raw_spec.get("hinge_edge_ids"), upper_bound=len(edge_faces)):
                for face_id in edge_faces.get(edge_id, []):
                    if face_id not in moving and 0 <= face_id < face_count:
                        owners[face_id].add(f"{part}:hinge_neighbor")

    river_faces = _int_id_set(metadata.get("river_face_ids"), upper_bound=face_count)
    for face_id in river_faces:
        owners[face_id].add("river")
    filler_faces = _int_id_set(metadata.get("filler_face_ids"), upper_bound=face_count)
    for face_id in filler_faces:
        owners[face_id].add("filler")

    return {
        face_id: "+".join(sorted(labels)) if labels else "filler"
        for face_id, labels in enumerate(owners)
    }

def _int_id_set(raw: Any, *, upper_bound: int) -> set[int]:
    result: set[int] = set()
    if not isinstance(raw, (list, tuple, set)):
        return result
    for value in raw:
        try:
            item = int(value)
        except (TypeError, ValueError):
            continue
        if 0 <= item < int(upper_bound):
            result.add(item)
    return result

def _edge_faces_by_id(pattern_fold: dict[str, Any]) -> dict[int, list[int]]:
    edges = pattern_fold.get("edges_vertices", [])
    faces = pattern_fold.get("faces_vertices", [])
    if not isinstance(edges, list) or not isinstance(faces, list):
        return {}
    edge_lookup: dict[tuple[int, int], int] = {}
    for edge_id, edge in enumerate(edges):
        if _valid_edge(edge, len(pattern_fold.get("vertices_coords", []) or [])):
            edge_lookup[tuple(sorted((int(edge[0]), int(edge[1]))))] = int(edge_id)
    edge_faces: dict[int, list[int]] = {edge_id: [] for edge_id in range(len(edges))}
    for face_id, face in enumerate(faces):
        if not isinstance(face, (list, tuple)) or len(face) < 3:
            continue
        face_vertices = [int(vertex_id) for vertex_id in face if isinstance(vertex_id, int)]
        for left, right in zip(face_vertices, face_vertices[1:] + face_vertices[:1], strict=False):
            edge_id = edge_lookup.get(tuple(sorted((left, right))))
            if edge_id is not None:
                edge_faces.setdefault(edge_id, []).append(int(face_id))
    return edge_faces

class _FoldedContactGeometry:
    """Prepare geometric contact facts once, then retain original face IDs.

    Coincident ordered footprints and oriented segments share native predicate
    results. Keys preserve float bits and point order, so this performs no
    snapping, winding changes or approximate matching. Tables belong to one
    layer check and are bounded by the existing geometry-index allowance.
    """
    def __init__(self, polygons, *, tol, deadline_monotonic=None):
        self.tol = tol
        self.deadline = deadline_monotonic
        self.polygons = polygons
        self.unique_polygons = []
        self.face_ids = {}
        footprints = {}
        for face, polygon in polygons:
            self.check_deadline()
            key = self.point_key(polygon)
            index = footprints.get(key)
            if index is None:
                index = len(self.unique_polygons)
                footprints[key] = index
                self.unique_polygons.append((index, polygon))
            self.face_ids[face] = index
        self.bounds = {face: _polygon_bbox(polygon) for face, polygon in polygons}
        self.prepared = {index: _prepare_polygon_interior(polygon)
                         for index, polygon in self.unique_polygons}
        self.containment = None
        self.clip_areas = {}
        self.face_sides = {}
        self.segment_pairs = {}
        self.segment_ids = {}

    @staticmethod
    def point_key(points):
        return tuple(tuple(struct.pack('!d', value) if isinstance(value, float)
                           else (type(value), value) for value in point) for point in points)

    def check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise _LayerGeometryDeadline

    def prepare_overlap(self):
        self.containment = _polygon_containment_index(
            self.unique_polygons, tol=self.tol, deadline_monotonic=self.deadline)

    def overlap_area(self, left_face, right_face):
        self.check_deadline()
        left = self.face_ids[left_face]
        right = self.face_ids[right_face]
        key = left, right
        if key in self.clip_areas:
            return self.clip_areas[key]
        subject = self.unique_polygons[left][1]
        clipper = self.unique_polygons[right][1]
        if self.containment is not None and self.containment[left, right]:
            retained = _dedupe_polygon_points(subject, tol=self.tol)
            area = abs(_polygon_area_float(retained)) if len(retained) >= 3 else 0.0
        else:
            area = _convex_polygon_intersection_area(
                subject, clipper, tol=self.tol, bboxes_checked=True)
        if len(self.clip_areas) < MAX_LAYER_INDEX_CELLS:
            self.clip_areas[key] = area
        return area

    def segment_id(self, segment):
        key = self.point_key(segment)
        if key not in self.segment_ids:
            self.segment_ids[key] = len(self.segment_ids)
        return self.segment_ids[key]

    def side(self, segment, face, *, segment_id=None):
        self.check_deadline()
        index = self.face_ids.get(face)
        if index is None:
            return _folded_face_side(segment, None, tol=self.tol)
        key = (self.segment_id(segment) if segment_id is None else segment_id, index)
        if key not in self.face_sides:
            value = _folded_face_side(segment, self.unique_polygons[index][1], tol=self.tol)
            if len(self.face_sides) >= MAX_LAYER_INDEX_CELLS:
                return value
            self.face_sides[key] = value
        return self.face_sides[key]

    def segment_kind(self, left, right, *, left_id=None, right_id=None):
        self.check_deadline()
        key = (self.segment_id(left) if left_id is None else left_id,
               self.segment_id(right) if right_id is None else right_id)
        if key not in self.segment_pairs:
            value = _segment_intersection_kind(left, right, tol=self.tol)
            if len(self.segment_pairs) >= MAX_LAYER_INDEX_CELLS:
                return value
            self.segment_pairs[key] = value
        return self.segment_pairs[key]

    def interior_queries(self, segments):
        unique, indices, keys = [], [], {}
        for segment in segments:
            self.check_deadline()
            key = segment['geometry_id'], self.point_key([segment['delta']])
            index = keys.get(key)
            if index is None:
                index = len(unique)
                keys[key] = index
                unique.append(segment)
            indices.append(index)
        table = _segment_polygon_interior_index(
            unique, self.unique_polygons, self.prepared, tol=self.tol,
            deadline_monotonic=self.deadline)
        return table, indices

def _solve_nonoverlap_layer_order(
    pattern_fold: dict[str, Any],
    transforms: dict[int, Affine2D],
    graph: dict[str, Any],
    *,
    tol: float,
    max_layer_component_variables: int = MAX_LAYER_COMPONENT_VARIABLES,
    max_layer_overlap_pairs: int | None = None,
    suppress_mv_fixed_orders: bool = False,
    preferred_layer_order: list[int] | None = None,
    preferred_above_below_pairs: list[tuple[int, int]] | None = None,
    required_layer_order: list[int] | None = None,
    required_above_below_pairs: list[tuple[int, int]] | None = None,
    explain_layer_infeasibility: bool = False,
    layer_solver_time_limit_seconds: float = 30.0,
    use_rank_milp: bool = False,
    additional_layer_constraints: list[LayerConstraint] | None = None,
    use_native_layer_solver: bool = False,
    layer_solver_deadline_monotonic: float | None = None,
    certificate_mode: str = "exhaustive",
    saved_layer_order: list[int] | None = None,
) -> dict[str, Any]:
    """Solve bounded layer-order subsets.

    If the flat-fold image has no positive-area face overlaps, any stable face
    order is feasible. Independent two-face stacks are also orderable. For
    larger overlap components, this solves the pure transitivity case and
    simple folded-edge taco/tortilla cases whose incident faces and overlap
    pairs are known. Unsupported folded-edge hazards still fail closed until
    the remaining constraint generator exists.
    """

    if certificate_mode not in {"exhaustive", "compact"}:
        raise ValueError("Unknown layer certificate mode")
    if certificate_mode == "compact" and not use_native_layer_solver:
        raise ValueError("Compact layer certificates require the native rank solver")
    if saved_layer_order is not None and certificate_mode != "compact":
        raise ValueError("Saved layer orders require complete compact input regeneration")
    native_deadline = (
        time.monotonic() + float(layer_solver_time_limit_seconds)
        if layer_solver_deadline_monotonic is None
        else float(layer_solver_deadline_monotonic)
    )

    def solve_native_or_legacy(**kwargs):
        if use_native_layer_solver:
            remaining = native_deadline - time.monotonic()
            if remaining <= 0:
                fixed_order_metrics.update(
                    layer_solver_backend="z3_rank_order",
                    layer_solver_statistics={"deadline_exceeded": True},
                )
                return LayerSolveResult(
                    solved=False, status="unknown",
                    conflict={"reason": "native_layer_deadline_exceeded"},
                    stats={"backend": "z3_rank_order", "deadline_exceeded": True},
                )
            kwargs.update(use_rank_z3=True, milp_time_limit_seconds=remaining)
            # Preserve the ordinary search gate; this selects a different bounded
            # engine rather than allowing the exponential DFS a larger component.
            kwargs["max_variables"] = max(1, int(max_layer_component_variables))
        result = solve_layer_constraints(**kwargs)
        if use_native_layer_solver:
            fixed_order_metrics.update(
                layer_solver_backend=result.stats.get("backend", "z3_rank_order"),
                layer_solver_statistics=dict(result.stats),
            )
        return result

    vertices = pattern_fold.get("vertices_coords", [])
    faces = pattern_fold.get("faces_vertices", [])
    if not isinstance(vertices, list) or not isinstance(faces, list):
        return {
            "solved": False,
            "layer_order": [],
            "metrics": {"layer_order_reason": "invalid_fold_payload"},
        }

    points = [_point2(vertex) for vertex in vertices]
    polygons: list[tuple[int, list[tuple[float, float]]]] = []
    area_tol = max(float(tol) * float(tol), 1e-12)
    layer_overlap_pair_cap = (
        None if max_layer_overlap_pairs is None else max(1, int(max_layer_overlap_pairs))
    )
    for face_id, face in enumerate(faces):
        if face_id not in transforms:
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {"layer_order_reason": "missing_face_transform", "missing_face": face_id},
            }
        if not isinstance(face, (list, tuple)) or len(face) < 3:
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {"layer_order_reason": "invalid_face", "face": face_id},
            }
        polygon: list[tuple[float, float]] = []
        for vertex_raw in face:
            if not isinstance(vertex_raw, int) or not (0 <= vertex_raw < len(points)):
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {"layer_order_reason": "invalid_face_vertex", "face": face_id},
                }
            point = points[vertex_raw]
            if point is None:
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {"layer_order_reason": "invalid_face_point", "face": face_id},
                }
            polygon.append(_apply_affine(transforms[face_id], point))
        polygon = _dedupe_polygon_points(polygon, tol=tol)
        if len(polygon) < 3 or abs(_polygon_area_float(polygon)) <= area_tol:
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {"layer_order_reason": "degenerate_folded_face", "face": face_id},
            }
        if not _is_convex_polygon(polygon, tol=tol):
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {"layer_order_reason": "nonconvex_folded_face", "face": face_id},
            }
        polygons.append((face_id, polygon))

    overlap_pairs: list[list[int]] = []
    overlap_degree: dict[int, int] = {}
    overlap_pair_count = 0
    try:
        contact_geometry = _FoldedContactGeometry(
            polygons, tol=tol, deadline_monotonic=native_deadline if use_native_layer_solver else None)
        contact_geometry.prepare_overlap()
    except _LayerGeometryDeadline:
        return {"solved": False, "layer_order": [], "metrics": {
            "layer_order_reason": "native_layer_deadline_exceeded", "layer_solver_status": "unknown"}}
    polygon_bounds = contact_geometry.bounds
    try:
        for left_idx, (left_face, left_polygon) in enumerate(polygons):
            for right_idx in range(left_idx + 1, len(polygons)):
                right_face, right_polygon = polygons[right_idx]
                if not _positive_bbox_overlap(polygon_bounds[left_face], polygon_bounds[right_face], tol=tol):
                    continue
                overlap_area = contact_geometry.overlap_area(left_face, right_face)
                if overlap_area > area_tol:
                    overlap_pair_count += 1
                    overlap_degree[left_face] = overlap_degree.get(left_face, 0) + 1
                    overlap_degree[right_face] = overlap_degree.get(right_face, 0) + 1
                    if layer_overlap_pair_cap is None or len(overlap_pairs) < layer_overlap_pair_cap:
                        overlap_pairs.append([left_face, right_face])
    except _LayerGeometryDeadline:
        return {"solved": False, "layer_order": [], "metrics": {
            "layer_order_reason": "native_layer_deadline_exceeded",
            "layer_solver_status": "unknown", "overlap_pair_count": overlap_pair_count}}
    try:
        hazards = _folded_edge_layer_hazards(
            graph, transforms, polygons, tol=tol,
            deadline_monotonic=native_deadline if use_native_layer_solver else None, contact_geometry=contact_geometry)
    except _LayerGeometryDeadline:
        return {"solved": False, "layer_order": [], "metrics": {
            "layer_order_reason": "native_layer_deadline_exceeded",
            "layer_solver_status": "unknown", "overlap_pair_count": overlap_pair_count}}
    hazard_constraints, unsolved_hazards = _constraints_from_folded_edge_hazards(hazards)
    supplemental_constraints = list(additional_layer_constraints or [])
    hazard_constraint_counts = _layer_constraint_type_counts(hazard_constraints)
    fixed_orders, fixed_order_conflicts, fixed_order_skipped = _fixed_layer_orders_from_mv_constraints(
        pattern_fold,
        graph,
        transforms,
        tol=tol,
    )
    effective_fixed_orders = {} if suppress_mv_fixed_orders else dict(fixed_orders)
    preferred_orders: dict[tuple[int, int], int] = {}
    if preferred_layer_order is not None:
        try:
            preferred = [int(face_id) for face_id in preferred_layer_order]
        except (TypeError, ValueError):
            preferred = []
        if sorted(preferred) != list(range(len(faces))):
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {"layer_order_reason": "invalid_preferred_layer_order"},
            }
        rank = {face_id: index for index, face_id in enumerate(preferred)}
        preferred_orders = {
            (left, right): 1 if rank[left] > rank[right] else 2
            for left, right in {
                (min(int(a), int(b)), max(int(a), int(b)))
                for a, b in overlap_pairs
            }
        }
    preferred_pair_count = 0
    if preferred_above_below_pairs is not None:
        for raw_above, raw_below in preferred_above_below_pairs:
            above = int(raw_above)
            below = int(raw_below)
            if (
                above == below
                or above < 0
                or below < 0
                or above >= len(faces)
                or below >= len(faces)
            ):
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {
                        "layer_order_reason": "invalid_preferred_above_below_pair",
                        "pair": [above, below],
                    },
                }
            pair, value = _fixed_order_pair(above, below)
            existing = preferred_orders.get(pair)
            if existing is not None and int(existing) != int(value):
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {
                        "layer_order_reason": "conflicting_preferred_above_below_pair",
                        "pair": [above, below],
                    },
                }
            preferred_orders[pair] = value
            preferred_pair_count += 1
    required_order_pair_count = 0
    if required_layer_order is not None:
        try:
            required = [int(face_id) for face_id in required_layer_order]
        except (TypeError, ValueError):
            required = []
        if sorted(required) != list(range(len(faces))):
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {"layer_order_reason": "invalid_required_layer_order"},
            }
        required_rank = {face_id: index for index, face_id in enumerate(required)}
        required_orders = {
            (left, right): 1 if required_rank[left] > required_rank[right] else 2
            for left, right in {
                (min(int(a), int(b)), max(int(a), int(b)))
                for a, b in overlap_pairs
            }
        }
        for pair, value in required_orders.items():
            existing = effective_fixed_orders.get(pair)
            if existing is not None and int(existing) != int(value):
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {
                        "layer_order_reason": "required_layer_order_conflicts_with_mv",
                        "conflicting_pair": list(pair),
                    },
                }
            effective_fixed_orders[pair] = value
        required_order_pair_count = len(required_orders)
    if required_above_below_pairs is not None:
        for raw_above, raw_below in required_above_below_pairs:
            above = int(raw_above)
            below = int(raw_below)
            if (
                above == below
                or above < 0
                or below < 0
                or above >= len(faces)
                or below >= len(faces)
            ):
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {
                        "layer_order_reason": "invalid_required_above_below_pair",
                        "pair": [above, below],
                    },
                }
            pair, value = _fixed_order_pair(above, below)
            existing = effective_fixed_orders.get(pair)
            if existing is not None and int(existing) != int(value):
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {
                        "layer_order_reason": "required_pair_conflicts_with_fixed_order",
                        "pair": [above, below],
                    },
                }
            effective_fixed_orders[pair] = value
            required_order_pair_count += 1
    suppressed_fixed_order_count = len(fixed_orders) if suppress_mv_fixed_orders else 0
    fixed_order_metrics = {
        "fixed_layer_order_count": len(fixed_orders),
        "applied_fixed_layer_order_count": len(effective_fixed_orders),
        "suppressed_fixed_layer_order_count": suppressed_fixed_order_count,
        "skipped_fixed_layer_order_count": fixed_order_skipped,
        "required_layer_order_pair_count": required_order_pair_count,
        "preferred_layer_order_pair_count": len(preferred_orders),
        "preferred_partial_order_pair_count": preferred_pair_count,
    }
    if fixed_order_conflicts:
        return {
            "solved": False,
            "layer_order": [],
            "metrics": {
                "layer_order_reason": "mv_fixed_order_conflict",
                "fixed_layer_order_conflicts": fixed_order_conflicts[:8],
                **fixed_order_metrics,
            },
        }
    layer_variable_cap = max(1, int(max_layer_component_variables))
    if certificate_mode == "compact":
        # Only canonical triples generated from overlap geometry are redundant:
        # a complete rank permutation implies every one. Keep ALL source tables,
        # including explicit or custom supplemental transitivity constraints.
        # This single native path also covers empty and duplicate overlap stacks;
        # it never falls through to a reduced/legacy solver or truncated proof.
        compact_metrics = {
            "overlap_pair_count": overlap_pair_count,
            "retained_overlap_pair_count": len(overlap_pairs),
            "max_retained_overlap_pairs": layer_overlap_pair_cap,
            "overlap_face_max_degree": max(overlap_degree.values(), default=0),
            "folded_edge_hazard_count": len(hazards),
            "folded_edge_layer_constraint_count": len(hazard_constraints),
            "unresolved_folded_edge_hazard_count": len(unsolved_hazards),
            "supplemental_layer_constraint_count": len(supplemental_constraints),
            "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
            "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
            "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
            "transitivity_constraint_count": 0,
            "universal_canonical_transitivity": True,
            **fixed_order_metrics,
        }
        unresolved_reason = None
        if overlap_pair_count != len(overlap_pairs):
            unresolved_reason = "compact_overlap_geometry_truncated"
        elif suppress_mv_fixed_orders:
            unresolved_reason = "compact_source_orders_suppressed"
        elif fixed_order_skipped:
            unresolved_reason = "compact_source_orders_incomplete"
        elif unsolved_hazards:
            unresolved_reason = "compact_folded_edge_hazards_unresolved"
        if unresolved_reason is not None:
            return {
                "solved": False, "layer_order": [],
                "metrics": {**compact_metrics, "layer_order_reason": unresolved_reason},
            }
        layer_constraints = hazard_constraints + supplemental_constraints
        # Freeze the trusted geometry ledger before search/serialization. It is
        # kept separate from the emitted certificate, so replay can detect any
        # omitted overlap, source direction, or supplemental constraint.
        source_fixed_rows = [
            [int(a), int(b), int(value)]
            for (a, b), value in sorted(effective_fixed_orders.items())
        ]
        constraint_rows = [constraint.to_dict() for constraint in layer_constraints]
        trusted_ledger = certificate_ledger(
            pattern_fold, overlap_pairs=overlap_pairs,
            fixed_orders=source_fixed_rows, constraints=constraint_rows,
        )
        if saved_layer_order is not None:
            # The saved order is only a witness. Regenerate every geometry row
            # above, then replay against that fresh ledger without searching.
            certificate = make_layer_certificate(
                pattern_fold, order=saved_layer_order, overlap_pairs=overlap_pairs,
                fixed_orders=source_fixed_rows, constraints=constraint_rows,
            )
            # The common global checker below verifies this certificate once,
            # just as it verifies a newly solved order. No copied file ledger
            # participates in that verification.
            return {
                "solved": True, "layer_order": list(saved_layer_order),
                "certificate_compact": certificate, "certificate_trusted_ledger": trusted_ledger,
                "metrics": {**compact_metrics, "layer_order_reason": "compact_saved_rank_order",
                            "layer_order_search_performed": False},
            }
        try:
            layer_solution = solve_native_or_legacy(
                face_count=len(faces),
                overlap_pairs=[(a, b) for a, b in overlap_pairs],
                constraints=layer_constraints,
                fixed_orders=effective_fixed_orders,
                preferred_orders=preferred_orders,
                max_variables=layer_variable_cap,
                explain_infeasible=explain_layer_infeasibility,
                milp_time_limit_seconds=layer_solver_time_limit_seconds,
            )
        except ValueError as exc:
            # The existing solver does not accept custom tables on canonical
            # constraint types. Never silently drop or canonicalize such input.
            return {
                "solved": False, "layer_order": [],
                "metrics": {**compact_metrics,
                            "layer_order_reason": "compact_constraint_unsupported",
                            "layer_solver_status": "unknown", "constraint_error": str(exc)},
            }
        compact_metrics.update(
            fixed_order_metrics,
            layer_solver_status=layer_solution.status,
            layer_solver_backend=layer_solution.stats.get("backend", "z3_rank_order"),
            layer_solver_constraint_count=len(layer_constraints),
        )
        if not layer_solution.solved:
            return {
                "solved": False, "layer_order": [],
                "metrics": {
                    **compact_metrics,
                    "layer_order_reason": ("compact_layer_constraints_infeasible"
                                           if layer_solution.status == "infeasible"
                                           else "native_layer_search_unknown"),
                    "layer_solver_conflict": layer_solution.conflict,
                },
            }
        layer_order = _layer_order_from_orders(len(faces), layer_solution.orders)
        return {
            "solved": True, "layer_order": layer_order,
            "certificate_compact": make_layer_certificate(
                pattern_fold, order=layer_order, overlap_pairs=overlap_pairs,
                fixed_orders=source_fixed_rows, constraints=constraint_rows,
            ),
            "certificate_trusted_ledger": trusted_ledger,
            "metrics": {**compact_metrics, "layer_order_reason": "compact_native_rank_order"},
        }
    if overlap_pair_count:
        max_degree = max(overlap_degree.values(), default=0)
        if max_degree <= 1 and not hazards:
            layer_solution = solve_native_or_legacy(
                face_count=len(faces),
                overlap_pairs=[(int(left), int(right)) for left, right in overlap_pairs],
                constraints=supplemental_constraints,
                fixed_orders=effective_fixed_orders,
                preferred_orders=preferred_orders,
                max_variables=layer_variable_cap,
                explain_infeasible=explain_layer_infeasibility,
                milp_time_limit_seconds=layer_solver_time_limit_seconds,
            )
            if not layer_solution.solved:
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {
                        "layer_order_reason": "mv_fixed_orders_infeasible",
                        "layer_solver_status": layer_solution.status,
                        "layer_solver_conflict": layer_solution.conflict,
                        "overlap_pair_count": overlap_pair_count,
                        "retained_overlap_pair_count": len(overlap_pairs),
                        "max_retained_overlap_pairs": layer_overlap_pair_cap,
                        "overlap_pairs": overlap_pairs,
                        "overlap_face_max_degree": max_degree,
                        **fixed_order_metrics,
                    },
                }
            return {
                "solved": True,
                "layer_order": _layer_order_from_orders(len(faces), layer_solution.orders),
                **_certificate_inputs(layer_solution.orders, []),
                "metrics": {
                    "layer_order_reason": "independent_two_face_stacks",
                    "overlap_pair_count": overlap_pair_count,
                    "retained_overlap_pair_count": len(overlap_pairs),
                    "max_retained_overlap_pairs": layer_overlap_pair_cap,
                    "overlap_pairs": overlap_pairs,
                    "overlap_face_max_degree": max_degree,
                    "layer_solver_status": layer_solution.status,
                    **fixed_order_metrics,
                },
            }
        if overlap_pair_count > len(overlap_pairs):
            compressed_solution = _compressed_duplicate_overlap_layer_order(
                face_count=len(faces),
                polygons=polygons,
                hazards=hazards,
                hazard_constraints=hazard_constraints,
                unsolved_hazards=unsolved_hazards,
                fixed_orders=effective_fixed_orders,
                fixed_order_conflicts=[] if suppress_mv_fixed_orders else fixed_order_conflicts,
                overlap_pair_count=overlap_pair_count,
                retained_overlap_pair_count=len(overlap_pairs),
                max_layer_overlap_pairs=layer_overlap_pair_cap,
                max_degree=max_degree,
                hazard_constraint_counts=hazard_constraint_counts,
                fixed_order_metrics=fixed_order_metrics,
                tol=tol,
                max_layer_component_variables=layer_variable_cap,
                explain_layer_infeasibility=explain_layer_infeasibility,
            )
            if compressed_solution is not None:
                return compressed_solution
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {
                    "layer_order_reason": "overlap_pair_count_exceeds_bound",
                    "overlap_pair_count": overlap_pair_count,
                    "retained_overlap_pair_count": len(overlap_pairs),
                    "max_retained_overlap_pairs": layer_overlap_pair_cap,
                    "overlap_pairs": overlap_pairs[:16],
                    "overlap_face_max_degree": max_degree,
                    "folded_edge_hazard_count": len(hazards),
                    "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
                    "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
                    "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
                    "folded_edge_layer_constraint_count": len(hazard_constraints),
                    "unresolved_folded_edge_hazard_count": len(unsolved_hazards),
                    **fixed_order_metrics,
                },
        }
        if not unsolved_hazards:
            transitivity_constraints, transitivity_metrics = _transitivity_constraints_from_overlap_cells(
                polygons,
                overlap_pairs,
                tol=tol,
            )
            layer_constraints = (
                transitivity_constraints
                + hazard_constraints
                + supplemental_constraints
            )
            transitivity_solution = solve_native_or_legacy(
                face_count=len(faces),
                overlap_pairs=[(int(left), int(right)) for left, right in overlap_pairs],
                constraints=layer_constraints,
                fixed_orders=effective_fixed_orders,
                preferred_orders=preferred_orders,
                max_variables=layer_variable_cap,
                explain_infeasible=explain_layer_infeasibility,
                milp_time_limit_seconds=layer_solver_time_limit_seconds,
                use_rank_milp=bool(use_rank_milp),
            )
            if not transitivity_solution.solved:
                reason = ("native_layer_search_unknown" if use_native_layer_solver
                          else "layer_order_component_exceeds_bound")
                if transitivity_solution.status != "unknown":
                    reason = "transitivity_constraints_infeasible"
                return {
                    "solved": False,
                    "layer_order": [],
                    "metrics": {
                        "layer_order_reason": reason,
                        "overlap_pair_count": overlap_pair_count,
                        "retained_overlap_pair_count": len(overlap_pairs),
                        "max_retained_overlap_pairs": layer_overlap_pair_cap,
                        "overlap_pairs": overlap_pairs[:16],
                        "overlap_face_max_degree": max_degree,
                        "folded_edge_hazard_count": len(hazards),
                        "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
                        "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
                        "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
                        "folded_edge_layer_constraint_count": len(hazard_constraints),
                        "layer_solver_status": transitivity_solution.status,
                        "layer_solver_conflict": transitivity_solution.conflict,
                        **transitivity_metrics,
                        **fixed_order_metrics,
                    },
                }
            return {
                "solved": True,
                "layer_order": _layer_order_from_orders(len(faces), transitivity_solution.orders),
                **_certificate_inputs(transitivity_solution.orders, layer_constraints),
                "metrics": {
                    "layer_order_reason": "transitivity_only_global_order",
                    "overlap_pair_count": overlap_pair_count,
                    "retained_overlap_pair_count": len(overlap_pairs),
                    "max_retained_overlap_pairs": layer_overlap_pair_cap,
                    "overlap_pairs": overlap_pairs[:16],
                    "overlap_face_max_degree": max_degree,
                    "folded_edge_hazard_count": len(hazards),
                    "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
                    "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
                    "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
                    "folded_edge_layer_constraint_count": len(hazard_constraints),
                    "unresolved_folded_edge_hazard_count": 0,
                    "layer_solver_status": transitivity_solution.status,
                    "layer_solver_backend": transitivity_solution.stats.get("backend", "dfs"),
                    "layer_solver_nodes": transitivity_solution.stats.get("nodes", 0),
                    "layer_solver_constraint_count": len(layer_constraints),
                    **transitivity_metrics,
                    **fixed_order_metrics,
                },
            }
        return {
            "solved": False,
            "layer_order": [],
            "metrics": {
                "layer_order_reason": "positive_area_face_overlap_requires_layer_solver",
                "overlap_pair_count": overlap_pair_count,
                "retained_overlap_pair_count": len(overlap_pairs),
                "max_retained_overlap_pairs": layer_overlap_pair_cap,
                "overlap_pairs": overlap_pairs[:16],
                "overlap_face_max_degree": max_degree,
                "folded_edge_hazard_count": len(hazards),
                "folded_edge_hazards": unsolved_hazards[:8],
                "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
                "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
                "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
                "folded_edge_layer_constraint_count": len(hazard_constraints),
                "unresolved_folded_edge_hazard_count": len(unsolved_hazards),
                **fixed_order_metrics,
            },
        }
    if hazards or supplemental_constraints:
        if not unsolved_hazards:
            layer_constraints = hazard_constraints + supplemental_constraints
            layer_solution = solve_native_or_legacy(
                face_count=len(faces),
                overlap_pairs=[],
                constraints=layer_constraints,
                fixed_orders=effective_fixed_orders,
                preferred_orders=preferred_orders,
                max_variables=max(len(hazard_constraints) + 1, layer_variable_cap),
                explain_infeasible=explain_layer_infeasibility,
                milp_time_limit_seconds=layer_solver_time_limit_seconds,
            )
            if layer_solution.solved:
                return {
                    "solved": True,
                    "layer_order": _layer_order_from_orders(len(faces), layer_solution.orders),
                    **_certificate_inputs(layer_solution.orders, layer_constraints),
                    "metrics": {
                        "layer_order_reason": "folded_edge_hazard_only_layer_order",
                        "overlap_pair_count": 0,
                        "overlap_pairs": [],
                        "overlap_face_max_degree": 0,
                        "folded_edge_hazard_count": len(hazards),
                        "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
                        "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
                        "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
                        "folded_edge_layer_constraint_count": len(hazard_constraints),
                        "unresolved_folded_edge_hazard_count": 0,
                        "layer_solver_status": layer_solution.status,
                        "layer_solver_nodes": layer_solution.stats.get("nodes", 0),
                        "layer_solver_constraint_count": len(layer_constraints),
                        "supplemental_layer_constraint_count": len(supplemental_constraints),
                        **fixed_order_metrics,
                    },
                }
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {
                    "layer_order_reason": "folded_edge_constraints_infeasible",
                    "overlap_pair_count": 0,
                    "overlap_pairs": [],
                    "overlap_face_max_degree": 0,
                    "folded_edge_hazard_count": len(hazards),
                    "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
                    "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
                    "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
                    "folded_edge_layer_constraint_count": len(hazard_constraints),
                    "unresolved_folded_edge_hazard_count": 0,
                    "layer_solver_status": layer_solution.status,
                    "layer_solver_conflict": layer_solution.conflict,
                    **fixed_order_metrics,
                },
            }
        return {
            "solved": False,
            "layer_order": [],
            "metrics": {
                "layer_order_reason": "folded_edge_hazard_requires_layer_solver",
                "overlap_pair_count": 0,
                "overlap_pairs": [],
                "overlap_face_max_degree": 0,
                "folded_edge_hazard_count": len(hazards),
                "folded_edge_hazards": unsolved_hazards[:8],
                "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
                "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
                "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
                "folded_edge_layer_constraint_count": len(hazard_constraints),
                "unresolved_folded_edge_hazard_count": len(unsolved_hazards),
                **fixed_order_metrics,
            },
        }
    if effective_fixed_orders:
        layer_solution = solve_native_or_legacy(
            face_count=len(faces),
            overlap_pairs=[],
            constraints=[],
            fixed_orders=effective_fixed_orders,
            preferred_orders=preferred_orders,
            max_variables=layer_variable_cap,
            explain_infeasible=explain_layer_infeasibility,
            milp_time_limit_seconds=layer_solver_time_limit_seconds,
        )
        if not layer_solution.solved:
            return {
                "solved": False,
                "layer_order": [],
                "metrics": {
                    "layer_order_reason": "mv_fixed_orders_infeasible",
                    "layer_solver_status": layer_solution.status,
                    "layer_solver_conflict": layer_solution.conflict,
                    "overlap_pair_count": 0,
                    **fixed_order_metrics,
                },
            }
        return {
            "solved": True,
            "layer_order": _layer_order_from_orders(len(faces), layer_solution.orders),
            **_certificate_inputs(layer_solution.orders, []),
            "metrics": {
                "layer_order_reason": "no_positive_area_face_overlaps",
                "overlap_pair_count": 0,
                "layer_solver_status": layer_solution.status,
                **fixed_order_metrics,
            },
        }
    return {
        "solved": True,
        "layer_order": list(range(len(faces))),
        **_certificate_inputs({}, []),
        "metrics": {
            "layer_order_reason": "no_positive_area_face_overlaps",
            "overlap_pair_count": 0,
            **fixed_order_metrics,
        },
    }

def _folded_edge_layer_hazards(
    graph: dict[str, Any],
    transforms: dict[int, Affine2D],
    polygons: list[tuple[int, list[tuple[float, float]]]],
    *,
    tol: float,
    deadline_monotonic: float | None = None,
    contact_geometry: _FoldedContactGeometry | None = None,
) -> list[dict[str, Any]]:
    geometry = contact_geometry or _FoldedContactGeometry(
        polygons, tol=tol, deadline_monotonic=deadline_monotonic)
    polygon_bboxes = geometry.bounds
    crease_edges: list[dict[str, Any]] = []
    for idx, constraint in enumerate(graph.get("constraints", [])):
        assignment = str(constraint.get("assignment", "U"))
        if assignment not in {"M", "V", "F"}:
            continue
        left = int(constraint["left"])
        right = int(constraint["right"])
        transform = transforms.get(left)
        if transform is None:
            continue
        edge = constraint["edge"]
        p0 = _apply_affine(transform, edge[0])
        p1 = _apply_affine(transform, edge[1])
        if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= tol:
            continue
        geometry_id = geometry.segment_id((p0, p1))
        face_sides = [
            geometry.side((p0, p1), face_id, segment_id=geometry_id)
            for face_id in (left, right)
        ]
        if 0 in face_sides:
            continue
        crease_edges.append(
            {
                "id": idx,
                "geometry_id": geometry_id,
                "assignment": assignment,
                "edge_faces": [left, right],
                "face_set": {left, right},
                "face_sides": face_sides,
                "segment": (p0, p1),
                "delta": (p1[0] - p0[0], p1[1] - p0[1]),
                "bbox": _segment_bbox((p0, p1)),
            }
        )

    interior_index, segment_indices = geometry.interior_queries(crease_edges)
    hazards: list[dict[str, Any]] = []
    for edge_index, edge_info in enumerate(crease_edges):
        segment = edge_info["segment"]
        edge_faces = edge_info["edge_faces"]
        face_set = edge_info["face_set"]
        for polygon_index, (face_id, polygon) in enumerate(polygons):
            if face_id in face_set:
                continue
            if not _bboxes_overlap(edge_info["bbox"], polygon_bboxes[face_id], tol=tol):
                continue
            footprint = geometry.face_ids[face_id]
            intersects = (bool(interior_index[segment_indices[edge_index], footprint]) if interior_index is not None
                          else _segment_intersects_prepared_polygon_interior(
                segment, geometry.prepared[footprint], edge_info["delta"], tol=tol
            ))
            if intersects:
                is_taco = edge_info["face_sides"][0] == edge_info["face_sides"][1]
                constraint_type = "taco_tortilla_candidate"
                constraint_faces = [int(edge_faces[0]), int(face_id), int(edge_faces[1])]
                if not is_taco:
                    constraint_type = "tortilla_tortilla_candidate"
                    constraint_faces = [int(edge_faces[0]), int(edge_faces[1]), int(face_id), int(face_id)]
                hazards.append(
                    {
                        "type": constraint_type,
                        "edge": edge_info["id"],
                        "edge_faces": list(edge_faces),
                        "face": face_id,
                        "constraint_faces": constraint_faces,
                    }
                )
    for left_idx, left in enumerate(crease_edges):
        for right in crease_edges[left_idx + 1 :]:
            if left["face_set"] & right["face_set"]:
                continue
            if not _bboxes_overlap(left["bbox"], right["bbox"], tol=tol):
                continue
            kind = geometry.segment_kind(left["segment"], right["segment"],
                                         left_id=left['geometry_id'], right_id=right['geometry_id'])
            if kind == "overlap":
                left_faces = [int(face) for face in left["edge_faces"]]
                right_faces = [int(face) for face in right["edge_faces"]]
                right_sides_on_left_line = [
                    geometry.side(left["segment"], face_id, segment_id=left['geometry_id'])
                    for face_id in right_faces
                ]
                classified = _classify_collinear_edge_pair(
                    left_faces,
                    list(left["face_sides"]),
                    right_faces,
                    right_sides_on_left_line,
                )
                if classified is None:
                    continue
                hazard_type, constraint_faces = classified
                hazards.append(
                    {
                        "type": hazard_type,
                        "edges": [left["id"], right["id"]],
                        "left_edge_faces": left_faces,
                        "right_edge_faces": right_faces,
                        "constraint_faces": constraint_faces,
                        "left_face_sides": list(left["face_sides"]),
                        "right_face_sides": right_sides_on_left_line,
                        "intersection": kind,
                    }
                )
    return hazards

def _classify_collinear_edge_pair(
    left_faces: list[int],
    left_sides: list[int],
    right_faces: list[int],
    right_sides: list[int],
) -> tuple[str, list[int]] | None:
    if len(left_faces) != 2 or len(right_faces) != 2 or len(left_sides) != 2 or len(right_sides) != 2:
        return None
    if 0 in left_sides or 0 in right_sides or len(set(left_faces + right_faces)) != 4:
        return None

    left_taco = left_sides[0] == left_sides[1]
    right_taco = right_sides[0] == right_sides[1]
    if left_taco and right_taco:
        if left_sides[0] != right_sides[0]:
            return None
        return "taco_taco_candidate", [left_faces[0], right_faces[0], left_faces[1], right_faces[1]]
    if not left_taco and not right_taco:
        ordered_right = right_faces if left_sides[0] == right_sides[0] else list(reversed(right_faces))
        return "tortilla_tortilla_candidate", [*left_faces, *ordered_right]

    if left_taco:
        tortilla_faces = right_faces
        tortilla_sides = right_sides
        taco_faces = left_faces
        taco_side = left_sides[0]
    else:
        tortilla_faces = left_faces
        tortilla_sides = left_sides
        taco_faces = right_faces
        taco_side = right_sides[0]
    tortilla_face = tortilla_faces[0] if taco_side == tortilla_sides[0] else tortilla_faces[1]
    return "taco_tortilla_candidate", [taco_faces[0], tortilla_face, taco_faces[1]]

def _folded_face_side(
    segment: tuple[tuple[float, float], tuple[float, float]],
    polygon: list[tuple[float, float]] | None,
    *,
    tol: float,
) -> int:
    if not polygon:
        return 0
    p0, p1 = segment
    center = (
        sum(point[0] for point in polygon) / len(polygon),
        sum(point[1] for point in polygon) / len(polygon),
    )
    cross = (p1[0] - p0[0]) * (center[1] - p0[1]) - (p1[1] - p0[1]) * (center[0] - p0[0])
    if abs(cross) <= tol:
        for point in polygon:
            cross = (p1[0] - p0[0]) * (point[1] - p0[1]) - (p1[1] - p0[1]) * (point[0] - p0[0])
            if abs(cross) > tol:
                break
    if abs(cross) <= tol:
        return 0
    return 1 if cross > 0.0 else -1

def _polygon_bbox(polygon: list[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)

def _positive_bbox_overlap(left, right, *, tol: float) -> bool:
    """The existing polygon clipper's positive-overlap bounds predicate."""
    return not (left[2] <= right[0] + tol or right[2] <= left[0] + tol
                or left[3] <= right[1] + tol or right[3] <= left[1] + tol)

def _segment_bbox(segment: tuple[tuple[float, float], tuple[float, float]]) -> tuple[float, float, float, float]:
    p0, p1 = segment
    return min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])

def _bboxes_overlap(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
    *,
    tol: float,
) -> bool:
    return not (
        left[2] < right[0] - tol
        or right[2] < left[0] - tol
        or left[3] < right[1] - tol
        or right[3] < left[1] - tol
    )

def _constraints_from_folded_edge_hazards(hazards: list[dict[str, Any]]) -> tuple[list[LayerConstraint], list[dict[str, Any]]]:
    constraints: list[LayerConstraint] = []
    unresolved: list[dict[str, Any]] = []
    seen: set[tuple[str, tuple[int, ...]]] = set()
    for hazard in hazards:
        hazard_type = str(hazard.get("type"))
        if hazard_type == "taco_tortilla_candidate":
            constraint_faces = hazard.get("constraint_faces")
            if isinstance(constraint_faces, list) and len(constraint_faces) == 3:
                raw_faces = constraint_faces
            else:
                edge_faces = hazard.get("edge_faces", [])
                if not isinstance(edge_faces, list) or len(edge_faces) != 2:
                    unresolved.append({**hazard, "reason": "missing_edge_faces"})
                    continue
                raw_faces = [edge_faces[0], edge_faces[1], hazard.get("face")]
            try:
                faces = (int(raw_faces[0]), int(raw_faces[1]), int(raw_faces[2]))
            except (TypeError, ValueError):
                unresolved.append({**hazard, "reason": "invalid_face_reference"})
                continue
            key = ("taco_tortilla", faces)
            if key not in seen:
                constraints.append(LayerConstraint("taco_tortilla", faces))
                seen.add(key)
            continue
        if hazard_type == "taco_taco_candidate":
            constraint_faces = hazard.get("constraint_faces")
            if isinstance(constraint_faces, list) and len(constraint_faces) == 4:
                raw_faces = constraint_faces
            else:
                left_edge_faces = hazard.get("left_edge_faces", [])
                right_edge_faces = hazard.get("right_edge_faces", [])
                if not isinstance(left_edge_faces, list) or len(left_edge_faces) != 2:
                    unresolved.append({**hazard, "reason": "missing_left_edge_faces"})
                    continue
                if not isinstance(right_edge_faces, list) or len(right_edge_faces) != 2:
                    unresolved.append({**hazard, "reason": "missing_right_edge_faces"})
                    continue
                raw_faces = [left_edge_faces[0], left_edge_faces[1], right_edge_faces[0], right_edge_faces[1]]
            try:
                faces = (int(raw_faces[0]), int(raw_faces[1]), int(raw_faces[2]), int(raw_faces[3]))
            except (TypeError, ValueError):
                unresolved.append({**hazard, "reason": "invalid_face_reference"})
                continue
            if len(set(faces)) != 4:
                unresolved.append({**hazard, "reason": "shared_or_duplicate_faces"})
                continue
            key = ("taco_taco", faces)
            if key not in seen:
                constraints.append(LayerConstraint("taco_taco", faces))
                seen.add(key)
            continue
        if hazard_type == "tortilla_tortilla_candidate":
            constraint_faces = hazard.get("constraint_faces")
            if not isinstance(constraint_faces, list) or len(constraint_faces) != 4:
                unresolved.append({**hazard, "reason": "missing_constraint_faces"})
                continue
            try:
                faces = (
                    int(constraint_faces[0]),
                    int(constraint_faces[1]),
                    int(constraint_faces[2]),
                    int(constraint_faces[3]),
                )
            except (TypeError, ValueError):
                unresolved.append({**hazard, "reason": "invalid_face_reference"})
                continue
            if faces[0] == faces[2] or faces[1] == faces[3]:
                unresolved.append({**hazard, "reason": "invalid_order_pairs"})
                continue
            key = ("tortilla_tortilla", faces)
            if key not in seen:
                constraints.append(LayerConstraint("tortilla_tortilla", faces))
                seen.add(key)
            continue
        unresolved.append(hazard)
    return constraints, unresolved

def _fixed_layer_orders_from_mv_constraints(
    pattern_fold: dict[str, Any],
    graph: dict[str, Any],
    transforms: dict[int, Affine2D],
    *,
    tol: float,
) -> tuple[dict[tuple[int, int], int], list[dict[str, Any]], int]:
    """Extract adjacent-face order from M/V assignment and folded winding."""

    fixed_orders: dict[tuple[int, int], int] = {}
    conflicts: list[dict[str, Any]] = []
    skipped = 0
    for index, constraint in enumerate(graph.get("constraints", [])):
        assignment = str(constraint.get("assignment", "U")).upper()
        if assignment not in {"M", "V"}:
            continue
        try:
            left = int(constraint["left"])
            right = int(constraint["right"])
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        left_winding = _folded_face_winding(pattern_fold, left, transforms.get(left), tol=tol)
        if left_winding == 0:
            skipped += 1
            continue

        local_left_above = assignment == "M"
        if left_winding < 0:
            local_left_above = not local_left_above
        above = left if local_left_above else right
        below = right if local_left_above else left

        pair, value = _fixed_order_pair(int(above), int(below))
        previous = fixed_orders.get(pair)
        if previous is not None and previous != value:
            conflicts.append(
                {
                    "constraint": index,
                    "pair": list(pair),
                    "previous": previous,
                    "next": value,
                    "assignment": assignment,
                    "faces": [left, right],
                }
            )
            continue
        fixed_orders[pair] = value
    return fixed_orders, conflicts, skipped

def _folded_face_winding(
    pattern_fold: dict[str, Any],
    face_id: int,
    transform: Affine2D | None,
    *,
    tol: float,
) -> int:
    faces = pattern_fold.get("faces_vertices", [])
    vertices = pattern_fold.get("vertices_coords", [])
    if not isinstance(faces, list) or not isinstance(vertices, list) or not (0 <= int(face_id) < len(faces)):
        return 0
    face = faces[int(face_id)]
    if not isinstance(face, (list, tuple)) or len(face) < 3:
        return 0
    if transform is None:
        return 0
    points: list[tuple[float, float]] = []
    for vertex_raw in face:
        if not isinstance(vertex_raw, int) or not (0 <= vertex_raw < len(vertices)):
            return 0
        point = _point2(vertices[vertex_raw])
        if point is None:
            return 0
        points.append(_apply_affine(transform, point))
    area = _polygon_area_float(points)
    if abs(area) <= max(float(tol) * float(tol), 1e-12):
        return 0
    return 1 if area > 0.0 else -1

def _fixed_order_pair(above: int, below: int) -> tuple[tuple[int, int], int]:
    if above == below:
        raise ValueError("Layer order requires distinct faces")
    if above < below:
        return (int(above), int(below)), 1
    return (int(below), int(above)), 2

def _layer_constraint_type_counts(constraints: list[LayerConstraint]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for constraint in constraints:
        counts[constraint.type] = counts.get(constraint.type, 0) + 1
    return counts

def _transitivity_constraints_from_overlap_cells(
    polygons: list[tuple[int, list[tuple[float, float]]]],
    overlap_pairs: list[list[int]],
    *,
    tol: float,
) -> tuple[list[LayerConstraint], dict[str, int]]:
    polygon_by_face = {int(face_id): polygon for face_id, polygon in polygons}
    overlap_set = {tuple(sorted((int(left), int(right)))) for left, right in overlap_pairs}
    pair_overlap_polygons: dict[tuple[int, int], list[tuple[float, float]]] = {}
    # Repeated folded faces often have exactly the same footprint. Reuse the
    # geometric work, but retain every face pair/triple and its constraint.
    # Keys preserve vertex order and exact coordinates: rounding, cyclic
    # normalization or swapping clip arguments could change a near-threshold
    # result in the existing floating-point clipper.
    polygon_ids: dict[tuple[tuple[float, float], ...], int] = {}

    def polygon_id(polygon: list[tuple[float, float]]) -> int:
        key = tuple((point[0], point[1]) for point in polygon)
        existing = polygon_ids.get(key)
        if existing is None:
            existing = len(polygon_ids)
            polygon_ids[key] = existing
        return existing

    face_polygon_ids = {face: polygon_id(polygon) for face, polygon in polygon_by_face.items()}
    pair_clip_cache: dict[tuple[int, int], list[tuple[float, float]]] = {}
    pair_overlap_ids: dict[tuple[int, int], int] = {}
    area_tol = max(float(tol) * float(tol), 1e-12)
    for left, right in sorted(overlap_set):
        left_polygon = polygon_by_face.get(left)
        right_polygon = polygon_by_face.get(right)
        if left_polygon is None or right_polygon is None:
            continue
        clip_key = (face_polygon_ids[left], face_polygon_ids[right])
        if clip_key not in pair_clip_cache:
            overlap_polygon = _convex_polygon_intersection_polygon(left_polygon, right_polygon, tol=tol)
            pair_clip_cache[clip_key] = (
                overlap_polygon
                if len(overlap_polygon) >= 3 and abs(_polygon_area_float(overlap_polygon)) > area_tol
                else []
            )
        overlap_polygon = pair_clip_cache[clip_key]
        if overlap_polygon:
            pair_overlap_polygons[(left, right)] = overlap_polygon
            pair_overlap_ids[(left, right)] = polygon_id(overlap_polygon)

    adjacency: dict[int, set[int]] = {}
    for left, right in pair_overlap_polygons:
        adjacency.setdefault(left, set()).add(right)
        adjacency.setdefault(right, set()).add(left)
    constraints: list[LayerConstraint] = []
    candidate_count = 0
    triple_clip_cache: dict[tuple[int, int], bool] = {}
    seen_triangles: set[tuple[int, int, int]] = set()
    for first, neighbors in adjacency.items():
        ordered_neighbors = sorted(face for face in neighbors if face > first)
        for second, third in combinations(ordered_neighbors, 2):
            if third not in adjacency.get(second, set()):
                continue
            triangle = (int(first), int(second), int(third))
            if triangle in seen_triangles:
                continue
            seen_triangles.add(triangle)
            first, second, third = triangle
            candidate_count += 1
            clip_key = (pair_overlap_ids[(first, second)], face_polygon_ids[third])
            if clip_key not in triple_clip_cache:
                triple_polygon = _convex_polygon_intersection_polygon(
                    pair_overlap_polygons[(first, second)],
                    polygon_by_face[third],
                    tol=tol,
                )
                triple_clip_cache[clip_key] = (
                    len(triple_polygon) >= 3 and abs(_polygon_area_float(triple_polygon)) > area_tol
                )
            if triple_clip_cache[clip_key]:
                constraints.append(LayerConstraint("transitivity", (first, second, third)))
    return constraints, {
        "overlap_cell_count": len(constraints),
        "transitivity_candidate_count": candidate_count,
        "transitivity_constraint_count": len(constraints),
    }

def _compressed_duplicate_overlap_layer_order(
    *,
    face_count: int,
    polygons: list[tuple[int, list[tuple[float, float]]]],
    hazards: list[dict[str, Any]],
    hazard_constraints: list[LayerConstraint],
    unsolved_hazards: list[dict[str, Any]],
    fixed_orders: dict[tuple[int, int], int],
    fixed_order_conflicts: list[dict[str, Any]],
    overlap_pair_count: int,
    retained_overlap_pair_count: int,
    max_layer_overlap_pairs: int | None,
    max_degree: int,
    hazard_constraint_counts: dict[str, int],
    fixed_order_metrics: dict[str, int],
    tol: float,
    max_layer_component_variables: int,
    explain_layer_infeasibility: bool,
) -> dict[str, Any] | None:
    """Solve duplicate-overlap stacks without enumerating identical cells.

    Appendix-F pleat grids can fold hundreds of faces onto a small number of
    identical polygon footprints. Enumerating every duplicate positive-area
    overlap creates a dense variable graph that does not add geometric
    information. This fallback is deliberately narrow: it only runs when the
    folded image has few unique polygons and there is real crease-derived layer
    information to solve. Toy dense-overlap fixtures with no crease provenance
    still fail closed through the normal bound.
    """

    if unsolved_hazards or fixed_order_conflicts:
        return None
    if not hazard_constraints and not fixed_orders:
        return None
    unique_polygon_count = _unique_folded_polygon_count(polygons, tol=tol)
    if unique_polygon_count > MAX_COMPRESSED_DUPLICATE_POLYGONS:
        return None

    layer_solution = solve_layer_constraints(
        face_count=int(face_count),
        overlap_pairs=[],
        constraints=hazard_constraints,
        fixed_orders=fixed_orders,
        max_variables=max(1, int(max_layer_component_variables)),
        explain_infeasible=explain_layer_infeasibility,
    )
    common_metrics = {
        "layer_order_reason": "compressed_duplicate_overlap_layer_order",
        "overlap_pair_count": int(overlap_pair_count),
        "retained_overlap_pair_count": int(retained_overlap_pair_count),
        "max_retained_overlap_pairs": max_layer_overlap_pairs,
        "overlap_face_max_degree": int(max_degree),
        "unique_folded_polygon_count": int(unique_polygon_count),
        "max_compressed_duplicate_polygons": MAX_COMPRESSED_DUPLICATE_POLYGONS,
        "folded_edge_hazard_count": len(hazards),
        "taco_taco_constraint_count": hazard_constraint_counts.get("taco_taco", 0),
        "taco_tortilla_constraint_count": hazard_constraint_counts.get("taco_tortilla", 0),
        "tortilla_tortilla_constraint_count": hazard_constraint_counts.get("tortilla_tortilla", 0),
        "folded_edge_layer_constraint_count": len(hazard_constraints),
        "unresolved_folded_edge_hazard_count": 0,
        "compressed_layer_order_note": (
            "Duplicate folded polygons were compressed; this solves folded-edge hazards "
            "and direct M/V adjacent-face fixed orders without enumerating every duplicate overlap pair."
        ),
        **fixed_order_metrics,
    }
    if not layer_solution.solved:
        return {
            "solved": False,
            "layer_order": [],
            "metrics": {
                **common_metrics,
                "layer_order_reason": "compressed_duplicate_layer_order_infeasible",
                "layer_solver_status": layer_solution.status,
                "layer_solver_conflict": layer_solution.conflict,
            },
        }

    layer_order = _topological_layer_order_from_orders(face_count, layer_solution.orders)
    if layer_order is None:
        return {
            "solved": False,
            "layer_order": [],
            "metrics": {
                **common_metrics,
                "layer_order_reason": "compressed_duplicate_layer_order_cycle",
                "layer_solver_status": layer_solution.status,
                "layer_solver_nodes": layer_solution.stats.get("nodes", 0),
                "layer_solver_constraint_count": len(hazard_constraints),
            },
        }

    return {
        "solved": True,
        "layer_order": layer_order,
        **_certificate_inputs(layer_solution.orders, hazard_constraints),
        "metrics": {
            **common_metrics,
            "layer_solver_status": layer_solution.status,
            "layer_solver_nodes": layer_solution.stats.get("nodes", 0),
            "layer_solver_backtracks": layer_solution.stats.get("backtracks", 0),
            "layer_solver_constraint_count": len(hazard_constraints),
            "layer_solver_variable_count": layer_solution.stats.get("variable_count", len(layer_solution.orders)),
            "layer_solver_component_count": layer_solution.stats.get("component_count", 0),
            "layer_solver_max_component_variables": layer_solution.stats.get("max_component_variables", 0),
        },
    }

def _compact_certificate_inputs(
    pattern_fold: dict[str, Any],
    order: list[int],
    *,
    overlap_pairs: list[list[int]],
    fixed_orders: list[list[int]],
    constraints: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "certificate_compact": make_layer_certificate(
            pattern_fold, order=order, overlap_pairs=overlap_pairs,
            fixed_orders=fixed_orders, constraints=constraints,
        ),
        "certificate_trusted_ledger": certificate_ledger(
            pattern_fold, overlap_pairs=overlap_pairs,
            fixed_orders=fixed_orders, constraints=constraints,
        ),
    }

def _certificate_inputs(
    orders: dict[tuple[int, int], int],
    constraints: list[LayerConstraint],
) -> dict[str, Any]:
    return {
        "certificate_pair_orders": [
            {"faces": [int(left), int(right)], "assignment": int(assignment)}
            for (left, right), assignment in sorted(orders.items())
        ],
        "certificate_constraints": [constraint.to_dict() for constraint in constraints],
    }

def _unique_folded_polygon_count(polygons: list[tuple[int, list[tuple[float, float]]]], *, tol: float) -> int:
    return len({_folded_polygon_signature(polygon, tol=tol) for _, polygon in polygons})

def _folded_polygon_signature(polygon: list[tuple[float, float]], *, tol: float) -> tuple[tuple[int, int], ...]:
    scale = max(float(tol) * 10.0, 1e-9)
    return tuple(sorted((int(round(point[0] / scale)), int(round(point[1] / scale))) for point in polygon))

def _topological_layer_order_from_orders(face_count: int, orders: dict[tuple[int, int], int]) -> list[int] | None:
    """Return bottom-to-top face order, or None when fixed layer facts cycle."""

    above_edges: dict[int, set[int]] = {face: set() for face in range(int(face_count))}
    indegree: dict[int, int] = {face: 0 for face in range(int(face_count))}
    for (left, right), assignment in orders.items():
        if assignment == 1:
            above, below = int(left), int(right)
        elif assignment == 2:
            above, below = int(right), int(left)
        else:
            return None
        if above == below or not (0 <= above < face_count) or not (0 <= below < face_count):
            return None
        if above in above_edges[below]:
            continue
        above_edges[below].add(above)
        indegree[above] += 1

    ready = sorted(face for face, degree in indegree.items() if degree == 0)
    order: list[int] = []
    while ready:
        face = ready.pop(0)
        order.append(face)
        for above in sorted(above_edges[face]):
            indegree[above] -= 1
            if indegree[above] == 0:
                ready.append(above)
        ready.sort()
    if len(order) != int(face_count):
        return None

    rank = {face: index for index, face in enumerate(order)}
    for (left, right), assignment in orders.items():
        if assignment == 1 and rank[int(left)] <= rank[int(right)]:
            return None
        if assignment == 2 and rank[int(right)] <= rank[int(left)]:
            return None
    return order

def _layer_order_from_orders(face_count: int, orders: dict[tuple[int, int], int]) -> list[int]:
    return _topological_layer_order_from_orders(face_count, orders) or []

def _prepare_polygon_interior(polygon):
    return (1.0 if _polygon_area_float(polygon) >= 0.0 else -1.0,
            tuple((a[0], a[1], b[0] - a[0], b[1] - a[1])
                  for a, b in zip(polygon, polygon[1:] + polygon[:1], strict=False)))

def _polygon_containment_index(polygons, *, tol, deadline_monotonic=None):
    """Index when the existing clipper leaves its ordered subject unchanged.

    Every original subject vertex must pass every original clip half-plane.
    All other cases retain the ordinary clipper, including boundary cuts. No
    swapped arguments, snapped coordinates or alternate tolerance are used.
    """
    if (not math.isfinite(tol) or tol < 0 or not polygons
            or len(polygons) ** 2 > MAX_LAYER_INDEX_CELLS):
        return None
    groups = {}
    for index, (_, polygon) in enumerate(polygons):
        if not polygon:
            return None
        groups.setdefault(len(polygon), []).append((index, polygon))
    if max(groups) ** 2 > MAX_LAYER_INDEX_CELLS:
        return None
    import numpy as np

    result = np.zeros((len(polygons), len(polygons)), dtype=bool)
    for subject_count, subjects in groups.items():
        for clip_count, clippers in groups.items():
            clip_batch = max(1, MAX_LAYER_INDEX_CELLS // (subject_count * clip_count))
            for first_clip in range(0, len(clippers), clip_batch):
                selected_clips = clippers[first_clip:first_clip + clip_batch]
                prepared = [_prepare_polygon_interior(polygon) for _, polygon in selected_clips]
                edges = np.asarray([row[1] for row in prepared], dtype=np.float64)
                orientations = np.asarray([row[0] for row in prepared], dtype=np.float64)
                ax, ay, sx, sy = (edges[None, :, None, :, axis] for axis in range(4))
                subject_batch = max(1, MAX_LAYER_INDEX_CELLS // (
                    len(selected_clips) * subject_count * clip_count))
                for first_subject in range(0, len(subjects), subject_batch):
                    if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                        raise _LayerGeometryDeadline
                    selected_subjects = subjects[first_subject:first_subject + subject_batch]
                    points = np.asarray([polygon for _, polygon in selected_subjects], dtype=np.float64)
                    with np.errstate(invalid="ignore", over="ignore"):
                        cross = (sx * (points[:, None, :, None, 1] - ay)
                                 - sy * (points[:, None, :, None, 0] - ax))
                        retained = np.all(orientations[None, :, None, None] * cross >= -tol, axis=(2, 3))
                    result[np.ix_([index for index, _ in selected_subjects],
                                  [index for index, _ in selected_clips])] = retained
    return result

def _segment_polygon_interior_index(segments, polygons, prepared, *, tol, deadline_monotonic=None):
    """Batch the legacy sampled predicate, retaining its exact scalar operations.

    This Boolean geometry index replaces repeated Python queries, not the
    predicate. It uses float64 elementary operations separately (no dot product
    or fused arithmetic), and Python's round rather than NumPy's different
    decimal rounding. Repeated sorted samples produce zero intervals, which
    the existing width test ignores just as removing duplicates would.
    """
    if (not math.isfinite(tol) or tol < 0 or not segments or not polygons
            or len(segments) * len(polygons) > MAX_LAYER_INDEX_CELLS):
        return None
    groups = {}
    for index, (face, _) in enumerate(polygons):
        count = len(prepared[face][1])
        if not count or count * (count + 2) > MAX_LAYER_INDEX_CELLS:
            return None
        groups.setdefault(count, []).append((index, face))
    import numpy as np

    result = np.zeros((len(segments), len(polygons)), dtype=bool)
    origins = np.asarray([row["segment"][0] for row in segments], dtype=np.float64)
    deltas = np.asarray([row["delta"] for row in segments], dtype=np.float64)
    decimal_round = np.frompyfunc(lambda value: round(float(value), 12), 1, 1)
    for count, members in groups.items():
        # Bound both the output and the largest line/face/sample/edge buffer.
        face_batch = max(1, MAX_LAYER_INDEX_CELLS // (count * (count + 2)))
        for first_face in range(0, len(members), face_batch):
            selected = members[first_face:first_face + face_batch]
            edges = np.asarray([prepared[face][1] for _, face in selected], dtype=np.float64)
            orientation = np.asarray([prepared[face][0] for _, face in selected], dtype=np.float64)
            ax, ay, sx, sy = (edges[:, :, axis] for axis in range(4))
            line_batch = max(1, MAX_LAYER_INDEX_CELLS // (len(selected) * count * (count + 2)))
            for first_line in range(0, len(segments), line_batch):
                if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
                    raise _LayerGeometryDeadline
                end_line = min(first_line + line_batch, len(segments))
                px = origins[first_line:end_line, 0, None, None]
                py = origins[first_line:end_line, 1, None, None]
                dx = deltas[first_line:end_line, 0, None, None]
                dy = deltas[first_line:end_line, 1, None, None]
                with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                    denominator = dx * sy - dy * sx
                    qpx, qpy = ax - px, ay - py
                    t = (qpx * sy - qpy * sx) / denominator
                    u = (qpx * dy - qpy * dx) / denominator
                    valid = ((np.abs(denominator) > tol) & (t >= -tol) & (t <= 1.0 + tol)
                             & (u >= -tol) & (u <= 1.0 + tol))
                    t = np.where(valid, np.maximum(0.0, np.minimum(1.0, t)), 0.0)
                    samples = np.empty((end_line - first_line, len(selected), count + 2), dtype=np.float64)
                    samples[:, :, 0], samples[:, :, 1] = 0.0, 1.0
                    samples[:, :, 2:] = decimal_round(t).astype(np.float64)
                    samples.sort(axis=-1)
                    left, right = samples[:, :, :-1], samples[:, :, 1:]
                    mid = (left + right) / 2.0
                    x = px + mid * dx
                    y = py + mid * dy
                    cross = (sx[None, :, None, :] * (y[:, :, :, None] - ay[None, :, None, :])
                             - sy[None, :, None, :] * (x[:, :, :, None] - ax[None, :, None, :]))
                    values = orientation[None, :, None, None] * cross
                    # The legacy test rejects value < tol, including its NaN
                    # behavior; changing this to value >= tol would differ.
                    inside = np.all(~(values < tol), axis=-1)
                    hits = np.any(inside & ((right - left) > tol), axis=-1)
                result[first_line:end_line, [index for index, _ in selected]] = hits
    return result

def _segment_intersects_prepared_polygon_interior(segment, prepared, delta, *, tol: float) -> bool:
    """Reuse geometry in the existing sampled segment/interior predicate."""
    p0, _ = segment
    dx, dy = delta
    orientation, edges = prepared
    samples = [0.0, 1.0]
    for ax, ay, sx, sy in edges:
        denominator = dx * sy - dy * sx
        if abs(denominator) <= tol:
            continue
        qpx, qpy = ax - p0[0], ay - p0[1]
        t = (qpx * sy - qpy * sx) / denominator
        u = (qpx * dy - qpy * dx) / denominator
        if -tol <= t <= 1.0 + tol and -tol <= u <= 1.0 + tol:
            samples.append(max(0.0, min(1.0, t)))
    samples = sorted(set(round(value, 12) for value in samples))
    for left, right in zip(samples, samples[1:], strict=False):
        if right - left <= tol:
            continue
        mid = (left + right) / 2.0
        point = (p0[0] + mid * dx, p0[1] + mid * dy)
        for ax, ay, sx, sy in edges:
            value = orientation * (sx * (point[1] - ay) - sy * (point[0] - ax))
            if value < tol:
                break
        else:
            if edges:
                return True
    return False

def _segment_intersection_kind(
    left: tuple[tuple[float, float], tuple[float, float]],
    right: tuple[tuple[float, float], tuple[float, float]],
    *,
    tol: float,
) -> str | None:
    p0, p1 = left
    q0, q1 = right
    rx = p1[0] - p0[0]
    ry = p1[1] - p0[1]
    sx = q1[0] - q0[0]
    sy = q1[1] - q0[1]
    denominator = rx * sy - ry * sx
    qpx = q0[0] - p0[0]
    qpy = q0[1] - p0[1]
    if abs(denominator) <= tol:
        if abs(qpx * ry - qpy * rx) > tol:
            return None
        left_len2 = rx * rx + ry * ry
        if left_len2 <= tol * tol:
            return None
        t0 = (qpx * rx + qpy * ry) / left_len2
        t1 = t0 + (sx * rx + sy * ry) / left_len2
        lo, hi = sorted((t0, t1))
        if min(1.0, hi) - max(0.0, lo) > tol:
            return "overlap"
        return None
    t = (qpx * sy - qpy * sx) / denominator
    u = (qpx * ry - qpy * rx) / denominator
    if tol < t < 1.0 - tol and tol < u < 1.0 - tol:
        return "cross"
    return None

def _apply_affine(transform: Affine2D, point: tuple[float, float]) -> tuple[float, float]:
    a, b, c, d, tx, ty = transform
    x, y = point
    return a * x + b * y + tx, c * x + d * y + ty

def _dedupe_polygon_points(points: list[tuple[float, float]], *, tol: float) -> list[tuple[float, float]]:
    deduped: list[tuple[float, float]] = []
    for point in points:
        if not deduped or math.hypot(point[0] - deduped[-1][0], point[1] - deduped[-1][1]) > tol:
            deduped.append(point)
    if len(deduped) > 1 and math.hypot(deduped[0][0] - deduped[-1][0], deduped[0][1] - deduped[-1][1]) <= tol:
        deduped.pop()
    return deduped

def _is_convex_polygon(points: list[tuple[float, float]], *, tol: float) -> bool:
    if len(points) < 3:
        return False
    sign = 0
    for idx, current in enumerate(points):
        previous = points[idx - 1]
        next_point = points[(idx + 1) % len(points)]
        cross = _cross(previous, current, next_point)
        if abs(cross) <= tol:
            continue
        current_sign = 1 if cross > 0 else -1
        if sign == 0:
            sign = current_sign
        elif sign != current_sign:
            return False
    return sign != 0

def _convex_polygon_intersection_area(
    subject: list[tuple[float, float]],
    clipper: list[tuple[float, float]],
    *,
    tol: float,
    bboxes_checked: bool = False,
) -> float:
    intersection = _convex_polygon_intersection_polygon(
        subject, clipper, tol=tol, bboxes_checked=bboxes_checked)
    if len(intersection) < 3:
        return 0.0
    return abs(_polygon_area_float(intersection))

def _convex_polygon_intersection_polygon(
    subject: list[tuple[float, float]],
    clipper: list[tuple[float, float]],
    *,
    tol: float,
    bboxes_checked: bool = False,
) -> list[tuple[float, float]]:
    if not bboxes_checked and not _bbox_overlaps(subject, clipper, tol=tol):
        return []
    output = list(subject)
    clip_orientation = 1.0 if _polygon_area_float(clipper) >= 0.0 else -1.0
    for idx, clip_start in enumerate(clipper):
        clip_end = clipper[(idx + 1) % len(clipper)]
        input_points = output
        output = []
        if not input_points:
            break
        segment_start = input_points[-1]
        for segment_end in input_points:
            end_inside = _inside_half_plane(segment_end, clip_start, clip_end, clip_orientation, tol=tol)
            start_inside = _inside_half_plane(segment_start, clip_start, clip_end, clip_orientation, tol=tol)
            if end_inside:
                if not start_inside:
                    output.append(_line_intersection(segment_start, segment_end, clip_start, clip_end))
                output.append(segment_end)
            elif start_inside:
                output.append(_line_intersection(segment_start, segment_end, clip_start, clip_end))
            segment_start = segment_end
    if len(output) < 3:
        return []
    return _dedupe_polygon_points(output, tol=tol)

def _bbox_overlaps(
    left: list[tuple[float, float]],
    right: list[tuple[float, float]],
    *,
    tol: float,
) -> bool:
    left_x = [point[0] for point in left]
    left_y = [point[1] for point in left]
    right_x = [point[0] for point in right]
    right_y = [point[1] for point in right]
    return not (
        max(left_x) <= min(right_x) + tol
        or max(right_x) <= min(left_x) + tol
        or max(left_y) <= min(right_y) + tol
        or max(right_y) <= min(left_y) + tol
    )

def _inside_half_plane(
    point: tuple[float, float],
    edge_start: tuple[float, float],
    edge_end: tuple[float, float],
    orientation: float,
    *,
    tol: float,
) -> bool:
    return orientation * _cross(edge_start, edge_end, point) >= -tol

def _line_intersection(
    p0: tuple[float, float],
    p1: tuple[float, float],
    q0: tuple[float, float],
    q1: tuple[float, float],
) -> tuple[float, float]:
    rx = p1[0] - p0[0]
    ry = p1[1] - p0[1]
    sx = q1[0] - q0[0]
    sy = q1[1] - q0[1]
    denominator = rx * sy - ry * sx
    if abs(denominator) <= 1e-15:
        return p1
    qpx = q0[0] - p0[0]
    qpy = q0[1] - p0[1]
    t = (qpx * sy - qpy * sx) / denominator
    return p0[0] + t * rx, p0[1] + t * ry

def _polygon_area_float(points: list[tuple[float, float]]) -> float:
    area = 0.0
    for left, right in zip(points, points[1:] + points[:1], strict=False):
        area += left[0] * right[1] - right[0] * left[1]
    return area / 2.0

def _cross(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

def _identity_affine() -> Affine2D:
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

def _reflection_affine(p0: tuple[float, float], p1: tuple[float, float]) -> Affine2D:
    dx = float(p1[0]) - float(p0[0])
    dy = float(p1[1]) - float(p0[1])
    length = math.hypot(dx, dy)
    if length <= 1e-12:
        return _identity_affine()
    ux = dx / length
    uy = dy / length
    a = 2.0 * ux * ux - 1.0
    b = 2.0 * ux * uy
    c = b
    d = 2.0 * uy * uy - 1.0
    tx = p0[0] - (a * p0[0] + b * p0[1])
    ty = p0[1] - (c * p0[0] + d * p0[1])
    return (a, b, c, d, tx, ty)

def _compose_affine(left: Affine2D, right: Affine2D) -> Affine2D:
    a1, b1, c1, d1, tx1, ty1 = left
    a2, b2, c2, d2, tx2, ty2 = right
    return (
        a1 * a2 + b1 * c2,
        a1 * b2 + b1 * d2,
        c1 * a2 + d1 * c2,
        c1 * b2 + d1 * d2,
        a1 * tx2 + b1 * ty2 + tx1,
        c1 * tx2 + d1 * ty2 + ty1,
    )

def _affine_close(left: Affine2D, right: Affine2D, *, tol: float) -> bool:
    return all(abs(a - b) <= tol for a, b in zip(left, right, strict=True))

def kawasaki_report(pattern_fold: dict[str, Any], *, threshold_deg: float | None = None) -> KawasakiReport:
    vertices = pattern_fold.get("vertices_coords", []) if isinstance(pattern_fold, dict) else []
    edges = pattern_fold.get("edges_vertices", []) if isinstance(pattern_fold, dict) else []
    assignments = pattern_fold.get("edges_assignment", []) if isinstance(pattern_fold, dict) else []
    if not isinstance(vertices, list) or not isinstance(edges, list):
        return KawasakiReport(
            valid=False,
            worst_residual_deg=180.0,
            checked_vertex_count=0,
            failing_vertex_count=0,
            skipped_boundary_vertex_count=0,
            skipped_low_degree_vertex_count=0,
            odd_degree_vertex_count=0,
            threshold_deg=threshold_deg,
        )
    if not isinstance(assignments, list) or len(assignments) != len(edges):
        assignments = ["U"] * len(edges)

    points = [_point2(vertex) for vertex in vertices]
    boundary_vertices = _boundary_vertices(points, pattern_fold)
    incident: dict[int, list[float]] = {idx: [] for idx, point in enumerate(points) if point is not None}
    for edge, assignment in zip(edges, assignments, strict=False):
        if assignment not in ACTIVE_OR_CREASE_ASSIGNMENTS or not _valid_edge(edge, len(points)):
            continue
        a, b = int(edge[0]), int(edge[1])
        point_a = points[a]
        point_b = points[b]
        if point_a is None or point_b is None:
            continue
        ax, ay = point_a
        bx, by = point_b
        if a not in boundary_vertices:
            incident[a].append(math.atan2(by - ay, bx - ax))
        if b not in boundary_vertices:
            incident[b].append(math.atan2(ay - by, ax - bx))

    checked: list[VertexKawasakiResidual] = []
    failing: list[VertexKawasakiResidual] = []
    odd_vertices: list[int] = []
    skipped_boundary = len(boundary_vertices)
    skipped_low_degree = 0
    max_residual = 0.0
    threshold = float(threshold_deg) if threshold_deg is not None else None

    for vertex_id, angles in incident.items():
        if vertex_id in boundary_vertices:
            continue
        unique_angles = _unique_angles(angles)
        degree = len(unique_angles)
        if degree < 4:
            skipped_low_degree += 1
            continue
        if degree % 2 != 0:
            odd_vertices.append(vertex_id)
            max_residual = max(max_residual, 180.0)
            continue
        residual = _vertex_kawasaki(vertex_id, unique_angles)
        checked.append(residual)
        max_residual = max(max_residual, residual.residual_deg)
        if threshold is not None and residual.residual_deg > threshold:
            failing.append(residual)

    valid = True
    if threshold is not None:
        valid = not failing and not odd_vertices

    return KawasakiReport(
        valid=valid,
        worst_residual_deg=max_residual,
        checked_vertex_count=len(checked),
        failing_vertex_count=len(failing),
        skipped_boundary_vertex_count=skipped_boundary,
        skipped_low_degree_vertex_count=skipped_low_degree,
        odd_degree_vertex_count=len(odd_vertices),
        threshold_deg=threshold,
        vertices=checked,
        failing_vertices=failing,
        odd_degree_vertices=odd_vertices[:64],
    )

def _vertex_kawasaki(vertex_id: int, angles: list[float]) -> VertexKawasakiResidual:
    ordered = sorted(_normalize_angle(angle) for angle in angles)
    sectors: list[float] = []
    for idx, angle in enumerate(ordered):
        next_angle = ordered[(idx + 1) % len(ordered)]
        delta = next_angle - angle
        if idx == len(ordered) - 1:
            delta += math.tau
        sectors.append(delta)
    sum_a = sum(sectors[0::2])
    sum_b = sum(sectors[1::2])
    residual = abs(sum_a - sum_b)
    return VertexKawasakiResidual(
        vertex=vertex_id,
        degree=len(ordered),
        residual_deg=math.degrees(residual),
        alternating_sum_a_deg=math.degrees(sum_a),
        alternating_sum_b_deg=math.degrees(sum_b),
        sector_angles_deg=[math.degrees(value) for value in sectors],
    )

def _boundary_vertices(points: list[tuple[float, float] | None], pattern_fold: dict[str, Any]) -> set[int]:
    boundary: set[int] = set()
    edges = pattern_fold.get("edges_vertices", [])
    assignments = pattern_fold.get("edges_assignment", [])
    if isinstance(edges, list) and isinstance(assignments, list):
        for edge, assignment in zip(edges, assignments, strict=False):
            if assignment == "B" and _valid_edge(edge, len(points)):
                boundary.add(int(edge[0]))
                boundary.add(int(edge[1]))

    finite = [point for point in points if point is not None]
    if not finite:
        return boundary
    xs = [point[0] for point in finite]
    ys = [point[1] for point in finite]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span = max(max_x - min_x, max_y - min_y, 1.0)
    eps = span * 1e-7
    for idx, point in enumerate(points):
        if point is None:
            continue
        x, y = point
        if abs(x - min_x) <= eps or abs(x - max_x) <= eps or abs(y - min_y) <= eps or abs(y - max_y) <= eps:
            boundary.add(idx)
    return boundary

def _point2(value: Any) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        return None
    try:
        x = float(value[0])
        y = float(value[1])
    except (TypeError, ValueError):
        return None
    if not math.isfinite(x) or not math.isfinite(y):
        return None
    return x, y

def _valid_edge(edge: Any, vertex_count: int) -> bool:
    return (
        isinstance(edge, (list, tuple))
        and len(edge) == 2
        and isinstance(edge[0], int)
        and isinstance(edge[1], int)
        and edge[0] != edge[1]
        and 0 <= edge[0] < vertex_count
        and 0 <= edge[1] < vertex_count
    )

def _normalize_angle(angle: float) -> float:
    value = math.fmod(angle, math.tau)
    return value + math.tau if value < 0 else value

def _unique_angles(angles: list[float]) -> list[float]:
    if not angles:
        return []
    ordered = sorted(_normalize_angle(angle) for angle in angles)
    unique = [ordered[0]]
    for angle in ordered[1:]:
        if abs(_angle_delta(angle, unique[-1])) > 1e-9:
            unique.append(angle)
    if len(unique) > 1 and abs(_angle_delta(unique[0], unique[-1])) <= 1e-9:
        unique.pop()
    return unique

def _angle_delta(a: float, b: float) -> float:
    delta = abs(a - b)
    return min(delta, math.tau - delta)

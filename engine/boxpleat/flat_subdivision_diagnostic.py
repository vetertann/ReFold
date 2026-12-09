"""Realized-state diagnostics only; never a validity gate.

F denotes an unfolded crease in this specific measured state. This module makes
no existential claim about an unsigned crease pattern, layer order or motion.
The complete input topology is retained. U remains unresolved, including when
its measured faces happen to coincide.
"""

from __future__ import annotations

import math

from typing import Any

import numpy as np

class ActiveRayDiagnosticState:
    """Retain exact per-face fits for the previous mesh in one shaping request."""
    def __init__(self):
        self._fits = {}
        self.counts = {'faces': {'computed': 0, 'reused': 0}}
        self.last_counts = {'faces': {'computed': 0, 'reused': 0}}

def _occurrences(fold: dict, positions: Any) -> list[np.ndarray]:
    faces = fold["faces_vertices"]
    try:
        array = np.asarray(positions, dtype=float)
    except ValueError:
        array = None
    if array is not None and array.ndim == 2:
        if array.shape[0] != len(fold["vertices_coords"]):
            raise ValueError("Material position count does not match source vertices")
        values = [array[face] for face in faces]
    else:
        if len(positions) != len(faces):
            raise ValueError("Face occurrence count does not match source faces")
        values = [np.asarray(row, dtype=float) for row in positions]
    result = []
    for face, value in zip(faces, values, strict=True):
        if value.shape not in ((len(face), 2), (len(face), 3)) or not np.isfinite(value).all():
            raise ValueError("Malformed measured face occurrences")
        result.append(np.column_stack((value, np.zeros(len(face)))) if value.shape[1] == 2 else value)
    return result

def _fit_faces(fold: dict, occurrences: list[np.ndarray], reuse=None) -> list[dict]:
    source = np.asarray(fold["vertices_coords"], dtype=float)[:, :2]
    result = []
    current = {}
    counts = {'computed': 0, 'reused': 0}
    for face, measured in zip(fold["faces_vertices"], occurrences, strict=True):
        key = (source[face].tobytes(), measured.shape, measured.tobytes()) if reuse is not None else None
        cached = reuse._fits.get(key) if reuse is not None else None
        if cached is not None:
            matrix, translation, normal, residual, metric, area = cached
            result.append(dict(affine_matrix=[list(row) for row in matrix],
                translation=list(translation), normal=list(normal),
                fit_residual=residual, metric_residual=metric, measured_area=area))
            current[key] = cached
            counts['reused'] += 1
            continue
        design = np.column_stack((source[face], np.ones(len(face))))
        affine, _, rank, _ = np.linalg.lstsq(design, measured, rcond=None)
        if rank != 3:
            raise ValueError("A measured source face has no two-dimensional area")
        matrix, translation = affine[:2].T, affine[2]
        normal = np.cross(matrix[:, 0], matrix[:, 1])
        area_vector = np.sum(np.cross(measured, np.roll(measured, -1, axis=0)), axis=0) / 2
        fit = {
            "affine_matrix": matrix.tolist(), "translation": translation.tolist(),
            "normal": normal.tolist(),
            "fit_residual": float(np.max(np.linalg.norm(design @ affine - measured, axis=1))),
            "metric_residual": float(np.max(np.abs(matrix.T @ matrix - np.eye(2)))),
            "measured_area": float(np.linalg.norm(area_vector)),
        }
        result.append(fit)
        if reuse is not None:
            # Immutable cache values keep returned diagnostic annotations local.
            current[key] = (tuple(map(tuple, fit['affine_matrix'])),
                tuple(fit['translation']), tuple(fit['normal']),
                fit['fit_residual'], fit['metric_residual'], fit['measured_area'])
            counts['computed'] += 1
    if reuse is not None:
        reuse._fits = current
        reuse.last_counts = {'faces': counts}
        for status, count in counts.items():
            reuse.counts['faces'][status] += count
    return result

def _map_delta(left: dict, right: dict, reflection: tuple[np.ndarray, np.ndarray] | None = None) -> float:
    matrix, translation = np.asarray(left["affine_matrix"]), np.asarray(left["translation"])
    if reflection is not None:
        rotation, offset = reflection
        translation = matrix @ offset + translation
        matrix = matrix @ rotation
    return max(float(np.max(np.abs(matrix - right["affine_matrix"]))),
               float(np.max(np.abs(translation - right["translation"]))))

def diagnose_active_rays(fold: dict, folded_positions: Any, *, tol: float = 1e-8,
                         angle_tol_deg: float = 1e-8, threshold_deg: float = 1e-6,
                         reuse: ActiveRayDiagnosticState | None = None) -> dict:
    """Measure F inactivity, then report the active-ray necessary condition.

    Positions are measured material vertices (N x 2/3) or measured face-local
    occurrences (one array per source face). No folded map is generated here.
    Degree two must be collinear, odd positive degree rejects, degree zero is
    vacuous. Boundary policy matches the legacy B-incidence/extrema policy.
    Unsafe F and U rays remain present and unresolved; they cannot yield a pass.
    """
    if min(tol, angle_tol_deg, threshold_deg) < 0:
        raise ValueError("Diagnostic tolerances must be nonnegative")
    points = np.asarray(fold["vertices_coords"], dtype=float)[:, :2]
    edges, faces = fold["edges_vertices"], fold["faces_vertices"]
    if not np.isfinite(points).all():
        raise ValueError("Nonfinite source coordinates")
    assignments = fold.get("edges_assignment", ["U"] * len(edges))
    angles = fold.get("edges_foldAngle", [None] * len(edges))
    if len(assignments) != len(edges) or len(angles) != len(edges):
        raise ValueError("Edge metadata count does not match topology")
    fits = _fit_faces(fold, _occurrences(fold, folded_positions), reuse)
    incidence: dict[tuple[int, int], list[int]] = {}
    for face_id, face in enumerate(faces):
        for a, b in zip(face, face[1:] + face[:1]):
            incidence.setdefault(tuple(sorted((a, b))), []).append(face_id)
    boundary = {v for edge, assignment in zip(edges, assignments, strict=True) if assignment == "B" for v in edge}
    span = max(float(np.ptp(points, axis=0).max()), 1.0)
    extreme = np.any((np.abs(points - points.min(axis=0)) <= span * 1e-7) |
                     (np.abs(points - points.max(axis=0)) <= span * 1e-7), axis=1)
    boundary.update(np.flatnonzero(extreme).tolist())
    details = []
    incident = [[] for _ in points]
    for edge_id, (edge, assignment, angle) in enumerate(zip(edges, assignments, angles, strict=True)):
        a, b = edge
        if a == b or np.linalg.norm(points[b] - points[a]) <= tol:
            raise ValueError("Degenerate source edge")
        for vertex in edge:
            incident[vertex].append(edge_id)
        adjacent = incidence.get(tuple(sorted(edge)), [])
        row = {"edge": edge_id, "vertices": list(edge), "assignment": assignment,
               "declared_angle_deg": angle, "adjacent_faces": adjacent, "excluded": False,
               "unresolved": assignment not in ("B", "M", "V"), "reason": "retained_active"}
        if assignment == "B":
            row["reason"] = "boundary"
        if len(adjacent) == 2:
            left, right = (fits[index] for index in adjacent)
            row["affine_delta"] = _map_delta(left, right)
            row["normal_delta"] = float(np.linalg.norm(np.asarray(left["normal"]) - right["normal"]))
            row["max_fit_residual"] = max(left["fit_residual"], right["fit_residual"])
            row["max_metric_residual"] = max(left["metric_residual"], right["metric_residual"])
            direction = points[b] - points[a]
            direction /= np.linalg.norm(direction)
            reflection = 2 * np.outer(direction, direction) - np.eye(2)
            row["half_turn_map_delta"] = _map_delta(left, right, (reflection, points[a] - reflection @ points[a]))
        if assignment == "F":
            numeric_zero = isinstance(angle, (int, float)) and not isinstance(angle, bool) and math.isfinite(angle) and abs(angle) <= angle_tol_deg
            checks = {"declared_zero_angle": numeric_zero, "two_incident_faces": len(adjacent) == 2,
                      "measured_same_rigid_map": len(adjacent) == 2 and all(row[key] <= tol for key in
                          ("affine_delta", "normal_delta", "max_fit_residual", "max_metric_residual"))}
            row["exclusion_checks"] = checks
            row["excluded"] = all(checks.values())
            row["unresolved"] = not row["excluded"]
            row["reason"] = "measured_inactive_F" if row["excluded"] else "unsafe_F_exclusion"
        elif assignment not in ("B", "M", "V"):
            row["reason"] = "unresolved_assignment"
        details.append(row)
    vertices = []
    for vertex, edge_ids in enumerate(incident):
        retained = [eid for eid in edge_ids if assignments[eid] != "B" and not details[eid]["excluded"]]
        unresolved = [eid for eid in retained if details[eid]["unresolved"]]
        ray_angles = []
        for eid in retained:
            a, b = edges[eid]
            delta = points[b if a == vertex else a] - points[vertex]
            angle = math.atan2(delta[1], delta[0]) % math.tau
            if not any(abs(math.atan2(math.sin(angle - old), math.cos(angle - old))) <= 1e-10 for old in ray_angles):
                ray_angles.append(angle)
        ray_angles.sort()
        degree = len(ray_angles)
        sectors = [math.degrees((ray_angles[(i + 1) % degree] - angle) % math.tau)
                   for i, angle in enumerate(ray_angles)]
        # A sole ray spans a full circle, rather than a zero-sized sector.
        if degree == 1:
            sectors = [360.0]
        residual = abs(sum(sectors[::2]) - sum(sectors[1::2])) if degree else 0.0
        numeric_pass = degree % 2 == 0 and residual <= threshold_deg
        status = "boundary" if vertex in boundary else (
            "unresolved" if unresolved else ("satisfied" if numeric_pass else "incompatible"))
        vertices.append({"vertex": vertex, "boundary": vertex in boundary, "incident_edges": edge_ids,
                         "active_edges": retained, "excluded_flat_edges": [eid for eid in edge_ids if details[eid]["excluded"]],
                         "unresolved_edges": unresolved, "active_degree": degree,
                         "sector_angles_deg": sectors, "residual_deg": residual,
                         "numeric_condition_pass": numeric_pass, "status": status})
    failures = [row["vertex"] for row in vertices if not row["boundary"] and not row["numeric_condition_pass"]]
    unresolved_edges = [row["edge"] for row in details if row["unresolved"]]
    nonrigid = [i for i, fit in enumerate(fits) if max(fit["fit_residual"], fit["metric_residual"]) > tol]
    return {"diagnostic_only": True, "necessary_not_sufficient": True,
            "boundary_contract": "legacy_B_incidence_or_xy_extrema", "tolerance": tol,
            "threshold_deg": threshold_deg, "angle_tol_deg": angle_tol_deg,
            "necessary_condition_pass": not failures and not unresolved_edges and not nonrigid,
            "active_ray_failures": failures, "unresolved_edges": unresolved_edges,
            "nonrigid_faces": nonrigid, "edge_details": details, "face_fits": fits, "vertices": vertices}

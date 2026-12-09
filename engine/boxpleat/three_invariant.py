from __future__ import annotations

from collections import Counter, defaultdict, deque

import math

from typing import Any

import numpy as np

from boxpleat.ownership_census import owner_atom_kind, owner_atoms, summarize_cycle_ownership

Affine2D = tuple[float, float, float, float, float, float]

def three_invariant_report(
    payload: dict[str, Any],
    *,
    transforms: dict[int, Affine2D] | None = None,
    tol: float = 1e-6,
) -> dict[str, Any]:
    """Measure projection, constant-depth hinges, and ordering prerequisites.

    The depth test uses the fully folded 2D face transforms. Its axis is the
    principal line through the folded semantic tips, matching the uniaxial
    base definition. A failed global closure does not automatically invalidate
    every local hinge: each hinge records its own mapped-vertex consistency.
    """

    resolved_transforms = dict(transforms or _first_path_face_transforms(payload))
    projection = projection_corridor_report(payload)
    depth = constant_depth_hinge_report(payload, transforms=resolved_transforms, tol=tol)
    return {
        "method": "three_invariant_verification",
        "source_basis": (
            "Lang-Demaine facet projection/corridors, constant-depth hinges, and reduced ordering graphs"
        ),
        "diagnostic_only": True,
        "tolerance": float(tol),
        "projection": projection,
        "depth": depth,
        "ordering": {
            "method": "face_transform_cycle_owner_and_mediator_trace",
            "cycle_specific": True,
        },
        "summary": {
            "flap_count": int(projection["summary"]["flap_count"]),
            "projection_valid_flap_count": int(projection["summary"]["valid_flap_count"]),
            "depth_valid_hinge_count": int(depth["summary"]["valid_hinge_count"]),
            "depth_invalid_hinge_count": int(depth["summary"]["invalid_hinge_count"]),
            "depth_unresolved_hinge_count": int(depth["summary"]["unresolved_hinge_count"]),
        },
    }

def projection_corridor_report(payload: dict[str, Any]) -> dict[str, Any]:
    faces = payload.get("faces_vertices", [])
    edges = payload.get("edges_vertices", [])
    if not isinstance(faces, list) or not isinstance(edges, list):
        return _empty_projection_report("missing_face_topology")
    specs = _semantic_flap_specs(payload)
    if not specs:
        return _empty_projection_report("missing_semantic_flap_map")

    edge_faces = _edge_faces_by_id(payload)
    hinge_ids_by_part = {
        _spec_part(spec, index): _int_ids(spec.get("hinge_edge_ids"), len(edges))
        for index, spec in enumerate(specs)
    }
    all_hinge_ids = set().union(*hinge_ids_by_part.values()) if hinge_ids_by_part else set()
    face_adjacency = _face_adjacency_excluding_edges(payload, all_hinge_ids)
    moving_by_part: dict[str, set[int]] = {}
    support_by_part: dict[str, set[int]] = {}
    for index, spec in enumerate(specs):
        part = _spec_part(spec, index)
        moving = _int_ids(spec.get("moving_face_ids"), len(faces))
        explicit_support_faces = spec.get("support_face_ids")
        support_faces: set[int] = (
            _int_ids(explicit_support_faces, len(faces))
            if isinstance(explicit_support_faces, list)
            else set()
        )
        if not isinstance(explicit_support_faces, list):
            for edge_id in _int_ids(spec.get("support_edge_ids"), len(edges)):
                support_faces.update(edge_faces.get(int(edge_id), set()))
        support_faces -= moving
        moving_by_part[part] = moving
        support_by_part[part] = support_faces
    face_owners, owner_source = _projection_face_owners(
        payload,
        specs=specs,
        moving_by_part=moving_by_part,
        edge_faces=edge_faces,
        face_count=len(faces),
    )
    raw_corridors = {
        part: {
            face_id
            for face_id, owner in face_owners.items()
            if part in _flap_parts_from_owner(owner)
        }
        for part in moving_by_part
    }

    rows: list[dict[str, Any]] = []
    for part in raw_corridors:
        corridor = raw_corridors[part]
        components = _face_components(corridor, face_adjacency)
        mixed_projection_faces = sorted(
            int(face_id)
            for face_id in corridor
            if not _face_has_exact_flap_projection(face_owners.get(int(face_id)), part)
        )
        moving = moving_by_part[part]
        moving_mismatch_faces = sorted(
            int(face_id)
            for face_id in moving
            if not _face_has_exact_flap_projection(face_owners.get(int(face_id)), part)
        )
        support_mismatch_faces = sorted(
            int(face_id)
            for face_id in support_by_part[part]
            if not _face_has_exact_flap_projection(face_owners.get(int(face_id)), part)
        )
        hinge_boundary_mismatches: list[dict[str, Any]] = []
        hinge_boundary_edge_count = 0
        for edge_id in sorted(hinge_ids_by_part[part]):
            adjacent = sorted(edge_faces.get(int(edge_id), set()))
            inside = [
                face_id
                for face_id in adjacent
                if _face_has_exact_flap_projection(face_owners.get(int(face_id)), part)
            ]
            if len(adjacent) == 2 and len(inside) == 1:
                hinge_boundary_edge_count += 1
            else:
                hinge_boundary_mismatches.append(
                    {
                        "edge_id": int(edge_id),
                        "incident_faces": adjacent,
                        "target_projection_incidence": len(inside),
                    }
                )
        connected = bool(corridor) and len(components) == 1
        single_projection = bool(
            not mixed_projection_faces
            and not moving_mismatch_faces
            and not support_mismatch_faces
        )
        hinge_projection_boundary_valid = bool(
            hinge_ids_by_part[part] and not hinge_boundary_mismatches
        )
        valid = bool(
            moving
            and connected
            and single_projection
            and hinge_projection_boundary_valid
        )
        rows.append(
            {
                "part": part,
                "moving_face_count": len(moving),
                "support_face_count": len(support_by_part[part]),
                "corridor_face_count": len(corridor),
                "component_count": len(components),
                "component_sizes": sorted((len(component) for component in components), reverse=True),
                "connected": connected,
                "single_projection": single_projection,
                "mixed_projection_face_count": len(mixed_projection_faces),
                "mixed_projection_faces_sample": mixed_projection_faces[:12],
                "moving_owner_mismatch_count": len(moving_mismatch_faces),
                "moving_owner_mismatch_sample": moving_mismatch_faces[:12],
                "support_owner_mismatch_count": len(support_mismatch_faces),
                "support_owner_mismatch_sample": support_mismatch_faces[:12],
                "hinge_edge_count": len(hinge_ids_by_part[part]),
                "hinge_projection_boundary_edge_count": hinge_boundary_edge_count,
                "hinge_projection_boundary_mismatch_count": len(hinge_boundary_mismatches),
                "hinge_projection_boundary_mismatch_sample": hinge_boundary_mismatches[:12],
                "hinge_projection_boundary_valid": hinge_projection_boundary_valid,
                "valid": valid,
                "reasons": [
                    reason
                    for reason, failed in (
                        ("missing_moving_faces", not moving),
                        ("corridor_disconnected", not connected),
                        ("multiple_tree_edge_projections", not single_projection),
                        ("support_projection_mismatch", bool(support_mismatch_faces)),
                        ("hinge_not_projection_boundary", not hinge_projection_boundary_valid),
                    )
                    if failed
                ],
            }
        )
    return {
        "status": "measured",
        "face_owner_source": owner_source,
        "facet_owner_map": {
            str(face_id): owner_record
            for face_id, owner_record in sorted(face_owners.items())
        },
        "facet_owner_counts": dict(Counter(face_owners.values())),
        "facet_owner_kind_counts": dict(
            Counter(_projection_owner_kind(owner) for owner in face_owners.values())
        ),
        "flaps": rows,
        "summary": {
            "face_count": len(faces),
            "owned_face_count": sum(
                1
                for owner in face_owners.values()
                if _projection_owner_kind(owner) in {"flap", "river"}
            ),
            "other_face_count": sum(
                1 for owner in face_owners.values() if _projection_owner_kind(owner) == "other"
            ),
            "mixed_projection_face_count": sum(
                1 for owner in face_owners.values() if _projection_owner_kind(owner) == "mixed"
            ),
            "all_facets_unambiguously_owned": all(
                _projection_owner_kind(owner) in {"flap", "river"}
                for owner in face_owners.values()
            ),
            "flap_count": len(rows),
            "valid_flap_count": sum(1 for row in rows if row["valid"]),
            "connected_flap_count": sum(1 for row in rows if row["connected"]),
            "single_projection_flap_count": sum(1 for row in rows if row["single_projection"]),
            "hinge_projection_boundary_flap_count": sum(
                1 for row in rows if row["hinge_projection_boundary_valid"]
            ),
            "all_valid": bool(rows) and all(row["valid"] for row in rows),
        },
    }

def constant_depth_hinge_report(
    payload: dict[str, Any],
    *,
    transforms: dict[int, Affine2D],
    tol: float = 1e-6,
) -> dict[str, Any]:
    faces = payload.get("faces_vertices", [])
    edges = payload.get("edges_vertices", [])
    vertices = payload.get("vertices_coords", [])
    assignments = payload.get("edges_assignment", [])
    if not isinstance(faces, list) or not isinstance(edges, list) or not isinstance(vertices, list):
        return _empty_depth_report("missing_face_topology")
    specs = _semantic_flap_specs(payload)
    if not specs:
        return _empty_depth_report("missing_semantic_flap_map")

    edge_faces = _edge_faces_by_id(payload)
    vertex_faces = _vertex_faces(faces)
    axis = _folded_depth_axis(payload, specs, transforms, vertex_faces, tol=tol)
    rows: list[dict[str, Any]] = []
    for index, spec in enumerate(specs):
        part = _spec_part(spec, index)
        hinge_ids = _int_ids(spec.get("hinge_edge_ids"), len(edges))
        if not hinge_ids:
            rows.append(_unresolved_hinge_row(part, "missing_hinge_edges"))
            continue
        if axis["vector"] is None:
            rows.append(_unresolved_hinge_row(part, str(axis["reason"]), hinge_edge_count=len(hinge_ids)))
            continue

        hinge_vertices = {
            int(vertex_id)
            for edge_id in hinge_ids
            for vertex_id in edges[int(edge_id)]
            if isinstance(vertex_id, int)
        }
        edge_components = _edge_components(hinge_ids, edges)
        mapped_points: dict[int, tuple[float, float]] = {}
        placement_spreads: list[float] = []
        missing_vertices: list[int] = []
        for vertex_id in sorted(hinge_vertices):
            mapped = _mapped_vertex(
                int(vertex_id),
                vertices=vertices,
                vertex_faces=vertex_faces,
                transforms=transforms,
            )
            if mapped["point"] is None:
                missing_vertices.append(int(vertex_id))
                continue
            mapped_points[int(vertex_id)] = mapped["point"]
            placement_spreads.append(float(mapped["spread"]))
        axis_vector = np.asarray(axis["vector"], dtype=np.float64)
        depth_values = [
            float(np.dot(np.asarray(point, dtype=np.float64), axis_vector))
            for point in mapped_points.values()
        ]
        depth_spread = max(depth_values) - min(depth_values) if depth_values else None
        max_placement_spread = max(placement_spreads, default=float("inf"))
        physical_ids = [edge_id for edge_id in hinge_ids if len(edge_faces.get(int(edge_id), set())) == 2]
        assignment_by_edge = {
            int(edge_id): (
                str(assignments[edge_id])
                if isinstance(assignments, list) and edge_id < len(assignments)
                else "U"
            )
            for edge_id in hinge_ids
        }
        expected_folded_ids = {
            edge_id for edge_id, assignment in assignment_by_edge.items() if assignment in {"M", "V"}
        }
        expected_unfolded_ids = {
            edge_id for edge_id, assignment in assignment_by_edge.items() if assignment == "F"
        }
        unknown_assignment_ids = sorted(
            edge_id
            for edge_id, assignment in assignment_by_edge.items()
            if assignment not in {"F", "M", "V"}
        )
        discontinuous_ids: list[int] = []
        unresolved_gradient_ids: list[int] = []
        gradient_jumps: list[float] = []
        for edge_id in sorted(hinge_ids):
            adjacent = sorted(edge_faces.get(int(edge_id), set()))
            if len(adjacent) != 2 or any(face_id not in transforms for face_id in adjacent):
                unresolved_gradient_ids.append(int(edge_id))
                continue
            left_gradient = _depth_gradient(transforms[adjacent[0]], axis_vector)
            right_gradient = _depth_gradient(transforms[adjacent[1]], axis_vector)
            jump = float(np.linalg.norm(left_gradient - right_gradient))
            gradient_jumps.append(jump)
            if jump > float(tol):
                discontinuous_ids.append(int(edge_id))
        chain_connected = len(edge_components) == 1
        all_physical = len(physical_ids) == len(hinge_ids)
        placement_consistent = not missing_vertices and max_placement_spread <= float(tol)
        constant_depth = depth_spread is not None and float(depth_spread) <= float(tol)
        gradient_discontinuous = (
            not unresolved_gradient_ids
            and len(discontinuous_ids) == len(hinge_ids)
        )
        discontinuous_set = set(discontinuous_ids)
        fold_state_mismatch_ids = sorted(
            (expected_folded_ids - discontinuous_set)
            | (expected_unfolded_ids & discontinuous_set)
        )
        fold_state_consistent = bool(
            not unresolved_gradient_ids
            and not unknown_assignment_ids
            and not fold_state_mismatch_ids
        )
        if expected_folded_ids and expected_unfolded_ids:
            fold_state = "mixed"
        elif expected_folded_ids:
            fold_state = "folded"
        elif expected_unfolded_ids:
            fold_state = "unfolded"
        else:
            fold_state = "unresolved"
        depth_valid = bool(
            chain_connected
            and all_physical
            and placement_consistent
            and constant_depth
            and fold_state_consistent
        )
        rows.append(
            {
                "part": part,
                "status": "valid" if depth_valid else "invalid",
                "depth_valid": depth_valid,
                "hinge_edge_count": len(hinge_ids),
                "hinge_edge_ids": sorted(int(edge_id) for edge_id in hinge_ids),
                "hinge_assignment_counts": dict(
                    Counter(assignment_by_edge.values())
                ),
                "chain_component_count": len(edge_components),
                "chain_connected": chain_connected,
                "physical_edge_count": len(physical_ids),
                "all_edges_physical": all_physical,
                "mapped_vertex_count": len(mapped_points),
                "missing_vertex_count": len(missing_vertices),
                "max_mapped_vertex_spread": (
                    max_placement_spread if math.isfinite(max_placement_spread) else None
                ),
                "placement_consistent": placement_consistent,
                "depth_spread": depth_spread,
                "constant_depth": constant_depth,
                "gradient_jump_min": min(gradient_jumps) if gradient_jumps else None,
                "gradient_jump_max": max(gradient_jumps) if gradient_jumps else None,
                "gradient_discontinuous_edge_count": len(discontinuous_ids),
                "gradient_unresolved_edge_count": len(unresolved_gradient_ids),
                "gradient_discontinuous_across_chain": gradient_discontinuous,
                "gradient_continuous_across_chain": bool(
                    not unresolved_gradient_ids and not discontinuous_ids
                ),
                "fold_state": fold_state,
                "expected_folded_edge_count": len(expected_folded_ids),
                "expected_unfolded_edge_count": len(expected_unfolded_ids),
                "unknown_assignment_edge_count": len(unknown_assignment_ids),
                "fold_state_mismatch_edge_count": len(fold_state_mismatch_ids),
                "fold_state_mismatch_edge_ids_sample": fold_state_mismatch_ids[:12],
                "fold_state_consistent": fold_state_consistent,
                "reasons": [
                    reason
                    for reason, failed in (
                        ("hinge_chain_disconnected", not chain_connected),
                        ("hinge_edge_not_physical", not all_physical),
                        ("folded_hinge_placement_inconsistent", not placement_consistent),
                        ("hinge_not_constant_depth", not constant_depth),
                        (
                            "hinge_fold_state_unresolved",
                            bool(unresolved_gradient_ids or unknown_assignment_ids),
                        ),
                        ("hinge_fold_state_mismatch", bool(fold_state_mismatch_ids)),
                    )
                    if failed
                ],
            }
        )
    return {
        "status": "measured" if axis["vector"] is not None else "unresolved",
        "axis": axis,
        "hinges": rows,
        "summary": {
            "hinge_count": len(rows),
            "valid_hinge_count": sum(1 for row in rows if row.get("depth_valid") is True),
            "invalid_hinge_count": sum(1 for row in rows if row.get("depth_valid") is False),
            "unresolved_hinge_count": sum(1 for row in rows if row.get("depth_valid") is None),
            "all_valid": bool(rows) and all(row.get("depth_valid") is True for row in rows),
        },
    }

def cycle_three_invariant_attribution(
    cycle: dict[str, Any],
    report: dict[str, Any],
) -> dict[str, Any]:
    ownership = summarize_cycle_ownership(cycle)
    involved_parts = sorted(
        {
            part
            for owner in [*ownership["member_owners"], *ownership["mediator_owners"]]
            for part in _flap_parts_from_owner(owner)
        }
    )
    projection_by_part = {
        str(row["part"]): row
        for row in report.get("projection", {}).get("flaps", [])
        if isinstance(row, dict) and row.get("part") is not None
    }
    depth_by_part = {
        str(row["part"]): row
        for row in report.get("depth", {}).get("hinges", [])
        if isinstance(row, dict) and row.get("part") is not None
    }
    missing_projection = [part for part in involved_parts if part not in projection_by_part]
    invalid_projection = [
        part for part in involved_parts if part in projection_by_part and not projection_by_part[part].get("valid")
    ]
    if ownership["includes_or_mediated_by_other"]:
        projection_status = "invalid_other_owned"
    elif missing_projection:
        projection_status = "unresolved"
    elif invalid_projection:
        projection_status = "invalid_corridor"
    else:
        projection_status = "valid"

    missing_depth = [part for part in involved_parts if part not in depth_by_part]
    invalid_depth = [
        part for part in involved_parts if part in depth_by_part and depth_by_part[part].get("depth_valid") is False
    ]
    unresolved_depth = [
        part for part in involved_parts if part in depth_by_part and depth_by_part[part].get("depth_valid") is None
    ]
    if not involved_parts:
        depth_status = "not_applicable"
    elif invalid_depth:
        depth_status = "invalid"
    elif missing_depth or unresolved_depth:
        depth_status = "unresolved"
    else:
        depth_status = "valid"

    violations = ["ordering"]
    if projection_status.startswith("invalid"):
        violations.insert(0, "projection")
    if depth_status == "invalid":
        violations.insert(1 if "projection" in violations else 0, "depth")
    if ownership["includes_or_mediated_by_other"]:
        hypothesis = "H-OWNERSHIP"
    elif projection_status == "invalid_corridor":
        hypothesis = "H-PROJECTION"
    elif depth_status == "invalid":
        hypothesis = "H-DEPTH"
    elif projection_status == "valid" and depth_status == "valid":
        hypothesis = "H-MOLECULE"
    else:
        hypothesis = "INCONCLUSIVE"
    return {
        "member_owners": list(ownership["member_owners"]),
        "mediator_owners": list(ownership["mediator_owners"]),
        "member_kind_counts": dict(ownership["member_kind_counts"]),
        "mediator_kind_counts": dict(ownership["mediator_kind_counts"]),
        "mediator_trace_source": ownership["mediator_trace_source"],
        "owned_only_members_and_mediators": bool(ownership["owned_only_members_and_mediators"]),
        "involved_flap_parts": involved_parts,
        "projection_status": projection_status,
        "projection_missing_parts": missing_projection,
        "projection_invalid_parts": invalid_projection,
        "depth_status": depth_status,
        "depth_missing_parts": missing_depth,
        "depth_invalid_parts": invalid_depth,
        "depth_unresolved_parts": unresolved_depth,
        "ordering_status": "invalid_face_transform_cycle",
        "violated_invariants": violations,
        "hypothesis_signal": hypothesis,
        "projection_rows": {
            part: _projection_row_summary(projection_by_part[part])
            for part in involved_parts
            if part in projection_by_part
        },
        "depth_rows": {
            part: _depth_row_summary(depth_by_part[part])
            for part in involved_parts
            if part in depth_by_part
        },
    }

def annotate_cycles_with_three_invariants(
    conflicts: list[dict[str, Any]],
    report: dict[str, Any],
) -> None:
    for conflict in conflicts:
        if not isinstance(conflict, dict):
            continue
        cycle = conflict.get("cycle")
        if isinstance(cycle, dict):
            cycle["three_invariant_attribution"] = cycle_three_invariant_attribution(cycle, report)

def _first_path_face_transforms(payload: dict[str, Any]) -> dict[int, Affine2D]:
    from boxpleat.flatfold import (
        _compose_affine,
        _face_adjacency,
        _identity_affine,
        _reflection_affine,
    )

    faces = payload.get("faces_vertices", [])
    if not isinstance(faces, list):
        return {}
    graph = _face_adjacency(payload)
    transforms: dict[int, Affine2D] = {}
    for root in range(len(faces)):
        if root in transforms:
            continue
        transforms[root] = _identity_affine()
        queue: deque[int] = deque([root])
        while queue:
            face_id = queue.popleft()
            current = transforms[face_id]
            for constraint in graph.get("by_face", {}).get(face_id, []):
                other = int(constraint["right"] if constraint["left"] == face_id else constraint["left"])
                if other in transforms:
                    continue
                relation = (
                    _identity_affine()
                    if str(constraint.get("assignment")) == "F"
                    else _reflection_affine(constraint["edge"][0], constraint["edge"][1])
                )
                transforms[other] = _compose_affine(current, relation)
                queue.append(other)
    return transforms

def _folded_depth_axis(
    payload: dict[str, Any],
    specs: list[dict[str, Any]],
    transforms: dict[int, Affine2D],
    vertex_faces: dict[int, set[int]],
    *,
    tol: float,
) -> dict[str, Any]:
    vertices = payload.get("vertices_coords", [])
    metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
    if "three_invariant_depth_axis" in metadata:
        raw_axis = metadata.get("three_invariant_depth_axis")
        if not isinstance(raw_axis, (list, tuple)) or len(raw_axis) < 2:
            return {
                "vector": None,
                "reason": "invalid_explicit_three_invariant_depth_axis",
                "source": "explicit_metadata",
                "tip_count": 0,
            }
        vector = np.asarray([float(raw_axis[0]), float(raw_axis[1])], dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if not np.all(np.isfinite(vector)) or norm <= float(tol):
            return {
                "vector": None,
                "reason": "invalid_explicit_three_invariant_depth_axis",
                "source": "explicit_metadata",
                "tip_count": 0,
            }
        vector = vector / norm
        return {
            "vector": [float(vector[0]), float(vector[1])],
            "reason": None,
            "source": "explicit_three_invariant_depth_axis",
            "tip_count": 0,
        }
    points: list[tuple[float, float]] = []
    tip_spreads: list[float] = []
    for spec in specs:
        raw_tip = spec.get("tip_vertex_id", spec.get("vertex_id"))
        if not isinstance(raw_tip, int):
            continue
        mapped = _mapped_vertex(
            int(raw_tip),
            vertices=vertices,
            vertex_faces=vertex_faces,
            transforms=transforms,
        )
        if mapped["point"] is not None:
            points.append(mapped["point"])
            tip_spreads.append(float(mapped["spread"]))
    if len(points) >= 2:
        array = np.asarray(points, dtype=np.float64)
        centered = array - np.mean(array, axis=0)
        _u, singular, vh = np.linalg.svd(centered, full_matrices=False)
        if len(singular) and float(singular[0]) > float(tol):
            vector = np.asarray(vh[0], dtype=np.float64)
            norm = float(np.linalg.norm(vector))
            if norm > float(tol):
                vector = vector / norm
                projections = centered @ vector
                return {
                    "vector": [float(vector[0]), float(vector[1])],
                    "reason": None,
                    "tip_count": len(points),
                    "tip_axis_span": float(np.max(projections) - np.min(projections)),
                    "max_tip_mapping_spread": max(tip_spreads, default=0.0),
                    "source": "principal_axis_of_folded_semantic_tips",
                }

    hinge_axis = _axis_perpendicular_to_folded_hinges(
        payload,
        specs,
        transforms,
        vertex_faces,
        tol=tol,
    )
    if hinge_axis["vector"] is not None:
        hinge_axis["tip_count"] = len(points)
        hinge_axis["max_tip_mapping_spread"] = max(tip_spreads, default=0.0)
        return hinge_axis
    return {
        "vector": None,
        "reason": hinge_axis.get("reason") or (
            "folded_tip_axis_degenerate" if points else "insufficient_folded_tip_points"
        ),
        "tip_count": len(points),
        "hinge_direction_count": hinge_axis.get("hinge_direction_count", 0),
    }

def _axis_perpendicular_to_folded_hinges(
    payload: dict[str, Any],
    specs: list[dict[str, Any]],
    transforms: dict[int, Affine2D],
    vertex_faces: dict[int, set[int]],
    *,
    tol: float,
) -> dict[str, Any]:
    vertices = payload.get("vertices_coords", [])
    edges = payload.get("edges_vertices", [])
    directions: list[np.ndarray] = []
    for spec in specs:
        hinge_ids = _int_ids(spec.get("hinge_edge_ids"), len(edges))
        hinge_vertices = {
            int(vertex_id)
            for edge_id in hinge_ids
            for vertex_id in edges[int(edge_id)]
            if isinstance(vertex_id, int)
        }
        points = [
            mapped["point"]
            for vertex_id in sorted(hinge_vertices)
            for mapped in [
                _mapped_vertex(
                    vertex_id,
                    vertices=vertices,
                    vertex_faces=vertex_faces,
                    transforms=transforms,
                )
            ]
            if mapped["point"] is not None
        ]
        if len(points) < 2:
            continue
        array = np.asarray(points, dtype=np.float64)
        centered = array - np.mean(array, axis=0)
        _u, singular, vh = np.linalg.svd(centered, full_matrices=False)
        if not len(singular) or float(singular[0]) <= float(tol):
            continue
        direction = np.asarray(vh[0], dtype=np.float64)
        norm = float(np.linalg.norm(direction))
        if norm > float(tol):
            directions.append(direction / norm)
    if not directions:
        return {
            "vector": None,
            "reason": "folded_hinge_direction_unresolved",
            "hinge_direction_count": 0,
        }
    scatter = sum((np.outer(direction, direction) for direction in directions), np.zeros((2, 2)))
    _values, vectors = np.linalg.eigh(scatter)
    elevation = np.asarray(vectors[:, -1], dtype=np.float64)
    elevation = elevation / max(float(np.linalg.norm(elevation)), float(tol))
    depth = np.asarray([-elevation[1], elevation[0]], dtype=np.float64)
    angular_residuals = [
        math.degrees(math.acos(max(-1.0, min(1.0, abs(float(np.dot(direction, elevation)))))))
        for direction in directions
    ]
    return {
        "vector": [float(depth[0]), float(depth[1])],
        "reason": None,
        "source": "perpendicular_to_common_folded_hinge_direction",
        "hinge_direction_count": len(directions),
        "max_hinge_parallel_residual_deg": max(angular_residuals, default=0.0),
    }

def _mapped_vertex(
    vertex_id: int,
    *,
    vertices: list[Any],
    vertex_faces: dict[int, set[int]],
    transforms: dict[int, Affine2D],
) -> dict[str, Any]:
    if not 0 <= int(vertex_id) < len(vertices):
        return {"point": None, "spread": None}
    raw = vertices[int(vertex_id)]
    if not isinstance(raw, (list, tuple)) or len(raw) < 2:
        return {"point": None, "spread": None}
    source = (float(raw[0]), float(raw[1]))
    candidates = [
        _apply_affine(transforms[face_id], source)
        for face_id in sorted(vertex_faces.get(int(vertex_id), set()))
        if face_id in transforms
    ]
    if not candidates:
        return {"point": None, "spread": None}
    array = np.asarray(candidates, dtype=np.float64)
    mean = np.mean(array, axis=0)
    spread = max((float(np.linalg.norm(point - mean)) for point in array), default=0.0)
    return {"point": (float(mean[0]), float(mean[1])), "spread": spread}

def _depth_gradient(transform: Affine2D, axis: np.ndarray) -> np.ndarray:
    a, b, c, d, _tx, _ty = transform
    return np.asarray(
        [axis[0] * a + axis[1] * c, axis[0] * b + axis[1] * d],
        dtype=np.float64,
    )

def _apply_affine(transform: Affine2D, point: tuple[float, float]) -> tuple[float, float]:
    a, b, c, d, tx, ty = transform
    x, y = point
    return a * x + b * y + tx, c * x + d * y + ty

def _semantic_flap_specs(payload: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
    raw = metadata.get("semantic_flap_map")
    if not isinstance(raw, list):
        raw = metadata.get("semantic_leaf_map")
    return [dict(item) for item in raw or [] if isinstance(item, dict)]

def _spec_part(spec: dict[str, Any], index: int) -> str:
    return str(spec.get("part") or spec.get("name") or f"flap_{index}")

def _int_ids(raw: Any, upper_bound: int) -> set[int]:
    if isinstance(raw, int):
        raw = [raw]
    if not isinstance(raw, (list, tuple, set)):
        return set()
    return {
        int(value)
        for value in raw
        if isinstance(value, int) and 0 <= int(value) < int(upper_bound)
    }

def _edge_faces_by_id(payload: dict[str, Any]) -> dict[int, set[int]]:
    edges = payload.get("edges_vertices", [])
    faces = payload.get("faces_vertices", [])
    edge_lookup = {
        tuple(sorted((int(edge[0]), int(edge[1])))): int(edge_id)
        for edge_id, edge in enumerate(edges)
        if isinstance(edge, list) and len(edge) == 2
    }
    result: dict[int, set[int]] = defaultdict(set)
    for face_id, face in enumerate(faces):
        if not isinstance(face, list):
            continue
        for left, right in zip(face, face[1:] + face[:1], strict=False):
            edge_id = edge_lookup.get(tuple(sorted((int(left), int(right)))))
            if edge_id is not None:
                result[int(edge_id)].add(int(face_id))
    return result

def _face_adjacency_excluding_edges(
    payload: dict[str, Any],
    blocked_edge_ids: set[int],
) -> dict[int, set[int]]:
    edge_faces_by_id = _edge_faces_by_id(payload)
    result: dict[int, set[int]] = defaultdict(set)
    for edge_id, adjacent_set in edge_faces_by_id.items():
        if int(edge_id) in blocked_edge_ids:
            continue
        adjacent = sorted(adjacent_set)
        if len(adjacent) == 2:
            left, right = adjacent
            result[left].add(right)
            result[right].add(left)
    return result

def _vertex_faces(faces: list[Any]) -> dict[int, set[int]]:
    result: dict[int, set[int]] = defaultdict(set)
    for face_id, face in enumerate(faces):
        if isinstance(face, list):
            for vertex_id in face:
                if isinstance(vertex_id, int):
                    result[int(vertex_id)].add(int(face_id))
    return result

def _face_components(corridor: set[int], adjacency: dict[int, set[int]]) -> list[set[int]]:
    remaining = set(corridor)
    result: list[set[int]] = []
    while remaining:
        root = min(remaining)
        component = {root}
        queue = deque([root])
        remaining.remove(root)
        while queue:
            face_id = queue.popleft()
            for neighbor in adjacency.get(face_id, set()):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        result.append(component)
    return result

def _edge_components(edge_ids: set[int], edges: list[Any]) -> list[set[int]]:
    by_vertex: dict[int, set[int]] = defaultdict(set)
    for edge_id in edge_ids:
        edge = edges[int(edge_id)]
        for vertex_id in edge:
            by_vertex[int(vertex_id)].add(int(edge_id))
    remaining = set(edge_ids)
    result: list[set[int]] = []
    while remaining:
        root = min(remaining)
        component = {root}
        queue = deque([root])
        remaining.remove(root)
        while queue:
            edge_id = queue.popleft()
            for vertex_id in edges[int(edge_id)]:
                for neighbor in by_vertex[int(vertex_id)]:
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        component.add(neighbor)
                        queue.append(neighbor)
        result.append(component)
    return result

def _explicit_face_owners(payload: dict[str, Any], *, face_count: int) -> dict[int, str]:
    metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
    raw = metadata.get("semantic_face_owners") or metadata.get("face_owners")
    if isinstance(raw, list):
        return {int(index): str(owner) for index, owner in enumerate(raw[:face_count]) if owner is not None}
    if isinstance(raw, dict):
        result: dict[int, str] = {}
        for face_id, owner in raw.items():
            try:
                index = int(face_id)
            except (TypeError, ValueError):
                continue
            if 0 <= index < int(face_count):
                result[index] = str(owner)
        return result
    return {}

def _projection_face_owners(
    payload: dict[str, Any],
    *,
    specs: list[dict[str, Any]],
    moving_by_part: dict[str, set[int]],
    edge_faces: dict[int, set[int]],
    face_count: int,
) -> tuple[dict[int, str], str]:
    explicit = _explicit_face_owners(payload, face_count=face_count)
    if explicit:
        return (
            {
                face_id: _normalize_projection_owner(
                    explicit.get(face_id, "other"),
                    known_parts=set(moving_by_part),
                )
                for face_id in range(int(face_count))
            },
            "explicit_semantic_face_owners",
        )

    edge_count = len(payload.get("edges_vertices", [])) if isinstance(payload.get("edges_vertices"), list) else 0
    blocked_hinges = {
        edge_id
        for spec in specs
        for edge_id in _int_ids(spec.get("hinge_edge_ids"), edge_count)
    }
    adjacency: dict[int, set[int]] = defaultdict(set)
    for edge_id, adjacent in edge_faces.items():
        if int(edge_id) in blocked_hinges or len(adjacent) != 2:
            continue
        left, right = sorted(adjacent)
        adjacency[int(left)].add(int(right))
        adjacency[int(right)].add(int(left))

    metadata = payload.get("metadata", {}) if isinstance(payload.get("metadata"), dict) else {}
    river_faces = _int_ids(metadata.get("river_face_ids"), face_count)
    owners: dict[int, str] = {}
    for component in _face_components(set(range(int(face_count))), adjacency):
        flap_parts = sorted(
            part
            for part, moving in moving_by_part.items()
            if component.intersection(moving)
        )
        has_river = bool(component.intersection(river_faces))
        atoms = [
            *(f"{part}:projection" for part in flap_parts),
            *(["river_0"] if has_river else []),
        ]
        owner = "+".join(atoms) if atoms else "other"
        for face_id in component:
            owners[int(face_id)] = owner
    return owners, "hinge_separated_components_seeded_by_moving_faces"

def _normalize_projection_owner(raw_owner: Any, *, known_parts: set[str]) -> str:
    normalized: list[str] = []
    for atom in owner_atoms(raw_owner):
        text = str(atom)
        normalized.append(f"{text}:projection" if text in known_parts else text)
    return "+".join(normalized) if normalized else "other"

def _face_has_exact_flap_projection(raw_owner: Any, part: str) -> bool:
    atoms = owner_atoms(raw_owner)
    return (
        _flap_parts_from_owner(raw_owner) == {str(part)}
        and all(owner_atom_kind(atom) == "flap" for atom in atoms)
    )

def _projection_owner_kind(raw_owner: Any) -> str:
    atoms = owner_atoms(raw_owner)
    kinds = {owner_atom_kind(atom) for atom in atoms}
    parts = _flap_parts_from_owner(raw_owner)
    if "other" in kinds:
        return "other"
    if len(parts) > 1 or len(kinds) > 1:
        return "mixed"
    if kinds == {"flap"}:
        return "flap"
    if kinds == {"river"}:
        return "river"
    return "other"

def _flap_parts_from_owner(raw_owner: Any) -> set[str]:
    result: set[str] = set()
    for atom in owner_atoms(raw_owner):
        if owner_atom_kind(atom) != "flap":
            continue
        result.add(str(atom).split(":", 1)[0])
    return result

def _projection_row_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "valid": bool(row.get("valid")),
        "connected": bool(row.get("connected")),
        "single_projection": bool(row.get("single_projection")),
        "support_owner_mismatch_count": int(row.get("support_owner_mismatch_count") or 0),
        "hinge_projection_boundary_valid": bool(row.get("hinge_projection_boundary_valid")),
        "hinge_projection_boundary_mismatch_count": int(
            row.get("hinge_projection_boundary_mismatch_count") or 0
        ),
        "component_count": int(row.get("component_count") or 0),
        "reasons": list(row.get("reasons") or []),
    }

def _depth_row_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": row.get("status"),
        "depth_valid": row.get("depth_valid"),
        "chain_connected": row.get("chain_connected"),
        "all_edges_physical": row.get("all_edges_physical"),
        "constant_depth": row.get("constant_depth"),
        "gradient_discontinuous_across_chain": row.get("gradient_discontinuous_across_chain"),
        "fold_state": row.get("fold_state"),
        "fold_state_consistent": row.get("fold_state_consistent"),
        "depth_spread": row.get("depth_spread"),
        "reasons": list(row.get("reasons") or []),
    }

def _unresolved_hinge_row(part: str, reason: str, *, hinge_edge_count: int = 0) -> dict[str, Any]:
    return {
        "part": part,
        "status": "unresolved",
        "depth_valid": None,
        "hinge_edge_count": int(hinge_edge_count),
        "reasons": [reason],
    }

def _empty_projection_report(reason: str) -> dict[str, Any]:
    return {
        "status": "unresolved",
        "reason": reason,
        "flaps": [],
        "summary": {
            "flap_count": 0,
            "valid_flap_count": 0,
            "connected_flap_count": 0,
            "single_projection_flap_count": 0,
            "hinge_projection_boundary_flap_count": 0,
            "all_valid": False,
        },
    }

def _empty_depth_report(reason: str) -> dict[str, Any]:
    return {
        "status": "unresolved",
        "reason": reason,
        "axis": {"vector": None, "reason": reason},
        "hinges": [],
        "summary": {
            "hinge_count": 0,
            "valid_hinge_count": 0,
            "invalid_hinge_count": 0,
            "unresolved_hinge_count": 0,
            "all_valid": False,
        },
    }

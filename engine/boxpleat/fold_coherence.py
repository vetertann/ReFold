from __future__ import annotations

from collections import defaultdict

from typing import Any

ACTIVE_ASSIGNMENTS = {"M", "V"}

def active_mv_face_coherence(payload: dict[str, Any]) -> dict[str, Any]:
    """Count active creases that are not shared by exactly two exported faces."""

    vertices = payload.get("vertices_coords", [])
    edges = payload.get("edges_vertices", [])
    assignments = payload.get("edges_assignment", [])
    faces = payload.get("faces_vertices", [])
    if not all(isinstance(value, list) for value in (vertices, edges, assignments, faces)):
        return {
            "valid": False,
            "reason": "invalid_fold_schema",
            "active_mv_edge_count": 0,
            "invalid_active_mv_edge_count": 0,
            "invalid_edges": [],
        }

    face_incidence: dict[tuple[int, int], set[int]] = defaultdict(set)
    for face_id, face in enumerate(faces):
        if not isinstance(face, list) or len(face) < 3:
            continue
        face_vertices = [int(vertex) for vertex in face if isinstance(vertex, int)]
        for left, right in zip(face_vertices, face_vertices[1:] + face_vertices[:1], strict=False):
            face_incidence[tuple(sorted((left, right)))].add(int(face_id))

    active_count = 0
    invalid: list[dict[str, Any]] = []
    for edge_id, edge in enumerate(edges):
        assignment = str(assignments[edge_id] if edge_id < len(assignments) else "U").upper()
        if assignment not in ACTIVE_ASSIGNMENTS:
            continue
        active_count += 1
        if not (
            isinstance(edge, list)
            and len(edge) == 2
            and all(isinstance(vertex, int) and 0 <= vertex < len(vertices) for vertex in edge)
        ):
            invalid.append(
                {
                    "edge_id": int(edge_id),
                    "edge": edge,
                    "assignment": assignment,
                    "incident_face_count": 0,
                    "incident_faces": [],
                    "reason": "invalid_edge_reference",
                }
            )
            continue
        key = tuple(sorted((int(edge[0]), int(edge[1]))))
        incident = sorted(face_incidence.get(key, set()))
        if len(incident) != 2:
            invalid.append(
                {
                    "edge_id": int(edge_id),
                    "edge": list(key),
                    "assignment": assignment,
                    "incident_face_count": len(incident),
                    "incident_faces": incident,
                    "reason": "active_mv_not_shared_by_two_faces",
                }
            )

    return {
        "valid": not invalid,
        "reason": None if not invalid else "invalid_active_mv_face_incidence",
        "vertex_count": len(vertices),
        "edge_count": len(edges),
        "face_count": len(faces),
        "active_mv_edge_count": active_count,
        "invalid_active_mv_edge_count": len(invalid),
        "invalid_edges": invalid,
    }

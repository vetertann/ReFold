from __future__ import annotations

from typing import Any

FORBIDDEN_GEOMETRY_KEYS = {
    "vertex",
    "vertices",
    "vertices_coords",
    "edge",
    "edges",
    "edges_vertices",
    "edges_assignment",
    "coordinate",
    "coordinates",
    "coords",
    "line",
    "lines",
    "crease",
    "creases",
    "assignment",
    "assignments",
    "fold_angle",
    "fold_angles",
    "foldangle",
    "foldangles",
    "fold_angle_degrees",
    "pattern",
    "pattern_fold",
    "fold",
}

def contains_forbidden_geometry(value: Any) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).replace("-", "_").lower()
            if normalized in FORBIDDEN_GEOMETRY_KEYS:
                return True
            if contains_forbidden_geometry(child):
                return True
    elif isinstance(value, list):
        return any(contains_forbidden_geometry(item) for item in value)
    return False

from __future__ import annotations

import math

import re

from typing import Any

from boxpleat.llm_client import LLMJsonSchema, validate_json_schema

from boxpleat.llm_shaping import contains_forbidden_geometry

SEMANTIC_TREE_SCHEMA = LLMJsonSchema(
    required_keys={"name", "category", "root", "children"},
    allowed_keys={"name", "category", "root", "children", "complexity", "color_top", "color_bottom"},
)

SEGMENT_REQUIRED_KEYS = {"name", "start", "end", "length", "azimuth_angle", "elevation_angle"}

SEGMENT_ALLOWED_KEYS = {*SEGMENT_REQUIRED_KEYS, "children", "width", "shaping_flap"}

SEMANTIC_GEOMETRY_KEYS = {
    "x",
    "y",
    "z",
    "xy",
    "xyz",
    "point",
    "points",
    "position",
    "positions",
    "node",
    "nodes",
    "face",
    "faces",
    "vertex_id",
    "vertex_ids",
    "edge_id",
    "edge_ids",
    "fold_percent",
    "fold_percentage",
    "folded_position",
    "unfolded_position",
}

MAX_SEMANTIC_SEGMENTS = 64

def validate_semantic_tree(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    if contains_forbidden_geometry(data) or _contains_forbidden_semantic_geometry(data):
        return None
    if not validate_json_schema(data, SEMANTIC_TREE_SCHEMA):
        return None

    name = _clean_text(data.get("name"))
    category = _clean_text(data.get("category"))
    root = _clean_text(data.get("root"))
    if not name or not category or not root:
        return None

    counter = {"count": 0}
    children = _normalize_segments(data.get("children"), counter=counter)
    if not children:
        return None
    segments = _flatten_segments(children)
    degree: dict[str, int] = {}
    for segment in segments:
        for endpoint in (segment["start"], segment["end"]):
            degree[endpoint] = degree.get(endpoint, 0) + 1
    if any(segment.get("shaping_flap") is True and
           all(degree[segment[endpoint]] != 1 for endpoint in ("start", "end"))
           for segment in segments):
        return None
    normalized = {"name": name, "category": category, "root": root, "children": children}
    complexity = _finite_float(data.get("complexity"), minimum=0.0, maximum=10.0) if "complexity" in data else None
    if "complexity" in data and complexity is None:
        return None
    if complexity is not None:
        normalized["complexity"] = complexity
    for key in ("color_top", "color_bottom"):
        if key not in data:
            continue
        color = _normalize_rgb(data.get(key))
        if color is None:
            return None
        normalized[key] = color
    return normalized

def _normalize_segments(value: Any, *, counter: dict[str, int]) -> list[dict[str, Any]] | None:
    if not isinstance(value, list) or not value:
        return None
    normalized: list[dict[str, Any]] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        keys = set(item)
        if not SEGMENT_REQUIRED_KEYS.issubset(keys):
            return None
        if not keys.issubset(SEGMENT_ALLOWED_KEYS):
            return None
        counter["count"] += 1
        if counter["count"] > MAX_SEMANTIC_SEGMENTS:
            return None
        name = _clean_text(item.get("name"))
        start = _clean_text(item.get("start"))
        end = _clean_text(item.get("end"))
        if not name or not start or not end or _node_id(start) == _node_id(end):
            return None
        length = _finite_float(item.get("length"), minimum=1e-6, maximum=100.0)
        azimuth = _finite_float(item.get("azimuth_angle"), minimum=-360.0, maximum=360.0)
        elevation = _finite_float(item.get("elevation_angle"), minimum=-180.0, maximum=180.0)
        if length is None or azimuth is None or elevation is None:
            return None
        segment: dict[str, Any] = {
            "name": name,
            "start": start,
            "end": end,
            "length": length,
            "azimuth_angle": azimuth,
            "elevation_angle": elevation,
        }
        # Explicit source-pattern semantics remain attached to the original
        # segment. The deterministic source chart decides their material use;
        # neither field supplies crease coordinates or fold assignments.
        if "width" in item:
            if type(item["width"]) not in (int, float):
                return None
            width = item["width"]
            if width <= 0 or (type(width) is float and not math.isfinite(width)):
                return None
            segment["width"] = width
        if "shaping_flap" in item:
            if type(item["shaping_flap"]) is not bool:
                return None
            segment["shaping_flap"] = item["shaping_flap"]
        if "children" in item:
            children = _normalize_segments(item.get("children"), counter=counter)
            if children is None:
                return None
            segment["children"] = children
        normalized.append(segment)
    return normalized

def _flatten_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    flattened: list[dict[str, Any]] = []
    for segment in segments:
        flattened.append({key: value for key, value in segment.items() if key != "children"})
        children = segment.get("children")
        if isinstance(children, list):
            flattened.extend(_flatten_segments(children))
    return flattened

def _contains_forbidden_semantic_geometry(value: Any) -> bool:
    if isinstance(value, dict):
        for key, child in value.items():
            normalized = str(key).replace("-", "_").lower()
            if normalized in SEMANTIC_GEOMETRY_KEYS:
                return True
            if _contains_forbidden_semantic_geometry(child):
                return True
    elif isinstance(value, list):
        return any(_contains_forbidden_semantic_geometry(item) for item in value)
    return False

def _clean_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = " ".join(value.strip().split())
    if not cleaned or len(cleaned) > 80:
        return None
    return cleaned

def _finite_float(value: Any, *, minimum: float, maximum: float) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < minimum or number > maximum:
        return None
    return number

def _normalize_rgb(value: Any) -> list[int] | None:
    if not isinstance(value, list) or len(value) != 3:
        return None
    rgb: list[int] = []
    for item in value:
        channel = _finite_float(item, minimum=0.0, maximum=255.0)
        if channel is None:
            return None
        rounded = int(round(channel))
        if abs(float(channel) - float(rounded)) > 1e-6:
            return None
        rgb.append(rounded)
    return rgb

def _node_id(label: str) -> str:
    node_id = re.sub(r"[^a-z0-9_]+", "_", str(label).strip().lower())
    node_id = re.sub(r"_+", "_", node_id).strip("_")
    return node_id or "part"

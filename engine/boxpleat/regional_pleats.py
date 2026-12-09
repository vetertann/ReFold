"""Exact regular-region pleat geometry from a structural packing SVG.

This standalone, opt-in study implements BP Studio's geometric face-axis rule,
not a literal implementation of Appendix F.1's unspecified border/fill heuristics.
No fold assignments, tree depths, device interiors or tip plugs are inferred.
Adapted from MIT-licensed BP Studio geometric rules (see BP_STUDIO_NOTICE.txt), commit
0496ad070ba4f4aeba3a018fd3b70e8213797aa1, src/core/design/cp/{faces,axisParallel}.ts.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from fractions import Fraction
from functools import cmp_to_key
from hashlib import sha256
from pathlib import Path
import re
from typing import Any
from xml.etree import ElementTree as ET

Point = tuple[Fraction, Fraction]


class RegionalPleatError(ValueError):
    def __init__(self, stage: str, detail: str):
        self.stage, self.detail = stage, detail
        super().__init__(f"{stage}: {detail}")


@dataclass(frozen=True)
class Segment:
    p1: Point
    p2: Point
    role: str


@dataclass(frozen=True)
class Packing:
    segments: tuple[Segment, ...]
    grid_size: int
    recovery: dict[str, Any]


@dataclass(frozen=True)
class Region:
    id: int
    vertices: tuple[Point, ...]
    axis: str | None
    status: str


@dataclass(frozen=True)
class Construction:
    structural_segments: tuple[Segment, ...]
    pleats: tuple[Segment, ...]
    faces: tuple[Region, ...]
    diagnostics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        def point(p: Point) -> list[str]:
            return [str(c) for c in p]

        def segment(s: Segment) -> dict[str, Any]:
            return {"p1": point(s.p1), "p2": point(s.p2), "role": s.role}

        return {
            "structural_segments": [segment(s) for s in self.structural_segments],
            "pleats": [segment(s) for s in self.pleats],
            "faces": [{"id": f.id, "vertices": [point(p) for p in f.vertices],
                       "axis": f.axis, "status": f.status} for f in self.faces],
            "diagnostics": self.diagnostics,
        }


def import_packing_svg(path: str | Path, grid_size: int) -> Packing:
    """Recover each integer grid endpoint uniquely from an integer SVG export.

    A display coordinate d is compatible with integer k iff
    abs(d - 1000*k/grid_size) <= 1/2. Inclusive ties conservatively count as
    ambiguity. There is no fitted scale, offset, approximate snap or fallback.
    """
    if isinstance(grid_size, bool) or not isinstance(grid_size, int) or grid_size < 1:
        raise RegionalPleatError("lattice", "grid_size must be a positive integer")
    data = Path(path).read_bytes()
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise RegionalPleatError("import", f"invalid XML: {exc}") from exc
    if root.tag.rsplit("}", 1)[-1] != "svg":
        raise RegionalPleatError("import", "root is not SVG")
    if set(root.attrib) != {"viewBox"}:
        raise RegionalPleatError("import", "unsupported root metadata (including transforms)")
    if root.get("viewBox", "").split() != ["0", "0", "1000", "1000"]:
        raise RegionalPleatError("lattice", "requires explicit viewBox 0 0 1000 1000")
    recovered: dict[str, int] = {}

    def coordinate(value: str) -> Fraction:
        if not re.fullmatch(r"[+-]?\d+", value):
            raise RegionalPleatError("lattice", f"display coordinate is not integer: {value!r}")
        if value not in recovered:
            d = int(value)
            candidates = [k for k in range(grid_size + 1)
                          if abs(Fraction(1000 * k, grid_size) - d) <= Fraction(1, 2)]
            if len(candidates) != 1:
                raise RegionalPleatError("lattice", f"coordinate {value} has {len(candidates)} lattice candidates")
            recovered[value] = candidates[0]
        return Fraction(recovered[value])

    roles = {"green": "hinge", "red": "ridge", "black": "boundary"}
    segments: list[Segment] = []
    for index, element in enumerate(root):
        if element.tag.rsplit("}", 1)[-1] != "line" or len(element):
            raise RegionalPleatError("import", f"unsupported SVG geometry at element {index}")
        if set(element.attrib) != {"stroke", "x1", "y1", "x2", "y2"}:
            raise RegionalPleatError("import", f"unsupported line metadata at element {index}")
        role = roles.get(element.get("stroke", ""))
        if role is None:
            raise RegionalPleatError("import", f"unknown structural color at element {index}")
        p = (coordinate(element.attrib["x1"]), coordinate(element.attrib["y1"]))
        q = (coordinate(element.attrib["x2"]), coordinate(element.attrib["y2"]))
        if p == q:
            raise RegionalPleatError("import", f"zero-length segment at element {index}")
        dx, dy = _sub(q, p)
        if role == "hinge" and dx and dy:
            raise RegionalPleatError("import", f"nonaxial hinge at element {index}")
        if role == "ridge" and dx and dy and abs(dx) != abs(dy):
            raise RegionalPleatError("import", f"ridge is neither axial nor 45-degree at element {index}")
        if role == "boundary" and not _on_square_side(p, q, grid_size):
            raise RegionalPleatError("import", f"black segment is not on square border at element {index}")
        segments.append(Segment(p, q, role))
    if not segments:
        raise RegionalPleatError("import", "empty packing")
    return Packing(tuple(segments), grid_size, {
        "source_sha256": sha256(data).hexdigest(),
        "rule": "unique integer k in [0,N], abs(display-1000*k/N)<=1/2",
        "display_to_grid": {k: recovered[k] for k in sorted(recovered, key=int)},
        "raw_role_counts": dict(sorted(Counter(s.role for s in segments).items())),
        "viewBox": [0, 0, 1000, 1000],
    })


def _sub(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def _cross(a: Point, b: Point) -> Fraction:
    return a[0] * b[1] - a[1] * b[0]


def _on(p: Point, s: Segment) -> bool:
    return (_cross(_sub(p, s.p1), _sub(s.p2, s.p1)) == 0
            and all(min(a, b) <= x <= max(a, b) for x, a, b in zip(p, s.p1, s.p2)))


def _on_square_side(p: Point, q: Point, n: int) -> bool:
    return any(p[i] == q[i] and p[i] in (0, n) for i in (0, 1))


def _intersections(a: Segment, b: Segment) -> set[Point]:
    r, s = _sub(a.p2, a.p1), _sub(b.p2, b.p1)
    d, offset = _cross(r, s), _sub(b.p1, a.p1)
    if d:
        t, u = _cross(offset, s) / d, _cross(offset, r) / d
        if 0 <= t <= 1 and 0 <= u <= 1:
            return {(a.p1[0] + t * r[0], a.p1[1] + t * r[1])}
        return set()
    if _cross(offset, r):
        return set()
    return {p for p in (a.p1, a.p2, b.p1, b.p2) if _on(p, a) and _on(p, b)}


def _planarize(segments: tuple[Segment, ...]) -> tuple[Segment, ...]:
    points = [{s.p1, s.p2} for s in segments]
    for i, a in enumerate(segments):
        for j in range(i + 1, len(segments)):
            hits = _intersections(a, segments[j])
            points[i].update(hits)
            points[j].update(hits)
    edges: dict[tuple[Point, Point], str] = {}
    for s, hits in zip(segments, points):
        ordered = sorted(hits)
        for p, q in zip(ordered, ordered[1:]):
            key = (p, q)
            if key in edges and edges[key] != s.role:
                raise RegionalPleatError("unsupported_overlap", f"multi-role structural interval {key}; roles {edges[key]}/{s.role} require explicit combined-role support")
            edges[key] = s.role
    return tuple(Segment(p, q, role) for (p, q), role in sorted(edges.items()))


def _angle_compare(a: Point, b: Point) -> int:
    def half(p: Point) -> int:
        return 0 if p[1] > 0 or (p[1] == 0 and p[0] > 0) else 1
    ha, hb = half(a), half(b)
    if ha != hb:
        return ha - hb
    c = _cross(a, b)
    return -1 if c > 0 else 1 if c < 0 else 0


def _area2(vertices: tuple[Point, ...]) -> Fraction:
    return sum((_cross(a, b) for a, b in zip(vertices, vertices[1:] + vertices[:1])), Fraction())


def _arrangement(edges: tuple[Segment, ...], n: int):
    outgoing: dict[Point, list[Point]] = {}
    roles: dict[tuple[Point, Point], str] = {}
    for s in edges:
        outgoing.setdefault(s.p1, []).append(s.p2)
        outgoing.setdefault(s.p2, []).append(s.p1)
        roles[s.p1, s.p2] = roles[s.p2, s.p1] = s.role
    for p, neighbors in outgoing.items():
        neighbors.sort(key=cmp_to_key(lambda a, b: _angle_compare(_sub(a, p), _sub(b, p))))
    visited: set[tuple[Point, Point]] = set()
    polygons: list[tuple[Point, ...]] = []
    edge_faces: dict[tuple[Point, Point], int] = {}
    exterior_count = 0
    for start in sorted(roles):
        if start in visited:
            continue
        ring: list[tuple[Point, Point]] = []
        h = start
        while h not in visited:
            visited.add(h)
            ring.append(h)
            p, q = h
            neighbors = outgoing[q]
            h = (q, neighbors[(neighbors.index(p) - 1) % len(neighbors)])
        if h != start:
            raise RegionalPleatError("topology", "half-edge walk joined an earlier face")
        vertices = tuple(h[0] for h in ring)
        area = _area2(vertices)
        if area < 0:
            exterior_count += 1
            if any(roles[h] != "boundary" for h in ring):
                raise RegionalPleatError("topology", "nonboundary edge on exterior face")
            continue
        if area == 0 or len(set(vertices)) != len(vertices):
            raise RegionalPleatError("topology", "degenerate or nonsimple bounded face")
        index = len(polygons)
        polygons.append(vertices)
        for h in ring:
            edge_faces[h] = index
    if exterior_count != 1 or sum(_area2(v) for v in polygons) != 2 * n * n:
        raise RegionalPleatError("topology", "faces do not partition exactly one complete square")
    for s in edges:
        count = sum((a, b) in edge_faces for a, b in ((s.p1, s.p2), (s.p2, s.p1)))
        if count != (1 if s.role == "boundary" else 2):
            raise RegionalPleatError("topology", "structural edge has incorrect bounded-face incidence")
    return polygons, edge_faces, roles


def _inside(p: Point, vertices: tuple[Point, ...]) -> bool:
    # Called only away from the arrangement edges.
    inside = False
    x, y = p
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        if (a[1] > y) != (b[1] > y):
            hit = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if hit > x:
                inside = not inside
    return inside


def construct_regional_pleats(packing: Packing, *, boundary_axis_seeds=()) -> Construction:
    """BP Studio regular-region interpretation without devices or tip plugs.

    Unknown device/tip geometry is never supplied implicitly. Explicit SVG
    metadata is rejected by the importer; mixed-hinge and unseeded regions
    have no axis and receive no pleats, as in the pinned source. Depth and
    elevation are unnecessary without M/V. Explicit actual-B construction
    fronts may optionally supply their analytically known normal axes.
    """
    # Optional explicit construction fronts may seed an axis at real B. They
    # remain boundary material, never an original-joint hinge. Empty input
    # preserves the original interpreter and serialized diagnostics exactly.
    seeds=tuple(boundary_axis_seeds)
    for seed in seeds:
        if (not isinstance(seed,Segment) or seed.role!='boundary' or seed.p1==seed.p2
                or not _on_square_side(seed.p1,seed.p2,packing.grid_size)
                or any(c<0 or c>packing.grid_size for p in (seed.p1,seed.p2) for c in p)):
            raise RegionalPleatError('axes','boundary axis seed is not a positive actual-square B interval')
        axis=0 if seed.p1[1]==seed.p2[1] else 1
        lo,hi=sorted((seed.p1[axis],seed.p2[axis]));covered=[]
        for source in packing.segments:
            if source.role=='boundary' and all(_on(p,source) for p in (seed.p1,seed.p2)):
                covered=[(lo,hi)];break
            if source.role=='boundary' and source.p1[1-axis]==source.p2[1-axis]==seed.p1[1-axis]:
                a,b=sorted((source.p1[axis],source.p2[axis]))
                if max(a,lo)<min(b,hi):covered.append((max(a,lo),min(b,hi)))
        cursor=lo
        for a,b in sorted(covered):
            if a>cursor:break
            cursor=max(cursor,b)
        if cursor<hi:raise RegionalPleatError('axes','boundary axis seed lacks complete original B coverage')
    edges = _planarize(packing.segments)
    polygons, edge_faces, roles = _arrangement(edges, packing.grid_size)
    hinge_axes: list[set[str]] = [set() for _ in polygons]
    boundary_axes: list[set[str]] = [set() for _ in polygons]
    neighbors: list[set[int]] = [set() for _ in polygons]
    for s in edges:
        incident = [edge_faces[h] for h in ((s.p1, s.p2), (s.p2, s.p1)) if h in edge_faces]
        if s.role == "hinge":
            direction = "vertical" if s.p1[1] == s.p2[1] else "horizontal"
            for i in incident:
                hinge_axes[i].add(direction)
        if s.role=='boundary' and seeds:
            for seed in seeds:
                axis=0 if seed.p1[1]==seed.p2[1] else 1
                if s.p1[1-axis]!=s.p2[1-axis] or s.p1[1-axis]!=seed.p1[1-axis]:continue
                low=max(min(s.p1[axis],s.p2[axis]),min(seed.p1[axis],seed.p2[axis]))
                high=min(max(s.p1[axis],s.p2[axis]),max(seed.p1[axis],seed.p2[axis]))
                if low<high:
                    if not all(_on(p,seed) for p in (s.p1,s.p2)):
                        raise RegionalPleatError('axes','boundary front endpoint is absent from structural subdivision')
                    direction='vertical' if seed.p1[1]==seed.p2[1] else 'horizontal'
                    for i in incident:boundary_axes[i].add(direction)
        if s.role == "ridge":
            dx, dy = _sub(s.p2, s.p1)
            if dx and abs(dx) == abs(dy):
                # Integral diagonal constant is BP Studio's grid-reflection condition.
                c = s.p1[0] - s.p1[1] if dx == dy else s.p1[0] + s.p1[1]
                if c.denominator != 1:
                    raise RegionalPleatError("axes", "45-degree ridge misses the integer grid")
                if len(incident) == 2:
                    a, b = incident
                    neighbors[a].add(b)
                    neighbors[b].add(a)
    axes: dict[int, str] = {}
    queue: deque[int] = deque()
    for i, choices in enumerate(hinge_axes):
        if boundary_axes[i]:
            choices=choices|boundary_axes[i]
            if len(choices)!=1:
                raise RegionalPleatError('axes','boundary construction front conflicts with a real-root axis')
        if len(choices) == 1:
            axes[i] = next(iter(choices))
            queue.append(i)
    while queue:
        i = queue.popleft()
        reflected = "vertical" if axes[i] == "horizontal" else "horizontal"
        for j in sorted(neighbors[i]):
            if hinge_axes[j] or boundary_axes[j]:
                # Seeded regions follow their own declared normal axis.
                continue
            if j in axes and axes[j] != reflected:
                raise RegionalPleatError("axes", f"inconsistent reflected directions in face {j}")
            if j not in axes:
                axes[j] = reflected
                queue.append(j)
    unresolved = sorted(set(range(len(polygons))) - set(axes))

    pleats: list[Segment] = []
    for axis in ("horizontal", "vertical"):
        for k in range(1, packing.grid_size):
            n = Fraction(packing.grid_size)
            line = (Segment((Fraction(0), Fraction(k)), (n, Fraction(k)), "pleat")
                    if axis == "horizontal" else
                    Segment((Fraction(k), Fraction(0)), (Fraction(k), n), "pleat"))
            hits = {line.p1, line.p2}
            for s in edges:
                hits.update(_intersections(line, s))
            ordered = sorted(hits)
            for p, q in zip(ordered, ordered[1:]):
                m = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
                coincident = [s for s in edges if _on(m, s)]
                if coincident:
                    # Already supplied as structural geometry; no duplicate pleat.
                    continue
                containing = [i for i, poly in enumerate(polygons) if _inside(m, poly)]
                if len(containing) != 1:
                    raise RegionalPleatError("clipping", f"candidate midpoint belongs to {len(containing)} faces")
                if axes.get(containing[0]) == axis:
                    pleats.append(Segment(p, q, "pleat"))
    result=Construction(edges, tuple(pleats), tuple(
        Region(i, poly, axes.get(i),
               "mixed_hinge_no_axis" if len(hinge_axes[i]) > 1 else
               "unseeded_no_axis" if i not in axes else
               "boundary_front_seeded" if boundary_axes[i] and not hinge_axes[i] else
               "hinge_seeded" if hinge_axes[i] else "ridge_reflected")
        for i, poly in enumerate(polygons)), {
            "interpretation": "BP Studio regular-region axes and integer-grid clipping; not full Appendix F.1",
            "grid_size": packing.grid_size,
            "recovery": packing.recovery,
            "structural_counts": dict(sorted(Counter(s.role for s in edges).items())),
            "region_count": len(polygons),
            "axis_counts": dict(sorted(Counter(axes.values()).items())),
            "pleat_segment_count": len(pleats),
            "depth_or_elevation_used": False,
            "no_axis_face_ids": unresolved,
            "mixed_hinge_face_ids": [i for i, h in enumerate(hinge_axes) if len(h) > 1],
            "special_regions": "no devices or tip plugs inferred or generated; no-axis faces receive no pleats",
            "outer_border": "retained as structural boundary, not duplicated as pleats",
            "assignment_or_motion_claim": False,
        })
    if seeds:
        result.diagnostics.update(boundary_axis_seeds=[
            {'p1':list(map(str,s.p1)),'p2':list(map(str,s.p2)),
             'provenance':'explicit_actual_B_construction_front; not a real joint'} for s in seeds],
            boundary_front_seeded_face_ids=[i for i,row in enumerate(boundary_axes) if row])
    return result

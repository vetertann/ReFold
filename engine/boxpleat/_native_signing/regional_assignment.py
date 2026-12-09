"""PROXY: bounded, grouped assignment on immutable regional pleat support.

This opt-in research module is a new local-constraint method, not the
unpublished COrigami solver.  It never reads solved references, chooses a
target-specific polarity, changes crease support, or certifies global validity.
The first candidate must be serialized and checked by an independent reader.
"""
from __future__ import annotations
from . import _unsupported_native_extension

from collections import Counter, deque
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import product
from typing import Any, Callable, Iterable

from ..flatfold import _crimp_reduce

def crimp_flat_foldable(vertex_sectors, *, tol_deg=1e-6):
    return bool(_crimp_reduce(vertex_sectors, tol_deg=tol_deg)['valid'])
from ..regional_pleats import (
    Point, Segment, _arrangement, _cross, _inside, _intersections,
    _on_square_side, _planarize, _sub,
)


class AssignmentError(ValueError):
    def __init__(self, stage: str, detail: str):
        self.stage, self.detail = stage, detail
        super().__init__(f"{stage}: {detail}")


class BudgetExceeded(AssignmentError):
    pass


@dataclass
class WorkBudget:
    child_limit: int = 10_000
    local_work_limit: int = 5_000_000
    attempted_children: int = 0
    local_work: int = 0
    candidate_row_evaluations: int = 0
    row_support_inspections: int = 0
    duplicate_states: int = 0
    contradictions: int = 0
    closure_rejections: int = 0
    propagation_relation_visits: int = 0
    propagation_queue_insertions: int = 0
    # Propagation only: ridge-choice row scans deliberately do not enter this.
    propagation_relation_visits_by_id: Counter = field(default_factory=Counter, repr=False)
    progress_callback: Callable[[dict[str, Any]], None] | None = None
    on_update: Callable[[dict[str, Any]], None] | None = None

    def _register(self) -> None:
        if self.on_update is not None:
            self.on_update(self.to_dict())

    def _notify(self) -> None:
        if self.progress_callback is not None:
            self.progress_callback(self.to_dict())

    def child(self) -> None:
        if self.attempted_children >= self.child_limit:
            raise BudgetExceeded("budget", "attempted decision-child limit")
        self.attempted_children += 1
        self._register()
        self._notify()

    def work(self, *, row: bool = False) -> None:
        if self.local_work >= self.local_work_limit:
            self._notify()
            raise BudgetExceeded("budget", "local relation-work limit")
        self.local_work += 1
        if row:
            self.candidate_row_evaluations += 1
        else:
            self.row_support_inspections += 1
        self._register()
        if self.local_work % 10_000 == 0:
            self._notify()

    def work_many(self, count: int, *, row: bool = False) -> None:
        """Post an allocator receipt with bounded progress/checkpoint callbacks.

        Receipts already describe completed work. Advance to the same 10,000-unit
        progress boundaries as repeated ``work`` calls, registering each boundary
        and the final partial block. A rejected overrun leaves the counter at its
        limit, exactly as individual debits would.
        """
        if type(count) is not int or count < 0:
            raise ValueError('work receipt must be a nonnegative integer')
        accepted = min(count, max(0, self.local_work_limit-self.local_work))
        target = self.local_work+accepted
        while self.local_work < target:
            increment = min(target-self.local_work, 10_000-self.local_work % 10_000)
            self.local_work += increment
            if row:
                self.candidate_row_evaluations += increment
            else:
                self.row_support_inspections += increment
            self._register()
            if self.local_work % 10_000 == 0:
                self._notify()
        if accepted < count:
            self._notify()
            raise BudgetExceeded('budget', 'local relation-work limit')

    def to_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in (
            "child_limit", "local_work_limit", "attempted_children", "local_work",
            "candidate_row_evaluations", "row_support_inspections",
            "duplicate_states", "contradictions", "closure_rejections",
            "propagation_relation_visits", "propagation_queue_insertions")}


@dataclass(frozen=True)
class SourceRecord:
    id: str
    segment: Segment
    resolution_factor: int = 1


@dataclass(frozen=True)
class Atom:
    id: int
    p1: Point
    p2: Point
    role: str
    source_id: str
    unit_interval: int | None = None


@dataclass(frozen=True)
class Variable:
    id: str
    kind: str
    values: tuple[str, ...]
    atoms: tuple[int, ...]
    # Each value contains one label for each atom, in ``atoms`` order.
    labels: tuple[tuple[str, ...], ...]
    preferred: int = 0


@dataclass(frozen=True)
class Relation:
    vertex: int
    variables: tuple[int, ...]
    # A row is a joint ray assignment. Each mask permits exactly the variable
    # alternatives producing ALL of that variable's incident ray labels.
    rows: tuple[tuple[int, ...], ...]


@dataclass
class AssignmentModel:
    grid_size: int
    sources: tuple[SourceRecord, ...]
    atoms: tuple[Atom, ...]
    vertices: tuple[Point, ...]
    faces: tuple[tuple[int, ...], ...]
    edge_faces: tuple[tuple[int, ...], ...]
    incident: tuple[tuple[int, ...], ...]
    variables: tuple[Variable, ...]
    atom_variable: tuple[int | None, ...]
    atom_labels: tuple[tuple[str, ...], ...]
    relations: tuple[Relation, ...]
    variable_relations: tuple[tuple[int, ...], ...]
    sections: tuple[dict[str, Any], ...]
    preference_pairs: tuple[tuple[str, str], ...]
    preference_disagreements: tuple[tuple[str, str], ...]
    hinge_eligibility: dict[str, bool]
    construction: dict[str, Any] = field(repr=False)
    joint_strip_events: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class SearchResult:
    status: str
    domains: tuple[int, ...] | None
    counts: dict[str, int]
    reason: str


def _point(value: Iterable[Any]) -> Point:
    parts = tuple(Fraction(str(v)) for v in value)
    if len(parts) != 2:
        raise AssignmentError("input", "a source point must have two coordinates")
    return parts  # type: ignore[return-value]


def _segment(value: dict[str, Any]) -> Segment:
    return Segment(_point(value["p1"]), _point(value["p2"]), value["role"])


def _direction(vector: Point) -> int:
    x, y = vector
    if not (x or y) or (x and y and abs(x) != abs(y)):
        raise AssignmentError("geometry", "ray is not axial or 45-degree")
    return {(1, 0): 0, (1, 1): 1, (0, 1): 2, (-1, 1): 3,
            (-1, 0): 4, (-1, -1): 5, (0, -1): 6, (1, -1): 7}[
        ((x > 0) - (x < 0), (y > 0) - (y < 0))]


def _ray(atom: Atom, vertex: Point) -> int:
    return _direction(_sub(atom.p2 if vertex == atom.p1 else atom.p1, vertex))


def _boundary(p: Point, n: int) -> bool:
    return p[0] in (0, n) or p[1] in (0, n)


def _atomize(sources: tuple[SourceRecord, ...], n: int, *, budget=None) -> tuple[Atom, ...]:
    points = [{s.segment.p1, s.segment.p2} for s in sources]
    for i, source in enumerate(sources):
        if budget is not None:
            budget.work()
        s = source.segment
        if s.role not in {"hinge", "ridge", "pleat", "boundary"}:
            raise AssignmentError("input", f"unsupported source role {s.role}")
        if s.p1 == s.p2 or any(c < 0 or c > n for p in (s.p1, s.p2) for c in p):
            raise AssignmentError("geometry", "degenerate or out-of-square source record")
        dx, dy = _sub(s.p2, s.p1)
        if s.role in {"hinge", "pleat"} and dx and dy:
            raise AssignmentError("geometry", "nonaxial hinge or pleat")
        if s.role == "hinge":
            if any((c*source.resolution_factor).denominator != 1 for p in (s.p1, s.p2) for c in p):
                raise AssignmentError("geometry", "hinge endpoint is not on the source grid")
            p, q = sorted((s.p1, s.p2))
            length = int((abs(q[0] - p[0]) + abs(q[1] - p[1]))*source.resolution_factor)
            for k in range(1, length):
                if budget is not None:
                    budget.work()
                points[i].add((p[0] + (q[0] - p[0]) * Fraction(k, length),
                               p[1] + (q[1] - p[1]) * Fraction(k, length)))
        _direction((dx, dy))
        if (s.role == "boundary") != _on_square_side(s.p1, s.p2, n):
            raise AssignmentError("geometry", "source boundary role and square border disagree")
        for j in range(i):
            if budget is not None:
                budget.work()
            hits = _intersections(s, sources[j].segment)
            points[i].update(hits)
            points[j].update(hits)
    owned: dict[tuple[Point, Point], tuple[SourceRecord, int | None]] = {}
    for source, hits in zip(sources, points):
        p0 = min(source.segment.p1, source.segment.p2)
        for p, q in zip(sorted(hits), sorted(hits)[1:]):
            if budget is not None:
                budget.work()
            if (p, q) in owned:
                raise AssignmentError("geometry", "overlapping records have ambiguous ownership")
            unit = None
            if source.segment.role == "hinge":
                midpoint = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
                offset = (abs(midpoint[0] - p0[0]) + abs(midpoint[1] - p0[1]))*source.resolution_factor
                unit = offset.numerator // offset.denominator
            owned[p, q] = (source, unit)
    return tuple(Atom(i, p, q, source.segment.role, source.id, unit)
                 for i, ((p, q), (source, unit)) in enumerate(sorted(owned.items())))


def _central_ridge_midpoints(sources, atoms, n):
    """Eligible symmetric axial-ridge centers on the actual source subdivision.

    A one-border ridge, an odd subdivision, and a vertical two-border ridge
    remain interleaved. The middle division must be the exact source midpoint;
    an uneven collection of intersections cannot invent a displaced center.
    """
    result = set()
    for source in sources:
        s = source.segment
        if s.role != 'ridge' or (s.p1[0] != s.p2[0] and s.p1[1] != s.p2[1]):
            continue
        first, second = _boundary(s.p1, n), _boundary(s.p2, n)
        if first != second or (first and s.p1[0] == s.p2[0]):
            continue
        pieces = sorted((a.p1, a.p2) for a in atoms if a.source_id == source.id)
        if not pieces or len(pieces) % 2:
            continue
        mid = tuple((a+b)/2 for a, b in zip(s.p1, s.p2))
        if (not _boundary(mid, n) and pieces[len(pieces)//2-1][1] == mid
                and pieces[len(pieces)//2][0] == mid):
            result.add(mid)
    return frozenset(result)


def _sections(atoms: tuple[Atom, ...], vertices: tuple[Point, ...],
              incident: tuple[tuple[int, ...], ...], *, split_vertices=frozenset()) -> tuple[tuple[int, ...], ...]:
    """Canonical IDs follow the least exact endpoint-pair atom key.

    Atom IDs already sort exact source geometry. This also fixes preference BFS
    order; original record ancestry is retained separately, never discarded.
    """
    links = {a.id: set() for a in atoms if a.role == "pleat"}
    for vertex, (p, edges) in enumerate(zip(vertices, incident)):
        if vertex in split_vertices or any(atoms[e].role == "hinge" for e in edges):
            continue
        unmatched = {e for e in edges if atoms[e].role == "pleat"}
        directions = {_ray(atoms[e], p): e for e in unmatched}
        for direction in range(4):
            if direction in directions and direction + 4 in directions:
                a, b = directions[direction], directions[direction + 4]
                links[a].add(b)
                links[b].add(a)
                unmatched.difference_update((a, b))
        if len(unmatched) == 2:
            a, b = sorted(unmatched)
            links[a].add(b)
            links[b].add(a)
        elif len(unmatched) > 2:
            raise AssignmentError("sections", "ambiguous pleat pairing")
    components: list[tuple[int, ...]] = []
    remaining = set(links)
    while remaining:
        queue = [min(remaining)]
        component: set[int] = set()
        while queue:
            a = queue.pop()
            if a in component:
                continue
            component.add(a)
            queue.extend(sorted(links[a] - component, reverse=True))
        remaining.difference_update(component)
        components.append(tuple(sorted(component)))
    return tuple(components)


def _eligible(source: SourceRecord, atoms: tuple[Atom, ...],
              vertices: tuple[Point, ...], incident: tuple[tuple[int, ...], ...], n: int) -> bool:
    p, q = sorted((source.segment.p1, source.segment.p2))
    length = int((abs(q[0] - p[0]) + abs(q[1] - p[1]))*source.resolution_factor)
    midpoint = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    if length % 2 or _boundary(midpoint, n) or midpoint not in vertices:
        return False
    edges = [atoms[e] for e in incident[vertices.index(midpoint)] if atoms[e].role != "boundary"]
    own = [e for e in edges if e.role == "hinge" and e.source_id == source.id]
    pleats = [e for e in edges if e.role == "pleat"]
    if len(own) != 2 or len(pleats) != 2:
        return False
    # Extra diagonal ridge rays do not remove the whole-source symmetric mode.
    # Actual local rows, exact closure and full layer admission decide which
    # complete sign tuples survive at these six/eight-ray junctions.
    extra = [e for e in edges if e not in own and e not in pleats]
    if len(extra) % 2 or any(e.role != 'ridge' or
            abs(e.p1[0]-e.p2[0]) != abs(e.p1[1]-e.p2[1]) or e.p1[0] == e.p2[0] for e in extra):
        return False
    h, k = (_ray(e, midpoint) for e in own)
    a, b = (_ray(e, midpoint) for e in pleats)
    return (h - k) % 8 == 4 and (a - b) % 8 == 4 and (a - h) % 4 == 2


def _preferences(construction: dict[str, Any], sources: tuple[SourceRecord, ...],
                 atoms: tuple[Atom, ...], sections: tuple[tuple[int, ...], ...]):
    source_sections: dict[str, set[int]] = {}
    for section, edges in enumerate(sections):
        for edge in edges:
            source_sections.setdefault(atoms[edge].source_id, set()).add(section)
    pairs: set[tuple[int, int]] = set()
    for region in sorted(construction["faces"], key=lambda r: r["id"]):
        axis = region["axis"]
        if axis not in {"horizontal", "vertical"}:
            continue
        polygon = tuple(_point(p) for p in region["vertices"])
        pieces = [s for s in sources if s.segment.role == "pleat" and
                  _inside(((s.segment.p1[0] + s.segment.p2[0]) / 2,
                           (s.segment.p1[1] + s.segment.p2[1]) / 2), polygon)]
        coordinate = 0 if axis == "horizontal" else 1
        normal = 1 - coordinate
        for i, a in enumerate(pieces):
            for b in pieces[i + 1:]:
                sa, sb = a.segment, b.segment
                if sa.p1[normal] != sa.p2[normal] or sb.p1[normal] != sb.p2[normal]:
                    raise AssignmentError("preferences", "saved region axis disagrees with clipped pleat")
                if abs(sa.p1[normal] - sb.p1[normal]) != 1:
                    continue
                if max(min(sa.p1[coordinate], sa.p2[coordinate]),
                       min(sb.p1[coordinate], sb.p2[coordinate])) >= min(
                           max(sa.p1[coordinate], sa.p2[coordinate]),
                           max(sb.p1[coordinate], sb.p2[coordinate])):
                    continue
                for x in sorted(source_sections.get(a.id, set())):
                    for y in sorted(source_sections.get(b.id, set())):
                        if x != y:
                            pairs.add(tuple(sorted((x, y))))
    neighbors = {s: set() for s in range(len(sections))}
    for a, b in sorted(pairs):
        neighbors[a].add(b)
        neighbors[b].add(a)
    preferred: dict[int, int] = {}
    disagreements: set[tuple[int, int]] = set()
    for root in sorted(neighbors):
        if root in preferred:
            continue
        preferred[root] = 0
        queue = deque([root])
        while queue:
            a = queue.popleft()
            for b in sorted(neighbors[a]):
                wanted = 1 - preferred[a]
                if b not in preferred:
                    preferred[b] = wanted
                    queue.append(b)
                elif preferred[b] != wanted:
                    disagreements.add(tuple(sorted((a, b))))
    return preferred, tuple(sorted(pairs)), tuple(sorted(disagreements))


def _local_allowed(directions: tuple[int, ...], labels: tuple[str, ...]) -> bool:
    active = [(d, s) for d, s in zip(directions, labels) if s != "F"]
    degree = len(active)
    if degree == 0:
        return True
    if degree == 2:
        return (active[1][0] - active[0][0]) % 8 == 4 and active[0][1] == active[1][1]
    if degree % 2 or degree < 2:
        return False
    angles = [(active[(i + 1) % degree][0] - active[i][0]) % 8 for i in range(degree)]
    if sum(angles[::2]) != 4 or sum(angles[1::2]) != 4:
        return False
    if abs(sum(1 if s == "M" else -1 for _, s in active)) != 2:
        return False
    return crimp_flat_foldable([
        {"theta": angle * 45, "left": active[i][1], "right": active[(i + 1) % degree][1]}
        for i, angle in enumerate(angles)])


def _joint_strip_x(atoms, p, edges):
    return (len(edges)==8 and {_ray(atoms[e],p) for e in edges}==set(range(8))
            and all(atoms[e].role==('pleat' if _ray(atoms[e],p)%2==0 else 'ridge') for e in edges))


def _joint_strip_family(labels):
    # Complete cyclic labels start at axial direction 0.
    axial=labels[::2]; ridges=labels[1::2]
    if len(set(ridges))==1 and sum(a==ridges[0] for a in axial)==1:
        return 'C'
    if axial[0]==axial[2] and axial[1]==axial[3]:
        return 'L'
    return None


def build_model(construction: dict[str, Any], packing_segments: tuple[Segment, ...], *,
                budget: WorkBudget, allow_joint_strip_rule=False) -> AssignmentModel:
    """Read only fixed geometry and original packing records, never a solution.

    Original SVG element order supplies immutable Sxxxx IDs; saved pleat order
    supplies Pxxxx IDs. Source records are kept even when a hinge is inactive.
    """
    if type(allow_joint_strip_rule) is not bool:
        raise AssignmentError('input','allow_joint_strip_rule must be boolean')
    n = construction["diagnostics"]["grid_size"]
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise AssignmentError("input", "invalid source grid size")
    if any(s.role not in {"hinge", "ridge", "boundary"} for s in packing_segments):
        raise AssignmentError("input", "packing contains nonstructural roles")
    saved = tuple(_segment(s) for s in construction["structural_segments"])
    if _planarize(packing_segments) != _planarize(saved):
        raise AssignmentError("input", "saved structural support differs from original packing")
    factor = construction['diagnostics'].get('source_resolution_factor', 1)
    if type(factor) is not int or factor not in (1, 2):
        raise AssignmentError('input', 'unsupported source resolution factor')
    sources = tuple(SourceRecord(f"S{i:04d}", s, factor) for i, s in enumerate(packing_segments)) + tuple(
        SourceRecord(f"P{i:04d}", _segment(s), factor) for i, s in enumerate(construction["pleats"]))
    computational_sources = frozenset()
    if ('computational_fixed_flat_source_ids' in construction['diagnostics'] or
            construction['diagnostics'].get('central_source_construction', {}).get('flat_subdivisions')):
        central_fixed_flat_source_ids = public_central_construction = _unsupported_native_extension
        computational_sources = central_fixed_flat_source_ids(construction, sources, budget)
        construction = public_central_construction(construction)
    if any(s.segment.role != "pleat" for s in sources[len(packing_segments):]):
        raise AssignmentError("input", "saved pleat record has another role")
    atoms = _atomize(sources, n)
    vertices = tuple(sorted({p for a in atoms for p in (a.p1, a.p2)}))
    vindex = {p: i for i, p in enumerate(vertices)}
    try:
        polygons, half_faces, _ = _arrangement(tuple(Segment(a.p1, a.p2, a.role) for a in atoms), n)
    except ValueError as exc:
        raise AssignmentError("material", str(exc)) from exc
    for polygon in polygons:
        turns = [_cross(_sub(b, a), _sub(c, b)) for a, b, c in zip(
            polygon, polygon[1:] + polygon[:1], polygon[2:] + polygon[:2])]
        if any(turn < 0 for turn in turns) or not any(turn > 0 for turn in turns):
            raise AssignmentError("material", "global checker requires convex bounded faces")
    if len(vertices) - len(atoms) + len(polygons) != 1:
        raise AssignmentError("material", "material is disconnected or has a hole")
    faces = tuple(tuple(vindex[p] for p in polygon) for polygon in polygons)
    edge_faces = tuple(tuple(half_faces[h] for h in ((a.p1, a.p2), (a.p2, a.p1))
                             if h in half_faces) for a in atoms)
    incident_lists: list[list[int]] = [[] for _ in vertices]
    for a in atoms:
        incident_lists[vindex[a.p1]].append(a.id)
        incident_lists[vindex[a.p2]].append(a.id)
    incident = tuple(tuple(sorted(edges, key=lambda e: _ray(atoms[e], p)))
                     for p, edges in zip(vertices, incident_lists))
    active_incident = tuple(tuple(e for e in edges if atoms[e].source_id not in computational_sources)
                            for edges in incident)
    for p, edges in zip(vertices, incident):
        directions = [_ray(atoms[e], p) for e in edges]
        if len(directions) != len(set(directions)) or len(directions) > 8:
            raise AssignmentError("geometry", "duplicate same-direction rays or unsupported degree")
    changed = frozenset(i for i,(p,edges) in enumerate(zip(vertices,active_incident))
                        if allow_joint_strip_rule and not _boundary(p,n) and _joint_strip_x(atoms,p,edges))
    active_sources = tuple(s for s in sources if s.id not in computational_sources)
    inference_atoms = _atomize(active_sources, n, budget=budget) if computational_sources else atoms
    ridge_centers = _central_ridge_midpoints(active_sources, inference_atoms, n)
    sections = _sections(atoms, vertices, active_incident,
                         split_vertices=changed | {vindex[p] for p in ridge_centers})
    preferred, pairs, disagreements = _preferences(construction, sources, atoms, sections)
    variables: list[Variable] = []
    eligibility: dict[str, bool] = {}
    for source in sources:
        if source.segment.role != "hinge":
            continue
        edges = tuple(a.id for a in atoms if a.source_id == source.id)
        length = int(sum(abs(x - y) for x, y in zip(source.segment.p1, source.segment.p2))*source.resolution_factor)
        eligible = _eligible(source, atoms, vertices, active_incident, n)
        eligibility[source.id] = eligible
        values = ["inactive", "interleaved_M", "interleaved_V"]
        if eligible:
            values.extend(("symmetric_M", "symmetric_V"))
        labels = []
        for value in values:
            signs = []
            for edge in edges:
                unit = atoms[edge].unit_interval
                assert unit is not None
                if value == "inactive":
                    signs.append("F")
                else:
                    k = min(unit, length - 1 - unit) if value.startswith("symmetric") else unit
                    phase = value.endswith("V")
                    signs.append("V" if (k + phase) % 2 else "M")
            labels.append(tuple(signs))
        variables.append(Variable("H" + source.id[1:], "hinge", tuple(values), edges, tuple(labels)))
    section_records = []
    for i, edges in enumerate(sections):
        name = f"PS{i:04d}"
        variables.append(Variable(name, "pleat", ("M", "V"), edges,
                                  (tuple("M" for _ in edges), tuple("V" for _ in edges)), preferred[i]))
        section_records.append({"id": name, "atoms": list(edges), "source_ids": sorted(
            {atoms[e].source_id for e in edges}), "preferred": ("M", "V")[preferred[i]],
            "canonical_order": "least exact endpoint-pair atom key"})
    for a in atoms:
        if a.role == "ridge":
            if a.source_id in computational_sources:
                variables.append(Variable(f"D{a.id:05d}", "subdivision", ("F",), (a.id,), (("F",),)))
            else:
                variables.append(Variable(f"R{a.id:05d}", "ridge", ("M", "V"), (a.id,), (("M",), ("V",))))
    atom_variable: list[int | None] = [None] * len(atoms)
    atom_labels: list[tuple[str, ...]] = [("B",)] * len(atoms)
    for variable_id, variable in enumerate(variables):
        for offset, edge in enumerate(variable.atoms):
            if atom_variable[edge] is not None:
                raise AssignmentError("variables", "atom has multiple variable owners")
            atom_variable[edge] = variable_id
            atom_labels[edge] = tuple(labels[offset] for labels in variable.labels)
    relations = []
    joint_strip_events=[]
    variable_relations: list[list[int]] = [[] for _ in variables]
    for vertex, (p, edges) in enumerate(zip(vertices, incident)):
        if _boundary(p, n):
            continue
        involved = tuple(sorted({atom_variable[e] for e in edges if atom_variable[e] is not None}))
        locations = {v: i for i, v in enumerate(involved)}
        directions = tuple(_ray(atoms[e], p) for e in edges)
        options = []
        sign_masks = []
        for edge in edges:
            compatible = {}
            for i, sign in enumerate(atom_labels[edge]):
                budget.work()
                compatible[sign] = compatible.get(sign, 0) | (1 << i)
            sign_masks.append(compatible)
            options.append(tuple(s for s in ("F", "M", "V") if s in compatible))
        rows: set[tuple[int, ...]] = set()
        event_rows=[]
        for labels in product(*options):
            budget.work(row=True)
            if not _local_allowed(directions, labels):
                continue
            family=_joint_strip_family(labels) if vertex in changed else None
            if vertex in changed and family is None:
                continue
            masks = [(1 << len(variables[v].values)) - 1 for v in involved]
            for edge, sign, compatible in zip(edges, labels, sign_masks):
                v = atom_variable[edge]
                if v is None:
                    raise AssignmentError("relations", "interior vertex has boundary ray")
                budget.work()
                masks[locations[v]] &= compatible[sign]
            if all(masks):
                rows.add(tuple(masks))
                if vertex in changed:
                    r=labels[1]
                    exceptional=next((e for e,label in zip(edges,labels) if atoms[e].role=='pleat' and label==r),-1)
                    priority=(0,0 if r=='M' else 1,exceptional) if family=='C' else (1,labels)
                    event_rows.append((priority,tuple(masks),family,tuple(labels)))
        relation_id = len(relations)
        relations.append(Relation(vertex, involved, tuple(sorted(rows))))
        for v in involved:
            variable_relations[v].append(relation_id)
        if vertex in changed:
            seen=set(); ordered=[]
            for _,masks,family,labels in sorted(event_rows):
                if masks not in seen:
                    ordered.append({'masks':list(masks),'family':family,'labels':list(labels)});seen.add(masks)
            joint_strip_events.append({'vertex':vertex,'relation':relation_id,'atoms':list(edges),'rows':ordered})
    return AssignmentModel(n, sources, atoms, vertices, faces, edge_faces, incident, tuple(variables),
                           tuple(atom_variable), tuple(atom_labels), tuple(relations),
                           tuple(tuple(r) for r in variable_relations), tuple(section_records),
                           tuple((f"PS{a:04d}", f"PS{b:04d}") for a, b in pairs),
                           tuple((f"PS{a:04d}", f"PS{b:04d}") for a, b in disagreements),
                           eligibility, construction, tuple(joint_strip_events))


def _supported_rows(relation: Relation, domains: tuple[int, ...] | list[int],
                    budget: WorkBudget):
    for row in relation.rows:
        valid = True
        for variable, mask in zip(relation.variables, row):
            budget.work()
            if not mask & domains[variable]:
                valid = False
                break
        if valid:
            yield row


PROPAGATION_MODES = ("full_sweep", "incident_queue")






# Affine maps (a,b,c,d,tx,ty) act as (a*x+b*y+tx,c*x+d*y+ty).
_IDENTITY = (Fraction(1), Fraction(0), Fraction(0), Fraction(1), Fraction(0), Fraction(0))


def _compose(t, s):
    a, b, c, d, x, y = t
    e, f, g, h, u, v = s
    return (a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h,
            a * u + b * v + x, c * u + d * v + y)


def _reflection(atom: Atom):
    dx, dy = _sub(atom.p2, atom.p1)
    norm = dx * dx + dy * dy
    a, b, d = (dx * dx - dy * dy) / norm, 2 * dx * dy / norm, (dy * dy - dx * dx) / norm
    x, y = atom.p1
    return a, b, b, d, x - a * x - b * y, y - b * x - d * y


def _indices(mask: int):
    return tuple(i for i in range(mask.bit_length()) if mask & (1 << i))


def closure_consistent(model: AssignmentModel, domains: tuple[int, ...], *, complete: bool = False) -> bool:
    """Exact face-cycle pruning over known identity/reflection seams only."""
    adjacency: list[list[tuple[int, tuple[Fraction, ...]]]] = [[] for _ in model.faces]
    for a, faces in zip(model.atoms, model.edge_faces):
        if len(faces) != 2:
            continue
        variable = model.atom_variable[a.id]
        assert variable is not None
        activity = {model.atom_labels[a.id][i] != "F" for i in _indices(domains[variable])}
        if len(activity) > 1:
            if complete:
                raise AssignmentError("closure", "complete closure requested with unknown activity")
            continue
        transform = _reflection(a) if True in activity else _IDENTITY
        left, right = faces
        adjacency[left].append((right, transform))
        adjacency[right].append((left, transform))
    transforms: dict[int, tuple[Fraction, ...]] = {}
    components = 0
    for root in range(len(model.faces)):
        if root in transforms:
            continue
        components += 1
        transforms[root] = _IDENTITY
        queue = deque([root])
        while queue:
            face = queue.popleft()
            for neighbor, seam in adjacency[face]:
                expected = _compose(transforms[face], seam)
                if neighbor in transforms:
                    if transforms[neighbor] != expected:
                        return False
                else:
                    transforms[neighbor] = expected
                    queue.append(neighbor)
    return not complete or components == 1






def candidate_artifacts(model: AssignmentModel, result: SearchResult) -> tuple[dict[str, Any], dict[str, Any]]:
    """Serialize full material and exact source/choice provenance for fresh reading."""
    if result.status != "candidate" or result.domains is None or any(d.bit_count() != 1 for d in result.domains):
        raise AssignmentError("serialization", "only a complete candidate may be serialized")
    assignments = []
    for a in model.atoms:
        v = model.atom_variable[a.id]
        assignments.append("B" if v is None else model.atom_labels[a.id][result.domains[v].bit_length() - 1])
    indices = {p: i for i, p in enumerate(model.vertices)}
    fold = {
        "file_spec": 1.2, "file_creator": "P57 PROXY grouped regional assignment",
        "frame_classes": ["creasePattern"], "frame_attributes": ["2D"],
        "vertices_coords": [[float(c / model.grid_size) for c in p] for p in model.vertices],
        "edges_vertices": [[indices[a.p1], indices[a.p2]] for a in model.atoms],
        "edges_assignment": assignments,
        "edges_foldAngle": [{"B": 0, "F": 0, "M": -180, "V": 180}[s] for s in assignments],
        "faces_vertices": [list(face) for face in model.faces],
    }
    point = lambda p: [str(c) for c in p]
    provenance = {
        "method": "PROXY source-informed grouped local-constraint assignment",
        "schema": "p57-regional-assignment-v1", "grid_size": model.grid_size,
        "vertices_exact": [point(p) for p in model.vertices],
        "sources": [{"id": s.id, "role": s.segment.role, "p1": point(s.segment.p1),
                     **({'source_resolution_factor':s.resolution_factor} if s.resolution_factor != 1 else {}),
                     "p2": point(s.segment.p2), "atoms": [a.id for a in model.atoms if a.source_id == s.id]}
                    for s in model.sources],
        "atoms": [{"id": a.id, "p1": point(a.p1), "p2": point(a.p2), "role": a.role,
                   "source_id": a.source_id, "unit_interval": a.unit_interval,
                   "variable_id": None if model.atom_variable[a.id] is None else model.variables[model.atom_variable[a.id]].id,
                   "faces": list(model.edge_faces[a.id])} for a in model.atoms],
        "variables": [{"id": v.id, "kind": v.kind, "atoms": list(v.atoms),
                       "value": v.values[result.domains[i].bit_length() - 1],
                       "domain_values": list(v.values)} for i, v in enumerate(model.variables)],
        "pleat_sections": {s["id"]: s["atoms"] for s in model.sections},
        "section_details": list(model.sections),
        "hinge_choices": {model.atoms[v.atoms[0]].source_id: v.values[result.domains[i].bit_length() - 1]
                          for i, v in enumerate(model.variables) if v.kind == "hinge"},
        "hinge_symmetric_eligibility": model.hinge_eligibility,
        "preference_pairs": [list(p) for p in model.preference_pairs],
        "preference_disagreements": [list(p) for p in model.preference_disagreements],
        "material": {"vertex_count": len(model.vertices), "atom_count": len(model.atoms),
                     "face_count": len(model.faces), "area_exact": str(model.grid_size ** 2),
                     "faces_vertices": [list(f) for f in model.faces]},
        "search": {"status": result.status, "reason": result.reason, "counts": result.counts},
        "physical_certificate_reused": False, "global_acceptance_claim": False,
    }
    if model.joint_strip_events:
        events=[]
        for event in model.joint_strip_events:
            labels=[assignments[e] for e in event['atoms']]
            events.append({'vertex':event['vertex'],'atoms':event['atoms'],
                           'labels':labels,'family':_joint_strip_family(labels)})
        provenance['joint_strip_rule']={'method':'PROXY complete eight-ray L/C union v1','events':events}
    return fold, provenance

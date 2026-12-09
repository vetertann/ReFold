"""Exact native axial pleats for a structural square-paper packing.

This constructs axial folds using native rational segments and lane intervals.
Selection is unsigned: materialization, fold assignment and admission are later
stages, and these lines alone establish none of those results.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil, floor
import time
from typing import Iterable

from ..regional_pleats import Point, Segment, _intersections


def _axis(s: Segment) -> int | None:
    """Coordinate varying along an axial segment, or None for a diagonal."""
    if s.p1[1] == s.p2[1]:
        return 0
    if s.p1[0] == s.p2[0]:
        return 1
    return None


def _overlap(a: Segment, b: Segment) -> bool:
    d = _axis(a)
    return (d is not None and _axis(b) == d
            and a.p1[1-d] == b.p1[1-d]
            and max(a.p1[d], b.p1[d]) < min(a.p2[d], b.p2[d]))


def _pieces(s: Segment, cuts: Iterable[Point]) -> tuple[Segment, ...]:
    points = sorted({s.p1, s.p2, *cuts})
    return tuple(Segment(a, b, "pleat") for a, b in zip(points, points[1:]))


def _geometry_work(budget, deadline_monotonic):
    def work():
        if deadline_monotonic is not None and time.monotonic() >= deadline_monotonic:
            raise TimeoutError('native pleat geometry deadline')
        if budget is not None:
            budget.work()
    return work


class _AxialIndex:
    """Exact line buckets for occupied or selected axial intervals."""
    def __init__(self, segments, work):
        self.lines = (defaultdict(list), defaultdict(list))
        self.levels = ([], [])
        self.work = work
        for segment in segments:
            self.add(segment)

    def add(self, segment):
        self.work()
        axis = _axis(segment)
        fixed = segment.p1[1-axis]
        if fixed not in self.lines[axis]:
            insort(self.levels[axis], fixed)
        self.lines[axis][fixed].append(segment)

    def overlaps(self, segment):
        axis = _axis(segment)
        for other in self.lines[axis].get(segment.p1[1-axis], ()):
            self.work()
            if _overlap(segment, other):
                return True
        return False

    def intersections(self, segment):
        axis = _axis(segment)
        fixed = segment.p1[1-axis]
        low, high = segment.p1[axis], segment.p2[axis]
        for other in self.lines[axis].get(fixed, ()):
            self.work()
            left, right = max(low, other.p1[axis]), min(high, other.p2[axis])
            if left <= right:
                points = {(left, fixed), (right, fixed)} if axis == 0 else {(fixed, left), (fixed, right)}
                yield other, points
        cross = 1-axis
        first = bisect_left(self.levels[cross], low)
        last = bisect_right(self.levels[cross], high)
        for level in self.levels[cross][first:last]:
            for other in self.lines[cross][level]:
                self.work()
                if other.p1[cross] <= fixed <= other.p2[cross]:
                    point = (level, fixed) if axis == 0 else (fixed, level)
                    yield other, {point}

    def covers(self, point):
        for axis in (0, 1):
            for segment in self.lines[axis].get(point[1-axis], ()):
                self.work()
                if segment.p1[axis] <= point[axis] <= segment.p2[axis]:
                    return True
        return False


def _lane_ridge_contacts(lanes, ridges, work):
    """Build the actual diagonal incidence once for every candidate interval."""
    hits, internal = {}, defaultdict(set)
    for lane in lanes:
        points = set()
        for ridge in ridges:
            work()
            for point in _intersections(lane, ridge):
                points.add(point)
                if point not in (ridge.p1, ridge.p2):
                    internal[point].add(ridge)
        hits[lane] = points
    return hits, internal


def _continued_pleats(lanes, ridges, established, size, *, recovery=True,
                       budget=None, deadline_monotonic=None, ridge_contacts=None):
    """One exact continuation step, including internal 45-degree reflections."""
    work = _geometry_work(budget, deadline_monotonic)
    lane_hits, internal = (_lane_ridge_contacts(lanes, ridges, work)
                           if ridge_contacts is None else ridge_contacts)
    selected_index = _AxialIndex(established, work)

    def reflected(pleat, lane, p):
        if p not in (pleat.p1, pleat.p2) or p not in (lane.p1, lane.p2):
            return False
        q = pleat.p2 if p == pleat.p1 else pleat.p1
        t = lane.p2 if p == lane.p1 else lane.p1
        u = tuple((c > d)-(c < d) for c, d in zip(q, p))
        v = tuple((c > d)-(c < d) for c, d in zip(t, p))
        for ridge in internal.get(p, ()):
            work()
            slope = 1 if ((ridge.p2[0]-ridge.p1[0]) * (ridge.p2[1]-ridge.p1[1])) > 0 else -1
            if v == (slope*u[1], slope*u[0]):
                return True
        return False

    result = set()
    for lane in lanes:
        work()
        border = any(c in (0, size) for p in (lane.p1, lane.p2) for c in p)
        if lane in established or (not border and (not recovery or
                not all(internal.get(p) for p in (lane.p1, lane.p2)))):
            continue
        if selected_index.overlaps(lane):
            continue
        ridge_hits = lane_hits[lane]
        contacts = list(selected_index.intersections(lane))
        if not contacts or not all(_axis(s) != _axis(lane) and hits <= ridge_hits for s, hits in contacts):
            continue
        if border or all(reflected(s, lane, p) for s, hits in contacts for p in hits):
            result.add(lane)
    return result


def _validate(segments: Iterable[Segment], size: int, *, work=None) -> tuple[Segment, ...]:
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("grid_size must be a positive integer")
    result = set()
    sides = defaultdict(list)
    for s in segments:
        if work is not None:
            work()
        if s.role not in {"boundary", "hinge", "ridge"}:
            raise ValueError(f"unsupported structural role: {s.role!r}")
        if (len(s.p1) != 2 or len(s.p2) != 2 or any(
                isinstance(c, bool) or not isinstance(c, (int, Fraction))
                for p in (s.p1, s.p2) for c in p)):
            raise ValueError("structural coordinates must be exact integers or fractions")
        if any(c < 0 or c > size for p in (s.p1, s.p2) for c in p):
            raise ValueError("structural endpoint lies outside the declared square")
        a, b = sorted((tuple(map(Fraction, s.p1)), tuple(map(Fraction, s.p2))))
        if a == b:
            raise ValueError("zero-length structural segment")
        line = Segment(a, b, s.role)
        axis = _axis(line)
        if s.role == "hinge" and axis is None:
            raise ValueError("hinges must be axial")
        if s.role == "ridge" and axis is None and abs(b[0]-a[0]) != abs(b[1]-a[1]):
            raise ValueError("ridges must be axial or diagonal at 45 degrees")
        if s.role == "boundary":
            if axis is None or a[1-axis] not in (0, size):
                raise ValueError("boundary segment must lie on a square side")
            sides[axis, a[1-axis]].append((a[axis], b[axis]))
        result.add(line)
    for axis in (0, 1):
        for side in (0, size):
            reach = Fraction(0)
            for low, high in sorted(sides[axis, side]):
                if low > reach:
                    break
                reach = max(reach, high)
            if reach != size:
                raise ValueError("structural boundary does not retain the complete square")
    return tuple(sorted(result, key=lambda s: (s.p1, s.p2, s.role)))


def construct_hinge_pleats(
    packing_segments: Iterable[Segment], grid_size: int, *, resolution_factor: int = 1,
    budget=None, deadline_monotonic=None, continuation_recovery: bool = True,
) -> tuple[tuple[Segment, ...], dict]:
    """Select unsigned axial pleats without moving or discarding input paper.

    Unit-spaced full-sheet lanes are divided by diagonal ridge barriers. A
    two-tip corner remains traversable unless the lane bisects its ridge rays.
    Hinges and four-ridge centers seed lanes; border turns and empty paper add
    the remaining lanes. Selected geometry is then split at *all* ridge hits,
    including corners deliberately traversed during selection.
    """
    if type(resolution_factor) is not int or resolution_factor not in (1, 2):
        raise ValueError('native pleat resolution_factor must be 1 or 2')
    if type(continuation_recovery) is not bool:
        raise ValueError('native continuation_recovery must be Boolean')
    work = _geometry_work(budget, deadline_monotonic)
    def intersections(a, b):
        work()
        return _intersections(a, b)
    structural = _validate(packing_segments, grid_size, work=work)
    if resolution_factor == 2:
        # Only the lane lattice changes. Structural material, source ownership,
        # requested lengths and the physical square stay in their original units.
        refined = tuple(Segment(tuple(c*2 for c in s.p1),
                                tuple(c*2 for c in s.p2), s.role) for s in structural)
        pleats, diagnostics = construct_hinge_pleats(refined, grid_size*2,
            budget=budget, deadline_monotonic=deadline_monotonic,
            continuation_recovery=continuation_recovery)
        return tuple(Segment(tuple(c/2 for c in s.p1), tuple(c/2 for c in s.p2), s.role)
                     for s in pleats), dict(diagnostics, grid_size=grid_size,
                         resolution_factor=2, lane_spacing_exact='1/2',
                         construction_lattice_side=grid_size*2)
    ridges = tuple(s for s in structural if s.role == "ridge" and _axis(s) is None)
    hinges = tuple(s for s in structural if s.role == "hinge")
    occupied = tuple(s for s in structural if s.role in {"hinge", "ridge"} and _axis(s) is not None)
    occupied_index = _AxialIndex(occupied, work)
    hinge_index = _AxialIndex(hinges, work)
    tip_count = Counter(p for s in ridges for p in (s.p1, s.p2))
    counters = Counter()
    lanes = []
    lane_hits = {}
    internal = defaultdict(set)
    for level in range(1, grid_size):
        work()
        for d in (0, 1):
            a = (Fraction(0), Fraction(level)) if d == 0 else (Fraction(level), Fraction(0))
            b = (Fraction(grid_size), Fraction(level)) if d == 0 else (Fraction(level), Fraction(grid_size))
            full = Segment(a, b, "pleat")
            contacts = defaultdict(list)
            for ridge in ridges:
                for p in intersections(full, ridge):
                    contacts[p].append(ridge)
                    if p not in (ridge.p1, ridge.p2):
                        internal[p].add(ridge)
            cuts = set()
            for p, touching in contacts.items():
                interior = any(p not in (s.p1, s.p2) for s in touching)
                if interior or len(touching) != 2:
                    cuts.add(p)
                    continue
                ends = [s.p2 if p == s.p1 else s.p1 for s in touching]
                # The two diagonal rays straddle the lane iff it bisects their
                # angle. All arithmetic is exact; no angle rounding is needed.
                straddles = (ends[0][1-d]-p[1-d]) * (ends[1][1-d]-p[1-d]) < 0
                counters["two_tip_split" if straddles else "two_tip_traversed"] += 1
                if straddles:
                    cuts.add(p)
            for part in _pieces(full, cuts):
                if occupied_index.overlaps(part):
                    counters["occupied_intervals_omitted"] += 1
                else:
                    lanes.append(part)
                    lane_hits[part] = {p for p in contacts if part.p1[d] <= p[d] <= part.p2[d]}

    # Sets preserve geometry; the lane list supplies a stable construction order.
    selected = set()
    for lane in lanes:
        work()
        if any(_axis(lane) != _axis(h) for h, _ in hinge_index.intersections(lane)):
            selected.add(lane)
    counters["hinge_seed_intervals"] = len(selected)
    for lane in lanes:
        work()
        if lane not in selected and any(tip_count[p] == 4 for p in (lane.p1, lane.p2)):
            selected.add(lane)
            counters["four_ridge_seed_intervals"] += 1

    # Each round adds previously absent members of a finite lane set. Internal
    # segments must be genuine reflected tip continuations at both turn ridges.
    # Repeat so one reflection can expose the next one before unused-paper fill.
    while True:
        turns = _continued_pleats(lanes, ridges, selected, grid_size,
                                  recovery=continuation_recovery,
                                  budget=budget, deadline_monotonic=deadline_monotonic,
                                  ridge_contacts=(lane_hits, internal))
        if not turns:
            break
        selected.update(turns)
        counters['continuation_rounds'] += 1
        for lane in turns:
            counters['border_turn_intervals' if any(c in (0, grid_size)
                for p in (lane.p1, lane.p2) for c in p) else 'internal_reflection_intervals'] += 1
        if not continuation_recovery:
            break  # Original border-only pass, then recompute uncovered fill.

    established = tuple(selected)
    established_index = _AxialIndex(established, work)
    eligible = tuple(lane for lane in lanes if lane not in selected
                     and next(established_index.intersections(lane), None) is None)
    by_point = defaultdict(list)
    for lane in eligible:
        work()
        d = _axis(lane)
        fixed = lane.p1[1-d]
        if fixed.denominator != 1:
            continue
        for moving in range(max(0, ceil(lane.p1[d])), min(grid_size, floor(lane.p2[d])) + 1):
            work()
            p = (Fraction(moving), fixed) if d == 0 else (fixed, Fraction(moving))
            by_point[p].append(lane)
    selected_index = _AxialIndex(selected, work)
    for p in sorted(by_point):
        work()
        if established_index.covers(p):
            continue
        for lane in by_point[p]:
            if not selected_index.overlaps(lane):
                selected.add(lane)
                selected_index.add(lane)
                counters["unused_paper_intervals"] += 1

    final = set()
    for lane in selected:
        work()
        final.update(_pieces(lane, lane_hits[lane]))
    output = tuple(sorted(final, key=lambda s: (s.p1, s.p2)))
    diagnostics = {
        "schema": "p57.native_hinge_pleats.v1",
        "method": "exact axial lanes, ridge barriers, hinge and center seeds, border turns and unused lanes",
        "grid_size": grid_size,
        "structural_segments": len(structural),
        "diagonal_ridges": len(ridges),
        "candidate_intervals": len(lanes),
        "selected_intervals": len(selected),
        "emitted_pleat_segments": len(output),
        "counts": dict(sorted(counters.items())),
        "unsigned": True,
        "coordinate_changes": 0,
        "boundary_validated": True,
        "layer_compatibility_established": False,
    }
    if not continuation_recovery:
        diagnostics['continuation_recovery'] = False
    return output, diagnostics

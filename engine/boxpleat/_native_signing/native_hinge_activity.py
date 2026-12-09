"""Optional longitudinal constraints on native whole-hinge activity.

A requested length equal to a straight material cross-section's own length
requires that cross-section to remain straight. An interior transverse hinge
therefore cannot fold. Geometry is derived from the two original joint banks;
metadata merely nominates a hinge and never supplies its folding assignment.
"""
from fractions import Fraction as Q

from .regional_assignment import AssignmentError
from ..regional_pleats import Segment, _intersections


def _point(value):
    return tuple(map(Q, value))


def _axis(a, b):
    return 0 if a[1] == b[1] and a[0] != b[0] else (
        1 if a[0] == b[0] and a[1] != b[1] else None)


def _owned_section(p, q, rectangles):
    d = _axis(p, q)
    intervals = []
    for raw in rectangles:
        if len(raw) != 4 or isinstance(raw[0], (list, tuple)):
            return False
        rect = tuple(map(Q, raw))
        if rect[1-d] <= p[1-d] <= rect[3-d]:
            intervals.append((rect[d], rect[d+2]))
    low, high = sorted((p[d], q[d]))
    cursor = low
    for first, last in sorted(intervals):
        if first > cursor:
            break
        if last >= cursor:
            cursor = max(cursor, last)
    return cursor >= high


def longitudinal_witness(hinge, allocation, structural):
    """Return an exact unobstructed bank-to-bank cross-section, if present.

    Only distinct semantic banks at the exact requested distance qualify.
    A diagonal ridge crossing the section invalidates this simple witness;
    such cases retain their ordinary free hinge menu.
    """
    d = _axis(hinge.p1, hinge.p2)
    if d is None:
        return None
    length = Q(allocation['grid_length'])
    sides = allocation.get('root_sides', ())
    for i, first in enumerate(sides):
        a, b = _point(first['p1']), _point(first['p2'])
        if _axis(a, b) != d:
            continue
        for second in sides[i+1:]:
            if first['joint'] == second['joint']:
                continue
            c, e = _point(second['p1']), _point(second['p2'])
            if _axis(c, e) != d or abs(c[1-d]-a[1-d]) != length:
                continue
            if not min(a[1-d], c[1-d]) < hinge.p1[1-d] < max(a[1-d], c[1-d]):
                continue
            low = max(min(a[d], b[d]), min(c[d], e[d]), min(hinge.p1[d], hinge.p2[d]))
            high = min(max(a[d], b[d]), max(c[d], e[d]), max(hinge.p1[d], hinge.p2[d]))
            if low >= high:
                continue
            t = (low+high)/2
            p = (t, a[1]) if d == 0 else (a[0], t)
            q = (t, c[1]) if d == 0 else (c[0], t)
            if not _owned_section(p, q, allocation.get('owned_rectangles', ())):
                continue
            section = Segment(*sorted((p, q)), 'pleat')
            if any(point not in (p, q)
                   for ridge in structural if ridge.role == 'ridge'
                   for point in _intersections(section, ridge)):
                continue
            return dict(p1=list(map(str, p)), p2=list(map(str, q)),
                        grid_length=str(length),
                        joints=[first['joint'], second['joint']])
    return None


def add_longitudinal_hinge_constraints(model, encoding, packing):
    """Constrain only nominated, independently witnessed native track fronts."""
    allocations = {row['branch']: row for row in
                   packing.recovery.get('internal_edge_allocations', ())}
    sources = {source.id: source.segment for source in model.sources}
    structural = tuple(source.segment for source in model.sources
                       if source.segment.role != 'pleat')
    variables = {tuple(sorted((sources[model.atoms[v.atoms[0]].source_id].p1,
                               sources[model.atoms[v.atoms[0]].source_id].p2))): i
                 for i, v in enumerate(model.variables) if v.kind == 'hinge'}
    forced, unresolved = [], []
    for row in packing.recovery.get('native_hinge_activity', ()):
        key = tuple(sorted((_point(row['p1']), _point(row['p2']))))
        if row.get('reason') != 'longitudinal_track_boundary':
            raise AssignmentError('hinge_activity', 'unsupported native activity nomination')
        if key not in variables or row.get('branch') not in allocations:
            raise AssignmentError('hinge_activity', 'activity nomination lacks original source or branch')
        i = variables[key]
        variable = model.variables[i]
        witness = longitudinal_witness(Segment(*key, 'hinge'), allocations[row['branch']], structural)
        detail = dict(variable=variable.id, branch=row['branch'],
                      p1=list(map(str, key[0])), p2=list(map(str, key[1])))
        if witness is None:
            unresolved.append(dict(detail, reason='no unobstructed exact-length bank cross-section'))
            continue
        # No supplied activity or M/V sign is trusted. The exact witness alone
        # forces the existing whole-source inactive menu entry.
        encoding.solver.add(encoding.choices[i][variable.values.index('inactive')])
        forced.append(dict(detail, activity='inactive', witness=witness))
    return dict(schema='p57.native_longitudinal_hinge_activity.v1',
                forced=forced, optional=unresolved,
                forced_count=len(forced), optional_count=len(unresolved),
                physical_certificate=False)

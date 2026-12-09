"""Exact source geometry for a constant-width orthogonal root river.

An axial centreline joins two square sides. Integer miter offsets partition its
real ribbon into connected unit tracks; diagonal miter joins are native ridge
sources. This constructs source paper only, never folded maps or fold signs.
"""
from fractions import Fraction as Q

from .metric_rectangular_packing import MetricPackingError
from .regional_pleats import Segment, _intersections


def _need(value, message):
    if not value:
        raise MetricPackingError('orthogonal root river: '+message)


def _connected(cells):
    if not cells:
        return False
    todo = [next(iter(cells))]; seen = set(todo)
    for x,y in todo:
        for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            if p in cells and p not in seen:
                seen.add(p); todo.append(p)
    return len(seen) == len(cells)


def cell_rectangles(cells):
    """Disjoint row runs, merged only across equal consecutive rows."""
    rows = {}
    for x,y in cells:
        rows.setdefault(y, []).append(x)
    out = []; active = {}; previous = None
    for y,xs in sorted(rows.items()):
        runs = []
        for x in sorted(xs):
            if runs and runs[-1][1] == x:
                runs[-1] = (runs[-1][0], x+1)
            else:
                runs.append((x,x+1))
        current = {}
        for run in runs:
            if previous is not None and y == previous+1:
                row = active.pop(run, None)
            else:
                row = None
            current[run] = [run[0], y, run[1], y+1] if row is None else [row[0],row[1],row[2],y+1]
        out.extend(active.values()); active = current; previous = y
    out.extend(active.values())
    return sorted(out)


def _segments(points):
    return [Segment(*sorted((a,b)), 'support') for a,b in zip(points, points[1:])]


def _simple_chain(points, *, closed=False, spend=lambda: None):
    lines = _segments(points+[points[0]] if closed else points)
    for i,a in enumerate(lines):
        for j in range(i):
            spend()
            b = lines[j]
            expected = {points[i]} if j == i-1 else ({points[0]} if closed and j == 0 and i == len(lines)-1 else set())
            _need(_intersections(a,b) == expected, 'offset contour touches or crosses itself')


def _mask(poly, n, spend):
    _need(len(poly) >= 4 and len(set(poly)) == len(poly), 'degenerate ribbon boundary')
    _simple_chain(poly, closed=True, spend=spend)
    _need(all(v.denominator == 1 and 0 <= v <= n for p in poly for v in p),
          'offset contour is nonintegral or outside the original square')
    cells = set()
    # Integer orthogonal boundaries permit an exact scanline fill. Every
    # crossing is an actual polygon edge, and no bounding-box paper is added.
    for y in range(int(min(p[1] for p in poly)),int(max(p[1] for p in poly))):
        crossings = []
        py = Q(2*y+1,2)
        for a,b in zip(poly,poly[1:]+poly[:1]):
            spend()
            if (a[1] > py) != (b[1] > py):
                _need(a[0] == b[0], 'nonorthogonal ribbon edge')
                crossings.append(int(a[0]))
        crossings.sort()
        _need(len(crossings) % 2 == 0, 'unpaired ribbon boundary crossing')
        for lo,hi in zip(crossings[::2],crossings[1::2]):
            for x in range(lo,hi):
                spend()
                cells.add((x,y))
    area = abs(sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(poly,poly[1:]+poly[:1])))/2
    _need(area == len(cells) and _connected(cells), 'ribbon is not a complete connected cell region')
    return frozenset(cells)


def build_root_band(n, k, path, *, spend=None):
    """Return exact cells and structural sources for a square-spanning ribbon.

    ``path`` is an axial rational centreline. Its endpoints lie on distinct
    square sides, normal to those sides. Every offset endpoint stays on the
    same side. A unit-wide track or bank which disconnects is rejected.
    The caller supplies the shared allocation work callback through ``spend``.
    """
    spend = spend if spend is not None else lambda: None
    _need(type(n) is int and n > 0 and type(k) is int and 0 < k < n, 'invalid square or width')
    try:
        points = [tuple(Q(str(v)) for v in p) for p in path]
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise MetricPackingError('orthogonal root river: invalid exact centreline') from exc
    _need(len(points) >= 2 and all(len(p) == 2 for p in points), 'invalid centreline')
    _need(all(0 <= v <= n for p in points for v in p), 'centreline outside square')
    directions = []; normals = []
    for a,b in zip(points,points[1:]):
        spend()
        delta = b[0]-a[0],b[1]-a[1]
        _need((delta[0] == 0) != (delta[1] == 0), 'empty or nonaxial centreline segment')
        d = tuple(0 if v == 0 else 1 if v > 0 else -1 for v in delta)
        directions.append(d); normals.append((-d[1],d[0]))
    _need(all(sum(a*b for a,b in zip(u,v)) == 0 for u,v in zip(directions,directions[1:])),
          'consecutive segments must make a right-angle turn')
    sides = []
    for p,d in ((points[0],directions[0]),(points[-1],directions[-1])):
        matches = [(axis,p[axis]) for axis in (0,1) if p[axis] in (0,n)]
        _need(len(matches) == 1 and d[matches[0][0]] != 0,
              'endpoint must meet exactly one square side normally')
        sides.append(matches[0])
    _need(sides[0] != sides[1], 'endpoints meet the same square side')
    _simple_chain(points, spend=spend)
    contours = []
    for level in range(k+1):
        spend()
        offset = Q(-k,2)+level
        shifts = [normals[0]] + [tuple(a+b for a,b in zip(u,v)) for u,v in zip(normals,normals[1:])] + [normals[-1]]
        contour = [tuple(p[i]+offset*s[i] for i in (0,1)) for p,s in zip(points,shifts)]
        for a,b,d in zip(contour,contour[1:],directions):
            _need(sum((b[i]-a[i])*d[i] for i in (0,1)) > 0,
                  'offset segment collapses or reverses')
        _simple_chain(contour, spend=spend)
        _need(all(p[s[0]] == s[1] for p,s in zip((contour[0],contour[-1]),sides)),
              'offset endpoint left its original square side')
        contours.append(contour)
    tracks = []; owned = set()
    for level,(a,b) in enumerate(zip(contours,contours[1:])):
        cells = _mask(a+list(reversed(b)),n,spend)
        _need(not (owned & cells), 'unit tracks overlap')
        owned.update(cells)
        tracks.append(dict(level=level,rectangles=cell_rectangles(cells),unit_cells=len(cells)))
    total = _mask(contours[0]+list(reversed(contours[-1])),n,spend)
    _need(owned == total, 'unit tracks do not partition complete ribbon')
    remaining = {(x,y) for x in range(n) for y in range(n)}-owned
    banks = []
    while remaining:
        todo = [min(remaining)]; bank = set(todo); remaining.remove(todo[0])
        for x,y in todo:
            spend()
            for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if p in remaining:
                    bank.add(p); todo.append(p); remaining.remove(p)
        banks.append(frozenset(bank))
    _need(len(banks) == 2, 'ribbon must leave exactly two connected banks')
    sources = [dict(level=level,p1=list(map(str,a)),p2=list(map(str,b)),role='hinge')
               for level,contour in enumerate(contours[1:-1],1) for a,b in zip(contour,contour[1:])]
    ridges = tuple(Segment(*sorted((a,b)), 'ridge') for a,b in zip(contours[0][1:-1],contours[-1][1:-1]))
    return dict(owned_rectangles=cell_rectangles(total),banks=tuple(banks),
        contour_tracks=tracks,track_sources=sources,ridges=ridges,
        root_band_contours=[[list(map(str,p)) for p in c] for c in contours],
        river_centerline=[list(map(str,p)) for p in points])

"""Lossless native packing handoff to the existing signer and shaping bus.

Crease geometry comes only from the native allocation. Rectangular terminals,
full-square strips and the allocator's actual contour lanes are supported;
other owner shapes are rejected rather than repacked or approximated.
"""
from collections import Counter
from fractions import Fraction as Q
import math


def _integer(value):
    q = Q(str(value))
    if q.denominator != 1:
        raise ValueError('Native packing handoff requires integral owner/hinge coordinates.')
    return int(q)


def _cells(rectangles):
    return Counter((x, y) for rect in rectangles
        for x in range(_integer(rect[0]), _integer(rect[2]))
        for y in range(_integer(rect[1]), _integer(rect[3])))


def _track_path(track):
    cells = _cells(track['rectangles'])
    if not cells or any(count != 1 for count in cells.values()):
        raise ValueError('Native contour track is empty or overlaps itself.')
    neighbors = {q: sorted(r for r in ((q[0]-1,q[1]), (q[0]+1,q[1]),
                  (q[0],q[1]-1), (q[0],q[1]+1)) if r in cells) for q in cells}
    ends = sorted(q for q, rows in neighbors.items() if len(rows) == 1)
    if len(cells) == 1:
        return list(cells)
    if len(ends) != 2 or any(len(rows) not in (1, 2) for rows in neighbors.values()):
        raise ValueError('Native contour track is not one simple complete cell path.')
    path = [ends[0]]
    while len(path) < len(cells):
        following = [q for q in neighbors[path[-1]] if len(path) < 2 or q != path[-2]]
        if len(following) != 1 or following[0] in path:
            raise ValueError('Native contour track cannot be ordered without changing its cells.')
        path.append(following[0])
    return path


def _terminal_centers(rect, length, n, tips, root_distance):
    """Complete a terminal's shaping span without moving its actual ridge tip.

    A ridge along a free sheet edge is absent from the CP. Its far endpoint
    can therefore be missing from ``tips``. Invert the length-radius box only
    where it fails to cover the owner: an interior end is inset by the branch
    length, while an uncovered free end lies on the actual sheet boundary.
    A point flap whose clipped square already represents its paper stays a
    point, even if a free-edge reach contour contains additional points.
    """
    lo = (rect.x, rect.y)
    hi = (rect.x + rect.width, rect.y + rect.height)
    tips = sorted(set(tips))
    if not tips:
        raise ValueError('Native terminal has no emitted ridge tip at its original reach.')
    axes = [axis for axis in (0, 1) if len({p[axis] for p in tips}) > 1]
    if len(axes) > 1:
        raise ValueError('Native terminal ridge tips do not form one axial shaping span.')
    start = [min(p[axis] for p in tips) for axis in (0, 1)]
    end = [max(p[axis] for p in tips) for axis in (0, 1)]
    for axis in (0, 1):
        if max(0, start[axis]-length) > lo[axis]:
            start[axis] = 0 if lo[axis] == 0 else lo[axis]+length
        if min(n, end[axis]+length) < hi[axis]:
            end[axis] = n if hi[axis] == n else hi[axis]-length
    if sum(a != b for a, b in zip(start, end)) > 1:
        raise ValueError('Native terminal owner cannot be represented by one axial shaping span.')
    centers = sorted(set((tuple(start), tuple(end))))
    if any(root_distance(p) != length for p in centers):
        raise ValueError('Native terminal shaping endpoint is not at its original reach.')
    if (tuple(max(0, start[axis]-length) for axis in (0, 1)) != lo or
            tuple(min(n, end[axis]+length) for axis in (0, 1)) != hi):
        raise ValueError('Native terminal shaping span changes its complete owned paper.')
    return centers


def _ridge_in_owner(segment, rect):
    """Clip a merged structural ridge to this owner; point contacts own no span."""
    a, b = (tuple(Q(str(v)) for v in segment[key]) for key in ('p1', 'p2'))
    lo, hi = Q(0), Q(1)
    for axis, lower, upper in ((0, rect.x, rect.x+rect.width),
                               (1, rect.y, rect.y+rect.height)):
        delta = b[axis]-a[axis]
        if not delta:
            if not lower <= a[axis] <= upper:
                return ()
            continue
        first, last = sorted(((Q(lower)-a[axis])/delta, (Q(upper)-a[axis])/delta))
        lo, hi = max(lo, first), min(hi, last)
    if lo >= hi:
        return ()
    points = tuple(tuple(a[k]+t*(b[k]-a[k]) for k in (0, 1)) for t in (lo, hi))
    midpoint = tuple((p+q)/2 for p, q in zip(*points))
    if not (rect.x < midpoint[0] < rect.x+rect.width and
            rect.y < midpoint[1] < rect.y+rect.height):
        return ()
    return points


def adapt_packing(design, native):
    from .engine import bus
    from .engine.crease_pattern.crease import Crease, Fold
    from .engine.crease_pattern.crease_pattern import CreasePattern
    from .engine.crease_pattern.point import Point
    from .engine.packing.config import PackingConfig
    from .engine.packing.river import RiverOrientation, HugSide

    raw = native.to_dict() if hasattr(native, 'to_dict') else native
    n = raw['packing']['grid_size']
    allocations = raw['allocations']
    by_name = {row['branch']: row for row in allocations}
    if len(by_name) != len(allocations) or set(by_name) != {s.name for s in design.source.children}:
        raise ValueError('Native packing handoff changed the original branch inventory.')
    owned = {name: _cells(row['owned_rectangles']) for name, row in by_name.items()}
    all_cells = sum(owned.values(), Counter())
    if set(all_cells) != {(x,y) for x in range(n) for y in range(n)} or any(v != 1 for v in all_cells.values()):
        raise ValueError('Native owner rectangles do not partition the requested complete square.')
    lines = []
    for row in raw['packing']['segments']:
        if row['role'] not in ('boundary', 'ridge', 'hinge'):
            raise ValueError('Unsupported native structural crease role: '+row['role'])
        a, b = [[float(Q(str(v))) for v in row[k]] for k in ('p1','p2')]
        lines.append(Crease(Point(x=a[0]/n,y=a[1]/n), Point(x=b[0]/n,y=b[1]/n),
            fold={'boundary':Fold.BORDER,'ridge':Fold.MOUNTAIN,'hinge':Fold.HINGE}[row['role']]))
    cp = CreasePattern(lines, grid_size=n, light_mode=True)
    flaps, rivers = {}, {}
    for name, row in by_name.items():
        length = _integer(row['grid_length'])
        if length != design.source[name].length:
            raise ValueError('Native packing changed original grid length: '+name)
        rects = tuple(bus.GridRect(x=_integer(r[0]),y=_integer(r[1]),
            width=_integer(r[2])-_integer(r[0]),height=_integer(r[3])-_integer(r[1]))
            for r in row['owned_rectangles'])
        if row['kind'] == 'flap':
            if len(rects) != 1:
                raise ValueError('Native terminal is not one supported rectangle: '+name)
            rect = rects[0]
            ridges = [_ridge_in_owner(segment, rect) for segment in raw['packing']['segments']
                      if segment['role'] == 'ridge']
            roots = [(tuple(map(_integer,s['p1'])),tuple(map(_integer,s['p2']))) for s in row['root_sides']]
            def root_distance(p):
                return min(max(abs(p[0]-min(max(p[0],min(a[0],b[0])),max(a[0],b[0]))),
                               abs(p[1]-min(max(p[1],min(a[1],b[1])),max(a[1],b[1])))) for a,b in roots)
            tips = sorted({tuple(_integer(v) for v in point)
                for ridge in ridges for point in ridge if root_distance(point) == length})
            # A complete edge strip has its entire reach locus on the sheet
            # boundary, so no interior ridge represents that free edge.
            if not tips:
                tips = sorted({(x, y)
                    for x in (rect.x, rect.x+rect.width)
                    for y in (rect.y, rect.y+rect.height)
                    if (x in (0, n) or y in (0, n)) and root_distance((x, y)) == length})
            try:
                tips = _terminal_centers(rect, length, n, tips, root_distance)
            except ValueError as error:
                raise ValueError(str(error)+' '+name) from error
            centers = tuple(bus.GridPoint(x=x,y=y) for x,y in tips)
            flaps[name] = bus.Flap(id=name,stick=name,rect=rect,circle_centers=centers,
                flap_type=rect.flap_type(n))
        elif len(rects) == 1 and ((rects[0].x == 0 and rects[0].width == n and rects[0].height == length) or
                                (rects[0].y == 0 and rects[0].height == n and rects[0].width == length)):
            horizontal = rects[0].width == n
            rivers[name] = bus.River(id=name,stick=name,width=length,kind='straight',rects=rects,
                offset=rects[0].y if horizontal else rects[0].x,
                orientation=RiverOrientation.HORIZONTAL if horizontal else RiverOrientation.VERTICAL)
        elif row.get('contour_tracks'):
            tracks = sorted(row['contour_tracks'],key=lambda track: track['level'])
            if [track['level'] for track in tracks] != list(range(length)):
                raise ValueError('Native contour tracks omit or duplicate an original width level: '+name)
            paths = [_track_path(track) for track in tracks]
            coverage = Counter(q for path in paths for q in path)
            if len(paths) != length or coverage != owned[name]:
                raise ValueError('Native contour tracks change owner cells or original width: '+name)
            # Align lane endpoints on the two true paper banks. The native
            # complete ownership and material reader independently verify them.
            for path in paths:
                if path[0] > path[-1]:
                    path.reverse()
            side = HugSide.LEFT
            if len(paths) > 1:
                inner = set(paths[1]); sides = set()
                for a,b in zip(paths[0],paths[0][1:]):
                    dx,dy = b[0]-a[0],b[1]-a[1]
                    for sign in (-1,1):
                        if (a[0]-sign*dy,a[1]+sign*dx) in inner:
                            sides.add(sign)
                if len(sides) != 1:
                    raise ValueError('Native contour lanes have no consistent ordered side: '+name)
                # Engine LEFT uses (dy,-dx) on its row/column grid. Lane zero
                # is the outer native contour, so its free side faces away
                # from lane one.
                side = HugSide.RIGHT if next(iter(sides)) < 0 else HugSide.LEFT
            rivers[name] = bus.River(id=name,stick=name,width=length,kind='hugging',rects=rects,
                paths=tuple(tuple(bus.GridPoint(x=x,y=y) for x,y in path) for path in paths),hug_side=side)
        else:
            raise ValueError('Native river has no supported exact strip or contour lane representation: '+name)
    hinges = []
    for row in raw['packing']['segments']:
        if row['role'] != 'hinge':
            continue
        a,b = [tuple(_integer(v) for v in row[k]) for k in ('p1','p2')]
        if a[0] != b[0] and a[1] != b[1]:
            raise ValueError('Native structural hinge is not axis aligned.')
        a,b = sorted((a,b)); step = (0,1) if a[0] == b[0] else (1,0)
        spans = []; count = max(b[0]-a[0],b[1]-a[1])
        for i in range(count):
            u = (a[0]+i*step[0],a[1]+i*step[1]); v=(u[0]+step[0],u[1]+step[1])
            midpoint = ((Q(u[0])+v[0])/2,(Q(u[1])+v[1])/2)
            normal = (Q(1,4),0) if a[0] == b[0] else (0,Q(1,4))
            elements = []
            for sign in (-1,1):
                cell = (math.floor(midpoint[0]+sign*normal[0]),math.floor(midpoint[1]+sign*normal[1]))
                names = [name for name,cells in owned.items() if cell in cells]
                if len(names) != 1:
                    raise ValueError('Native hinge lacks two complete owner banks.')
                elements.append(names[0])
            if elements[0] == elements[1]:
                if elements[0] not in rivers:
                    raise ValueError('Native internal hinge is not inside a river.')
                elements = elements[:1]
            elements = tuple(elements)
            if spans and spans[-1][2] == elements:
                spans[-1] = (spans[-1][0],v,elements)
            else:
                spans.append((u,v,elements))
        for u,v,elements in spans:
            hinges.append(bus.Hinge(id=len(hinges),segment=bus.GridSegment(p1=bus.GridPoint(x=u[0],y=u[1]),
                p2=bus.GridPoint(x=v[0],y=v[1])),elements=elements))
    return bus.PackedCreasePattern(design=design,packed_tree=design.source,grid_size=n,
        creases=cp,flaps=flaps,rivers=rivers,hinges=tuple(hinges),
        config=PackingConfig(recovery=False,remove_central_crease=False,use_level_shifter=False),
        diagnostics=bus.PackingDiagnostics(grid_size=n,reason='fresh native P57 allocation; lossless geometry handoff'))

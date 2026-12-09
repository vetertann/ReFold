"""Native source paper for ordered unit-cell river layers.

Cell paths nominate a construction, not a folded map. Their complete disjoint
unit cells are retained. Right-angle turns receive diagonal reflection ridges;
nonconsecutive side contacts receive independent internal hinges. These rules
were studied against COrigami's Apache-2.0 compute_ridges/compute_hinges rules;
no vendor code is imported or executed. Signs, exact reaches and layers must
still pass the ordinary saved-material admission.
"""
from fractions import Fraction as Q

from .metric_rectangular_packing import MetricPackingError
from .native_orthogonal_river import cell_rectangles
from .regional_pleats import Segment


def _need(value, reason):
    if not value:
        raise MetricPackingError('cell river: '+reason)


def _neighbors(p):
    x,y = p
    return ((x-1,y),(x+1,y),(x,y-1),(x,y+1))


def _side(a,b):
    x,y = a; dx,dy = b[0]-x,b[1]-y
    _need(abs(dx)+abs(dy) == 1, 'source cells do not share a whole side')
    if dx:
        p,q = (x+(dx>0),y),(x+(dx>0),y+1)
    else:
        p,q = (x,y+(dy>0)),(x+1,y+(dy>0))
    return tuple(map(Q,p)),tuple(map(Q,q))


def _ridge(cell, incoming, outgoing):
    """Reflect the transverse direction across the turn's bisector."""
    if incoming == outgoing:
        return None
    _need(sum(a*b for a,b in zip(incoming,outgoing)) == 0,
          'path reverses inside one source cell')
    tangent = tuple(a-b for a,b in zip(incoming,outgoing))
    x,y = cell
    points = ((x,y),(x+1,y+1)) if tangent[0]*tangent[1]>0 else ((x,y+1),(x+1,y))
    return Segment(*sorted(tuple(map(Q,p)) for p in points),'ridge')


def _endpoint_direction(cell, adjacent, n, starting):
    """Extend through the actual square side, including border-parallel turns."""
    d = tuple(adjacent[i]-cell[i] for i in (0,1))
    normal = []
    for axis in (0,1):
        if cell[axis] in (0,n-1):
            v = [0,0]; v[axis] = 1 if cell[axis] == 0 else -1
            normal.append(tuple(v))
    _need(normal, 'open unit path endpoint is not on the square boundary')
    # A perpendicular exit is unambiguous. At a square corner a path parallel
    # to one side enters from the other side without inventing outside cells.
    entry = next((v for v in normal if sum(a*b for a,b in zip(v,d)) == 0),None)
    if entry is None:
        entry = next((v for v in normal if v == d),None)
    _need(entry is not None, 'path endpoint points out of the original square')
    return entry if starting else tuple(-v for v in entry)


def build_cell_river(n, k, layer_paths, *, spend=None, corner_endpoint_ridges=True):
    """Construct the actual source union and all path-contact crease sources.

    Layers use ordered integer ``(x,y)`` cells. ``k`` is the independently
    requested original grid width and must equal the number of complete
    disjoint layers. Complement components are returned as actual cell masks;
    their count is never changed to manufacture a child pocket. The default
    retains native corner reflections; the explicit alternate policy omits
    open endpoint ridges at exact square corners, matching the pinned source.
    """
    spend = spend if spend is not None else lambda: None
    _need(type(n) is int and n>0 and type(k) is int and 0<k<n,'invalid square or width')
    _need(type(corner_endpoint_ridges) is bool,'invalid corner endpoint source policy')
    _need(isinstance(layer_paths,(list,tuple)) and len(layer_paths)==k,
          'requested width differs from complete layer count')
    layers = []; all_cells = set(); ridges = set(); internal = set(); tracks = []
    for path in layer_paths:
        _need(isinstance(path,(list,tuple)) and len(path)>=2,'unit path is empty or has no direction')
        cells = []
        for raw in path:
            spend()
            _need(isinstance(raw,(list,tuple)) and len(raw)==2 and all(type(v) is int for v in raw),
                  'source cell is not an exact integer pair')
            p = tuple(raw)
            _need(all(0<=v<n for v in p),'source cell leaves the original square')
            _need(p not in all_cells,'width collapse: unit layers overlap or repeat source cells')
            all_cells.add(p);cells.append(p)
        directions = [tuple(b[i]-a[i] for i in (0,1)) for a,b in zip(cells,cells[1:])]
        _need(all(sum(abs(v) for v in d)==1 for d in directions),'path has a missing or diagonal source cell')
        closed = len(cells)>2 and sum(abs(a-b) for a,b in zip(cells[0],cells[-1]))==1
        incoming = [_endpoint_direction(cells[0],cells[1],n,True)]+directions if not closed else []
        if closed:
            closure = tuple(cells[0][i]-cells[-1][i] for i in (0,1))
            incoming = [closure]+directions
            outgoing = directions+[closure]
        else:
            outgoing = directions+[_endpoint_direction(cells[-1],cells[-2],n,False)]
        for index,(cell,u,v) in enumerate(zip(cells,incoming,outgoing)):
            spend()
            if (not corner_endpoint_ridges and not closed and index in (0,len(cells)-1)
                    and all(coordinate in (0,n-1) for coordinate in cell)):
                continue
            ridge = _ridge(cell,u,v)
            if ridge is not None:ridges.add(ridge)
        indices = {p:i for i,p in enumerate(cells)}
        for p,i in indices.items():
            for q in _neighbors(p):
                spend()
                j = indices.get(q)
                if j is not None and i<j and j-i!=1 and not (closed and i==0 and j==len(cells)-1):
                    internal.add(Segment(*sorted(_side(p,q)),'hinge'))
        layers.append(frozenset(cells))
    for level,(a,b) in enumerate(zip(layers,layers[1:]),1):
        pairs = set()
        for p in a:
            for q in _neighbors(p):
                spend()
                if q in b:pairs.add(_side(p,q))
        _need(pairs,'width collapse: adjacent unit layers are separated')
        tracks.extend(dict(level=level,p1=list(map(str,p)),p2=list(map(str,q)),role='hinge')
                      for p,q in sorted(pairs))
    # A source region is retained only when all its actual unit paper is
    # connected through sides; corner contacts do not connect a layer.
    seen = {next(iter(all_cells))};todo = list(seen)
    for p in todo:
        for q in _neighbors(p):
            spend()
            if q in all_cells and q not in seen:seen.add(q);todo.append(q)
    _need(seen==all_cells,'source ribbon is disconnected')
    remaining = {(x,y) for x in range(n) for y in range(n)}-all_cells
    banks = []
    while remaining:
        todo=[min(remaining)];bank=set(todo);remaining.remove(todo[0])
        for p in todo:
            for q in _neighbors(p):
                spend()
                if q in remaining:remaining.remove(q);bank.add(q);todo.append(q)
        banks.append(frozenset(bank))
    result = dict(owned_rectangles=cell_rectangles(all_cells),banks=tuple(banks),
        contour_tracks=[dict(level=i,rectangles=cell_rectangles(cells),unit_cells=len(cells))
                        for i,cells in enumerate(layers)],
        track_sources=tracks,hairpin_sources=[dict(p1=list(map(str,s.p1)),p2=list(map(str,s.p2)),
            role='hinge',reason='same_layer_return_contact') for s in sorted(internal,key=lambda s:(s.p1,s.p2))],
        ridges=tuple(sorted(ridges,key=lambda s:(s.p1,s.p2))),
        cell_river_paths=[[list(p) for p in path] for path in layer_paths],
        source_coordinate_law='unit-cell reflection sources; exact signed reach required')
    if not corner_endpoint_ridges:
        result['cell_river_corner_endpoint_ridges'] = False
    return result

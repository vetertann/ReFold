"""Nested unit tracks following an actual occupied bank boundary.

The available cell mask supplies the parent contour. Its complement is real
occupied paper, never a new free edge. The existing exact miter-band builder
constructs every offset and rejects collapsed layers before returning a child.
"""
from fractions import Fraction as Q

from .metric_rectangular_packing import MetricPackingError
from .native_orthogonal_river import build_root_band


def _need(value, message):
    if not value:
        raise MetricPackingError('nested hugging river: '+message)


def parent_bank_contour(n, available, *, spend=None):
    """Recover the occupied interface, directed with available paper on left."""
    spend = spend if spend is not None else lambda: None
    cells = frozenset(tuple(p) for p in available)
    _need(cells and all(type(x) is int and type(y) is int and
        0 <= x < n and 0 <= y < n for x,y in cells), 'invalid available bank')
    outgoing = {}; incoming = {}
    for x,y in sorted(cells):
        for neighbor,a,b in (((x,y-1),(x,y),(x+1,y)),
                ((x+1,y),(x+1,y),(x+1,y+1)),
                ((x,y+1),(x+1,y+1),(x,y+1)),
                ((x-1,y),(x,y+1),(x,y))):
            spend()
            if (0 <= neighbor[0] < n and 0 <= neighbor[1] < n
                    and neighbor not in cells):
                _need(a not in outgoing and b not in incoming,
                    'occupied interface branches or touches itself')
                outgoing[a] = b; incoming[b] = a
    starts = set(outgoing)-set(incoming); ends = set(incoming)-set(outgoing)
    _need(len(starts) == len(ends) == 1,
          'occupied interface is not one open contour')
    path = [next(iter(starts))]
    while path[-1] in outgoing:
        spend()
        path.append(outgoing[path[-1]])
        _need(len(path) <= len(outgoing)+1, 'occupied interface contains a cycle')
    _need(len(path) == len(outgoing)+1, 'occupied interface is disconnected')
    corners = [path[0]]
    for a,b,c in zip(path,path[1:],path[2:]):
        if (b[0]-a[0],b[1]-a[1]) != (c[0]-b[0],c[1]-b[1]):
            corners.append(b)
    return corners+[path[-1]]


def build_nested_band(n, k, available, *, spend=None):
    """Use k complete parallel layers beside the occupied parent bank.

    Supported boundaries are simple orthogonal contours joining two original
    square sides. The residual child bank must be exactly one complete bank
    of the same native band, with no overlap or discarded available paper.
    """
    spend = spend if spend is not None else lambda: None
    available = frozenset(tuple(p) for p in available)
    contour = parent_bank_contour(n, available, spend=spend)
    normals = []
    for a,b in zip(contour,contour[1:]):
        dx,dy = b[0]-a[0],b[1]-a[1]
        normals.append((0 if dy == 0 else -1 if dy > 0 else 1,
                        0 if dx == 0 else 1 if dx > 0 else -1))
    shifts = [normals[0]] + [tuple(a+b for a,b in zip(u,v))
        for u,v in zip(normals,normals[1:])] + [normals[-1]]
    centerline = [[str(Q(p[i])+Q(k,2)*s[i]) for i in (0,1)]
                  for p,s in zip(contour,shifts)]
    band = build_root_band(n,k,centerline,spend=spend)
    owned = frozenset((x,y) for x0,y0,x1,y1 in band['owned_rectangles']
        for x in range(x0,x1) for y in range(y0,y1))
    _need(owned <= available, 'offset layers leave available parent bank')
    residual = available-owned
    _need(residual and residual in band['banks'],
          'offset layers do not leave one complete coherent child bank')
    actual = [[str(v) for v in p] for p in contour]
    _need(band['root_band_contours'][0] == actual,
          'first offset no longer follows actual occupied parent boundary')
    return dict(band, residual_cells=residual, orthogonal_parent_contour=actual)

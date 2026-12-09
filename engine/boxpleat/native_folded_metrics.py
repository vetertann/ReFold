"""Original branch reaches from complete native candidate material.

The existing independent baseline reader establishes square coverage, ownership
and original joints. Exact actual F/M/V maps establish the candidate geometry;
they are not fitted to the baseline maps. Complete joints must share a transverse
direction. Independently supplied segmented paths additionally bind original
endpoint level sets and all intervening actual material. This does not establish
private-node creases or bending. Other layouts remain unknown. Layers, motion,
useful shape and a branch centerline are separate.
"""

from fractions import Fraction as Q

from .internal_edge_allocation_audit import _area, _cross

from .signed_terminal_audit import require

def _convex_material_polygon(vertices, face, n):
    require(isinstance(face, list) and len(face) >= 3 and len(set(face)) == len(face)
            and all(type(v) is int and 0 <= v < len(vertices) for v in face),
            'dynamic material has malformed face')
    poly = [vertices[v] for v in face]
    require(all(0 <= x <= n for p in poly for x in p) and _area(poly) > 0,
            'dynamic material face is empty or outside original square')
    turns = [_cross(a, b, p) for a, b in zip(poly, poly[1:]+poly[:1]) for p in poly]
    require(all(v >= 0 for v in turns) or all(v <= 0 for v in turns),
            'dynamic material face is not a simple convex polygon')
    return poly

def _segment_in_polygon(a, b, poly):
    """Exact closed segment clipping; a zero-length touch is not a contour."""
    signed = sum(p[0]*q[1]-p[1]*q[0] for p, q in zip(poly, poly[1:]+poly[:1]))
    lo, hi = Q(0), Q(1)
    sign = 1 if signed > 0 else -1
    for p, q in zip(poly, poly[1:]+poly[:1]):
        va, vb = sign*_cross(p, q, a), sign*_cross(p, q, b)
        if va < 0 and vb < 0:
            return None
        if va < 0 <= vb:
            lo = max(lo, va/(va-vb))
        elif vb < 0 <= va:
            hi = min(hi, va/(va-vb))
    if lo >= hi:
        return None
    return tuple(tuple(a[i]+t*(b[i]-a[i]) for i in (0, 1)) for t in (lo, hi))

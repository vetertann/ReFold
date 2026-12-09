"""Independent saved-artifact audit for the optional PROXY rectangle family.

This reader imports no allocator or map constructor.  It reconstructs material
incidence and original source joints from saved face cycles and original tree
data, then measures each saved affine face map.  It does not certify source
menus, M/V choices, layer order, or a folding motion.
"""

from __future__ import annotations

from fractions import Fraction as Q

class InternalEdgeArtifactError(ValueError):
    """The serialized material/map artifact fails an independent obligation."""

def _require(condition, message):
    if not condition:
        raise InternalEdgeArtifactError(message)

def _q(value):
    _require(not isinstance(value, bool), 'boolean is not an exact coordinate')
    try:
        return Q(str(value))
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise InternalEdgeArtifactError('nonfinite or malformed exact number') from error

def _point(value):
    _require(isinstance(value, (list, tuple)) and len(value) == 2,
             'expected a two-dimensional exact point')
    return tuple(_q(x) for x in value)

def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def _area(points):
    return abs(sum(a[0]*b[1]-a[1]*b[0]
                   for a, b in zip(points, points[1:]+points[:1])))/2

def _value(line, point):
    return line[0]*point[0]+line[1]*point[1]+line[2]

def _clip(polygon, line):
    """Exact clipping of a convex face by a closed affine half-plane."""
    if not polygon:
        return []
    result = []
    for a, b in zip(polygon, polygon[1:]+polygon[:1]):
        va, vb = _value(line, a), _value(line, b)
        if va <= 0:
            result.append(a)
        if (va < 0 < vb) or (vb < 0 < va):
            t = va/(va-vb)
            result.append(tuple(a[i]+t*(b[i]-a[i]) for i in (0, 1)))
    return list(dict.fromkeys(result))

"""Independent material/affine/source reader for bounded repeated returns.

This module imports no producer, chart selector, crease emitter or atomizer.
Expected pieces are an exact polygon overlay derived from the actual owner
rectangle, complete recovered roots, original reach and original joint level.
The old reader still owns whole-sheet/river/old-chart/seam/reflection checks.
Source menus are deliberately a separate, explicit fresh invocation.
"""

from __future__ import annotations

from .internal_edge_allocation_audit import _require, _area, _clip

def _polygon_intersection(first, second):
    """Independent exact convex polygon intersection, including face interiors."""
    signed = sum(a[0]*b[1]-a[1]*b[0]
                 for a,b in zip(second, second[1:]+second[:1]))
    _require(signed != 0, 'zero-area polygon in repeated-return overlay')
    result = first
    for a,b in zip(second,second[1:]+second[:1]):
        dx,dy=b[0]-a[0],b[1]-a[1]
        line=(dy,-dx,dx*a[1]-dy*a[0])
        if signed < 0:
            line=tuple(-x for x in line)
        result=_clip(result,line)
        if len(result)<3 or not _area(result):
            return []
    return result

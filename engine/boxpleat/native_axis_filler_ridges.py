"""Actual rectangle-style ridges for typed central paper, without a tree edge."""
from fractions import Fraction as Q

from . import internal_edge_allocation as geometry
from .metric_rectangular_packing import MetricPackingError


def axis_filler_ridges(rect,n,*,y_ridge_at_border=True,spend=lambda:None):
    """Reuse minimum-front clipping with only the rectangle's legal free ends.

    A non-square rectangle ends along its longer axis. A square optionally
    treats its true paper boundary as a free return, yielding a Y instead of X.
    These are physical source ridges; no branch depth or semantic identity is
    supplied or inferred.
    """
    if (type(n) is not int or n<4 or n%2 or type(y_ridge_at_border) is not bool
            or len(rect)!=4 or any(type(v) is not int for v in rect)
            or not 0<=rect[0]<rect[2]<=n or not 0<=rect[1]<rect[3]<=n):
        raise MetricPackingError('invalid physical axis filler source rectangle')
    x0,y0,x1,y1=rect
    if not ((x0==n//2-1 and x1==n//2+1) or
            (y0==n//2-1 and y1==n//2+1)):
        raise MetricPackingError('physical axis filler is not centered two-column paper')
    widths=(x1-x0,y1-y0)
    # _sides order is negative/positive X then negative/positive Y.
    forms=[]
    for index,(interior,_,_,form) in enumerate(geometry._sides(rect,n)):
        spend()
        normal=index//2
        free=(not interior and (widths[normal]>widths[1-normal] or
                               (widths[0]==widths[1] and y_ridge_at_border)))
        if not free:forms.append(tuple(map(Q,form)))
    ridges=geometry._ridge_segments(dict(outer_rect=rect,owned_rectangles=[rect]),n,forms=forms)
    for _ in ridges:spend()
    return tuple(sorted(ridges,key=lambda s:(s.p1,s.p2,s.role)))


def axis_filler_ridge_choices(rect,n,spend=lambda:None):
    """Both enabled source styles, coalescing only identical actual ridge sets."""
    choices=[];seen=set()
    for flag in (True,False):
        ridges=axis_filler_ridges(rect,n,y_ridge_at_border=flag,spend=spend)
        if ridges in seen:continue
        seen.add(ridges);choices.append((flag,ridges))
    return tuple(choices)

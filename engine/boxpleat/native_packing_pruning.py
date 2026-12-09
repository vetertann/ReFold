"""Exact optional search obstacles, separate from original material ownership.

The right half is a search obstacle only when an explicitly symmetric packing
requests that policy for an off-axis river. It remains original paper for all
coverage, bank, source and metric checks. No score or physical rule is changed.
"""
from .metric_rectangular_packing import MetricPackingError


def effective_river_occupancy(n, actual_occupied, *, is_symmetric=False,
        on_axis=False, hug_boundaries=False, symmetry_line_obstacles=False,
        spend=lambda count=1: None):
    """Return frozen search obstacles without changing the actual cell set.

    Axis rivers retain their complete domain. Asymmetric/default requests
    likewise keep every original candidate. The explicit half-domain policy
    matches the pinned packer's off-axis symmetry-line obstacle operation.
    """
    flags=(is_symmetric,on_axis,hug_boundaries,symmetry_line_obstacles)
    if type(n) is not int or n<=0 or any(type(flag) is not bool for flag in flags):
        raise MetricPackingError('symmetry search obstacles need an exact square and Boolean options')
    occupied=frozenset(tuple(p) for p in actual_occupied)
    for p in occupied:
        spend()
        if len(p)!=2 or any(type(v) is not int or not 0<=v<n for v in p):
            raise MetricPackingError('symmetry search obstacle lies outside original square')
    if not (is_symmetric and symmetry_line_obstacles and not on_axis and not hug_boundaries):
        return occupied
    if n%2:
        raise MetricPackingError('required half-domain symmetry needs an even square')
    effective=set(occupied)
    for y in range(n):
        for x in range(n//2,n):
            spend()
            effective.add((x,y))
    return frozenset(effective)

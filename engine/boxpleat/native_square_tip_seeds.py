"""Ordinary length-k terminal seeds: a 2k square clipped only by the sheet.

This is a placement preference, not a replacement material allocation. Native
owner admission and complete-pocket coverage still decide which cuts are legal.
"""


def square_tip_center(rect, n, k):
    """Return an integer center whose clipped 2k square is exactly ``rect``."""
    center = []
    for lo, hi in ((rect[0], rect[2]), (rect[1], rect[3])):
        candidates = (lo+k, hi-k, 0, n)
        value = next((c for c in candidates if 0 <= c <= n and
                      max(0, c-k) == lo and min(n, c+k) == hi), None)
        if value is None:
            return None
        center.append(value)
    return tuple(center)

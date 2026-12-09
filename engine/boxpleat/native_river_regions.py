"""Finite native bent-root paths and exact covers of their actual bank masks.

The path is a construction choice, never a reference packing. A bank may be
nonrectangular; each placed original subtree still uses the existing exact
terminal/recursive-collar rule. No material outside the square is introduced.
"""
from fractions import Fraction as Q


def root_path_choice(n, k, index):
    """Unrank an L or two-turn path without replaying earlier placements.

    Integer bank contours come from centre coordinates with half-width phase.
    L and two-turn choices are interleaved, including all square rotations.
    Geometry admission, not the descriptor, establishes that a tube is legal.
    """
    half = Q(k, 2)
    values = sorted((half + i for i in range(1, n-k)),
                    key=lambda v: (abs(2*v-n), v))
    m = len(values)
    if not m or index < 0:
        return None
    sizes = (4*m*m, 2*m*m*(m-1))
    if index >= sum(sizes):
        return None
    common = min(sizes)
    if index < 2*common:
        rank, kind = divmod(index, 2)
    else:
        kind = int(sizes[1] > sizes[0])
        rank = common + index - 2*common
    if kind == 0:
        rotation, rank = divmod(rank, m*m)
        a, b = divmod(rank, m)
        path = [(Q(0), values[b]), (values[a], values[b]), (values[a], Q(n))]
    else:
        rotation, rank = divmod(rank, m*m*(m-1))
        a, rank = divmod(rank, m*(m-1))
        b, c = divmod(rank, m-1)
        c += c >= b
        path = [(Q(0), values[b]), (values[a], values[b]),
                (values[a], values[c]), (Q(n), values[c])]
    for _ in range(rotation):
        path = [(n-y, x) for x, y in path]
    return [[str(x), str(y)] for x, y in path]


def cells_to_rows(cells):
    """Stable JSON unit-cell mask; callers retain original absolute positions."""
    return [list(p) for p in sorted(cells)]


def partial_branch_contacts(row, placed, n, spend):
    """Reject a new branch touching nonincident already owned paper.

    Both complete cell-side contacts and purely corner contacts are checked.
    The new child's material has not been placed yet, so every prior contact
    must belong to its original parent joint. Full joint connectivity remains
    an independent complete-layout gate.
    """
    occupied={}
    for previous in placed:
        for x0,y0,x1,y1 in previous['owned_rectangles']:
            for x in range(x0,x1):
                for y in range(y0,y1):
                    spend();occupied[x,y]=previous
    cells={(x,y) for x0,y0,x1,y1 in row['owned_rectangles']
           for x in range(x0,x1) for y in range(y0,y1)}
    endpoints={row['start'],row['end']}
    for x,y in cells:
        spend()
        if not (0<=x<n and 0<=y<n) or (x,y) in occupied:return False
        for dx in (-1,0,1):
            for dy in (-1,0,1):
                spend()
                previous=occupied.get((x+dx,y+dy))
                if previous is not None and endpoints & {previous['start'],previous['end']}!={row['parent_joint']}:
                    return False
    return True


def bank_rectangle_choice(cells, names, by_name, n, index, spend):
    """One exact-cover choice at the first uncovered cell of a real bank.

    First-cell anchoring removes placement-order permutations. Rectangles are
    whole subtree footprints; their complete child material is retained by the
    existing recursive branch production. No pocket wall becomes a free edge.
    """
    if not cells or not names:
        return None
    ax, ay = min(cells, key=lambda p: (p[1], p[0]))
    # The first uncovered cell must be the lower-left corner of whichever
    # rectangle covers it, since all earlier cells have already been assigned.
    widths = []
    for x in range(ax, n):
        spend()
        if (x, ay) not in cells:
            break
        widths.append(x+1)
    count = 0
    for right in reversed(widths):
        for top in range(ay+1, n+1):
            spend()
            if any((x, top-1) not in cells for x in range(ax, right)):
                break
            rect = [ax, ay, right, top]
            for name in names:
                spend()
                k = by_name[name]['grid_length']
                if min(right-ax, top-ay) < k:
                    continue
                if count == index:
                    return name, rect
                count += 1
    return None

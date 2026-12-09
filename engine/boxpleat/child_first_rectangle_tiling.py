"""Lazy complete child-supported rectangle tilings, including nonslicing ones.

Supports are sufficient numeric dimensions only. Each original edge remains
separate, and retained native charts, complete joints and maps must admit every
layout. The five-region pinwheel is a parameterized ordering prefix; the residual
rectangle search handles any positive child count without quotienting identities.
"""
from itertools import combinations

FAMILY = 'child_first_supported_rectangle_tiling_v1'


def layouts_in(rect, family, spend, stats):
    n = family.n
    x0, y0, x3, y3 = rect
    if not (0 <= x0 < x3 <= n and 0 <= y0 < y3 <= n):
        return
    labels = tuple(index for group in family.groups for index in group)
    support_cache = {}

    def supported(index, box):
        flags = (box[0] == 0, box[2] == n, box[1] == 0, box[3] == n)
        width, height = box[2] - box[0], box[3] - box[1]
        key = (index, flags)
        spend()
        if key not in support_cache:
            counts = tuple(int(index in group) for group in family.groups)
            support_cache[key] = family.table(counts, flags)[0]
        return family.packed.contains(support_cache[key][height], width)

    def assign(boxes, remaining, selected=()):
        spend()
        if not boxes:
            if not remaining:
                yield selected
            return
        # Fail early using every actual box's complete-child dimension menu.
        choices = []
        for position, box in enumerate(boxes):
            allowed = tuple(i for i in remaining if supported(i, box))
            if not allowed:
                return
            choices.append((len(allowed), position, allowed))
        _, position, allowed = min(choices)
        box = boxes[position]
        rest = boxes[:position] + boxes[position + 1:]
        for index in allowed:
            yield from assign(rest, tuple(i for i in remaining if i != index),
                              selected + ((index, box),))

    # No coordinates come from examples. All positive interior cut pairs in the
    # actual pocket are retained; approximately equal spans merely order them.
    if len(labels) == 5:
        def pairs(low, high):
            result = list(combinations(range(low + 1, high), 2))
            spend(len(result))
            return sorted(result, key=lambda p: (
                abs(3 * (p[0] - low) - (high - low)) +
                abs(3 * (p[1] - p[0]) - (high - low)), p))
        for x1, x2 in pairs(x0, x3):
            for y1, y2 in pairs(y0, y3):
                spend()
                boxes = ((x0, y0, x2, y1), (x2, y0, x3, y2),
                         (x1, y2, x3, y3), (x0, y1, x1, y3),
                         (x1, y1, x2, y2))
                for layout in assign(boxes, labels):
                    stats['child_first_nonslicing_layouts'] += 1
                    yield layout, 'five_region_pinwheel'

    def cells(box):
        return frozenset((x, y) for x in range(box[0], box[2])
                         for y in range(box[1], box[3]))

    whole = cells(rect)
    spend(len(whole))

    def residual(remaining, unfilled, selected):
        spend()
        if not remaining:
            if not unfilled:
                stats['child_first_residual_layouts'] += 1
                yield selected, 'supported_residual_rectangles'
            return
        if len(unfilled) < len(remaining):
            return
        ax, ay = min(unfilled, key=lambda p: (p[1], p[0]))
        # Anchoring the lexicographically first cell gives each rectangular
        # partition one construction order, including disconnected residuals.
        boxes = []
        for right in range(ax + 1, x3 + 1):
            for top in range(ay + 1, y3 + 1):
                spend()
                box = (ax, ay, right, top)
                admissible = tuple(i for i in remaining if supported(i, box))
                if not admissible:
                    continue
                mask = cells(box)
                spend(len(mask))
                if mask <= unfilled:
                    boxes.append((-len(mask), box, mask, admissible))
        spend(len(boxes))
        for _, box, mask, admissible in sorted(boxes, key=lambda row: (row[0], row[1])):
            for index in admissible:
                yield from residual(tuple(i for i in remaining if i != index),
                                    unfilled - mask, selected + ((index, box),))
    yield from residual(labels, whole, ())

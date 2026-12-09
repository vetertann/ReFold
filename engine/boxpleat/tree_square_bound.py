"""Necessary square size for the native axial tree-front construction."""
from __future__ import annotations


def tree_metric_square_bound(edges, adjacency):
    """Return the exact weighted diameter and an original-edge witness.

    This bound concerns admissible native axial-front paper. Its owner depth
    functions are minima/maxima of signed unit-axis affine functions, so each
    is 1-Lipschitz in the source L-infinity metric. Complete original-joint
    interfaces glue at the corresponding metric-tree endpoints. Owner depths
    lie in their requested edge intervals and attain the distal endpoints.
    Consequently the complete sheet maps continuously into the metric tree.
    Subdividing a straight source segment at chart boundaries bounds its tree
    image length by the segment's L-infinity length, at most the square side.
    Any two attained tree endpoints therefore have tree distance <= that side.

    These axial-front productions preserve the conditions, and the native
    material/source admission checks them on emitted paper. The unsigned
    contour ownership audit alone does not establish folded reaches. This is
    not a bound for arbitrary origami or other chart grammars. Return fronts
    retain signed unit-axis forms. Semantic path reductions must be validated
    before passing their metric edges here.
    """
    def farthest(start):
        distances = {start: 0}
        parents = {}
        pending = [start]
        while pending:
            joint = pending.pop()
            for edge in adjacency[joint]:
                end = edge['end'] if edge['start'] == joint else edge['start']
                if end in distances:
                    continue
                distances[end] = distances[joint] + edge['grid_length']
                parents[end] = (joint, edge['name'])
                pending.append(end)
        end = min(distances, key=lambda joint: (-distances[joint], joint))
        return end, distances[end], parents

    first, _, _ = farthest(min(adjacency))
    second, distance, parents = farthest(first)
    branches = []
    joint = second
    while joint != first:
        joint, name = parents[joint]
        branches.append(name)
    return dict(rule='native_axial_tree_metric_diameter',
                minimum_grid_size=distance, endpoints=[first, second],
                branches=list(reversed(branches)),
                scope='complete native axial-front tree map on an uncut square',
                sufficiency_claim=False)

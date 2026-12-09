"""Conform a retained-paper subdivision using its existing material seams.

The incoming edge and point maps describe already conformed source polygons.
Only split parents and their incident neighbors can gain source vertices. IDs
are remapped for all retained material; no accepted input is mutated.
"""

from collections import defaultdict

from .native_pose import _check_material_topology, _deadline, _material_topology
from .signed_terminal_audit import mapped


def _on_segment(q, a, b):
    return (all(min(a[k], b[k]) <= q[k] <= max(a[k], b[k]) for k in (0, 1))
            and (q[0]-a[0])*(b[1]-a[1]) == (q[1]-a[1])*(b[0]-a[0]))


def refine_material_topology(bound, refined, parents, deadline):
    """Return exact seam maps for convex subdivisions of the current pieces.

    ``parents`` binds each emitted child to its retained source parent, whose
    affine material map must be unchanged. A new
    vertex on an old edge is inserted into *every* incident parent's children,
    including an unchanged neighbor. Point-only contacts remain in incidence.
    Historical contexts without a complete inventory use the full conformer.
    The caller still checks the complete posed 3D edge/point continuity.
    """
    _deadline(deadline)
    pieces = bound['pieces']
    old_edges, old_incidence = bound.get('edges'), bound.get('incidence')
    if old_edges is None or old_incidence is None:
        return _material_topology(refined, bound['n'], deadline)
    children = defaultdict(list)
    for i, parent in enumerate(parents):
        if refined[i]['map'] != pieces[parent]['map']:
            return _material_topology(refined, bound['n'], deadline)
        children[parent].append(i)
    # Only inventories of the actual incoming polygons can be inherited.
    # Incomplete historical maps are recoverable; no validity gate is waived.
    for parent, piece in enumerate(pieces):
        source = piece['source']
        if (not children[parent] or 'flat_exact' not in piece
                or any(parent not in old_incidence.get(q, ()) for q in source)
                or any(parent not in old_edges.get(tuple(sorted((a, b))), ())
                       for a, b in zip(source, source[1:]+source[:1]))):
            return _material_topology(refined, bound['n'], deadline)
    changed = {parent for parent, ids in children.items()
               if len(ids) != 1 or refined[ids[0]]['source'] != pieces[parent]['source']}
    candidates = {}
    for parent in changed:
        _deadline(deadline)
        candidates[parent] = {q for i in children[parent] for q in refined[i]['source']}
    # Each original edge is already atomic. Its ownership list supplies all
    # neighbors of a newly introduced crossing, without searching other paper.
    additions = defaultdict(set)
    for parent in changed:
        source = pieces[parent]['source']
        for q in candidates[parent]-set(source):
            for a, b in zip(source, source[1:]+source[:1]):
                if _on_segment(q, a, b):
                    for neighbor in old_edges[tuple(sorted((a, b)))]:
                        additions[neighbor].add(q)
    affected = changed | set(additions)
    for parent in affected:
        _deadline(deadline)
        points = candidates.get(parent, set(pieces[parent]['source'])) | additions[parent]
        for i in children[parent]:
            piece = refined[i]
            source, conformed = piece['source'], []
            for a, b in zip(source, source[1:]+source[:1]):
                axis = 0 if a[0] != b[0] else 1
                cuts = [((q[axis]-a[axis])/(b[axis]-a[axis]), q)
                        for q in points if q != b and _on_segment(q, a, b)]
                conformed.extend(q for _, q in sorted(cuts))
            piece['source'] = conformed
            piece['flat_exact'] = [mapped(piece['map'], q) for q in conformed]
    # Keep existing seam geometry and remap retained IDs. Remove the affected
    # parents' old contributions before inserting their conformed children.
    retained = {parent: ids[0] for parent, ids in children.items() if parent not in affected}
    edges = defaultdict(list, ((edge, [retained[i] for i in ids if i in retained])
                              for edge, ids in old_edges.items()))
    edges = defaultdict(list, ((edge, ids) for edge, ids in edges.items() if ids))
    incidence = defaultdict(set, ((q, {retained[i] for i in ids if i in retained})
                                 for q, ids in old_incidence.items()))
    incidence = defaultdict(set, ((q, ids) for q, ids in incidence.items() if ids))
    for parent in affected:
        for i in children[parent]:
            source = refined[i]['source']
            for q in source:
                incidence[q].add(i)
            for a, b in zip(source, source[1:]+source[:1]):
                edges[tuple(sorted((a, b)))].append(i)
    # Match the full conformer's ascending panel-ID ownership order.
    for ids in edges.values():
        ids.sort()
    _check_material_topology(refined, bound['n'], edges, incidence, deadline)
    return edges, incidence

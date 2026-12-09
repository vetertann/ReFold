"""Exact readback of separate native attachment lines on signed paper.

Ownership and branch incidence, rather than the constructor's hinge claims,
define the interfaces. This geometric witness is not a layer proof. Final
admission additionally consumes the existing full material and replay checks.
"""
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json

from .grid_limits import NATIVE_GRID_CAP
from .internal_edge_allocation import _interfaces
from .internal_edge_allocation_audit import _area, _clip, _point, _q
from .native_folded_metrics import _convex_material_polygon, _segment_in_polygon
from .regional_pleats import _intersections
from .signed_terminal_audit import label_closure, mapped


def _need(value, reason):
    if not value:
        raise ValueError(reason)


def _hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                             allow_nan=False).encode()).hexdigest()


def _merge(parts):
    result = []
    for lo, hi in sorted(parts):
        _need(lo < hi, 'zero-length attachment interval')
        if result and lo <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], hi))
        else:
            result.append((lo, hi))
    return tuple(result)


def _components(rows):
    """Closed source networks, including intersections inside longer segments."""
    unseen = set(range(len(rows)))
    result = []
    while unseen:
        pending = [min(unseen)]; unseen.remove(pending[0]); group = []
        while pending:
            i = pending.pop(); group.append(i)
            adjacent = [j for j in unseen if _intersections(rows[i][1], rows[j][1])]
            unseen.difference_update(adjacent); pending.extend(adjacent)
        result.append(sorted(group))
    return result


def _source(raw):
    n = raw['packing']['grid_size']
    _need(type(n) is int and 0 < n <= NATIVE_GRID_CAP, 'invalid native square')
    allocations = raw['allocations']
    _need(isinstance(allocations, list) and allocations, 'missing complete native owners')
    names = [a['branch'] for a in allocations]
    _need(all(isinstance(s, str) and s for s in names) and len(set(names)) == len(names),
          'duplicate or malformed native owner')
    incident = defaultdict(set)
    for a in allocations:
        _need(isinstance(a['start'], str) and isinstance(a['end'], str) and
              a['start'] != a['end'], 'invalid native branch endpoints')
        _need(_q(a['grid_length']) > 0, 'invalid native branch length')
        for node in (a['start'], a['end']):
            incident[node].add(a['branch'])
        _need(a['owned_rectangles'], 'native owner has no material')
        for rect in a['owned_rectangles']:
            _need(isinstance(rect, (list, tuple)) and len(rect) == 4 and
                  all(type(v) is int for v in rect) and
                  0 <= rect[0] < rect[2] <= n and 0 <= rect[1] < rect[3] <= n,
                  'native ownership must use bounded integral rectangles')
    recovery = raw['packing']['recovery']
    branches = recovery['source_tree']['children']
    ledger = {b['name']: b for b in branches}
    _need(len(ledger) == len(branches) and set(ledger) == set(names),
          'native owner inventory differs from source tree')
    for a in allocations:
        b = ledger[a['branch']]
        _need((a['start'], a['end']) == (b['start'], b['end']),
              'native owner incidence differs from source tree')
        _need(_q(a['grid_length']) == _q(b['length'])*_q(recovery['source_to_grid_scale']),
              'native owner length differs from source tree')
    # This reader derives every true two-sided boundary from complete cells.
    interfaces = _interfaces(allocations, n, require_joint_connected=False)
    joints = defaultdict(list)
    for joint, owners, segment in interfaces:
        joints[joint].append((owners, segment))
    _need(set(joints) == {j for j, owners in incident.items() if len(owners) > 1},
          'native material omits an incident joint')
    return n, allocations, incident, joints


def _faces(fold, n):
    factor = Q(1) if 'grid_size' in fold else Q(n)
    if 'grid_size' in fold:
        _need(_q(fold['grid_size']) == n, 'signed square differs from native square')
    points = [tuple(v*factor for v in _point(p)) for p in fold['vertices_coords']]
    polygons = [_convex_material_polygon(points, face, Q(n)) for face in fold['faces_vertices']]
    _need(polygons and sum(map(_area, polygons), Q(0)) == n*n,
          'signed source faces omit or repeat paper')
    edges, labels = fold['edges_vertices'], fold['edges_assignment']
    _need(len(edges) == len(labels) and
          all(isinstance(e, (list, tuple)) and len(e) == 2 and
              all(type(v) is int and 0 <= v < len(points) for v in e) for e in edges),
          'malformed signed source edges')
    maps, incidence, _ = label_closure(fold, points)
    signed = {tuple(sorted(e)): label for e, label in zip(edges, labels)}
    _need(len(signed) == len(edges) and set(signed) == set(incidence),
          'signed graph differs from source faces')
    for (a, b), ids in incidence.items():
        boundary = any(points[a][d] == points[b][d] and points[a][d] in (0, n) for d in (0, 1))
        _need((signed[a, b] == 'B') == boundary and len(ids) == (1 if boundary else 2),
              'signed paper has a slit or nonmanifold edge')
    return polygons, maps


def _owner_pieces(allocations, polygons):
    pieces = defaultdict(list)
    for a in allocations:
        for fi, poly in enumerate(polygons):
            for x0, y0, x1, y1 in a['owned_rectangles']:
                clipped = poly
                for line in ((-1, 0, x0), (1, 0, -x1), (0, -1, y0), (0, 1, -y1)):
                    clipped = _clip(clipped, line)
                if clipped and _area(clipped) > 0:
                    pieces[a['branch']].append((fi, clipped))
    return pieces


def _occurrences(owners, segment, pieces, maps):
    a, b = segment.p1, segment.p2
    axis = 0 if a[0] != b[0] else 1
    delta = b[axis]-a[axis]
    occurrences = []
    for owner in owners:
        own = []
        for fi, poly in pieces[owner]:
            clipped = _segment_in_polygon(a, b, poly)
            if clipped is None:
                continue
            lo, hi = sorted((p[axis]-a[axis])/delta for p in clipped)
            own.append((lo, hi, fi, clipped))
        events = sorted({Q(0), Q(1)} | {v for row in own for v in row[:2]})
        for lo, hi in zip(events, events[1:]):
            mid = (lo+hi)/2
            _need(sum(s <= mid <= t for s, t, _, _ in own) == 1,
                  'attachment lacks exactly one complete material side: '+owner)
        for lo, hi, fi, src in own:
            occurrences.append(dict(owner=owner, face=fi, source=src,
                                    image=tuple(mapped(maps[fi], p) for p in src), lo=lo, hi=hi))
    # Across all source subdivisions, BOTH actual owner sides must coincide.
    events = sorted({r[k] for r in occurrences for k in ('lo', 'hi')})
    for lo, hi in zip(events, events[1:]):
        mid = (lo+hi)/2
        sides = [r for r in occurrences if r['lo'] <= mid <= r['hi']]
        _need(len(sides) == 2 and {r['owner'] for r in sides} == set(owners),
              'attachment does not have two incident material sides')
        for t in (lo, hi):
            p = tuple(a[d]+t*(b[d]-a[d]) for d in (0, 1))
            _need(mapped(maps[sides[0]['face']], p) == mapped(maps[sides[1]['face']], p),
                  'attachment material sides separate after folding')
    return occurrences


def _image_interval(rows, origin, tangent, axis):
    parts = []
    for row in rows:
        a, b = row['image']
        _need(a != b and all((p[0]-origin[0])*tangent[1] ==
                            (p[1]-origin[1])*tangent[0] for p in (a, b)),
              'complete attachment images do not share one exact nonzero support')
        parts.append(tuple(sorted((a[axis], b[axis]))))
    merged = _merge(parts)
    _need(len(merged) == 1, 'complete folded attachment interval has a gap')
    return merged[0]


def verify_folded_attachments(fold, native_packing, *, physical_check=None):
    """Return geometry evidence; ``valid`` also requires verified physical input.

    The optional evidence is supplied by normal signed-base admission after its
    material check and independent certificate replay, never read from packing.
    """
    result = dict(schema='native_folded_attachment_proof_v1', geometry_valid=False,
                  valid=False, joints=[], reason=None, physical_folding_sequence_proved=False)
    try:
        raw = native_packing.to_dict() if hasattr(native_packing, 'to_dict') else native_packing
        n, allocations, incident, joints = _source(raw)
        polygons, maps = _faces(fold, n)
        pieces = _owner_pieces(allocations, polygons)
        for joint, rows in sorted(joints.items()):
            components = _components(rows)
            actual = [_occurrences(owners, segment, pieces, maps) for owners, segment in rows]
            _need({r['owner'] for group in actual for r in group} == incident[joint],
                  'complete attachment omits an incident owner: '+joint)
            witness = dict(joint=joint, source_component_count=len(components),
                           incident_owners=sorted(incident[joint]), interfaces=[])
            for (owners, segment), occurrences in zip(rows, actual):
                witness['interfaces'].append(dict(owners=list(owners),
                    source_segment_grid_exact=[list(map(str, p)) for p in (segment.p1, segment.p2)],
                    occurrences=[dict(owner=r['owner'], face=r['face'],
                        source_segment_grid_exact=[list(map(str, p)) for p in r['source']],
                        folded_segment_grid_exact=[list(map(str, p)) for p in r['image']]) for r in occurrences]))
            if len(components) > 1:
                flat = [r for group in actual for r in group]
                origin, end = flat[0]['image']; tangent = tuple(b-a for a, b in zip(origin, end))
                axis = 0 if tangent[0] else 1
                target = _image_interval(flat, origin, tangent, axis)
                for component in components:
                    _need(_image_interval([r for i in component for r in actual[i]], origin, tangent, axis) == target,
                          'separate attachment components have unequal full folded intervals: '+joint)
                for owner in incident[joint]:
                    _need(_image_interval([r for r in flat if r['owner'] == owner], origin, tangent, axis) == target,
                          'incident owner has an incomplete folded joint interval: '+owner)
                witness.update(full_interval_images_equal=True,
                    folded_interval_grid_exact=[[str(v) for v in p] for p in (
                        tuple(origin[d]+(target[0]-origin[axis])*tangent[d]/tangent[axis] for d in (0, 1)),
                        tuple(origin[d]+(target[1]-origin[axis])*tangent[d]/tangent[axis] for d in (0, 1)))])
            result['joints'].append(witness)
        result.update(geometry_valid=True, square_grid=n, source_fold_sha256=_hash(fold),
                      complete_two_sided_interfaces=True)
        if physical_check is None:
            result['reason'] = 'awaiting verified complete material and layer certificate replay'
            return result
        material = physical_check['material']
        _need(material.get('valid') is True and material.get('source_fold_sha256') == _hash(fold)
              and material.get('square_grid') == n and
              material.get('material', {}).get('complete_connected_uncut_square') is True and
              physical_check.get('complete_square') is True,
              'missing or stale complete-square material evidence')
        replay = physical_check['certificate_replay']
        _need(physical_check.get('global_layers_checked') is True and replay.get('valid') is True,
              'complete layer certificate replay was not accepted')
        result.update(valid=True, reason=None, complete_material_verified=True,
                      global_layers_checked=True, certificate_replay=replay,
                      material_evidence_reused=True)
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError) as error:
        result['reason'] = str(error) or type(error).__name__
    return result

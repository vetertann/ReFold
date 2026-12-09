"""Finite exact anchors from actual semantic MAIN source contours and banks.

The planner never invents a box or maps coordinates into a folded state. Its
consumer must bind each source-point witness through the actual current panel
maps, execute the bounded crease and retain ordinary material/admission gates.
"""

from collections import defaultdict

from fractions import Fraction as Q

from hashlib import sha256

import json

from .native_pose import PoseStop, _deadline, _material_topology

SCHEMA = 'native_actual_source_anchor_policy_v1'

def _need(ok, reason):
    if not ok:
        raise PoseStop('source_anchor_policy', reason, unknown=True)

def _q(value):
    _need(not isinstance(value, bool), 'boolean is not a source coordinate')
    try:
        return Q(str(value))
    except (ValueError, TypeError, ZeroDivisionError) as error:
        raise PoseStop('source_anchor_policy', 'malformed exact source coordinate', unknown=True) from error

def _point(value):
    _need(isinstance(value, (tuple, list)) and len(value) == 2, 'source anchor requires a two-dimensional point')
    return tuple(map(_q, value))

def _cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])

def _on(p, a, b):
    return _cross(a, b, p) == 0 and all(min(a[k], b[k]) <= p[k] <= max(a[k], b[k]) for k in (0, 1))

def _contains(poly, p):
    turns = [_cross(a, b, p) for a, b in zip(poly, poly[1:]+poly[:1])]
    return all(t >= 0 for t in turns) or all(t <= 0 for t in turns)

def _auxiliary(piece):
    return piece.get('auxiliary_id') is not None or piece.get('material_role') == 'auxiliary'

def _signed_area(poly):
    return sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(poly, poly[1:]+poly[:1]))

def _direction(a, b):
    _need(a != b and (a[0] == b[0] or a[1] == b[1]),
          'actual source boundary is outside the supported axial flap/river class')
    return (Q((b[0] > a[0])-(b[0] < a[0])), Q((b[1] > a[1])-(b[1] < a[1])))

def _dir_index(a, b):
    return {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}[_direction(a, b)]

def _reduce(vertices, closed):
    points = list(vertices)
    changed = True
    while changed:
        changed = False
        for i in range(len(points)):
            if not closed and i in (0, len(points)-1):
                continue
            a, b, c = points[i-1], points[i], points[(i+1) % len(points)]
            if _cross(a, b, c) == 0 and _on(b, a, c):
                points.pop(i)
                changed = True
                break
    _need(len(points) >= (4 if closed else 2), 'source boundary has no nondegenerate axial span')
    if closed:
        start = min(range(len(points)), key=lambda i: points[i])
        points = points[start:]+points[:start]
    return points

def _source_contours(bound, main_ids, deadline):
    # Reuse the full uncut-paper atomizer, on copies: source interfaces and
    # point-only contacts survive, and no caller dictionary is mutated.
    pieces = [dict(p, source=[_point(q) for q in p['source']]) for p in bound['pieces']]
    edges, _ = _material_topology(pieces, _q(bound['n']), deadline)
    atoms = {}
    selected = set(main_ids)
    for i in main_ids:
        _deadline(deadline)
        poly = pieces[i]['source']
        if _signed_area(poly) < 0:
            poly = list(reversed(poly))
        for a, b in zip(poly, poly[1:]+poly[:1]):
            incidence = edges[tuple(sorted((a, b)))]
            if len(selected.intersection(incidence)) == 1:
                _direction(a, b)
                _need((a, b) not in atoms, 'duplicate directed MAIN boundary atom')
                atoms[a, b] = i
    _need(bool(atoms), 'original semantic MAIN owner has no actual source contour')
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for a, b in atoms:
        outgoing[a].append((a, b))
        incoming[b].append((a, b))
    _need(set(outgoing) == set(incoming) and all(len(outgoing[q]) == len(incoming[q]) for q in outgoing),
          'MAIN source contour is not balanced')
    successor = {}
    for a, b in atoms:
        _deadline(deadline)
        reverse = _dir_index(b, a)
        choices = outgoing[b]
        # Immediately clockwise from the incoming reverse halfedge keeps MAIN
        # on the left. At a point touch this separates the two genuine loops.
        _need(len({_dir_index(c, d) for c, d in choices}) == len(choices),
              'MAIN contour has overlapping outgoing halfedges')
        next_edge = min(choices, key=lambda e: (reverse-_dir_index(*e)) % 4)
        _need((reverse-_dir_index(*next_edge)) % 4 != 0, 'MAIN source contour backtracks through a slit')
        successor[a, b] = next_edge
    _need(len(set(successor.values())) == len(atoms), 'MAIN point-contact halfedges have ambiguous continuation')
    seen, loops = set(), []
    for start in sorted(atoms):
        if start in seen:
            continue
        edge, vertices = start, []
        while edge not in seen:
            _deadline(deadline)
            seen.add(edge)
            vertices.append(edge[0])
            edge = successor[edge]
        _need(edge == start, 'MAIN source contour joins a different halfedge loop')
        loops.append(_reduce(vertices, True))
    return pieces, atoms, sorted(loops, key=tuple)

def _segment_witness(a, b, atoms):
    direction = _direction(a, b)
    axis = 0 if direction[0] else 1
    intervals, normals, piece_ids = [], set(), set()
    for (c, d), pid in atoms.items():
        if _cross(a, b, c) or _cross(a, b, d):
            continue
        lo, hi = max(min(a[axis], b[axis]), min(c[axis], d[axis])), min(max(a[axis], b[axis]), max(c[axis], d[axis]))
        if lo < hi:
            intervals.append((lo, hi))
            v = _direction(c, d)
            normals.add((-v[1], v[0]))
            piece_ids.add(pid)
    cursor = min(a[axis], b[axis])
    for lo, hi in sorted(intervals):
        _need(lo <= cursor, 'named source bank has a gap in the actual MAIN contour')
        cursor = max(cursor, hi)
    _need(cursor == max(a[axis], b[axis]) and len(normals) == 1,
          'source segment is not covered by one actual inward MAIN contour')
    return next(iter(normals)), sorted(piece_ids)

def _walk_domain(paths, atoms, unit, inset, n, deadline):
    """Finite raw attempts, including literal short-corner source variants."""
    for path in paths:
        for orientation in (1, -1):
            vertices = path['vertices'] if orientation == 1 else list(reversed(path['vertices']))
            segments = list(zip(vertices, vertices[1:]+(vertices[:1] if path['closed'] else [])))
            for edge_index, (a, b) in enumerate(segments):
                _deadline(deadline)
                length = abs(b[0]-a[0])+abs(b[1]-a[1])
                count = int(length/unit)
                steps = range(count+1) if not path['closed'] and edge_index == len(segments)-1 else range(count)
                inward, boundary_ids = _segment_witness(a, b, atoms)
                for step in steps:
                    _deadline(deadline)
                    terminal = step == count
                    along = _direction(a, b)
                    q = tuple(a[k]+step*unit*along[k] for k in (0, 1))
                    corner = step == 0 or terminal
                    geometric_corner = corner and q in path.get('geometric_corners', path['vertices'])
                    named_tip = corner and path['bank_name'] is not None
                    far = a if terminal else b
                    if terminal:
                        along = tuple(-v for v in along)
                    available = abs(far[0]-q[0])+abs(far[1]-q[1])
                    border = any(far[k] in (0, n) for k in (0, 1))
                    forward = Q(0)
                    if corner:
                        forward = 2*unit
                        if available < forward:
                            lower = min(inset, available)
                            upper = available if border else max(lower, available-inset)
                            forward = (lower+upper)/2
                    base = dict(path=path, orientation=orientation, q=q, inward=inward,
                        along=along, corner=corner, terminal=terminal, available=available,
                        geometric_corner=geometric_corner, named_bank_tip=named_tip,
                        border=border, boundary_ids=boundary_ids)
                    if named_tip and not geometric_corner:
                        # An authoritative named-bank segment endpoint is a
                        # tip in the source helper even when geometrically
                        # collinear. Keep its source rule as an extra variant;
                        # anonymous MAIN refinement points remain noncorners.
                        yield dict(base, forward=Q(0), corner=False, policy='regular_grid_walk')
                        yield dict(base, forward=forward, policy='declared_named_bank_tip')
                    else:
                        yield dict(base, forward=forward, policy='clipped_actual_span')
                    # The pinned helper retains a literal two-step slide when
                    # a nonterminal short-edge default remains on paper. Keep
                    # that candidate separately, then require actual MAIN
                    # containment just like every other source proposal.
                    if corner and not terminal and available < 2*unit:
                        literal = tuple(q[k]+inset*inward[k]+2*unit*along[k] for k in (0, 1))
                        if all(0 <= v <= n for v in literal):
                            yield dict(base, forward=2*unit, policy='literal_upstream_corner_forward')

def plan_source_anchors(bound, branch, *, source_unit_grid, inset_grid, banks=(),
                        main_piece_ids=None, cursor=0, limit=None, deadline=None,
                        expected_domain_sha256=None, charge=None):
    """Return a finite page of exact, source-backed inscribed anchor candidates.

    ``source_unit_grid`` is the frozen physical size of one source grid step;
    it is never inferred from later crease intersections. ``inset_grid`` is a
    physical distance in the original source-square coordinates. One attempted
    inscription costs one candidate unit (including rejected outside points).
    ``limit`` paginates these units; it does not relax any admission predicate.
    The caller retains the first three fast locations before using this policy.
    """
    _deadline(deadline)
    unit, inset, n = _q(source_unit_grid), _q(inset_grid), _q(bound['n'])
    _need(unit > 0 and inset > 0 and (n/unit).denominator == 1,
          'source unit/inset must be positive and the frozen source grid must divide the square')
    declared_unit = (bound.get('central_shaping_source') or {}).get('source_unit_grid')
    _need(declared_unit is None or unit == _q(declared_unit),
          'source unit differs from the actual declared source normalization')
    _need(type(cursor) is int and cursor >= 0 and (limit is None or type(limit) is int and limit > 0),
          'source anchor cursor/page limit is invalid')
    canonical = [i for i, p in enumerate(bound['pieces'])
                 if p.get('original_semantic_owner', p['owner']) == branch and not _auxiliary(p)]
    main_ids = canonical if main_piece_ids is None else list(main_piece_ids)
    _need(main_ids and len(set(main_ids)) == len(main_ids) and all(type(i) is int and i in canonical for i in main_ids),
          'source anchor MAIN IDs do not bind original semantic nonauxiliary paper')
    pieces, atoms, loops = _source_contours(bound, main_ids, deadline)
    paths = [dict(name='contour:'+str(i), bank_name=None, closed=True, vertices=poly)
             for i, poly in enumerate(loops)]
    bank_names = set()
    for bank in banks:
        _deadline(deadline)
        name = bank.get('name')
        _need(isinstance(name, str) and name and name not in bank_names, 'named source banks must have unique identities')
        bank_names.add(name)
        rows = bank.get('segments', [bank])
        _need(bool(rows), 'named source bank has no actual segments')
        segments = [(_point(row['p1']), _point(row['p2'])) for row in rows]
        _need(all(a != b for a, b in segments) and all(b == c for (_, b), (c, _) in zip(segments, segments[1:])),
              'named source bank segments are not an ordered continuous chain')
        closed = segments[-1][1] == segments[0][0]
        _need('closed' not in bank or bank['closed'] == closed, 'named source bank closed/open declaration differs from its actual endpoints')
        vertices = [a for a, _ in segments]+([] if closed else [segments[-1][1]])
        paths.append(dict(name='bank:'+name, bank_name=name, joint=bank.get('joint'), role=bank.get('role'),
                          closed=closed, vertices=vertices, geometric_corners=_reduce(vertices, closed)))
    for path in paths:
        vertices = path['vertices']
        _need(all(0 <= q[k] <= n and (q[k]/unit).denominator == 1 for q in vertices for k in (0, 1)),
              'actual source corners/bank endpoints are inconsistent with the frozen source grid')
        for a, b in zip(vertices, vertices[1:]+(vertices[:1] if path['closed'] else [])):
            _segment_witness(a, b, atoms)
    pin = dict(schema=SCHEMA, branch=branch, n=str(n), unit=str(unit), inset=str(inset),
               main=[dict(id=i, source=[list(map(str, q)) for q in pieces[i]['source']]) for i in main_ids],
               paths=[dict(p, vertices=[list(map(str, q)) for q in p['vertices']],
                           geometric_corners=[list(map(str, q)) for q in p.get('geometric_corners', p['vertices'])])
                      for p in paths])
    domain_hash = sha256(json.dumps(pin, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    _need(expected_domain_sha256 is None or expected_domain_sha256 == domain_hash,
          'source anchor cursor belongs to a different actual source domain')
    candidates, examined, rejected = [], 0, 0
    domain = list(_walk_domain(paths, atoms, unit, inset, n, deadline))
    total = len(domain)
    _need(cursor <= total, 'source anchor cursor exceeds the finite actual source domain')
    for index in range(cursor, total):
        if limit is not None and examined >= limit:
            break
        _deadline(deadline)
        if charge is not None:
            charge(1)
        examined += 1
        raw = domain[index]
        path, orientation, q, inward, along, corner, terminal, available, border, forward, boundary_ids = (
            raw[k] for k in ('path', 'orientation', 'q', 'inward', 'along', 'corner', 'terminal', 'available', 'border', 'forward', 'boundary_ids'))
        anchor = tuple(q[k]+inset*inward[k]+forward*along[k] for k in (0, 1))
        containing = [i for i in main_ids if _contains(pieces[i]['source'], anchor)]
        if not containing or not all(0 <= v <= n for v in anchor):
            rejected += 1
            continue
        boundary_ids = [i for i in boundary_ids if _contains(pieces[i]['source'], q)]
        _need(bool(boundary_ids), 'walk point lost its actual MAIN boundary panel witness')
        candidates.append(dict(index=index, source_anchor=anchor, boundary_point=q,
            anchor_policy=raw['policy'],
            containing_piece_ids=containing, boundary_piece_ids=boundary_ids,
            path_id=path['name'], bank_name=path['bank_name'], bank_joint=path.get('joint'), bank_role=path.get('role'),
            forward_orientation=orientation, closed=path['closed'], corner=raw['geometric_corner'],
            named_bank_tip=raw['named_bank_tip'], inscription_corner=corner, open_terminal=terminal,
            far_end_on_paper_border=border, available_source_steps=available/unit,
            source_step_grid=unit, inset_grid=inset, inset_source_steps=inset/unit,
            corner_forward_source_steps=forward/unit, inward_source_direction=inward,
            forward_source_direction=along, main_interior_is_left_of_canonical_boundary=True))
    next_cursor = cursor+examined
    return dict(schema=SCHEMA, source_geometry_class='actual_axial_MAIN_contours_and_named_banks',
        domain_sha256=domain_hash, source_unit_grid=unit, physical_inset_grid=inset,
        original_semantic_owner=branch, main_piece_ids=main_ids,
        contours_exact=[tuple(poly) for poly in loops], candidates=candidates,
        cursor=cursor, next_cursor=next_cursor, total_candidates=total,
        charged_candidate_units=examined, rejected_outside_MAIN=rejected, exhausted=next_cursor == total,
        auxiliary_paper_excluded_from_anchor_domain_only=True,
        virtual_outside_paper_elements_supported=False, old_crease_reuse_supported=False)

"""Bounded source creases on the complete retained native paper.

This is an endpoint constructor, not a motion or layer solver. It refines the
actual source arrangement, retains unedited old relative facet rotations, and
propagates the requested new dihedrals through the entire connected square.
All dual edges, shared source points and explicitly fixed panels must agree.
"""

from collections import defaultdict, deque

from fractions import Fraction as Q

from itertools import combinations

import math

import numpy as np

from .internal_edge_allocation_audit import _area, _point

from .native_internal_bend import _panel_map

from .native_pose import PoseStop, _deadline, _material_topology

from .native_pose_audit import TOL

from .regional_pleats import (Segment, RegionalPleatError, _arrangement,
                             _inside, _intersections, _on, _on_square_side)

def _need(ok, reason, **witness):
    if not ok:
        raise PoseStop('clipped_source_fold', reason, witness=witness or None)

def _frame(piece, positions):
    """Recover a source-oriented proper frame from the incoming actual facet."""
    xyz = np.asarray(positions, float)
    _need(xyz.shape == (len(piece['source']), 3) and np.isfinite(xyz).all(),
          'current state does not bind every source corner')
    mapping = _panel_map(piece, xyz)
    translation = mapping((Q(0), Q(0)))
    u = mapping((Q(1), Q(0)))-translation
    v = mapping((Q(0), Q(1)))-translation
    rotation = np.column_stack((u, v, np.cross(u, v)))
    _need(np.max(abs(rotation.T@rotation-np.eye(3))) < TOL and
          max(np.linalg.norm(mapping(q)-p) for q, p in zip(piece['source'], xyz)) < TOL,
          'current source facet is not rigid and isometric')
    return rotation, translation

def _position(frame, point):
    rotation, translation = frame
    return rotation@np.array([float(point[0]), float(point[1]), 0.])+translation

def _rotation(edge, degrees):
    a, b = edge
    axis = np.array([float(b[0]-a[0]), float(b[1]-a[1]), 0.])
    axis /= np.linalg.norm(axis)
    angle = math.radians(degrees)
    skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]],
                     [-axis[1], axis[0], 0.]])
    return (math.cos(angle)*np.eye(3)+(1-math.cos(angle))*np.outer(axis, axis)
            +math.sin(angle)*skew)

def _refine_segments(original, added, flat_original_edges, deadline):
    """Original edges are already conformed; only new-edge pairs need splits."""
    segments = list(original)+[s for s, _ in added]
    cuts = [{s.p1, s.p2} for s in segments]
    count = len(original)
    pair_tests = dict(new_old=0, new_new=0)
    for j in range(count, len(segments)):
        _deadline(deadline)
        b = segments[j]
        for i in range(j):
            a = segments[i]
            if any(max(a.p1[k], a.p2[k]) < min(b.p1[k], b.p2[k]) or
                   max(b.p1[k], b.p2[k]) < min(a.p1[k], a.p2[k]) for k in (0, 1)):
                continue
            pair_tests['new_old' if i < count else 'new_new'] += 1
            hits = _intersections(a, b)
            if len(hits) == 2:
                if i < count:
                    _need(tuple(sorted((a.p1, a.p2))) in flat_original_edges,
                          'added crease overlaps an existing active crease or paper boundary')
                else:
                    _need(added[i-count][1] == added[j-count][1],
                          'added creases have conflicting dihedrals on an overlapping source interval')
            cuts[i].update(hits); cuts[j].update(hits)
    atoms, activated = {}, set()
    for index, (s, points) in enumerate(zip(segments, cuts)):
        points = sorted(points)
        for a, b in zip(points, points[1:]):
            if index >= count and (a, b) in atoms and atoms[a, b][1] is None:
                activated.add((a, b))
            atoms[a, b] = (s.role, None if index < count else added[index-count][1])
    return atoms, activated, pair_tests

def _parent_face(polygon, originals, old_edges, deadline):
    """Choose a true interior witness; a nonconvex polygon's mean may be outside."""
    a, b = polygon[:2]
    midpoint = tuple((a[k]+b[k])/2 for k in (0, 1))
    inward = (a[1]-b[1], b[0]-a[0])  # arrangement polygons are CCW
    epsilon = Q(1)
    while True:
        _deadline(deadline)
        q = tuple(midpoint[k]+epsilon*inward[k] for k in (0, 1))
        if _inside(q, tuple(polygon)) and not any(_on(q, s) for s in old_edges):
            parents = [i for i, p in enumerate(originals) if _inside(q, tuple(p['source']))]
            _need(len(parents) == 1, 'refined source face has ambiguous original ownership')
            return parents[0]
        epsilon /= 2

def fold_clipped_source(bound, state, source_segments, *, source_window=None,
                        root_piece=0, fixed_piece_ids=(), deadline=None):
    """Return refined bound, geometric endpoint and an explicit evidence event.

    ``source_segments`` contains exact ``p1``, ``p2`` and finite
    ``fold_angle_degrees``. The signed angle rotates the canonical source-left
    facet to the source-right facet about the lexicographically increasing
    source edge, using the right-hand rule. It is an absolute new dihedral,
    not a rotation added to an original crease. An explicitly overlapped old
    subdivision can be activated only when its actual incoming relative facet
    rotation is identity. Old active creases and paper boundaries reject.

    ``source_window`` is an optional convex source polygon containing every
    added segment. It limits crease insertion, never paper or propagation.
    The root keeps its incoming current frame; every child of each original
    ``fixed_piece_ids`` must also stay pointwise fixed. Callers must include
    nonselected owners there. Every old source/owner/provenance field survives;
    the returned parent IDs identify the incoming material subdivision.
    """
    _deadline(deadline)
    old = bound['pieces']
    _need(bool(old) and len(old) == len(state), 'complete current source material is required')
    _need(type(root_piece) is int and 0 <= root_piece < len(old), 'invalid root piece')
    fixed = set(fixed_piece_ids)
    _need(all(type(i) is int and 0 <= i < len(old) for i in fixed), 'invalid fixed source piece')
    frames = [_frame(p, xyz) for p, xyz in zip(old, state)]
    flat_maps = [_panel_map(p, p['flat']) for p in old]
    # Topology conformance works on copies and retains the immutable source map.
    conformed = [dict(p, source=list(p['source'])) for p in old]
    edges, incidence = _material_topology(conformed, bound['n'], deadline)
    _need(sum((_area(p['source']) for p in conformed), Q(0)) == bound['n']**2,
          'incoming source material does not preserve complete square area')
    for q, ids in incidence.items():
        positions = [_position(frames[i], q) for i in ids]
        _need(max((np.linalg.norm(a-b) for a, b in combinations(positions, 2)), default=0.) < TOL,
              'incoming shared source occurrences separate')
    original = [Segment(a, b, 'boundary' if _on_square_side(a, b, bound['n']) else 'material')
                for a, b in sorted(edges)]
    flat_original_edges = {edge for edge, ids in edges.items()
                           if len(ids) == 2 and np.max(abs(
                               frames[ids[0]][0].T@frames[ids[1]][0]-np.eye(3))) < TOL}
    window = None
    if source_window is not None:
        from .native_folded_metrics import _convex_material_polygon
        window = [_point(q) for q in source_window]
        _convex_material_polygon(window, list(range(len(window))), Q(bound['n']))
    added = []
    for row in source_segments:
        _deadline(deadline)
        a, b = sorted((_point(row['p1']), _point(row['p2'])))
        angle = row['fold_angle_degrees']
        _need(type(angle) in (int, float) and math.isfinite(angle) and -180 <= angle <= 180,
              'new dihedral must be finite and within [-180, 180] degrees')
        _need(a != b and all(0 <= v <= bound['n'] for q in (a, b) for v in q),
              'added source segment is empty or outside original paper')
        if window is not None:
            from .native_folded_metrics import _segment_in_polygon
            clipped = _segment_in_polygon(a, b, window)
            _need(clipped == (a, b), 'added source segment escapes the declared source window')
        added.append((Segment(a, b, 'material'), float(angle)))
    _need(added, 'no bounded source crease segments supplied')
    atoms, activated, pair_tests = _refine_segments(original, added, flat_original_edges, deadline)
    try:
        polygons, directed_faces, _ = _arrangement(
            tuple(Segment(a, b, role) for (a, b), (role, _) in sorted(atoms.items())), bound['n'])
    except RegionalPleatError as error:
        raise PoseStop('clipped_source_fold', 'dangling or inconsistent clipped source arrangement: '+str(error)) from error
    refined, parents = [], []
    for polygon in polygons:
        _deadline(deadline)
        parent = _parent_face(polygon, conformed, original, deadline)
        parents.append(parent)
        refined.append(dict(old[parent], id=len(refined), source=list(polygon),
                            flat=np.asarray([flat_maps[parent](q) for q in polygon])))
    edges, incidence = _material_topology(refined, bound['n'], deadline)
    adjacency = defaultdict(list)
    atom_rows = []
    for edge, (role, angle) in sorted(atoms.items()):
        a, b = edge
        if role == 'boundary':
            continue
        left, right = directed_faces[a, b], directed_faces[b, a]
        relative = (frames[parents[left]][0].T@frames[parents[right]][0] if angle is None
                    else _rotation(edge, angle))
        adjacency[left].append((right, edge, relative))
        adjacency[right].append((left, edge, relative.T))
        if angle is not None:
            atom_rows.append(dict(p1=list(map(str, a)), p2=list(map(str, b)),
                                  fold_angle_degrees=angle, source_left_piece=left, source_right_piece=right,
                                  activated_flat_subdivision=edge in activated))
    root = parents.index(root_piece)
    propagated = {root: frames[root_piece]}
    pending = deque([root])
    cycle_error = 0.
    while pending:
        _deadline(deadline)
        i = pending.popleft()
        rotation, translation = propagated[i]
        for j, edge, relative in adjacency[i]:
            next_rotation = rotation@relative
            next_translation = _position(propagated[i], edge[0])-_position((next_rotation, np.zeros(3)), edge[0])
            candidate = next_rotation, next_translation
            if j not in propagated:
                propagated[j] = candidate; pending.append(j)
            else:
                error = max(float(np.max(abs(propagated[j][0]-next_rotation))),
                            float(np.linalg.norm(propagated[j][1]-next_translation)))
                cycle_error = max(cycle_error, error)
                _need(error < TOL, 'clipped source dihedrals have an inconsistent face-dual cycle',
                      source_edge=[[str(v) for v in q] for q in edge], residual=error)
    _need(len(propagated) == len(refined), 'clipped source face dual is disconnected')
    endpoint = [np.asarray([_position(propagated[i], q) for q in p['source']])
                for i, p in enumerate(refined)]
    # Playback binds the actual incoming world frame to the endpoint for every
    # retained facet; this event need not be one global axis/packet rotation.
    # Independent facet interpolation between these endpoints is illustrative,
    # not an established seam-closed or layer-respecting folding trajectory.
    incoming_maps = [_panel_map(p, xyz) for p, xyz in zip(old, state)]
    facet_transforms, replay_error = [], 0.
    for i, parent in enumerate(parents):
        rotation_delta = propagated[i][0]@frames[parent][0].T
        translation_delta = propagated[i][1]-rotation_delta@frames[parent][1]
        facet_transforms.append(dict(piece_id=i, parent_piece_id=parent,
            rotation_delta=rotation_delta.tolist(), translation_delta=translation_delta.tolist()))
        for q, expected in zip(refined[i]['source'], endpoint[i]):
            actual = rotation_delta@incoming_maps[parent](q)+translation_delta
            replay_error = max(replay_error, float(np.linalg.norm(actual-expected)))
    _need(replay_error < TOL, 'facet replay transforms do not reproduce the actual endpoint',
          residual=replay_error)
    seam_error = 0.
    for q, ids in incidence.items():
        positions = [_position(propagated[i], q) for i in ids]
        seam_error = max(seam_error, max((float(np.linalg.norm(a-b)) for a, b in combinations(positions, 2)), default=0.))
    _need(seam_error < TOL, 'clipped source fold separates a shared material seam or point')
    fixed_error = max((float(np.linalg.norm(_position(propagated[i], q)-_position(frames[parent], q)))
                       for i, parent in enumerate(parents) if parent in fixed
                       for q in refined[i]['source']), default=0.)
    _need(fixed_error < TOL, 'clipped source fold moves explicitly fixed source material', residual=fixed_error)
    changed = [i for i, parent in enumerate(parents)
               if max(np.linalg.norm(_position(propagated[i], q)-_position(frames[parent], q))
                      for q in refined[i]['source']) >= TOL]
    result = dict(bound, pieces=refined, edges=edges, incidence=incidence)
    result.pop('exact_overlap_cache', None)
    event = dict(method='native_clipped_source_dihedral_propagation', status='GEOMETRIC_ENDPOINT',
        stage='complete', changed_material=bool(changed), moving_piece_ids=changed,
        moving_owners=sorted({refined[i]['owner'] for i in changed}),
        refinement_parent_piece_ids=parents, original_source_cut_segments=atom_rows,
        activated_flat_subdivision_atoms=[dict(row, incoming_fold_angle_degrees=0.)
                                         for row in atom_rows if row['activated_flat_subdivision']],
        source_segment_geometry_pair_tests=pair_tests,
        facet_transforms=facet_transforms,
        facet_transform_convention='incoming_world_to_endpoint_world',
        maximum_facet_transform_replay_error_grid=replay_error,
        intermediate_facet_interpolation_is_illustrative=True,
        source_window_polygon_exact=None if window is None else [[str(v) for v in q] for q in window],
        root_piece_id=root, fixed_incoming_piece_ids=sorted(fixed),
        maximum_face_dual_cycle_error=cycle_error, maximum_shared_vertex_gap_grid=seam_error,
        maximum_fixed_material_displacement_grid=fixed_error,
        checked_internal_source_atom_count=len(atoms)-sum(role == 'boundary' for role, _ in atoms.values()),
        original_relative_dihedrals_preserved=not bool(activated),
        unedited_original_relative_dihedrals_preserved=True,
        original_dihedral_preservation_scope=('except_explicit_activated_flat_subdivision_atoms'
                                              if activated else 'all_original_source_intervals'),
        complete_original_square_retained=True,
        source_crease_angle_convention='right_hand_canonical_source_left_to_right',
        shaped_global_layers_checked=False, physical_folding_sequence_proved=False,
        continuous_stack_motion_verified=False, source_layer_certificate_scope='original admitted base')
    return result, endpoint, event

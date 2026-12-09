"""Exact-direction branch bends whose new creases stay in source windows.

Only the window must retain a common current plane. Distal owner material may
already be bent. The complete source arrangement transports that material,
retaining its old relative dihedrals and every nonselected owner's position.
"""

from fractions import Fraction as Q

import math

import numpy as np

from .internal_edge_allocation_audit import _area, _clip

from .native_clipped_source_fold import fold_clipped_source

from .native_internal_bend import _panel_map

from .native_pose import PoseStop, _deadline, _material_topology

from .native_pose_audit import TOL

from .repeated_return_audit import _polygon_intersection

from .signed_terminal_audit import mapped

def _need(ok, reason):
    if not ok:
        raise PoseStop('source_window_branch_fold', reason, unknown=True)

def _chart_frame(flat, posed):
    basis = np.column_stack((flat[:, :2], np.ones(len(flat))))
    frame, _, rank, _ = np.linalg.lstsq(basis, posed, rcond=None)
    _need(rank == 3 and np.max(abs(basis@frame-posed)) < TOL,
          'selected source window does not have one current material frame')
    _need(abs(np.linalg.norm(frame[0])-1.) < TOL and abs(np.linalg.norm(frame[1])-1.) < TOL
          and abs(np.dot(frame[0], frame[1])) < TOL,
          'source window frame is not isometric')
    return frame

def _distal_direction(bound, state, branch):
    spec = bound['branches'][branch]
    sense = (1 if spec['tip_level_grid'] > spec['root_level_grid'] else -1)*spec.get('semantic_direction_sign', 1)
    directions = []
    for p, xyz in zip(bound['pieces'], state):
        if p['owner'] == branch and any(abs(q[0]-spec['tip_level_grid']) < TOL for q in p['flat']):
            directions.append(sense*_chart_frame(np.asarray(p['flat']), np.asarray(xyz))[0])
    _need(directions and all(np.linalg.norm(d-directions[0]) < TOL for d in directions),
          'actual distal source panels do not have one semantic xyz tangent')
    return directions[0]

def fold_branch_in_source_window(bound, state, branch, target_azimuth, target_elevation,
                                 window_rectangles_exact, *, deadline=None, inset=.1,
                                 crease_location='root_inset', half_turn_sign=None,
                                 _source_anchor_hint=None):
    """Derive bounded source cuts and return a checked geometric endpoint.

    The caller supplies source-backed, nonoverlapping rectangles, never an
    enclosing box substituted for them. Geometry comes from current window
    facets; the initial direction comes from actual distal facets. Source
    masks, original ownership and all unedited relative dihedrals survive.
    The caller retains its ordinary local CP, exact metric and target gates.
    No shaped layer order or physical trajectory is claimed here.
    """
    from .native_auxiliary_material import moving_material_owners
    _deadline(deadline)
    _need(branch in bound['branches'], 'unknown source window branch')
    _need(len(state) == len(bound['pieces']), 'window state does not bind every source panel')
    _need(all(math.isfinite(v) for v in (target_azimuth, target_elevation, inset))
          and abs(target_elevation) <= 90. and inset > 0., 'invalid exact xyz target or inset')
    _need(crease_location in ('root_inset', 'source_vertex_gap', 'tip_inset'), 'unknown crease location policy')
    _need(half_turn_sign is None or (type(half_turn_sign) in (int, float) and half_turn_sign in (-1, 1)),
          'half-turn side must be an explicit sign')
    pieces = bound['pieces']
    rectangles = [tuple(Q(str(v)) for v in row) for row in window_rectangles_exact]
    initial = _distal_direction(bound, state, branch)
    azimuth, elevation = map(math.radians, (target_azimuth, target_elevation))
    desired = np.array([math.cos(azimuth)*math.cos(elevation), math.sin(azimuth)*math.cos(elevation), math.sin(elevation)])
    metadata = dict(branch=branch, initial_direction_xyz=initial.tolist(), target_direction_xyz=desired.tolist(),
        target_direction_degrees=float(target_azimuth), target_elevation_degrees=float(target_elevation),
        source_window_rectangles_exact=[list(map(str,r)) for r in rectangles],
        source_window_insertion_only=True, axis_policy='exact_target', semantic_plane_axes=[0,1],
        rotation_convention='rodrigues_right_hand_v1', crease_location_policy=crease_location)
    if np.linalg.norm(initial-desired) < TOL:
        _need(half_turn_sign is None, 'half-turn side supplied for an unchanged tangent')
        event = dict(metadata, method='native_clipped_source_dihedral_propagation', status='GEOMETRIC_ENDPOINT',
            changed_material=False, moving_piece_ids=[], moving_owners=[], turn_degrees=0.,
            refinement_parent_piece_ids=list(range(len(pieces))), original_source_cut_segments=[],
            distal_direction_xyz=initial.tolist(), requested_direction_xyz_error=float(np.linalg.norm(initial-desired)),
            facet_transform_convention='incoming_world_to_endpoint_world',
            facet_transforms=[dict(piece_id=i,parent_piece_id=i,rotation_delta=np.eye(3).tolist(),translation_delta=[0.,0.,0.])
                              for i in range(len(pieces))], maximum_facet_transform_replay_error_grid=0.,
            source_window_fragment_count=0, original_relative_dihedrals_preserved=True,
            unedited_original_relative_dihedrals_preserved=True, complete_original_square_retained=True,
            shaped_global_layers_checked=False, physical_folding_sequence_proved=False,
            intermediate_facet_interpolation_is_illustrative=True)
        return bound, state, event
    _need(rectangles and all(len(r) == 4 and 0 <= r[0] < r[2] <= bound['n'] and
                            0 <= r[1] < r[3] <= bound['n'] for r in rectangles),
          'source window rectangles are empty or leave the original square')
    for i, r in enumerate(rectangles):
        _need(all(max(r[0], q[0]) >= min(r[2], q[2]) or max(r[1], q[1]) >= min(r[3], q[3])
                  for q in rectangles[:i]), 'source window rectangles overlap')
    own = [i for i, p in enumerate(pieces) if p['owner'] == branch]
    _need(own, 'source window branch owns no paper')
    previous = [_panel_map(p, xyz) for p, xyz in zip(pieces, state)]
    flat_maps = [_panel_map(p, p['flat']) for p in pieces]
    material = []
    for i in own:
        _deadline(deadline)
        for x0, y0, x1, y1 in rectangles:
            polygon = _polygon_intersection(pieces[i]['source'], [(x0,y0),(x1,y0),(x1,y1),(x0,y1)])
            if polygon and _area(polygon) > 0:
                material.append((i, polygon))
    _need(material, 'source window has no positive-area owned material')
    metadata.update(source_window_owned_area_grid_squared_exact=str(sum((_area(poly) for _,poly in material),Q(0))),
                    original_selected_owner_area_grid_squared_exact=str(sum((_area(pieces[i]['source']) for i in own),Q(0))))
    flat = np.array([flat_maps[i](q) for i, polygon in material for q in polygon])
    posed = np.array([previous[i](q) for i, polygon in material for q in polygon])
    frame = _chart_frame(flat, posed)
    plane_normal = np.cross(frame[0], frame[1]); plane_normal /= np.linalg.norm(plane_normal)
    spec = bound['branches'][branch]
    outward = (1 if spec['tip_level_grid'] > spec['root_level_grid'] else -1)*frame[0]
    metadata.update(current_window_plane_normal=plane_normal.tolist(), window_frame_rows=frame[:2].tolist())
    axis = np.cross(plane_normal, desired-initial)
    if np.linalg.norm(axis) < TOL:
        # A change purely along the window normal leaves every in-plane axis
        # with equal initial/target projections. Choose the current transverse
        # direction so the crease retains longitudinal support separation.
        axis = frame[1].copy()
        metadata['window_crease_axis_rule'] = 'current_transverse_for_normal_only_change'
    else:
        metadata['window_crease_axis_rule'] = 'plane_normal_cross_distal_direction_change'
    _need(np.linalg.norm(axis) > TOL, 'target needs a crease outside the current window plane')
    axis /= np.linalg.norm(axis)
    turn = math.atan2(float(np.dot(axis, np.cross(initial, desired))),
                      float(np.dot(initial, desired)-np.dot(axis, initial)*np.dot(axis, desired)))
    if half_turn_sign is not None:
        _need(abs(abs(math.degrees(turn))-180.) < TOL, 'half-turn side cannot change a partial dihedral')
        turn = float(half_turn_sign)*math.pi
    rotation = (math.cos(turn)*np.eye(3)+(1-math.cos(turn))*np.outer(axis, axis)
                +math.sin(turn)*np.array([[0.,-axis[2],axis[1]],[axis[2],0.,-axis[0]],[-axis[1],axis[0],0.]]))
    _need(np.linalg.norm(rotation@initial-desired) < TOL, 'window-plane crease cannot reach exact distal xyz target')
    normal = np.cross(plane_normal, axis)
    if np.dot(normal, outward) < 0:
        normal = -normal
    longitudinal = float(np.dot(normal, outward))
    _need(longitudinal > TOL, 'exact crease has no outward window separation')
    selected = moving_material_owners(bound, bound['descendants'][branch]) | {branch}
    fixed_ids = [i for i,p in enumerate(pieces) if p['owner'] not in selected]
    _need(fixed_ids, 'source window shaping needs a retained nonselected root frame')
    conformed = [dict(p, source=list(p['source'])) for p in pieces]
    _, incidence = _material_topology(conformed, bound['n'], deadline)
    fixed_support, distal_support = [], []
    for i in own:
        for q in conformed[i]['source']:
            chart, xyz = flat_maps[i](q), previous[i](q)
            owners = {pieces[j]['owner'] for j in incidence[q]}
            if abs(chart[0]-spec['root_level_grid']) < TOL or owners-selected:
                fixed_support.append(float(normal@xyz))
            if abs(chart[0]-spec['tip_level_grid']) < TOL or owners & (selected-{branch}):
                distal_support.append(float(normal@xyz))
    _need(fixed_support and distal_support, 'window crease lacks complete original root or distal support')
    lower, upper = max(fixed_support), min(distal_support)
    level = root_level = lower+inset*longitudinal
    _need(level < upper-TOL, 'window crease cannot keep complete fixed support proximal and distal support moving')
    if crease_location == 'source_vertex_gap':
        critical = sorted({level, upper} | {float(normal@xyz) for xyz in posed if level < float(normal@xyz) < upper})
        gaps = [(b-a,a,b) for a,b in zip(critical,critical[1:]) if b-a > 2*TOL]
        _need(gaps, 'no source-vertex-free window crease interval')
        _, a, b = max(gaps, key=lambda r:(r[0],-r[1])); level = (a+b)/2
    elif crease_location == 'tip_inset':
        level = upper-min(inset*longitudinal,(upper-root_level)/2)
    if _source_anchor_hint is not None:
        from .native_source_anchor_binding import bind_source_anchor
        candidate = bind_source_anchor(bound,branch,_source_anchor_hint,inset=inset,deadline=deadline)
        source_point = candidate['source_anchor']
        images = [previous[i](source_point) for i in candidate['containing_piece_ids']]
        _need(images and all(np.linalg.norm(q-images[0]) < TOL for q in images),
              'source anchor has inconsistent actual material occurrences')
        _need(abs(float((images[0]-posed[0])@plane_normal)) < TOL,
              'source anchor does not lie in the current window plane')
        level = float(normal@images[0])
        _need(root_level-TOL <= level < upper-TOL,
              'source anchor escapes the complete fixed/distal support interval')
        metadata['source_anchor_policy'] = dict(candidate,source_anchor=list(map(str,source_point)))
        metadata['crease_location_policy'] = 'actual_source_contour_inscription'
    # Rationalize one line in the exact shared folded chart, never independent
    # floating lines per facet: shared source crossings must be identical.
    exact_chart = np.array([[float(v) for v in mapped(pieces[i]['map'], q)]
                            for i, polygon in material for q in polygon])
    basis = np.column_stack((exact_chart, np.ones(len(exact_chart))))
    chart_map, _, rank, _ = np.linalg.lstsq(basis, posed, rcond=None)
    _need(rank == 3 and np.max(abs(basis@chart_map-posed)) < TOL,
          'source window has no common exact folded chart')
    a,b,c = (Q(str(float(v))) for v in (normal@chart_map[0],normal@chart_map[1],normal@chart_map[2]-level))
    cuts = {}
    for i, polygon in material:
        _deadline(deadline)
        m = pieces[i]['map']
        line = (a*m[0]+b*m[2],a*m[1]+b*m[3],a*m[4]+b*m[5]+c)
        halves = [_clip(polygon,line),_clip(polygon,tuple(-v for v in line))]
        points = sorted({q for poly in halves for q in poly if line[0]*q[0]+line[1]*q[1]+line[2] == 0})
        if len(points) < 2:
            continue
        p,q = points[0],points[-1]
        tangent = previous[i](q)-previous[i](p); tangent /= np.linalg.norm(tangent)
        along = float(tangent@axis)
        _need(abs(abs(along)-1.) < TOL, 'pulled source crease misses the current physical axis')
        direction = q[0]-p[0],q[1]-p[1]
        distal_left = -direction[1]*line[0]+direction[0]*line[1] > 0
        angle = math.degrees(turn)*(1 if along > 0 else -1)*(-1 if distal_left else 1)
        _need((p,q) not in cuts or abs(cuts[p,q]-angle) < TOL, 'source windows prescribe conflicting dihedrals')
        cuts[p,q] = angle
    _need(cuts, 'exact crease does not cross the actual source window')
    rows = [dict(p1=list(map(str,p)),p2=list(map(str,q)),fold_angle_degrees=angle)
            for (p,q),angle in sorted(cuts.items())]
    result, endpoint, event = fold_clipped_source(bound,state,rows,root_piece=min(fixed_ids),
                                                fixed_piece_ids=fixed_ids,deadline=deadline)
    actual = _distal_direction(result,endpoint,branch)
    _need(np.linalg.norm(actual-desired) < TOL, 'emitted distal source tangent misses exact xyz target')
    pivot = posed[0]+normal*(level-float(normal@posed[0]))
    event.update(metadata, turn_degrees=math.degrees(turn), axis_direction=axis.tolist(),
        axis_point_grid=pivot.tolist(), inset_grid=float(inset),
        fixed_support_maximum=lower,distal_support_minimum=upper,crease_normal_level_grid=level,
        minimum_root_inset_level_grid=root_level,distal_direction_xyz=actual.tolist(),
        requested_direction_xyz_error=float(np.linalg.norm(actual-desired)),source_window_fragment_count=len(rows))
    return result, endpoint, event

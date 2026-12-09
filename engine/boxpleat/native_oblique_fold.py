"""Exact-target shaping by an owner-bounded crease in its current paper plane.

This geometric endpoint uses the admitted folded-sheet XY plane for semantic
azimuths.  It does not certify a layer-respecting path through the base stack.
"""

from itertools import combinations

from fractions import Fraction as Q

import math

import numpy as np

from .internal_edge_allocation_audit import _area, _clip

from .native_internal_bend import _panel_map

def fold_branch_flat(bound, state, branch, target, *, deadline=None, inset=.1,
                     axis_policy='exact_target', target_elevation=None, crease_location='root_inset', half_turn_sign=None,
                     span_fraction=None):
    """Pull one physical crease into actual panels and carry attached children.

    Without ``target_elevation`` the existing exact planar half-turn is retained.
    A numeric elevation requests xyz geometry: the axis lies in the current
    owner plane and perpendicular to target minus initial material tangent.
    The signed angle follows Rodrigues, carrying the actual ancestor frame.

    Exact requested azimuths take precedence over upstream slope clipping.
    A crease that cannot separate the complete fixed seam from the complete
    distal support is unsupported; no target or source dimension is changed.
    ``crease_location='span_fraction'`` places the crease at ``span_fraction``
    of the free span between the complete fixed seam and the distal support.
    All input dictionaries and arrays remain unchanged on rejection.
    """
    from .native_pose import PoseStop, OwnerFrameUnavailable, _deadline, _wrap
    from .native_material_refinement import refine_material_topology
    from .native_pose import mapped
    from .native_pose_audit import TOL

    def need(ok, reason):
        if not ok:
            raise PoseStop('oblique_flat_branch_fold', reason, unknown=True)

    oriented = target_elevation is not None
    _deadline(deadline)
    need(axis_policy in ('exact_target', 'bounded_slope'), 'unknown oblique axis policy')
    need(half_turn_sign is None or (type(half_turn_sign) in (int, float) and half_turn_sign in (-1, 1)),
         'half-turn side must be an explicit sign')
    need(crease_location in ('root_inset', 'source_vertex_gap', 'tip_inset', 'span_fraction'), 'unknown crease location policy')
    need((crease_location == 'span_fraction') == (span_fraction is not None)
         and (span_fraction is None or (type(span_fraction) in (int, float) and 0. < span_fraction < 1.)),
         'a span-fraction crease needs one fraction strictly inside the free span')
    need(branch in bound['branches'], 'unknown oblique fold branch')
    need(math.isfinite(target) and math.isfinite(inset) and inset > 0,
         'oblique target and positive inset must be finite')
    pieces, spec = bound['pieces'], bound['branches'][branch]
    need(len(state) == len(pieces), 'oblique state does not bind every panel')
    if bound.get('central_shaping_source') is not None:
        from .native_central_shaping import central_source_window
        try:
            window = central_source_window(bound, branch, deadline=deadline)
        except (ValueError, KeyError, TypeError) as error:
            raise PoseStop('source_window_binding', str(error), unknown=True) from error
        if window is not None:
            need(axis_policy == 'exact_target', 'source-window folding requires the exact target axis policy')
            from .native_window_branch_fold import fold_branch_in_source_window
            result, endpoint, event = fold_branch_in_source_window(
                bound, state, branch, target, 0. if target_elevation is None else target_elevation,
                window['window_rectangles_exact'], deadline=deadline, inset=inset,
                crease_location=crease_location, half_turn_sign=half_turn_sign)
            event['central_source_window'] = window
            return result, endpoint, event
    own = [i for i, p in enumerate(pieces) if p['owner'] == branch]
    need(own, 'oblique branch has no owned source paper')
    flat = np.concatenate([pieces[i]['flat'] for i in own])
    posed = np.concatenate([state[i] for i in own])
    matrix, _, rank, _ = np.linalg.lstsq(np.column_stack((flat[:, :2], np.ones(len(flat)))), posed, rcond=None)
    need(rank == 3, 'selected owner has no positive-area material frame')
    if np.max(abs(np.column_stack((flat[:, :2], np.ones(len(flat))))@matrix-posed)) >= TOL:
        from .native_clipped_source_fold import _frame as source_facet_frame
        # A valid piecewise-rigid owner may use an existing source window.
        # Malformed or strained incoming paper is not that capability gap.
        for piece, xyz in zip(pieces, state):
            _deadline(deadline)
            try:
                source_facet_frame(piece, xyz)
            except (PoseStop, ValueError) as error:
                raise PoseStop('oblique_flat_branch_fold', str(error), unknown=True) from error
        raise OwnerFrameUnavailable('oblique_flat_branch_fold',
            'selected owner no longer has one rigid material frame', unknown=True)
    need(oriented or np.max(abs(posed[:, 2])) < TOL, 'oblique profile requires one common folded-sheet XY plane')
    if oriented:
        need(axis_policy == 'exact_target' and math.isfinite(target_elevation) and abs(target_elevation) <= 90.,
             'oriented fold requires exact finite azimuth/elevation')
    plane_normal = np.cross(matrix[0], matrix[1])
    need(np.linalg.norm(plane_normal) > TOL and abs(np.linalg.norm(matrix[0])-1.) < TOL
         and abs(np.linalg.norm(matrix[1])-1.) < TOL and abs(np.dot(matrix[0], matrix[1])) < TOL,
         'selected owner does not retain an isometric oriented paper frame')
    plane_normal /= np.linalg.norm(plane_normal)
    outward_sign = 1 if spec['tip_level_grid'] > spec['root_level_grid'] else -1
    semantic_sign = spec.get('semantic_direction_sign', 1)
    outward = outward_sign*matrix[0]
    initial = semantic_sign*outward
    actual = math.degrees(math.atan2(initial[1], initial[0]))
    delta = _wrap(target-actual)
    desired = np.array([math.cos(math.radians(target)), math.sin(math.radians(target)), 0.])
    if oriented:
        desired[:2] *= math.cos(math.radians(target_elevation))
        desired[2] = math.sin(math.radians(target_elevation))
    changed = np.linalg.norm(desired-initial) > TOL if oriented else abs(delta) > TOL
    from .native_auxiliary_material import moving_material_owners
    carried = ((moving_material_owners(bound, bound['descendants'][branch]) if changed
                else set(bound['descendants'][branch]))-{branch})
    event = dict(branch=branch, method='inset_oblique_flat_branch_fold',
        status='GEOMETRIC_ENDPOINT', stage='complete', changed_material=abs(delta) > TOL,
        initial_direction_degrees=actual, target_direction_degrees=float(target),
        distal_direction_degrees=float(target), semantic_plane_axes=[0, 1],
        rotation_convention='rodrigues_right_hand_v1', axis_policy=axis_policy,
        effective_target_direction_degrees=float(target), requested_heading_error_degrees=0.,
        axis_adjustments=[],
        moving_owners=sorted(carried | {branch}), continuous_stack_motion_verified=False,
        source_layer_certificate_scope='original admitted base', slope_policy='exact_target_no_clipping')
    if oriented:
        event.update(method='inset_oriented_branch_fold', semantic_plane_axes=[0, 1],
            changed_material=bool(changed), target_elevation_degrees=float(target_elevation),
            initial_direction_xyz=initial.tolist(), target_direction_xyz=desired.tolist(),
            current_owner_plane_normal=plane_normal.tolist(), owner_frame_rows=matrix[:2].tolist())
    need(half_turn_sign is None or changed, 'half-turn side supplied for an unchanged tangent')
    if not changed:
        event.update(turn_degrees=0., moving_piece_ids=[i for i, p in enumerate(pieces)
                     if p['owner'] in carried | {branch}],
                     axis_point_grid=[0., 0., 0.], axis_direction=[0., 1., 0.])
        return bound, state, event
    axis = initial+desired
    if np.linalg.norm(axis) < TOL:
        axis = np.array([-initial[1], initial[0], 0.])
    axis /= np.linalg.norm(axis)
    if oriented:
        axis = np.cross(plane_normal, desired-initial)
        need(np.linalg.norm(axis) > TOL, 'target needs an axis normal to the current paper plane')
        axis /= np.linalg.norm(axis)
    # Upstream's local x is transverse (direction cross plane normal), local
    # y is the initial semantic tangent. Its active wrapper bounds y/x at 3,
    # removes |y/x| > 10 and snaps slopes within .1 of either diagonal.
    # These optional approximations never change the original semantic target.
    transverse = np.cross(initial, np.array([0., 0., 1.]))
    local_x, local_y = float(np.dot(axis, transverse)), float(np.dot(axis, initial))
    raw_slope = local_y/local_x if abs(local_x) > TOL else None
    adjusted_slope = raw_slope
    if axis_policy == 'bounded_slope':
        need(raw_slope is not None and abs(raw_slope) <= 10.,
             'bounded oblique policy rejects a near-longitudinal crease slope above 10')
        if abs(raw_slope) > 3.:
            adjusted_slope = math.copysign(3., raw_slope)
            event['axis_adjustments'].append('clip_longitudinal_over_transverse_slope_to_3')
        if abs(abs(raw_slope)-1.) < .1:
            adjusted_slope = math.copysign(1., raw_slope)
            event['axis_adjustments'].append('snap_near_diagonal_axis')
        axis = transverse+adjusted_slope*initial
        axis /= np.linalg.norm(axis)
    effective = 2*np.dot(axis, initial)*axis-initial
    effective_heading = math.degrees(math.atan2(effective[1], effective[0]))
    event.update(axis_local_slope_before=raw_slope, axis_local_slope_after=adjusted_slope,
                 effective_target_direction_degrees=effective_heading,
                 distal_direction_degrees=effective_heading,
                 requested_heading_error_degrees=_wrap(effective_heading-target),
                 slope_policy=('exact_target_no_clipping' if axis_policy == 'exact_target' else
                               'local_slope_clip_3_snap_diagonal_tolerance_0.1_reject_above_10'))
    if oriented:
        cosine = float(np.dot(initial, desired)-np.dot(axis, initial)*np.dot(axis, desired))
        sine = float(np.dot(axis, np.cross(initial, desired)))
        turn = math.atan2(sine, cosine)
        if half_turn_sign is not None:
            need(abs(abs(math.degrees(turn))-180.) < TOL, 'half-turn side cannot change a partial dihedral')
            turn = float(half_turn_sign)*math.pi
        rotation = (math.cos(turn)*np.eye(3)+(1-math.cos(turn))*np.outer(axis, axis)
                    +math.sin(turn)*np.array([[0., -axis[2], axis[1]],
                        [axis[2], 0., -axis[0]], [-axis[1], axis[0], 0.]]))
        need(np.linalg.norm(rotation@initial-desired) < TOL, 'oriented crease cannot reach the exact xyz target')
        event.update(turn_degrees=math.degrees(turn), distal_direction_xyz=(rotation@initial).tolist(),
                     effective_target_direction_degrees=float(target), distal_direction_degrees=float(target),
                     requested_heading_error_degrees=0.,
                     slope_policy='exact_xyz_target_no_clipping')
    normal = np.cross(plane_normal, axis) if oriented else np.array([-axis[1], axis[0], 0.])
    if np.dot(normal, outward) < 0:
        normal = -normal
    longitudinal = float(np.dot(normal, outward))
    need(longitudinal > TOL, 'exact oblique target gives no longitudinal crease separation')
    # The entire real fixed seam (including point contacts) stays proximal.
    # Branch-root support is included even at exterior paper boundaries.
    occurrences = {}
    for i, p in enumerate(pieces):
        for q, xyz in zip(p['source'], state[i]):
            occurrences.setdefault(q, []).append((i, np.asarray(xyz)))
    fixed, distal_support = [], []
    for i in own:
        p = pieces[i]
        for q, chart, xyz in zip(p['source'], p['flat'], state[i]):
            owners = {pieces[j]['owner'] for j, _ in occurrences[q]}
            if abs(chart[0]-spec['root_level_grid']) < TOL or owners-({branch}|carried):
                fixed.append(float(np.dot(normal, xyz)))
            if abs(chart[0]-spec['tip_level_grid']) < TOL or owners & carried:
                distal_support.append(float(np.dot(normal, xyz)))
    need(fixed and distal_support, 'oblique crease has no complete root or distal support')
    lower, upper = max(fixed), min(distal_support)
    level = lower+inset*longitudinal
    need(level < upper-TOL,
         'exact oblique crease cannot keep the complete fixed seam proximal and distal support moving')
    root_inset_level = level
    if crease_location == 'source_vertex_gap':
        # Only the normal offset changes. Keep all fixed seams proximal and all
        # distal supports moving; use real source-vertex images to avoid a
        # crease through an existing vertex when another interval is available.
        critical = sorted({level, upper} | {float(np.dot(normal, xyz)) for xyz in posed
                                           if level < float(np.dot(normal, xyz)) < upper})
        gaps = [(b-a, a, b) for a, b in zip(critical, critical[1:]) if b-a > 2*TOL]
        need(gaps, 'no source-vertex-free crease location preserves all supports')
        _, a_gap, b_gap = max(gaps, key=lambda row:(row[0], -row[1]))
        level = (a_gap+b_gap)/2
    elif crease_location == 'tip_inset':
        level = upper-min(inset*longitudinal, (upper-root_inset_level)/2)
    elif crease_location == 'span_fraction':
        level = lower+float(span_fraction)*(upper-lower)
    need(root_inset_level-TOL <= level < upper-TOL, 'crease location escapes the exact support interval')
    pivot = normal*level
    if oriented:
        # The axis passes through the CURRENT owner plane after ancestor turns.
        origin = posed[0]
        pivot = origin+normal*(level-float(np.dot(normal, origin)))
    # Rationalize ONE line in the exact shared folded chart, then compose
    # its coefficients with each exact source-face map. Independent floating
    # panel lines would create distinct crossings on a common material edge.
    chart = np.asarray([[float(v) for v in mapped(pieces[i]['map'], q)]
                        for i in own for q in pieces[i]['source']])
    chart_basis = np.column_stack((chart, np.ones(len(chart))))
    chart_map, _, chart_rank, _ = np.linalg.lstsq(chart_basis, posed, rcond=None)
    need(chart_rank == 3 and np.max(abs(chart_basis@chart_map-posed)) < TOL,
         'selected owner has no rigid common exact folded chart')
    a, b, c = (Q(str(float(v))) for v in
               (np.dot(normal, chart_map[0]), np.dot(normal, chart_map[1]),
                np.dot(normal, chart_map[2])-level))
    previous = [_panel_map(p, q) for p, q in zip(pieces, state)]
    flat_maps = [_panel_map(p, p['flat']) for p in pieces]
    refined, parents, moving, cuts = [], [], [], []
    for i, p in enumerate(pieces):
        _deadline(deadline)
        if p['owner'] == branch:
            m = p['map']
            line = (a*m[0]+b*m[2], a*m[1]+b*m[3], a*m[4]+b*m[5]+c)
            groups = [(_clip(p['source'], line), False),
                      (_clip(p['source'], tuple(-v for v in line)), True)]
            groups = [(poly, flag) for poly, flag in groups if len(poly) >= 3 and _area(poly) > 0]
            need(sum((_area(poly) for poly, _ in groups), Q(0)) == _area(p['source']),
                 'oblique subdivision changed source area')
            points = sorted({q for poly, _ in groups for q in poly
                             if line[0]*q[0]+line[1]*q[1]+line[2] == 0})
            if len(points) >= 2:
                cuts.append(dict(source_face=p['source_face'], p1=list(map(str, points[0])), p2=list(map(str, points[-1]))))
        else:
            groups = [(p['source'], p['owner'] in carried)]
        for poly, flag in groups:
            refined.append(dict(p, id=len(refined), source=list(poly)))
            parents.append(i)
            moving.append(flag)
    need(cuts and any(moving), 'oblique crease has no positive-area distal material')
    edges, incidence = refine_material_topology(bound, refined, parents, deadline)
    result_state = []
    # A 180 degree Rodrigues turn is 2 aa^T-I; avoid a spurious sin(pi) height.
    if not oriented:
        rotation = 2*np.outer(axis, axis)-np.eye(3)
    for i, p in enumerate(refined):
        p['flat'] = np.asarray([flat_maps[parents[i]](q) for q in p['source']])
        current = np.asarray([previous[parents[i]](q) for q in p['source']])
        result_state.append((current-pivot)@rotation.T+pivot if moving[i] else current)
    for q, ids in incidence.items():
        _deadline(deadline)
        positions = [result_state[i][refined[i]['source'].index(q)] for i in ids]
        need(max((np.linalg.norm(a-b) for a, b in combinations(positions, 2)), default=0.) < TOL,
             'oblique fold would separate a shared material edge or point')
    result = dict(bound, pieces=refined, edges=edges, incidence=incidence)
    result.pop('exact_overlap_cache', None)
    event.update(turn_degrees=event.get('turn_degrees', 180. if half_turn_sign is None else 180.*half_turn_sign), inset_grid=float(inset),
        axis_point_grid=pivot.tolist(), axis_direction=axis.tolist(),
        fixed_support_maximum=lower, distal_support_minimum=upper,
        crease_location_policy=crease_location, crease_normal_level_grid=level,
        **({'crease_span_fraction': float(span_fraction)} if span_fraction is not None else {}),
        minimum_root_inset_level_grid=root_inset_level,
        moving_piece_ids=[i for i, flag in enumerate(moving) if flag],
        refinement_parent_piece_ids=parents, original_source_cut_segments=cuts)
    return result, result_state, event

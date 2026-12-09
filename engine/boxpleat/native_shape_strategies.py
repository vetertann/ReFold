"""Exact multi-crease alternatives using the existing retained-paper primitive.

These are geometric endpoints, not certificates of collision-free folding.
Every stage keeps the original source panels and their material identities.
"""

import math

import numpy as np

from .native_oblique_fold import fold_branch_flat

TOL = 1e-8

def _angles(direction):
    return (math.degrees(math.atan2(direction[1], direction[0])),
            math.degrees(math.asin(float(np.clip(direction[2], -1., 1.)))))

def _frame(bound, state, branch):
    from .native_pose import PoseStop
    own = [i for i, p in enumerate(bound['pieces']) if p['owner'] == branch]
    flat = np.concatenate([bound['pieces'][i]['flat'] for i in own])
    posed = np.concatenate([state[i] for i in own])
    basis = np.column_stack((flat[:, :2], np.ones(len(flat))))
    matrix, _, rank, _ = np.linalg.lstsq(basis, posed, rcond=None)
    if rank != 3 or np.max(abs(basis@matrix-posed)) >= TOL:
        raise PoseStop('geometric_fold_strategy', 'owner has no single current paper frame', unknown=True)
    spec = bound['branches'][branch]
    sign = (1 if spec['tip_level_grid'] > spec['root_level_grid'] else -1)
    direction = sign*spec.get('semantic_direction_sign', 1)*matrix[0]
    normal = np.cross(matrix[0], matrix[1])
    return direction/np.linalg.norm(direction), normal/np.linalg.norm(normal)

def _distal_bound(bound, branch, moving):
    """Expose only the previously moving owner tail, retaining its fixed seam.

    The proximal panels acquire a temporary owner solely while the primitive
    identifies the real material interface. They are never removed or moved.
    """
    moving = set(moving)
    existing = {p['owner'] for p in bound['pieces']}
    proximal = '__geometric_proximal__'+branch
    while proximal in existing:
        proximal = '_'+proximal
    pieces = [dict(p, original_semantic_owner=p.get('original_semantic_owner',p['owner']),
                   owner=proximal if p['owner'] == branch and i not in moving else p['owner'])
              for i, p in enumerate(bound['pieces'])]
    return dict(bound, pieces=pieces), proximal

def _admit(validator, bound, state, events, deadline=None):
    if validator is not None:
        from .native_pose import _deadline
        _deadline(deadline)
        check = validator(bound, state, events)
        _deadline(deadline)
        events[-1]['strategy_step_local_admission'] = dict(valid=True,
            contract=check.get('contract'), classification=check.get('classification'))

def _sequence(bound, state, branch, directions, *, deadline, inset, validator=None, planned_steps=None,
              lead_span_fraction=None):
    from .native_auxiliary_material import moving_material_owners
    original = bound
    material_owners = moving_material_owners(original, original['descendants'][branch])
    parents = list(range(len(bound['pieces'])))
    events, moving = [], None
    for step_index, direction in enumerate(directions):
        azimuth, elevation = _angles(direction)
        active, proximal = (bound, None) if moving is None else _distal_bound(bound, branch, moving)
        step = planned_steps[step_index] if planned_steps is not None else None
        side = None
        if step is not None:
            from .native_pose import PoseStop
            initial, normal = _frame(active, state, branch)
            if (np.linalg.norm(initial-step['initial_direction_xyz']) >= TOL or
                    np.linalg.norm(normal-step['initial_normal_xyz']) >= TOL):
                raise PoseStop('geometric_fold_strategy', 'planned fold does not bind the actual transported material frame')
            if abs(abs(step['turn_degrees'])-180.) < TOL:
                axis = np.cross(normal, np.asarray(direction)-initial)
                axis /= np.linalg.norm(axis)
                alignment = float(axis@np.asarray(step['axis_direction']))
                if abs(abs(alignment)-1.) >= TOL:
                    raise PoseStop('geometric_fold_strategy', 'planned half-turn axis differs from the exact material crease')
                side = math.copysign(1., step['turn_degrees']*alignment)
        lead = lead_span_fraction if step_index == 0 else None
        result, proposal, event = fold_branch_flat(active, state, branch, azimuth,
            target_elevation=elevation, deadline=deadline,
            inset=step['inset_grid'] if step is not None else inset, half_turn_sign=side,
            **({'crease_location': 'span_fraction', 'span_fraction': lead} if lead is not None else {}))
        if step is not None:
            tail, _ = _distal_bound(result, branch, event['moving_piece_ids'])
            actual_direction, actual_normal = _frame(tail, proposal, branch)
            if (np.linalg.norm(actual_direction-direction) >= TOL or
                    np.linalg.norm(actual_normal-step['final_normal_xyz']) >= TOL):
                raise PoseStop('geometric_fold_strategy', 'emitted distal material differs from the planned direction or normal')
            event.update(shaping_step_kind=step['kind'],
                         planned_distal_normal_xyz=step['final_normal_xyz'],
                         measured_distal_normal_xyz=actual_normal.tolist())
        refinement = event.get('refinement_parent_piece_ids', list(range(len(result['pieces']))))
        from .native_pose_events import remap_material_events
        events = remap_material_events(events, refinement)
        parents = [parents[i] for i in refinement]
        if proximal is not None:
            result = dict(result, pieces=[dict(p, owner=branch if p['owner'] == proximal else p['owner'])
                                         for p in result['pieces']])
        bound, state = result, proposal
        moving = event['moving_piece_ids']
        event.update(strategy_fold_index=len(events), strategy_fold_count=len(directions))
        events.append(event)
        for retained in events:
            retained['refinement_parent_piece_ids'] = parents
            retained['moving_owners'] = sorted(material_owners)
        _admit(validator, bound, state, events, deadline)
    for event in events:
        event['refinement_parent_piece_ids'] = parents
        event['moving_owners'] = sorted(material_owners)
    return bound, state, events

def fold_branch_strategy(bound, state, branch, target, *, target_elevation=None,
                         strategy='auto', deadline=None, inset=.1, axis_policy='exact_target', validator=None, angle_policy='exact',
                         lead_span_fraction=None):
    """Try one exact fold first, then bounded deterministic crease alternatives.

    Automatic alternatives start from the original material state after a
    support/location failure OR rejection by the local shaped-CP validator.
    Every intermediate multi-fold endpoint is checked before continuing.
    ``single`` preserves the primitive and refuses alternatives.
    Explicit ``shallow_folds`` and ``rotate_bend`` expose the same legal actions.
    Returns events in fold order, with all piece IDs and refinement parents
    bound to the final refined paper, ready for the existing pose exporter.
    ``lead_span_fraction`` places only the first crease along the free span and
    is limited to the explicit ``single``, ``shallow_folds`` and
    ``compact_shallow_folds`` strategies; later creases keep their planned insets.
    """
    from .native_pose import PoseStop, OwnerFrameUnavailable
    strategy = 'rotate_bend' if strategy in ('no_flip', 'NO_FLIP', 2) else strategy
    if angle_policy not in ('exact', 'upstream_legacy'):
        raise ValueError('unknown shallow angle policy')
    if strategy not in ('single', 'auto', 'shallow_folds', 'rotate_bend', 'compact_shallow_folds','source_window'):
        raise ValueError('unknown geometric fold strategy')
    if angle_policy != 'exact' and strategy != 'shallow_folds':
        raise ValueError('legacy angle policy requires explicit shallow_folds')
    if lead_span_fraction is not None and strategy not in ('single', 'shallow_folds', 'compact_shallow_folds'):
        raise ValueError('a span-fraction lead crease needs an explicit single or two-flip strategy')
    lead = {'crease_location': 'span_fraction', 'span_fraction': lead_span_fraction} if lead_span_fraction is not None else {}
    elevation = 0. if target_elevation is None else float(target_elevation)
    if not math.isfinite(target) or not math.isfinite(elevation) or abs(elevation) > 90.:
        raise ValueError('fold target must be finite azimuth and elevation')
    failures = []
    owner_frame_error = None
    if strategy in ('single', 'auto'):
        try:
            result, proposal, event = fold_branch_flat(bound, state, branch, target,
                target_elevation=target_elevation, deadline=deadline, inset=inset, axis_policy=axis_policy, **lead)
            events = [event]
            _admit(validator, result, proposal, events, deadline)
            return result, proposal, events
        except PoseStop as exc:
            if (strategy == 'single' or axis_policy != 'exact_target' or
                    (not isinstance(exc, OwnerFrameUnavailable) and
                     exc.stage not in ('shaped_cp_local_foldability', 'retained_requested_target') and
                     not any(token in str(exc) for token in (
                         'complete fixed seam proximal and distal support moving',
                         'separate a shared material edge or point',
                         'no positive-area distal material')) and
                     exc.stage not in ('source_window_branch_fold', 'clipped_source_fold'))):
                raise
            if isinstance(exc, OwnerFrameUnavailable):
                owner_frame_error = exc
            failures.append(dict(strategy='single', stage=exc.stage, reason=str(exc)))
    elif axis_policy != 'exact_target':
        raise ValueError('multi-fold strategies require exact targets')
    if strategy == 'auto' and failures and owner_frame_error is None and 'complete fixed seam proximal and distal support moving' not in failures[-1]['reason']:
        # A different legal offset can avoid an existing source vertex or
        # incompatible local junction without changing axis or target.
        for location in ('source_vertex_gap', 'tip_inset'):
            try:
                result, proposal, event = fold_branch_flat(bound, state, branch, target,
                    target_elevation=target_elevation, deadline=deadline, inset=inset,
                    axis_policy=axis_policy, crease_location=location)
                events = [event]
                _admit(validator, result, proposal, events, deadline)
                event.update(geometric_strategy='single', strategy_prior_failures=list(failures))
                return result, proposal, events
            except PoseStop as exc:
                if exc.stage == 'pose_budget':
                    raise
                failures.append(dict(strategy='single', crease_location=location,
                                     stage=exc.stage, reason=str(exc)))
    initial_location_failures = list(failures)
    def source_alternative():
        if strategy in ('auto','source_window') and (bound.get('shaping_source') or bound.get('central_shaping_source')):
            from .native_source_anchor_binding import fold_branch_at_source_anchors, source_owner_banks, branch_source_windows
            from .native_window_branch_fold import fold_branch_in_source_window
            for window_index,window in enumerate(branch_source_windows(bound,branch,deadline=deadline)):
                offset_possible = True
                invariant_failures = ('cannot keep complete fixed support proximal',
                    'does not have one current material frame','no positive-area owned material',
                    'no outward window separation','window-plane crease cannot reach exact')
                if window_index == 0 and bound.get('central_shaping_source') and not window.get('central_contraction_applied') is False:
                    offset_possible = not any(any(reason in row['reason'] for reason in invariant_failures) for row in initial_location_failures)
                if strategy == 'source_window' or window_index or not bound.get('central_shaping_source') or window.get('central_contraction_applied') is False:
                    for location in ('root_inset','source_vertex_gap','tip_inset'):
                        try:
                            result,proposal,event = fold_branch_in_source_window(bound,state,branch,target,
                                0. if target_elevation is None else target_elevation,
                                window['window_rectangles_exact'],inset=inset,deadline=deadline,
                                crease_location=location)
                            _admit(validator,result,proposal,[event],deadline)
                            event.update(branch_source_window=window,geometric_strategy='source_window',
                                         strategy_requested_azimuth_degrees=float(target),
                                         strategy_requested_elevation_degrees=elevation, shaping_angle_policy=angle_policy,
                                         strategy_prior_failures=list(failures))
                            return result,proposal,[event]
                        except PoseStop as exc:
                            if exc.stage == 'pose_budget':
                                raise
                            failures.append(dict(strategy='alternate_source_bank',crease_location=location,
                                bank_joint=window.get('adjusted_bank_joint'),stage=exc.stage,reason=str(exc)))
                            if any(reason in str(exc) for reason in invariant_failures):
                                offset_possible = False
                                break
                if not offset_possible:
                    continue
                try:
                    result, proposal, event = fold_branch_at_source_anchors(
                        bound,state,branch,target,0. if target_elevation is None else target_elevation,
                        window['window_rectangles_exact'],source_unit_grid=window['source_unit_grid'],
                        banks=source_owner_banks(bound,branch),inset=inset,deadline=deadline,
                        validator=(None if validator is None else lambda b,s,e: validator(b,s,[e])))
                    event.update(branch_source_window=window, geometric_strategy='source_window',
                                 strategy_requested_azimuth_degrees=float(target),
                                 strategy_requested_elevation_degrees=elevation, shaping_angle_policy=angle_policy,
                                 strategy_prior_failures=list(failures))
                    return result,proposal,[event]
                except PoseStop as exc:
                    if exc.stage == 'pose_budget':
                        raise
                    failures.append(dict(strategy='source_contour_anchor',stage=exc.stage,reason=str(exc),witness=exc.witness))
        return None
    if owner_frame_error is not None:
        alternative = source_alternative()
        if alternative is not None:
            return alternative
        raise owner_frame_error
    if strategy == 'source_window':
        alternative = source_alternative()
        if alternative is not None:
            return alternative
        raise PoseStop('geometric_fold_strategy','no exact actual-source window strategy fits',
                       witness=dict(attempts=failures),unknown=True)
    try:
        initial, normal = _frame(bound, state, branch)
    except PoseStop:
        alternative = source_alternative()
        if alternative is not None:
            return alternative
        raise
    azimuth, altitude = math.radians(target), math.radians(elevation)
    desired = np.array([math.cos(azimuth)*math.cos(altitude),
                        math.sin(azimuth)*math.cos(altitude), math.sin(altitude)])
    projected = desired-np.dot(desired, normal)*normal
    norm = np.linalg.norm(projected)
    choices = ('shallow_folds', 'rotate_bend', 'compact_shallow_folds') if strategy == 'auto' else (strategy,)
    for choice in choices:
        from .native_shallow_policy import plan_shallow_folds, measure_owner_width
        if choice == 'compact_shallow_folds':
            # Retain the pre-existing exact two-flip family when the source's
            # real seam separation admits it with less bend clearance. It is
            # an independently checked native alternative, not the upstream
            # width-depth policy or a relaxation of the physical gates.
            if norm < TOL:
                continue
            planar = projected/norm
            bisector = initial+planar
            if np.linalg.norm(bisector) < TOL or np.linalg.norm(initial-planar) < TOL:
                continue
            directions = [-bisector/np.linalg.norm(bisector), planar]
            if np.linalg.norm(planar-desired) > TOL:
                directions.append(desired)
            plan = dict(steps=None, width_measurement=measure_owner_width(bound, state, branch, initial, normal),
                additional_bend_inset_grid=0., effective_direction_xyz=desired.tolist(), target_error_norm=0.)
        else:
            plan = plan_shallow_folds(initial, normal, desired, bound=bound, state=state,
                branch=branch, strategy=choice, angle_policy=angle_policy, base_inset=inset)
            directions = [np.asarray(step['direction_xyz']) for step in plan['steps']]
        if not directions:
            # An explicit no-op strategy still receives the same real gate.
            result, proposal, event = fold_branch_flat(bound, state, branch, target,
                target_elevation=target_elevation, deadline=deadline, inset=inset)
            events = [event]
            _admit(validator, result, proposal, events, deadline)
            return result, proposal, events
        try:
            result, proposal, events = _sequence(bound, state, branch, directions,
                deadline=deadline, inset=inset, validator=validator, planned_steps=plan['steps'],
                lead_span_fraction=lead_span_fraction)
            for index, event in enumerate(events):
                event.update(geometric_strategy=choice, strategy_fold_index=index,
                    strategy_fold_count=len(events), strategy_requested_azimuth_degrees=float(target),
                    strategy_requested_elevation_degrees=elevation,
                    strategy_prior_failures=failures, shaping_angle_policy=angle_policy,
                    measured_owner_width=plan['width_measurement'],
                    additional_bend_inset_grid=plan['additional_bend_inset_grid'],
                    planned_effective_direction_xyz=plan['effective_direction_xyz'],
                    planned_target_error_norm=plan['target_error_norm'])
            return result, proposal, events
        except PoseStop as exc:
            if exc.stage == 'pose_budget':
                raise
            failures.append(dict(strategy=choice, stage=exc.stage, reason=str(exc)))
    alternative = source_alternative()
    if alternative is not None:
        return alternative
    raise PoseStop('geometric_fold_strategy', 'no exact retained-material crease strategy fits',
                   witness=dict(attempts=failures), unknown=True)

"""Geometric internal bends on one admitted native paper state."""

from collections import defaultdict

from copy import deepcopy

from hashlib import sha256

from pathlib import Path

import itertools

import json

import math

import numpy as np

from shapely.geometry import Polygon, box

from shapely.ops import unary_union

TOL = 1e-8

def audit_geometric_pose(path):
    """Measure saved facets and distal directions without calling the shaper."""
    data = json.loads(Path(path).read_text())
    return _audit_geometric_payload(data)

def _audit_geometric_payload(data):
    """Measure a candidate in memory using the saved-paper audit contract."""
    result = dict(valid=False, mode='geometric', global_layers_checked=False,
                  physical_folding_sequence_proved=False)
    try:
        def need(ok, reason):
            if not ok:
                raise ValueError(reason)
        pieces = data['pieces']
        polygons = [Polygon(p['source_polygon_grid']) for p in pieces]
        n = data['square_grid']
        axes = data.get('semantic_plane_axes', [0, 2])
        need(axes in ([0, 2], [0, 1]), 'unknown semantic plane')
        planar = data.get('shaping_profile') == 'oblique_flat'
        oriented = data.get('shaping_profile') == 'oriented'
        need(not planar or axes == [0, 1], 'oblique profile must bind folded-sheet XY semantics')
        need(all(p.is_valid and p.area > 0 for p in polygons), 'invalid source panel')
        total = sum(p.area for p in polygons)
        need(abs(total-n*n) < TOL and
             unary_union(polygons).symmetric_difference(box(0, 0, n, n)).area < TOL,
             'complete original square coverage failed')
        occurrences = defaultdict(list)
        error = 0.
        for p in pieces:
            src = np.asarray(p['source_polygon_grid'])
            posed = np.asarray(p['posed_polygon_grid'])
            need(src.ndim == 2 and src.shape[1] == 2 and np.isfinite(src).all() and
                 posed.shape == (len(src), 3) and np.isfinite(posed).all(), 'invalid endpoint coordinates')
            need(not planar or np.max(abs(posed[:, 2])) < TOL,
                 'oblique endpoint leaves its declared common semantic plane')
            for i, j in itertools.combinations(range(len(src)), 2):
                error = max(error, abs(float(np.linalg.norm(src[i]-src[j])-
                                             np.linalg.norm(posed[i]-posed[j]))))
            for q, xyz in zip(p['source_polygon_exact'], posed):
                occurrences[tuple(q)].append(xyz)
        gap = max((float(np.linalg.norm(a-b)) for rows in occurrences.values()
                   for a, b in itertools.combinations(rows, 2)), default=0.)
        need(max(error, gap) < TOL, 'material isometry or shared-vertex continuity failed')
        measurements = []
        for name, branch in data['branches'].items():
            roots, tips, headings, directions = [], [], [], []
            sign = 1 if branch['tip_level_grid'] > branch['root_level_grid'] else -1
            for p in pieces:
                if p['owner'] != name:
                    continue
                flat = np.asarray(p['flat_polygon_grid'], float)
                need(flat.shape == (len(p['source_polygon_grid']), 3) and np.isfinite(flat).all(),
                     'invalid retained flat material coordinates')
                posed = np.asarray(p['posed_polygon_grid'])
                root_ids = np.where(abs(flat[:, 0]-branch['root_level_grid']) < TOL)[0]
                tip_ids = np.where(abs(flat[:, 0]-branch['tip_level_grid']) < TOL)[0]
                roots.extend(posed[root_ids])
                tips.extend(posed[tip_ids])
                if len(tip_ids):
                    basis = np.column_stack((flat[:, :2], np.ones(len(flat))))
                    transform, _, rank, _ = np.linalg.lstsq(basis, posed, rcond=None)
                    need(rank == 3, 'degenerate distal source panel')
                    direction = sign*transform[0]
                    need(abs(np.linalg.norm(direction)-1.) < TOL, 'distal tangent is not unit material length')
                    if branch.get('semantic_direction_sign', 1) < 0:
                        direction *= -1
                    directions.append(direction)
                    headings.append(math.degrees(math.atan2(direction[axes[1]], direction[axes[0]])))
            need(roots and tips and headings, 'missing actual branch supports '+name)
            need(all(np.linalg.norm(v-directions[0]) < TOL for v in directions),
                 'distal branch material has inconsistent xyz direction '+name)
            direction = directions[0]
            angle = headings[0]
            need(oriented or all(abs((value-angle+180)%360-180) < TOL for value in headings),
                 'distal branch material has inconsistent heading '+name)
            origin, tip = np.mean(roots, axis=0), np.mean(tips, axis=0)
            delta = tip-origin
            measurements.append(dict(branch=name, requested_material_length_grid=branch['length_grid'],
                distal_direction_degrees=angle, distal_direction_xyz=direction.tolist(),
                distal_elevation_degrees=math.degrees(math.asin(float(np.clip(direction[2], -1., 1.)))) if oriented else None,
                root_to_tip_chord_xyz_grid=float(np.linalg.norm(delta)), root_to_tip_chord_grid=float(np.linalg.norm(delta[axes])),
                root_to_tip_chord_direction_degrees=math.degrees(math.atan2(delta[axes[1]], delta[axes[0]])),
                chord_measurement='difference of means of retained root and distal support occurrences'))
        result.update(valid=True, material_area_grid_squared=total,
            maximum_panel_distance_error_grid=error, maximum_shared_vertex_gap_grid=gap,
            branch_measurements=measurements)
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as exc:
        result['first_failure'] = str(exc)
    return result

def _material_distal_direction(bound, state, branch, deadline=None):
    """Read the actual retained distal facets, independent of a fold proposal."""
    from .native_pose import PoseStop, _deadline
    spec = bound['branches'][branch]
    sense = (1 if spec['tip_level_grid'] > spec['root_level_grid'] else -1)*spec.get('semantic_direction_sign', 1)
    directions = []
    for panel, xyz in zip(bound['pieces'], state):
        _deadline(deadline)
        if panel['owner'] != branch:
            continue
        flat = np.asarray(panel['flat'])
        if not np.any(abs(flat[:, 0]-spec['tip_level_grid']) < TOL):
            continue
        fit, _, rank, _ = np.linalg.lstsq(np.column_stack((flat[:, :2], np.ones(len(flat)))), xyz, rcond=None)
        direction = sense*fit[0]
        if rank != 3 or not np.isfinite(direction).all() or abs(np.linalg.norm(direction)-1.) >= TOL:
            raise PoseStop('retained_requested_target', 'distal material frame cannot be verified: '+branch, unknown=True)
        directions.append(direction)
    if not directions or any(np.linalg.norm(row-directions[0]) >= TOL for row in directions):
        raise PoseStop('retained_requested_target', 'actual distal facets disagree or are absent: '+branch, unknown=True)
    return directions[0]

def _verify_retained_targets(before_bound, before_state, candidate_bound, candidate_state,
                             requests, completed, current_branch, deadline=None):
    """A clipped edit must preserve every earlier attained requested direction.

    Deliberate legacy approximations remain labeled approximations; they are
    preserved at their actual preceding direction, never promoted to exact.
    """
    from .native_pose import PoseStop, _deadline
    checked = []
    for action in requests:
        _deadline(deadline)
        if action['id'] not in completed or action['branch'] == current_branch:
            continue
        branch = action['branch']
        before = _material_distal_direction(before_bound, before_state, branch, deadline)
        actual = _material_distal_direction(candidate_bound, candidate_state, branch, deadline)
        az, el = map(math.radians, (action['target'], action['elevation_angle']))
        requested = np.array([math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el)])
        attained_before = np.linalg.norm(before-requested) < TOL
        expected = requested if attained_before else before
        error = float(np.linalg.norm(actual-expected))
        row = dict(id=action['id'], branch=branch, attained_before=bool(attained_before),
                   preceding_distal_direction_xyz=before.tolist(), measured_distal_direction_xyz=actual.tolist(),
                   requested_direction_xyz=requested.tolist(), retained_direction_error_norm=error)
        if error >= TOL:
            raise PoseStop('retained_requested_target', 'clipped edit would lose an earlier material direction: '+branch,
                           unknown=True, witness=row)
        checked.append(row)
    return checked

def _retained_no_fold_check(bound, state, candidate_bound, candidate_state, events, prior_check):
    """Reuse local admission when the ordinary primitive returns the same paper."""
    if (candidate_bound is not bound or candidate_state is not state or len(events) != 1
            or not isinstance(prior_check, dict) or prior_check.get('valid') is not True):
        return None
    event = events[0]
    if (event.get('method') not in ('inset_oblique_flat_branch_fold', 'inset_oriented_branch_fold')
            or event.get('changed_material') is not False
            or type(event.get('turn_degrees')) not in (int, float)
            or event['turn_degrees'] != 0
            or any('refinement' in key or key in ('facet_transforms', 'original_source_cut_segments')
                   for key in event)):
        return None
    return deepcopy(prior_check)

def continue_geometric_pose(bound, movements, output, source_hashes, deadline, strict_report,
                            *, profile='transverse', axis_policy='exact_target', strategy='auto', angle_policy='exact', branch_policies=None, accepted_state_callback=None):
    """Continue the retained endpoint with local bends and explicit evidence."""
    from .native_pose import _requests, _motion, _wrap, _deadline, PoseStop
    from .native_internal_bend import bend_terminal
    from .native_pose_export import export_native_pose
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if profile not in ('transverse', 'oblique_flat', 'oriented'):
        raise ValueError('unknown geometric shaping profile')
    planar = profile in ('oblique_flat', 'oriented')
    oriented = profile == 'oriented'
    if planar:
        # These profiles start from the independently admitted bound material,
        # not a strict parallel-hinge endpoint or its direction measurements.
        state = [p['flat'].copy() for p in bound['pieces']]
        angles = {name: 0. for name in bound['branches']}
    else:
        initial = json.loads(Path(strict_report['pose_path']).read_text())
        state = [np.asarray(p['posed_polygon_grid']) for p in initial['pieces']]
        angles = {}
        for row in strict_report['endpoint_readback']['branch_measurements']:
            spec = bound['branches'][row['branch']]
            base_angle = 180. if spec['tip_level_grid'] < spec['root_level_grid'] else 0.
            if spec.get('semantic_direction_sign', 1) < 0:
                base_angle += 180.
            angles[row['branch']] = _wrap(row['direction_degrees']-base_angle)
    report = dict(schema='native_geometric_pose_report_v1', mode='geometric', valid=False,
        status='GEOMETRIC_POSE_INCOMPLETE', stage='internal_branch_bend', source_hashes=source_hashes,
        source_physical_status=strict_report['status'], source_physical_stage=strict_report['stage'],
        global_layers_checked=False, physical_folding_sequence_proved=False,
        shaping_profile=profile, oblique_axis_policy=axis_policy, shaping_angle_policy=angle_policy, shaping_branch_policies=branch_policies, semantic_plane_axes=[0, 1] if planar else [0, 2],
        coordinate_frame=(('Anchor azimuth aligned +x, semantic lateral +y, global elevation +z; current owner frames follow ancestors.' if oriented else
                           'Anchor-forward +x, semantic lateral +y, common folded-sheet normal +z.') if planar else
                          'Anchor-forward +x, transverse +y, semantic lateral +z.'),
        movements=[] if planar else list(strict_report['movements']), requested_actions=list(strict_report['requested_actions']),
        completed_requested_action_ids=[] if planar else list(strict_report['completed_requested_action_ids']),
        attained_requested_action_ids=[], final_requested_action_states=[])
    pose_path, report_path = output/'native_pose.json', output/'pose_report.json'
    report.update(pose_path=str(pose_path.resolve()), report_path=str(report_path.resolve()))
    completed = set(report['completed_requested_action_ids'])
    retained_payload = None
    def measure_candidate():
        nonlocal retained_payload
        payload = dict(schema='native_material_pose_v1', mode='geometric', geometric_pose=True,
            square_grid=bound['n'], grid_scale=bound['scale'], status=report['status'], valid=report['valid'],
            source_hashes=source_hashes, source_layer_order=bound['order'],
            anchor_branch=bound['anchor'], anchor_semantic_azimuth=bound['anchor_azimuth'],
            branches=bound['branches'], movements=report['movements'],
            shaping_profile=profile, oblique_axis_policy=axis_policy, shaping_angle_policy=angle_policy, shaping_branch_policies=branch_policies, semantic_plane_axes=report['semantic_plane_axes'],
            coordinate_frame=report['coordinate_frame'],
            global_layers_checked=False, physical_folding_sequence_proved=False,
            pieces=[dict(id=p['id'], source_face=p['source_face'], owner=p['owner'],
                source_polygon_exact=[[str(v) for v in q] for q in p['source']],
                source_polygon_grid=[[float(v) for v in q] for q in p['source']],
                flat_polygon_grid=p['flat'].tolist(), posed_polygon_grid=q.tolist(),
                **{key:p[key] for key in ('material_role', 'auxiliary_id', 'original_joint', 'original_joints', 'original_semantic_owner') if key in p})
                for p, q in zip(bound['pieces'], state)])
        for key in ('local_shaped_cp_check', 'rejected_request_units', 'blocked_request_units'):
            if key in report:
                payload[key] = report[key]
        if 'material_frame' in bound:
            payload['material_frame'] = bound['material_frame']
        if 'central_shaping_source' in bound:
            payload['central_shaping_source'] = bound['central_shaping_source']
        if 'shaping_source' in bound:
            payload['shaping_source'] = bound['shaping_source']
        if 'chain_material_binding' in bound:
            payload['chain_material_binding'] = bound['chain_material_binding']
        if 'auxiliary_material_binding' in bound:
            payload['auxiliary_material_binding'] = bound['auxiliary_material_binding']
        if 'joint_auxiliary_registry' in bound:
            payload['joint_auxiliary_material'] = list(bound['joint_auxiliary_registry'].values())
            payload['joint_auxiliary_actual_banks'] = bound['joint_auxiliary_actual_banks']
        payload.update({key: report[key] for key in ('requested_actions', 'completed_requested_action_ids',
            'attained_requested_action_ids', 'final_requested_action_states')})
        audit = _audit_geometric_payload(payload)
        report['endpoint_readback'] = audit
        directions = {row['branch']:np.asarray(row['distal_direction_xyz'])
                      for row in audit.get('branch_measurements', [])}
        def target_error(action):
            if not oriented:
                return abs(_wrap(headings[action['branch']]-action['target_degrees']))
            az, el = map(math.radians, (action['target_degrees'], action['elevation_angle']))
            wanted = np.array([math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el)])
            # Vector distance preserves a decisive tolerance near zero and both poles.
            return float(np.linalg.norm(directions[action['branch']]-wanted))
        headings = {row['branch']:row['distal_direction_degrees']
                    for row in audit.get('branch_measurements', [])}
        report['final_requested_action_states'] = [dict(id=action['id'], branch=action['branch'],
            completed=action['id'] in completed,
            measured_direction_degrees=headings.get(action['branch']),
            measured_direction_xyz=directions[action['branch']].tolist() if action['branch'] in directions else None,
            requested_direction_xyz_error=target_error(action) if action['branch'] in headings else None,
            requested_heading_error_degrees=(_wrap(headings[action['branch']]-action['target_degrees'])
                if action['branch'] in headings else None),
            final_state_valid=bool(audit['valid'] and action['branch'] in headings and
                target_error(action) < TOL),
            attained=bool(action['id'] in completed and audit['valid'] and action['branch'] in headings and
                target_error(action) < TOL))
            for action in report['requested_actions']]
        report['completed_requested_action_ids'] = [r['id'] for r in report['requested_actions'] if r['id'] in completed]
        report['attained_requested_action_ids'] = [r['id'] for r in report['final_requested_action_states'] if r['attained']]
        payload.update({key:report[key] for key in ('completed_requested_action_ids',
            'attained_requested_action_ids', 'final_requested_action_states')})
        retained_payload = payload
        if not audit['valid']:
            raise PoseStop('geometric_endpoint_readback', audit.get('first_failure', 'invalid geometric material'))
        return audit
    try:
        from .native_local_foldability import (LocalShapingState, require_local_shaping,
            shaping_request_units, ShapingTransaction)
        local_state = LocalShapingState()
        requests = _requests(bound, movements, allow_elevation=oriented)
        measure_candidate()
        def execute_request(request):
            nonlocal bound, state, angles, completed
            if request['id'] in completed:
                return
            _deadline(deadline)
            name, target = request['branch'], request['target']
            from .native_shape_policy_options import resolve_branch_shaping_policy
            selected_policy = resolve_branch_shaping_policy(branch_policies, name, strategy=strategy, angle_policy=angle_policy)
            validated_local_check = None
            def validate_strategy(candidate_bound, candidate_state, candidate_events):
                nonlocal validated_local_check
                parents = candidate_events[-1].get('refinement_parent_piece_ids')
                prior = report['movements']
                if parents is not None:
                    from .native_pose_events import remap_material_events
                    prior = remap_material_events(prior, parents)
                validated_local_check = _retained_no_fold_check(bound, state,
                    candidate_bound, candidate_state, candidate_events, report.get('local_shaped_cp_check'))
                if validated_local_check is None:
                    validated_local_check = require_local_shaping(candidate_bound, candidate_state,
                        movements=prior+candidate_events, reuse=local_state)
                if any(event.get('method') == 'native_clipped_source_dihedral_propagation'
                       for event in candidate_events):
                    validated_local_check['retained_requested_targets'] = _verify_retained_targets(
                        bound, state, candidate_bound, candidate_state, requests, completed, name, deadline)
                return validated_local_check
            if planar:
                from .native_shape_strategies import fold_branch_strategy
                new_bound, proposal, rows = fold_branch_strategy(
                    bound, state, name, target, deadline=deadline, axis_policy=axis_policy, strategy=selected_policy['strategy'], validator=validate_strategy,
                    angle_policy=selected_policy['angle_policy'], inset=selected_policy['inset_grid'],
                    **({'target_elevation':request['elevation_angle']} if oriented else {}))
                new_angles = angles
                row = rows[-1]
            else:
                try:
                    proposal, new_angles, row = _motion(bound, state, angles, name, target, deadline)
                    new_bound = bound
                except PoseStop as root_error:
                    if root_error.stage not in ('fixed_stack_departure', 'continuous_arc',
                                                 'inherited_contact', 'complete_subtree_interface'):
                        raise
                    new_bound, proposal, new_angles, row = bend_terminal(
                        bound, state, angles, name, target, deadline=deadline)
                    row['root_motion_failure'] = dict(stage=root_error.stage, reason=str(root_error), witness=root_error.witness)
                rows = [row]
            previous = bound, state, angles
            previous_movements = list(report['movements'])
            previous_completed = set(completed)
            parents = row.get('refinement_parent_piece_ids')
            if parents is not None:
                from .native_pose_events import remap_material_events
                report['movements'] = remap_material_events(report['movements'], parents)
            local_check = (validated_local_check if planar else
                           require_local_shaping(new_bound, proposal,
                               movements=report['movements']+rows, reuse=local_state))
            bound, state, angles = new_bound, proposal, new_angles
            for event in rows:
                event['requested_action_id'] = request['id']
                event['requested_action'] = dict(next(action for action in report['requested_actions']
                    if action['id'] == request['id']))
                event['requested_branch_shaping_policy'] = dict(selected_policy)
            report['movements'].extend(rows)
            completed.add(request['id'])
            report['local_shaped_cp_check'] = local_check
            try:
                measure_candidate()
            except PoseStop:
                bound, state, angles = previous
                report['movements'] = previous_movements
                completed.clear(); completed.update(previous_completed)
                raise
        failed_owners = set()
        for unit in shaping_request_units(bound, requests):
            _deadline(deadline)
            owners = {request['branch'] for request in unit}
            blocked = {name for name in owners if any(name in bound['descendants'][failed]
                                                      for failed in failed_owners)}
            if blocked:
                report.setdefault('blocked_request_units', []).append(dict(
                    requested_action_ids=[r['id'] for r in unit], branches=sorted(owners),
                    reason='required ancestor or symmetric partner was rejected'))
                failed_owners.update(owners)
                continue
            transaction = ShapingTransaction(bound, state, angles, report, completed)
            try:
                for request in unit:
                    execute_request(request)
            except PoseStop as exc:
                bound, state, angles = transaction.restore()
                if exc.stage == 'pose_budget':
                    raise
                report.setdefault('rejected_request_units', []).append(dict(
                    requested_action_ids=[r['id'] for r in unit], branches=sorted(owners),
                    stage=exc.stage, reason=str(exc), witness=exc.witness,
                    atomic_material_and_event_rollback=True))
                failed_owners.update(owners)
                report['local_shaped_cp_check'] = require_local_shaping(
                    bound, state, movements=report['movements'], reuse=local_state)
                # Measure the complete survivor after discarding the paired
                # edits, then keep independent requests available.
                measure_candidate()
        if len(report['attained_requested_action_ids']) == len(report['requested_actions']):
            report.update(valid=True, status='GEOMETRIC_POSE_COMPLETE', stage='complete')
        else:
            rejected = report.get('rejected_request_units', [])
            report['first_failure'] = (rejected[0]['reason'] if rejected else
                                       'distal branch direction differs from a requested target')
            if rejected:
                report['stage'] = rejected[0]['stage']
            if planar and (axis_policy == 'bounded_slope' or angle_policy != 'exact' or
                           any(p.get('angle_policy') == 'upstream_legacy' for p in (branch_policies or {}).values())) and len(completed) == len(report['requested_actions']):
                report.update(status='GEOMETRIC_POSE_APPROXIMATE', stage='approximate_target_direction')
        measure_candidate()
    except PoseStop as exc:
        report.update(valid=False, status='GEOMETRIC_POSE_INCOMPLETE', stage=exc.stage,
                      first_failure=str(exc), witness=exc.witness)
        try:
            measure_candidate()
        except PoseStop:
            # Retain a failed readback as evidence, while the ordinary strict
            # endpoint remains independently saved in the parent directory.
            pass
    if retained_payload is not None:
        # Candidate folds and pair rollback stay in memory. Publish the final
        # paper once, then bind acceptance to the reopened serialized state.
        pose_path.write_text(json.dumps(retained_payload, indent=2, allow_nan=False)+'\n')
        report['pose_sha256'] = sha256(pose_path.read_bytes()).hexdigest()
        report['endpoint_readback'] = audit_geometric_pose(pose_path)
        if not report['endpoint_readback']['valid']:
            report.update(valid=False, status='GEOMETRIC_POSE_INCOMPLETE',
                stage='geometric_endpoint_readback', first_failure=report['endpoint_readback'].get(
                    'first_failure', 'serialized geometric material is invalid'))
    if report.get('endpoint_readback', {}).get('valid') is True:
        report.update(export_native_pose(pose_path, bound['fold'], bound['provenance']))
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if report.get('valid') is True and accepted_state_callback is not None:
        # Preserve the exact refined material, current coordinates and event IDs.
        # Consumers must still reopen and verify their own emitted artifacts.
        accepted_state_callback(bound, state, report)
    return report

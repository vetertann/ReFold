"""Request-driven, whole-material, parallel-hinge native shaping.

No saved candidate, animal recipe or secondary generator enters this module.
The supported family has transverse parallel joint axes and planar semantic
azimuths. Every action changes one complete subtree of the current state.
Continuous clearance is proved conservatively; inconclusive bounds are UNKNOWN.
"""

from collections import defaultdict

from bisect import bisect_left, bisect_right

from pathlib import Path

import itertools

import json

import math

import time

import numpy as np

from shapely.geometry import Polygon

from .repeated_return_audit import _polygon_intersection

from .signed_terminal_audit import label_closure, mapped, point

from .native_pose_audit import audit_native_pose, TOL

from .native_pose_export import export_native_pose

class PoseStop(ValueError):
    def __init__(self, stage, message, *, unknown=False, witness=None):
        super().__init__(message)
        self.stage, self.unknown, self.witness = stage, unknown, witness

class OwnerFrameUnavailable(PoseStop):
    """Valid incoming facets do not share one owner-wide rigid frame."""

def _need(ok, stage, message, **kw):
    if not ok:
        raise PoseStop(stage, message, **kw)

def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')

def _deadline(deadline):
    _need(deadline is None or time.monotonic() < deadline,
          'pose_budget', 'shared deadline reached during shaping', unknown=True)

def _wrap(angle):
    return (angle+180.) % 360.-180.

def _turn(points, center, degrees):
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    R = np.array([[c, 0., -s], [0., 1., 0.], [s, 0., c]])
    return (np.asarray(points)-center)@R.T+center

def _material_topology(pieces, n, deadline):
    """Conform all original material edges, retaining point-only contacts too."""
    points = {p for piece in pieces for p in piece['source']}
    # Exact broad phase: an edge can only contain source points inside its
    # coordinate bounds. Query the shorter sorted coordinate interval instead
    # of rescanning every source point for every panel edge. Collinearity,
    # subdivision order and all complete-material checks below stay exact.
    ordered = [sorted(points, key=lambda q: q[k]) for k in (0, 1)]
    coordinates = [[q[k] for q in ordered[k]] for k in (0, 1)]
    edges, incidence = defaultdict(list), defaultdict(set)
    for i, piece in enumerate(pieces):
        _deadline(deadline)
        poly, new = piece['source'], []
        for a, b in zip(poly, poly[1:]+poly[:1]):
            d = b[0]-a[0], b[1]-a[1]
            axis = 0 if d[0] else 1
            lower, upper = [min(a[k], b[k]) for k in (0, 1)], [max(a[k], b[k]) for k in (0, 1)]
            spans = [(bisect_left(coordinates[k], lower[k]), bisect_right(coordinates[k], upper[k]))
                     for k in (0, 1)]
            index = min((0, 1), key=lambda k: spans[k][1]-spans[k][0])
            start, end = spans[index]
            other = 1-index
            candidates = (ordered[index][j] for j in range(start, end)
                          if lower[other] <= ordered[index][j][other] <= upper[other])
            cuts = []
            for q in candidates:
                if (q[0]-a[0])*d[1] != (q[1]-a[1])*d[0]:
                    continue
                t = (q[axis]-a[axis])/d[axis]
                if 0 <= t < 1:
                    cuts.append((t, q))
            new.extend(q for _, q in sorted(cuts))
        piece['source'] = new
        piece['flat_exact'] = [mapped(piece['map'], p) for p in new]
        for q in new:
            incidence[q].add(i)
        for a, b in zip(new, new[1:]+new[:1]):
            edges[tuple(sorted((a, b)))].append(i)
    _check_material_topology(pieces, n, edges, incidence, deadline)
    return edges, incidence

def _check_material_topology(pieces, n, edges, incidence, deadline):
    """Check a conformed inventory, independently of how it was updated."""
    _deadline(deadline)
    adjacency = defaultdict(set)
    for edge, ids in edges.items():
        _need(len(ids) in (1, 2), 'material_binding', 'nonmanifold ownership subdivision')
        if len(ids) == 1:
            _need(any(edge[0][k] == edge[1][k] and edge[0][k] in (0, n) for k in (0, 1)),
                  'material_binding', 'ownership subdivision introduces an interior slit')
        else:
            i, j = ids
            _need(all(mapped(pieces[i]['map'], p) == mapped(pieces[j]['map'], p) for p in edge),
                  'material_binding', 'exact source material edge separates')
            adjacency[i].add(j)
            adjacency[j].add(i)
    seen, todo = {0}, [0]
    while todo:
        for j in adjacency[todo.pop()]-seen:
            seen.add(j)
            todo.append(j)
    _need(len(seen) == len(pieces) and len(incidence)-len(edges)+len(pieces) == 1,
          'material_binding', 'retained material is not one connected disk')

def _positive_overlap(a, b):
    if min(a[:, 0].max(), b[:, 0].max()) <= max(a[:, 0].min(), b[:, 0].min()):
        return False
    if min(a[:, 1].max(), b[:, 1].max()) <= max(a[:, 1].min(), b[:, 1].min()):
        return False
    return Polygon(a[:, :2]).intersection(Polygon(b[:, :2])).area > 0

def _inherited_overlap(bound, i, j):
    cache = bound.setdefault('exact_overlap_cache', {})
    key = tuple(sorted((i, j)))
    if key not in cache:
        first, second = (bound['pieces'][k]['flat_exact'] for k in key)
        positive_box = all(min(max(p[d] for p in first), max(p[d] for p in second))
                           > max(min(p[d] for p in first), min(p[d] for p in second)) for d in (0, 1))
        cache[key] = bool(positive_box and _polygon_intersection(first, second))
    return cache[key]

def _sector_segment_clear(a, b, rmax, start, turn):
    """Conservative full radial sector vs stationary segment in x-z.

    Return True only when each interval delimited by ray/circle intersections
    lies outside the closed swept sector. Axis-only contact is retained.
    """
    a, b = np.asarray(a), np.asarray(b)
    d = b-a
    cuts = [0., 1.]
    aa, bb, cc = float(d@d), float(2*a@d), float(a@a-rmax*rmax)
    if aa > TOL*TOL:
        disc = bb*bb-4*aa*cc
        if disc >= 0:
            cuts += [t for t in ((-bb-math.sqrt(disc))/(2*aa), (-bb+math.sqrt(disc))/(2*aa)) if 0 <= t <= 1]
    for angle in (start, start+turn):
        ray = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
        cross = lambda x, y: x[0]*y[1]-x[1]*y[0]
        denom = cross(d, ray)
        if abs(denom) > TOL:
            t = -cross(a, ray)/denom
            if 0 <= t <= 1:
                cuts.append(t)
    cuts = sorted(set(cuts))
    probes = cuts+[(x+y)/2 for x, y in zip(cuts, cuts[1:])]
    for t in probes:
        q = a+t*d
        radius = float(np.linalg.norm(q))
        if radius < TOL or radius > rmax+TOL:
            continue
        angle = math.degrees(math.atan2(q[1], q[0]))
        travel = ((angle-start) % 360.) if turn > 0 else ((start-angle) % 360.)
        # The original departure plane is handled separately with the source stack.
        if TOL < travel <= abs(turn)+TOL:
            return False
    return True

def _motion(bound, state, owner_angles, branch, target, deadline):
    _deadline(deadline)
    pieces, spec = bound['pieces'], bound['branches'][branch]
    from .native_auxiliary_material import moving_material_owners, material_owner_angle
    # A genuine identity leaves every auxiliary panel untouched. Resolving an
    # unsupported carrier interface is needed only once material will move.
    owners = set(bound['descendants'][branch])
    moving = {i for i, p in enumerate(pieces) if p['owner'] in owners}
    parent_angle = owner_angles[spec['parent']] if spec['parent'] else 0.
    root = np.array([spec['root_level_grid'], 0., 0.])
    # Root location follows every accepted ancestor transform, not just its angle.
    roots = [state[i][j] for i in moving for j, q in enumerate(pieces[i]['flat'])
             if pieces[i]['owner'] == branch and abs(q[0]-spec['root_level_grid']) < TOL]
    _need(roots, 'complete_subtree_interface', 'actual root support absent: '+branch)
    root = np.asarray(roots[0]).copy()
    root[1] = 0.
    actual = owner_angles[branch]+(180. if spec['tip_level_grid'] < spec['root_level_grid'] else 0.)
    if spec.get('semantic_direction_sign',1) < 0:
        actual += 180.
    theta = _wrap(target-actual)
    row = dict(branch=branch, target_direction_degrees=target,
               initial_direction_degrees=_wrap(actual), turn_degrees=theta,
               moving_owners=sorted(owners), moving_piece_ids=sorted(moving),
               axis_point_grid=root.tolist(), axis_direction=[0., 1., 0.])
    if abs(theta) < TOL:
        row.update(status='PASS_IDENTITY', stage='complete', changed_material=False)
        return state, owner_angles, row
    owners = moving_material_owners(bound, owners)
    moving = {i for i, p in enumerate(pieces) if p['owner'] in owners}
    row.update(moving_owners=sorted(owners), moving_piece_ids=sorted(moving))
    _need(abs(theta) < 180.-TOL, 'continuous_arc', 'strict whole-arc proof supports only sub-180 turns', unknown=True)
    boundary = []
    boundary_axis_positions = []
    for q, ids in bound['incidence'].items():
        if ids & moving and ids-moving:
            points = [state[i][pieces[i]['source'].index(q)] for i in ids]
            _need(max(np.linalg.norm(p[[0, 2]]-root[[0, 2]]) for p in points) < TOL,
                  'complete_subtree_interface', 'off-axis material edge or point attachment', witness={'source_point': list(map(str, q)), 'pieces': sorted(ids)})
            boundary.append(q)
            boundary_axis_positions.extend(float(p[1]) for p in points)
    _need(boundary and max(boundary_axis_positions)-min(boundary_axis_positions) > TOL,
          'complete_subtree_interface', 'complete subtree has no finite material interface')
    graph = defaultdict(set)
    for q, ids in bound['incidence'].items():
        q0 = state[next(iter(ids))][pieces[next(iter(ids))]['source'].index(q)]
        if np.linalg.norm(q0[[0, 2]]-root[[0, 2]]) < TOL:
            continue
        for i, j in itertools.combinations(ids, 2):
            graph[i].add(j)
            graph[j].add(i)
    seen, todo = {min(moving)}, [min(moving)]
    while todo:
        for j in graph[todo.pop()]-seen:
            seen.add(j)
            todo.append(j)
    _need(seen == moving, 'complete_subtree_interface', 'subtree ownership differs from actual off-axis connected component')
    normal = np.array([-math.sin(math.radians(owner_angles[branch])), 0., math.cos(math.radians(owner_angles[branch]))])
    longitudinal = np.array([normal[2], 0., -normal[0]])
    _need(max(abs(float((q-root)@normal)) for i in moving for q in state[i]) < TOL,
          'continuous_arc', 'moving descendants do not share the supported current hinge plane', unknown=True)
    radii = [(q-root)@longitudinal for i in moving for q in state[i]]
    _need(min(radii) > -TOL or max(radii) < TOL, 'continuous_arc', 'complete subtree straddles its hinge', unknown=True)
    side = 1 if max(radii) > TOL else -1
    departure = side*(1 if theta > 0 else -1)
    coplanar_pairs = sector_pairs = 0
    for i in sorted(moving):
        _deadline(deadline)
        P = state[i]
        radius = max(np.linalg.norm((q-root)[[0, 2]]) for q in P)
        start = math.degrees(math.atan2(side*longitudinal[2], side*longitudinal[0]))
        for j, fixed in enumerate(state):
            if j in moving:
                continue
            if min(P[:, 1].max(), fixed[:, 1].max()) < max(P[:, 1].min(), fixed[:, 1].min())-TOL:
                continue
            distance = (fixed-root)@normal
            if max(abs(distance)) < TOL:
                # A rank may be transported only by one identical rigid map.
                angle = owner_angles[branch]
                moved_i = _turn(pieces[i]['flat'], np.zeros(3), angle)
                moved_j = _turn(pieces[j]['flat'], np.zeros(3), angle)
                same_map = (abs(_wrap(material_owner_angle(bound, pieces[j]['owner'], owner_angles)-angle)) < TOL
                            and np.linalg.norm((P[0]-moved_i[0])-(fixed[0]-moved_j[0])) < TOL)
                # Transported source contacts are measured on exact canonical
                # polygons: every strictly positive area counts, including
                # areas below the floating-point seam tolerance. In particular,
                # transformed edge contacts cannot become spurious float slivers.
                if same_map:
                    if not _inherited_overlap(bound, i, j):
                        continue
                else:
                    project = lambda q: np.column_stack([q@longitudinal, q[:, 1]])
                    if not _positive_overlap(project(P), project(fixed)):
                        continue
                _need(same_map, 'inherited_contact',
                      'new coplanar contact has no transported source-order certificate', unknown=True,
                      witness={'moving_piece': i, 'stationary_piece': j})
                coplanar_pairs += 1
                delta = bound['rank'][pieces[i]['source_face']]-bound['rank'][pieces[j]['source_face']]
                _need(-delta*departure > 0, 'fixed_stack_departure',
                      'requested departure crosses stationary inherited layer order',
                      witness={'moving_piece': i, 'stationary_piece': j, 'moving_face': pieces[i]['source_face'], 'stationary_face': pieces[j]['source_face'], 'moving_rank_minus_fixed_rank': delta, 'normal_departure_sign': departure})
                continue
            cloud = fixed[:, [0, 2]]-root[[0, 2]]
            span = np.ptp(cloud, axis=0)
            dim = int(np.argmax(span))
            a, b = cloud[np.argmin(cloud[:, dim])], cloud[np.argmax(cloud[:, dim])]
            d = b-a
            if np.linalg.norm(d) > TOL:
                _need(max(abs(float(d[0]*(q-a)[1]-d[1]*(q-a)[0]))/np.linalg.norm(d) for q in cloud) < TOL,
                      'continuous_arc', 'stationary piece projection is not a supported segment', unknown=True)
            _need(_sector_segment_clear(a, b, radius, start, theta), 'continuous_arc',
                  'swept-sector bound meets previously moved stationary material', unknown=True,
                  witness={'moving_piece': i, 'stationary_piece': j, 'radius_grid': radius, 'sector_start_degrees': start, 'turn_degrees': theta})
            sector_pairs += 1
    proposed = [_turn(q, root, theta) if i in moving else q.copy() for i, q in enumerate(state)]
    angles = {k: v+theta if k in owners else v for k, v in owner_angles.items()}
    row.update(status='PASS_CONTINUOUS_ZERO_THICKNESS', stage='complete', changed_material=True,
               complete_external_material_contact_vertices=len(boundary),
               inherited_positive_area_contact_pairs=coplanar_pairs, swept_sector_excluded_pairs=sector_pairs,
               continuous_arc_argument='All moving material stays in one rigid half-plane about a common transverse axis. Coplanar stationary material is excluded by strict departure and sub-180 sine sign; noncoplanar stationary pieces are excluded by a conservative complete radial sector. Axis contacts remain zero-thickness contacts. Finite-thickness hinge realization is unproved.')
    return proposed, angles, row

def _requests(bound, movements, *, allow_elevation=False):
    branches = bound['branches']
    if not movements:
        pending, ordered = list(branches), []
        while pending:
            ready = [k for k in pending if branches[k]['parent'] is None or branches[k]['parent'] in ordered]
            _need(ready, 'semantic_binding', 'cannot order cyclic branch hierarchy')
            for k in ready:
                ordered.append(k)
                pending.remove(k)
        movements = [{'branch': k} for k in ordered]
    result = []
    for input_index, raw in enumerate(movements):
        entry = {'branch': raw} if isinstance(raw, str) else dict(raw)
        _need(entry.get('branch') in branches, 'movement_request', 'unknown requested branch')
        b = branches[entry['branch']]
        elevation = float(entry.get('elevation_angle', b.get('elevation_angle', 0)))
        azimuth = float(entry.get('azimuth_angle', b.get('azimuth_angle', 0)))
        _need(math.isfinite(elevation) and math.isfinite(azimuth) and
              (abs(elevation) <= 90. if allow_elevation else abs(elevation) < TOL),
              'movement_request', 'parallel-hinge shaping requires finite planar azimuths', unknown=True)
        entry.update(id=f"action_{input_index:04d}:{entry['branch']}", input_index=input_index,
                     azimuth_angle=azimuth, elevation_angle=elevation,
                     target=_wrap(azimuth-bound['anchor_azimuth']))
        if 'excursion_degrees' in entry:
            excursion = float(entry['excursion_degrees'])
            _need(math.isfinite(excursion) and TOL < abs(excursion) < 180.-TOL,
                  'movement_request', 'excursion must be nonzero and sub-180')
        result.append(entry)
    return result

def _unknown_stop_kind(stage, *, entered_run=False, retained_endpoint_valid=False):
    if stage in ('pose_budget', 'deadline'):
        return 'resource_unknown'
    if stage == 'movement_request':
        return 'request_binding_unknown'
    if entered_run and retained_endpoint_valid and stage in ('continuous_arc', 'inherited_contact'):
        return 'motion_capability_unknown'
    return 'source_binding_unknown'

def _run(bound, movements, output, source_hashes, deadline):
    output.mkdir(parents=True, exist_ok=True)
    pieces = bound['pieces']
    state = [p['flat'].copy() for p in pieces]
    angles = {k: 0. for k in bound['branches']}
    report = dict(schema='native_material_pose_report_v1', valid=False, status='unknown', stage='movement_request',
                  entered_run=True, stop_kind=None,
                  movements=[], requested_actions=[], completed_requested_action_ids=[],
                  attained_requested_action_ids=[], final_requested_action_states=[],
                  source_hashes=source_hashes, state_policy='Each action starts at the last accepted complete-material endpoint.',
                  finite_thickness_motion_proved=False, recognizable_shape_established=False)
    pose_path = output/'native_pose.json'
    report_path = output/'pose_report.json'
    report.update(pose_path=str(pose_path.resolve()), report_path=str(report_path.resolve()))
    completed = set()
    def persist():
        payload = dict(schema='native_material_pose_v1', square_grid=bound['n'], grid_scale=bound['scale'],
                       status=report['status'], valid=report['valid'],
                       source_hashes=source_hashes, source_layer_order=bound['order'],
                       anchor_branch=bound['anchor'], anchor_semantic_azimuth=bound['anchor_azimuth'],
                       coordinate_frame='Anchor-forward +x, transverse +y, semantic lateral +z. Proper source gauge keeps source +z normal.',
                       branches=bound['branches'], movements=report['movements'],
                       pieces=[dict(id=p['id'], source_face=p['source_face'], owner=p['owner'],
                                    source_polygon_exact=[[str(v) for v in q] for q in p['source']],
                                    source_polygon_grid=[[float(v) for v in q] for q in p['source']],
                                    flat_polygon_grid=p['flat'].tolist(), posed_polygon_grid=q.tolist(),
                                    **{key:p[key] for key in ('material_role', 'auxiliary_id', 'original_joint', 'original_joints') if key in p})
                               for p, q in zip(pieces, state)])
        if 'chain_material_binding' in bound:
            payload['chain_material_binding'] = bound['chain_material_binding']
        if 'material_frame' in bound:
            payload['material_frame'] = bound['material_frame']
        if 'auxiliary_material_binding' in bound:
            payload['auxiliary_material_binding'] = bound['auxiliary_material_binding']
        if 'joint_auxiliary_registry' in bound:
            payload['joint_auxiliary_material'] = list(bound['joint_auxiliary_registry'].values())
            payload['joint_auxiliary_actual_banks'] = bound['joint_auxiliary_actual_banks']
            if 'joint_auxiliary_owner_contacts' in bound:
                payload['joint_auxiliary_owner_contacts'] = bound['joint_auxiliary_owner_contacts']
        if 'central_shaping_source' in bound:
            payload['central_shaping_source'] = bound['central_shaping_source']
        if 'shaping_source' in bound:
            payload['shaping_source'] = bound['shaping_source']
        _save(pose_path, payload)
        audit = audit_native_pose(pose_path)
        report['endpoint_readback'] = audit
        report['stop_kind'] = (_unknown_stop_kind(report['stage'], entered_run=True,
                              retained_endpoint_valid=audit['valid']) if report['status']=='unknown' and 'first_failure' in report else None)
        payload['stop_kind'] = report['stop_kind']
        directions = {r['branch']:r['direction_degrees'] for r in audit.get('branch_measurements', [])}
        action_states = []
        for action in report['requested_actions']:
            final_valid = (audit['valid'] and action['branch'] in directions
                           and abs(_wrap(directions[action['branch']]-action['target_degrees'])) < TOL)
            action_states.append(dict(id=action['id'], branch=action['branch'], completed=action['id'] in completed,
                                      final_state_valid=bool(final_valid),
                                      attained=bool(action['id'] in completed and final_valid)))
        report['completed_requested_action_ids'] = [a['id'] for a in report['requested_actions'] if a['id'] in completed]
        report['attained_requested_action_ids'] = [a['id'] for a in action_states if a['attained']]
        report['final_requested_action_states'] = action_states
        for key in ('requested_actions', 'completed_requested_action_ids', 'attained_requested_action_ids',
                    'final_requested_action_states'):
            payload[key] = report[key]
        # Only metadata changes after the independent coordinate readback.
        _save(pose_path, payload)
        _save(report_path, report)
        _need(audit['valid'], 'serialized_endpoint_readback', audit.get('first_failure', 'endpoint readback failed'))
        return audit
    try:
        try:
            requests = _requests(bound, movements)
        except (ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, PoseStop):
                raise
            raise PoseStop('movement_request',str(exc),unknown=True) from exc
        report['requested_actions'] = [dict(id=r['id'], input_index=r['input_index'], branch=r['branch'],
                                          target_degrees=r['target'], azimuth_angle=r['azimuth_angle'],
                                          elevation_angle=r['elevation_angle'],
                                          **({'excursion_degrees':float(r['excursion_degrees'])}
                                             if 'excursion_degrees' in r else {})) for r in requests]
        persist()
        final_targets = {}
        for request in requests:
            _deadline(deadline)
            name, target = request['branch'], request['target']
            final_targets[name] = target
            proposal, new_angles, row = _motion(bound, state, angles, name, target, deadline)
            row['requested_action_id'] = request['id']
            report['movements'].append(row)
            state, angles = proposal, new_angles
            audit = persist()
            measured = next(r for r in audit['branch_measurements'] if r['branch'] == name)
            _need(abs(_wrap(measured['direction_degrees']-target)) < TOL,
                  'serialized_direction_readback', 'emitted branch misses requested direction')
            if 'excursion_degrees' in request:
                excursion = float(request['excursion_degrees'])
                before = [q.copy() for q in state]
                before_angles = dict(angles)
                state, angles, row = _motion(bound, state, angles, name, target+excursion, deadline)
                row.update(action='excursion', requested_action_id=request['id'])
                report['movements'].append(row)
                persist()
                # The actual accepted arc is reversible with every fixed piece
                # unchanged. Apply its inverse to these serialized departure
                # coordinates; do not substitute the saved starting endpoint.
                departure_data = json.loads(pose_path.read_text())
                state = [np.asarray(p['posed_polygon_grid']) for p in departure_data['pieces']]
                moving = set(row['moving_piece_ids'])
                center = np.asarray(row['axis_point_grid'])
                state = [_turn(q, center, -row['turn_degrees']) if i in moving else q.copy()
                         for i, q in enumerate(state)]
                angles = before_angles
                report['movements'].append(dict(branch=name, action='return', requested_action_id=request['id'], status='PASS_CONTINUOUS_INVERSE',
                                               stage='complete', changed_material=True,
                                               turn_degrees=-row['turn_degrees'],
                                               inverse_of_movement_index=len(report['movements'])-1,
                                               axis_point_grid=row['axis_point_grid'],
                                               moving_piece_ids=row['moving_piece_ids'],
                                               continuous_arc_argument='Exact inverse of the preceding admitted continuous arc, from its serialized actual departure endpoint; all stationary coordinates unchanged.'))
                persist()
                _need(max(float(np.max(abs(a-b))) for a, b in zip(before, state)) < TOL,
                      'serialized_return_readback', 'actual returned material differs from departure endpoint')
                returned = next(r for r in report['endpoint_readback']['branch_measurements'] if r['branch'] == name)
                _need(abs(_wrap(returned['direction_degrees']-target)) < TOL,
                      'serialized_return_readback', 'actual returned branch misses requested target')
            completed.add(request['id'])
            persist()
        final_audit = persist()
        final_directions = {r['branch']: r['direction_degrees'] for r in final_audit['branch_measurements']}
        for name, target in final_targets.items():
            _need(abs(_wrap(final_directions[name]-target)) < TOL,
                  'final_requested_direction_readback', 'later movement displaced an earlier requested branch: '+name)
        report['all_final_requested_directions_verified'] = True
        report.update(valid=True, status='PASS', stage='complete')
        persist()
    except PoseStop as exc:
        report.update(valid=False, status='unknown' if exc.unknown or exc.stage=='movement_request' else 'infeasible', stage=exc.stage,
                      first_failure=str(exc), witness=exc.witness)
        # Preserve the evolving state reached, never replace it with a saved pose.
        try:
            persist()
        except PoseStop as audit_exc:
            report.update(status='infeasible', stage=audit_exc.stage, first_failure=str(audit_exc), stop_kind=None)
    report.update(export_native_pose(pose_path, bound['fold'], bound['provenance']))
    report.update(pose_path=str(pose_path.resolve()), report_path=str(report_path.resolve()))
    _save(report_path, report)
    return report

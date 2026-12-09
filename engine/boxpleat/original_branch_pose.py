"""Model-selected posing of the admitted original material segments.

The state starts at the signed base, with no automatic aiming pass.  A joint
bend rotates the complete material subtree about its actual finite attachment;
it never substitutes a nearby inset crease.  General direction aiming remains
the existing native exact geometric construction and is identified separately.
These are checked geometric endpoints, not a collision-free folding proof.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import math
import os

import numpy as np

from .native_geometric_pose import _audit_geometric_payload, _material_distal_direction
from .native_local_foldability import require_local_shaping
from .native_pose import PoseStop, _deadline, _wrap
from .native_pose_export import _rotation

TOL = 1e-8
# Named deterministic recipes, selected by ID rather than model fold geometry.
JOINT_BENDS = {f'{side}_{name}': sign * angle
               for side, sign in (('positive', 1), ('negative', -1))
               for name, angle in (('gentle', 15.), ('medium', 30.), ('strong', 60.))}
# A bend along a branch: a named point on its free span, a semantic turn and an amount.
BRANCH_BEND_POSITIONS = {'one_quarter': .25, 'middle': .5, 'three_quarters': .75}
BRANCH_BEND_TURNS = ('azimuth_plus', 'azimuth_minus', 'raise', 'lower')
BRANCH_BEND_AMOUNTS = {'gentle': 15., 'medium': 30., 'strong': 60.}


def branch_bend_enabled():
    """Explicit opt-in; without it the posing catalog is unchanged."""
    return os.environ.get('SHAPER_BRANCH_BEND', '').strip().lower() in ('1', 'true', 'yes', 'on')


def _need(ok, message):
    if not ok:
        raise PoseStop('original_branch_pose', message, unknown=True)


def _angles(vector, anchor=0.):
    vector = np.asarray(vector, float)
    return dict(az=_wrap(math.degrees(math.atan2(vector[1], vector[0])) + anchor),
                el=math.degrees(math.asin(float(np.clip(vector[2], -1., 1.)))))


def _joint_frame(bound, positions, branch):
    """Recover the whole actual moving/fixed interface, including point contacts."""
    from .native_auxiliary_material import moving_material_owners
    _need(branch in bound['branches'], 'unknown original branch: ' + str(branch))
    spec = bound['branches'][branch]
    _need(spec['parent'] is not None, 'the anchored original branch has no fixed parent')
    owners = moving_material_owners(bound, set(bound['descendants'][branch]))
    moving = {i for i, piece in enumerate(bound['pieces']) if piece['owner'] in owners}
    _need(moving, 'selected original subtree has no material')
    boundary, source = [], []
    for q, ids in bound['incidence'].items():
        if not (ids & moving and ids - moving):
            continue
        points = [np.asarray(positions[i])[bound['pieces'][i]['source'].index(q)] for i in ids]
        _need(max(np.linalg.norm(p - points[0]) for p in points) < TOL,
              'incoming shared material interface is separated')
        boundary.append(points[0])
        source.append(q)
    _need(len(boundary) >= 2, 'original joint has no finite material attachment')
    xyz = np.asarray(boundary)
    pivot = xyz.mean(axis=0)
    _, singular, axes = np.linalg.svd(xyz - pivot, full_matrices=False)
    _need(singular[0] > TOL, 'original joint material attachment has zero length')
    axis = axes[0]
    # A stable material orientation makes named positive/negative recipes
    # independent of SVD sign and source-panel inventory order.
    lo, hi = min(range(len(source)), key=lambda i: source[i]), max(range(len(source)), key=lambda i: source[i])
    reference = xyz[hi] - xyz[lo]
    if np.linalg.norm(reference) < TOL:
        i = int(np.argmax(np.linalg.norm(xyz - xyz[0], axis=1)))
        reference = xyz[i] - xyz[0]
    if axis @ reference < 0:
        axis = -axis
    _need(max(np.linalg.norm(np.cross(p - pivot, axis)) for p in xyz) < TOL,
          'the complete original joint interface is not one straight hinge')
    # All occurrences of the original segment's root support must lie on this
    # exact joint.  A straight incidental contact cannot displace the pivot.
    roots = [np.asarray(positions[i])[j] for i in moving
             if bound['pieces'][i]['owner'] == branch
             for j, p in enumerate(bound['pieces'][i]['flat'])
             if abs(p[0] - spec['root_level_grid']) < TOL]
    _need(roots and max(np.linalg.norm(np.cross(p - pivot, axis)) for p in roots) < TOL,
          'moving/fixed material hinge does not coincide with the original joint')
    return dict(pivot=pivot, axis=axis, moving=moving, owners=owners,
                source_points=source, span=float(np.ptp((xyz - pivot) @ axis)))


def _fixed_material_evidence(before_bound, before, after_bound, after, moving_owners):
    """Compare actual fixed facets, supporting refinements without nearest matches."""
    from .native_internal_bend import _panel_map
    maps = [_panel_map(piece, xyz) for piece, xyz in zip(before_bound['pieces'], before)]
    inventory = {(piece['source_face'], piece['owner']): [] for piece in before_bound['pieces']}
    for i, piece in enumerate(before_bound['pieces']):
        inventory[piece['source_face'], piece['owner']].append(i)
    # Fixed owners are normally unrefined. The fallback uses exact source
    # polygon containment when native aiming has conformed a neighboring edge.
    from shapely.geometry import Polygon
    error, checked = 0., 0
    for piece, xyz in zip(after_bound['pieces'], after):
        if piece['owner'] in moving_owners:
            continue
        candidates = inventory.get((piece['source_face'], piece['owner']), [])
        exact = next((i for i in candidates if set(piece['source']) <= set(before_bound['pieces'][i]['source'])), None)
        if exact is None:
            polygon = Polygon(np.asarray(piece['source'], float))
            exact = next((i for i in candidates if Polygon(np.asarray(before_bound['pieces'][i]['source'], float)).covers(polygon)), None)
        _need(exact is not None, 'fixed original material cannot be matched to the accepted pose')
        expected = np.asarray([maps[exact](q) for q in piece['source']])
        error = max(error, float(np.max(np.linalg.norm(expected - xyz, axis=1))))
        checked += 1
    _need(error < TOL, 'selected edit moved material outside its original subtree')
    return dict(fixed_panel_count=checked, maximum_fixed_material_motion_grid=error)


@dataclass
class OriginalBranchPoseState:
    bound: dict
    positions: list
    movements: list = field(default_factory=list)
    source_hashes: dict = field(default_factory=dict)
    local_check: dict = field(default_factory=dict)
    _narrowing_cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_bound(cls, bound, *, source_hashes=None, deadline=None):
        _deadline(deadline)
        bound = deepcopy(bound)
        state = cls(bound, [p['flat'].copy() for p in bound['pieces']],
                    source_hashes=dict(source_hashes or {}))
        state._validate(deadline=deadline)
        return state

    @classmethod
    def from_signed(cls, tree, base, material, scale, fold, order, *, source_hashes=None, deadline=None):
        from .corigami_pose import _bind_material
        return cls.from_bound(_bind_material(tree, base, material, scale, fold, order, deadline),
                              source_hashes=source_hashes, deadline=deadline)

    def to_payload(self):
        bound = self.bound
        payload = dict(schema='native_material_pose_v1', mode='geometric', geometric_pose=True,
            status='GEOMETRIC_ENDPOINT', valid=True, square_grid=bound['n'], grid_scale=bound['scale'],
            shaping_profile='oriented', semantic_plane_axes=[0, 1],
            coordinate_frame='Anchor-forward +x, semantic lateral +y, elevation +z; grid units.',
            original_branch_pose=True, source_hashes=deepcopy(self.source_hashes),
            source_layer_order=bound['order'], anchor_branch=bound['anchor'],
            anchor_semantic_azimuth=bound['anchor_azimuth'], branches=deepcopy(bound['branches']),
            movements=deepcopy(self.movements), local_shaped_cp_check=deepcopy(self.local_check),
            global_layers_checked=False, physical_folding_sequence_proved=False,
            pieces=[dict(id=p['id'], source_face=p['source_face'], owner=p['owner'],
                source_polygon_exact=[[str(v) for v in q] for q in p['source']],
                source_polygon_grid=[[float(v) for v in q] for q in p['source']],
                flat_polygon_grid=p['flat'].tolist(), posed_polygon_grid=np.asarray(xyz).tolist(),
                **{key: deepcopy(p[key]) for key in ('material_role', 'auxiliary_id', 'original_joint',
                    'original_joints', 'original_semantic_owner') if key in p})
                for p, xyz in zip(bound['pieces'], self.positions)])
        for key in ('material_frame', 'chain_material_binding', 'auxiliary_material_binding', 'photo_world_orientation'):
            if key in bound:
                payload[key] = deepcopy(bound[key])
        return payload

    def _validate(self, *, deadline=None):
        _deadline(deadline)
        audit = _audit_geometric_payload(self.to_payload())
        _need(audit['valid'], audit.get('first_failure', 'original material audit failed'))
        self.local_check = require_local_shaping(self.bound, self.positions, movements=self.movements)
        _deadline(deadline)
        return audit

    def _joint_candidate(self, branch, bend, *, deadline=None):
        _deadline(deadline)
        _need(bend in JOINT_BENDS, 'unknown named joint bend')
        hinge = _joint_frame(self.bound, self.positions, branch)
        rotation = _rotation(hinge['axis'], JOINT_BENDS[bend])
        proposal = [(xyz - hinge['pivot']) @ rotation.T + hinge['pivot']
                    if i in hinge['moving'] else xyz.copy()
                    for i, xyz in enumerate(self.positions)]
        event = dict(branch=branch, joint_name=self.bound['branches'][branch]['material_root_joint'],
            method='original_joint_hinge', status='GEOMETRIC_ENDPOINT', stage='complete',
            changed_material=True, bend=bend, turn_degrees=JOINT_BENDS[bend],
            axis_point_grid=hinge['pivot'].tolist(), axis_direction=hinge['axis'].tolist(),
            rotation_convention='rodrigues_right_hand_v1',
            moving_piece_ids=sorted(hinge['moving']), moving_owners=sorted(hinge['owners']),
            finite_joint_span_grid=hinge['span'], actual_original_joint=True,
            continuous_stack_motion_verified=False)
        return proposal, event

    def legal_joint_bends(self, branch, *, deadline=None):
        """Offer only endpoints admitted on this exact current paper state."""
        choices = []
        try:
            hinge = _joint_frame(self.bound, self.positions, branch)
        except PoseStop:
            return choices
        direction = _material_distal_direction(self.bound, self.positions, branch, deadline)
        spec = self.bound['branches'][branch]
        tips = [self.positions[i][j] for i, p in enumerate(self.bound['pieces']) if p['owner'] == branch
                for j, v in enumerate(p['flat']) if abs(v[0] - spec['tip_level_grid']) < TOL]
        tip = np.mean(tips, axis=0)
        for name, angle in JOINT_BENDS.items():
            try:
                proposal, event = self._joint_candidate(branch, name, deadline=deadline)
                candidate = OriginalBranchPoseState(self.bound, proposal, self.movements + [event], self.source_hashes)
                candidate._validate(deadline=deadline)
                rotation = _rotation(hinge['axis'], angle)
                delta = float(((tip - hinge['pivot']) @ rotation.T + hinge['pivot'] - tip)[2])
                choices.append(dict(bend=name, achieved_direction=_angles(rotation @ direction, self.bound['anchor_azimuth']),
                    tip_height_change_grid=delta, motion='raises distal support' if delta > TOL else
                    'lowers distal support' if delta < -TOL else 'moves distal support at the same height',
                    admission='complete material and local CP endpoint checks; layers and motion unproved'))
            except PoseStop:
                continue
        return choices

    def describe(self, *, deadline=None):
        narrowing = {row['element_name']: row for row in self.legal_narrowing(deadline=deadline)}
        rows = []
        for name, spec in self.bound['branches'].items():
            direction = _material_distal_direction(self.bound, self.positions, name, deadline)
            row = dict(name=name, element_name=name, parent=spec['parent'],
                joint_name=spec['material_root_joint'], length_grid=spec['length_grid'],
                current_direction=_angles(direction, self.bound['anchor_azimuth']),
                current_direction_xyz=direction.tolist(), descendants=sorted(self.bound['descendants'][name]),
                original_segment=True, legal_joint_bends=[],
                legal_narrowing=([narrowing[name]] if name in narrowing else []))
            try:
                hinge = _joint_frame(self.bound, self.positions, name)
                row.update(joint_pivot_grid=hinge['pivot'].tolist(), joint_axis_direction=hinge['axis'].tolist(),
                    finite_joint_span_grid=hinge['span'], legal_joint_bends=self.legal_joint_bends(name, deadline=deadline))
            except PoseStop as error:
                row['joint_bend_unavailable_reason'] = str(error)
            rows.append(row)
        orientation = self.bound.get('photo_world_orientation')
        if orientation:
            from .photo_first_pose import global_heading, world_rotation
            for row in rows:
                row['current_direction'] = global_heading(**row['current_direction'], orientation=orientation)
                row['current_direction_xyz'] = (world_rotation(orientation) @ np.asarray(row['current_direction_xyz'])).tolist()
                for choice in row['legal_joint_bends']:
                    choice['achieved_direction'] = global_heading(**choice['achieved_direction'], orientation=orientation)
                    # Local height deltas cannot establish world support after body incline.
                    choice.pop('tip_height_change_grid', None)
                    choice['motion'] = 'Named bend about the current material joint; achieved_direction is in global photo axes.'
        return dict(backend='original_signed_material',
            **({'photo_world_orientation': deepcopy(orientation)} if orientation else {}),
            original_branches=rows, elements=rows,
            accepted_edit_count=len(self.movements), initial_pose_automatically_aimed=False,
            global_layers_checked=False, physical_folding_sequence_proved=False)

    def tool_catalog(self):
        return tool_catalog(self)

    def legal_narrowing(self, *, deadline=None):
        """Disclose only cap folds admitted on these exact accepted facets."""
        from hashlib import sha256
        digest = sha256()
        digest.update(repr((self.bound['branches'], self.bound.get('sense', 1))).encode())
        for piece, xyz in zip(self.bound['pieces'], self.positions):
            digest.update(repr((piece['owner'], piece['source'], piece['map'])).encode())
            digest.update(np.asarray(piece['flat'], float).tobytes())
            digest.update(np.asarray(xyz, float).tobytes())
        key = digest.hexdigest()
        if self._narrowing_cache.get('key') == key:
            return deepcopy(self._narrowing_cache['rows'])
        rows = []
        for name in self.bound['branches']:
            _deadline(deadline)
            try:
                _, evidence = self.apply_narrowing(name, deadline=deadline)
                rows.append(dict(element_name=name, recipe='edge_taper',
                    before_middle_width_grid=evidence['before_middle_width_grid'],
                    after_middle_width_grid=evidence['after_middle_width_grid']))
            except PoseStop:
                continue
        self._narrowing_cache = dict(key=key, rows=deepcopy(rows))
        return rows

    def apply_joint_bend(self, element_name, joint_name, *, bend, deadline=None):
        _need(element_name in self.bound['branches'], 'unknown original branch')
        _need(joint_name == self.bound['branches'][element_name]['material_root_joint'],
              'selected joint is not the actual original branch root')
        proposal, event = self._joint_candidate(element_name, bend, deadline=deadline)
        # Isolate lazy native caches as well as posed arrays from the accepted state.
        candidate = OriginalBranchPoseState(deepcopy(self.bound), proposal,
            deepcopy(self.movements) + [event], deepcopy(self.source_hashes))
        audit = candidate._validate(deadline=deadline)
        fixed = _fixed_material_evidence(self.bound, self.positions, candidate.bound,
                                         candidate.positions, set(event['moving_owners']))
        measured = _material_distal_direction(candidate.bound, candidate.positions, element_name, deadline)
        evidence = dict(ok=True, tool='bend_at_joint', branch=element_name, joint_name=joint_name,
            bend=bend, actual_original_joint=True, achieved_direction=_angles(measured, self.bound['anchor_azimuth']),
            moving_owners=event['moving_owners'], geometry_audit=audit,
            local_shaped_cp_check=candidate.local_check, **fixed)
        return candidate, evidence

    def apply_rotation(self, rotations, *, deadline=None):
        _need(type(rotations) is list and bool(rotations), 'rotations must be a nonempty list')
        names = [row.get('element_name') for row in rotations if type(row) is dict]
        _need(len(names) == len(rotations) and len(set(names)) == len(names), 'rotations need distinct original branch names')
        candidate = deepcopy(self)
        evidence = []
        from .native_shape_strategies import fold_branch_strategy
        from .native_pose_events import remap_material_events
        for row in rotations:
            _need(set(row) <= {'element_name', 'az', 'el', 'target'}, 'unsupported original rotation argument')
            name = row['element_name']
            _need(name in candidate.bound['branches'], 'unknown original branch')
            _need(row.get('target', 'original') == 'original', 'only original semantic targets are supported')
            spec = candidate.bound['branches'][name]
            az, el = row.get('az', spec.get('azimuth_angle', 0.)), row.get('el', spec.get('elevation_angle', 0.))
            _need(type(az) in (int, float) and type(el) in (int, float) and math.isfinite(az)
                  and math.isfinite(el) and -180. <= az <= 180. and -90. <= el <= 90., 'invalid semantic branch direction')
            requested = dict(az=az, el=el)
            if candidate.bound.get('photo_world_orientation'):
                from .photo_first_pose import local_heading
                local = local_heading(az, el, candidate.bound['photo_world_orientation'])
                az, el = local['az'], local['el']
            target = _wrap(az - candidate.bound['anchor_azimuth'])
            check = None
            def admit(bound, positions, events):
                nonlocal check
                parents = events[-1].get('refinement_parent_piece_ids')
                history = candidate.movements if parents is None else remap_material_events(candidate.movements, parents)
                check = require_local_shaping(bound, positions, movements=history + events)
                return check
            bound, positions, events = fold_branch_strategy(candidate.bound, candidate.positions,
                name, target, target_elevation=el, strategy='auto', axis_policy='exact_target',
                validator=admit, deadline=deadline)
            parents = events[-1].get('refinement_parent_piece_ids')
            history = candidate.movements if parents is None else remap_material_events(candidate.movements, parents)
            moved = set().union(*(set(event['moving_owners']) for event in events))
            fixed = _fixed_material_evidence(candidate.bound, candidate.positions, bound, positions, moved)
            candidate = OriginalBranchPoseState(bound, positions, history + events, candidate.source_hashes, check or {})
            audit = candidate._validate(deadline=deadline)
            evidence.append(dict(branch=name, requested_direction=requested,
                methods=[event['method'] for event in events], actual_original_joint=False,
                moving_owners=sorted(moved), geometry_audit=audit, **fixed))
        return candidate, dict(ok=True, tool='rotation_3d', rotations=evidence,
                              local_shaped_cp_check=candidate.local_check)

    def apply_branch_bend(self, element_name, *, position, turn, amount, deadline=None):
        """Bend one branch at a named point of its free span, keeping its paper face.

        The free span runs from the last fixed or earlier crease seam to the
        distal support. A turn within the current paper plane uses the existing
        exact two-flip strategies, so the carried paper is not mirrored; a turn
        out of the plane uses one transverse crease. A branch bent before is
        bent again only beyond its latest crease.
        """
        from .native_shape_strategies import _distal_bound, _frame, fold_branch_strategy
        from .native_pose_events import remap_material_events
        _need(element_name in self.bound['branches'], 'unknown original branch')
        _need(position in BRANCH_BEND_POSITIONS, 'unknown position along the branch')
        _need(turn in BRANCH_BEND_TURNS, 'unknown branch bend turn')
        _need(amount in BRANCH_BEND_AMOUNTS, 'unknown branch bend amount')
        _deadline(deadline)
        bound, proximal = self.bound, None
        try:
            direction, normal = _frame(bound, self.positions, element_name)
        except PoseStop:
            previous = next((event for event in reversed(self.movements)
                             if event.get('branch') == element_name and event.get('moving_piece_ids')), None)
            _need(previous is not None, 'selected branch has no single paper frame and no earlier crease to bend beyond')
            bound, proximal = _distal_bound(self.bound, element_name, previous['moving_piece_ids'])
            direction, normal = _frame(bound, self.positions, element_name)
        angle = math.radians(BRANCH_BEND_AMOUNTS[amount])
        up = np.array([0., 0., 1.])
        if self.bound.get('photo_world_orientation'):
            from .photo_first_pose import world_rotation
            up = world_rotation(self.bound['photo_world_orientation']).T @ up
        if turn in ('azimuth_plus', 'azimuth_minus'):
            axis = up
            sign = 1. if turn == 'azimuth_plus' else -1.
        else:
            axis = np.cross(up, direction)
            _need(np.linalg.norm(axis) > TOL, 'a vertical branch has no defined rise or fall')
            axis /= np.linalg.norm(axis)
            sign = -1. if turn == 'raise' else 1.
            elevation_now = math.degrees(math.asin(float(np.clip(direction@up, -1., 1.))))
            _need(abs(elevation_now - sign*BRANCH_BEND_AMOUNTS[amount]) < 90.-1e-6,
                  'branch bend would tilt the branch past vertical')
        target = _rotation(axis, sign*math.degrees(angle))@direction
        _need(abs(float(target[2])) <= 1.-TOL, 'branch bend would point the branch vertically')
        azimuth = math.degrees(math.atan2(target[1], target[0]))
        elevation = math.degrees(math.asin(float(np.clip(target[2], -1., 1.))))
        in_plane = abs(float(target@normal)) < TOL
        strategies = ('shallow_folds', 'compact_shallow_folds') if in_plane else ('single', 'shallow_folds')
        failures = []
        for strategy in strategies:
            check = None
            def admit(result, positions, events):
                nonlocal check
                parents = events[-1].get('refinement_parent_piece_ids')
                history = self.movements if parents is None else remap_material_events(self.movements, parents)
                check = require_local_shaping(result, positions, movements=history + events)
                return check
            try:
                result, positions, events = fold_branch_strategy(bound, self.positions, element_name, azimuth,
                    target_elevation=elevation, strategy=strategy, axis_policy='exact_target',
                    validator=admit, deadline=deadline, lead_span_fraction=BRANCH_BEND_POSITIONS[position])
            except PoseStop as error:
                if error.stage == 'pose_budget':
                    raise
                failures.append(dict(strategy=strategy, stage=error.stage, reason=str(error)))
                continue
            if proximal is not None:
                result = dict(result, pieces=[dict(p, owner=element_name if p['owner'] == proximal else p['owner'])
                                              for p in result['pieces']])
            for event in events:
                event.update(branch_bend=dict(position=position, span_fraction=BRANCH_BEND_POSITIONS[position],
                    turn=turn, amount=amount, turn_degrees=BRANCH_BEND_AMOUNTS[amount],
                    beyond_earlier_crease=proximal is not None, paper_plane_turn=in_plane))
            parents = events[-1].get('refinement_parent_piece_ids')
            history = self.movements if parents is None else remap_material_events(self.movements, parents)
            # The bent branch's own paper before its new crease must not move.
            from .native_internal_bend import _panel_map
            crease_moved = set().union(*(set(event['moving_piece_ids']) for event in events))
            lineage = parents if parents is not None else list(range(len(result['pieces'])))
            previous = {}
            proximal_error, proximal_checked = 0., 0
            for i, piece in enumerate(result['pieces']):
                if piece['owner'] != element_name or i in crease_moved:
                    continue
                parent = lineage[i]
                if parent not in previous:
                    previous[parent] = _panel_map(self.bound['pieces'][parent], self.positions[parent])
                expected = np.asarray([previous[parent](q) for q in piece['source']])
                proximal_error = max(proximal_error, float(np.max(np.linalg.norm(expected-np.asarray(positions[i]), axis=1))))
                proximal_checked += 1
            _need(proximal_checked > 0, 'branch bend left none of the branch before its crease')
            _need(proximal_error < TOL, 'branch bend moved the branch before its crease')
            moved = set().union(*(set(event['moving_owners']) for event in events)) - {element_name}
            fixed = _fixed_material_evidence(self.bound, self.positions, result, positions, moved | {element_name})
            candidate = OriginalBranchPoseState(result, positions, history + events,
                                                deepcopy(self.source_hashes), check or {})
            audit = candidate._validate(deadline=deadline)
            measured = _material_distal_direction(candidate.bound, candidate.positions, element_name, deadline)
            return candidate, dict(ok=True, tool='bend_along_branch', branch=element_name, position=position,
                turn=turn, amount=amount, strategy=strategy, crease_count=len(events),
                requested_distal_direction=_angles(target, self.bound['anchor_azimuth']),
                achieved_direction=_angles(measured, self.bound['anchor_azimuth']),
                actual_original_joint=False, beyond_earlier_crease=proximal is not None,
                bent_branch_proximal_panel_count=proximal_checked,
                maximum_bent_branch_proximal_motion_grid=proximal_error,
                moving_owners=sorted(moved | {element_name}), geometry_audit=audit,
                local_shaped_cp_check=candidate.local_check, strategy_failures=failures, **fixed)
        raise PoseStop('branch_bend', 'no exact crease at this point of the branch is admitted',
                       unknown=True, witness=failures)

    def apply_narrowing(self, element_name, *, recipe='edge_taper', deadline=None):
        """Fold a real free-edge cap, retaining the accepted joint and paw."""
        from .native_edge_taper import fold_edge_cap, section_diameter
        from .native_internal_bend import _panel_map
        from .native_pose_events import remap_material_events
        _need(recipe == 'edge_taper', 'unknown deterministic narrowing recipe')
        _need(element_name in self.bound['branches'], 'unknown original branch')
        before_width = section_diameter(self.bound, self.positions, element_name)
        failures = []
        for side in (-1, 1):
            try:
                bound, positions, event = fold_edge_cap(self.bound, self.positions,
                    element_name, side, deadline=deadline)
                history = remap_material_events(self.movements, event['refinement_parent_piece_ids'])
                candidate = OriginalBranchPoseState(bound, positions, history+[event], deepcopy(self.source_hashes))
                audit = candidate._validate(deadline=deadline)
                after_width = section_diameter(bound, positions, element_name)
                _need(after_width < before_width-TOL, 'free-edge fold did not narrow the actual middle section')
                fixed = _fixed_material_evidence(self.bound, self.positions, bound, positions, {element_name})
                # Every moved child lies between the quarter stations; the
                # complete root/paw regions retain their preceding facet map.
                before_maps = [_panel_map(p, xyz) for p, xyz in zip(self.bound['pieces'], self.positions)]
                protected_error = 0.
                spec = bound['branches'][element_name]
                for i, (piece, xyz) in enumerate(zip(bound['pieces'], positions)):
                    if piece['owner'] != element_name:
                        continue
                    for q, flat, actual in zip(piece['source'], piece['flat'], xyz):
                        u = (flat[0]-spec['root_level_grid'])/(spec['tip_level_grid']-spec['root_level_grid'])
                        if u <= .25+TOL or u >= .75-TOL:
                            expected = before_maps[event['refinement_parent_piece_ids'][i]](q)
                            protected_error = max(protected_error, float(np.linalg.norm(expected-actual)))
                _need(protected_error < TOL, 'narrowing moved protected original joint or paw material')
                return candidate, dict(ok=True, tool='narrow_branch', branch=element_name, recipe=recipe,
                    width_measurement='maximum 3D distance across every actual facet of the material middle cross-section',
                    before_middle_width_grid=before_width, after_middle_width_grid=after_width,
                    maximum_protected_end_region_motion_grid=protected_error,
                    protection='Complete proximal and distal quarters, all other owners and original joint/paw material remain fixed.',
                    geometry_audit=audit, local_shaped_cp_check=candidate.local_check, **fixed)
            except PoseStop as error:
                failures.append(dict(side=side, reason=str(error), witness=error.witness))
        raise PoseStop('free_edge_taper', 'no admitted taper narrows the shaft while retaining its joint and paw',
                       unknown=True, witness=failures)


def tool_catalog(state):
    names = list(state.bound['branches'])
    narrowing_names = [row['element_name'] for row in state.legal_narrowing()]
    joint_names = []
    for name in names:
        try:
            _joint_frame(state.bound, state.positions, name)
            joint_names.append(name)
        except PoseStop:
            pass
    element = dict(type='string', enum=names)
    def obj(properties, required):
        return dict(type='object', properties=properties, required=required, additionalProperties=False)
    joint = obj(dict(element_name=element,
        joint_name=dict(type='string', enum=sorted({b['material_root_joint'] for b in state.bound['branches'].values()})),
        bend=dict(type='string', enum=list(JOINT_BENDS))), ['element_name', 'joint_name', 'bend'])
    rotation = obj(dict(element_name=element,
        az=dict(type='number', minimum=-180, maximum=180),
        el=dict(type='number', minimum=-90, maximum=90),
        target=dict(type='string', enum=['original'])), ['element_name'])
    tools = [dict(name='bend_at_joint', parameters=joint,
        description='Bend only the selected original branch and descendants around its actual finite original joint. '
            'Choose a listed legal_joint_bends option from the current observation; its attained direction and rise/fall are disclosed. '
            'The parent remains fixed. There is no substitute inset pivot.',
        eligibility=dict(available=bool(joint_names), elements=joint_names,
            condition='Current verified straight finite material joint and listed legal endpoint.',
            evidence='The current observation lists only endpoint-admitted named joint bends.')),
        dict(name='rotation_3d', parameters=obj(dict(rotations=dict(type='array', items=rotation, minItems=1)), ['rotations']),
        description='Aim only the listed original branches in semantic azimuth/elevation using native exact material folds. '
            'May add inset creases; use bend_at_joint for a bend at the existing original joint.',
        eligibility=dict(available=bool(names), elements=names,
            condition='Native exact current-paper construction and full local endpoint admission must pass.',
            evidence='Direction aiming can add inset creases; endpoint legality is checked on execution.')),
        dict(name='narrow_branch', parameters=obj(dict(element_name=dict(type='string', enum=narrowing_names),
            recipe=dict(type='string', enum=['edge_taper'])), ['element_name', 'recipe']),
            description='Fold an actual free-edge triangular cap inward to taper the shaft. '
                'The full proximal/distal quarters and every other branch remain fixed. '
                'Straight rectangular shafts may have no legal cap and reject. '
                'This changes the middle width; it does not promise uniform narrowing.',
            eligibility=dict(available=bool(narrowing_names), elements=narrowing_names,
                condition='An actual free-edge cap and straight current hinge, full-paper/local-CP checks, and reduced measured middle width.',
                evidence='Admission is checked on execution; full layers and continuous folding motion remain unproved.'))]
    if branch_bend_enabled():
        tools.append(dict(name='bend_along_branch', parameters=obj(dict(element_name=element,
            position=dict(type='string', enum=list(BRANCH_BEND_POSITIONS)),
            turn=dict(type='string', enum=list(BRANCH_BEND_TURNS)),
            amount=dict(type='string', enum=list(BRANCH_BEND_AMOUNTS))),
            ['element_name', 'position', 'turn', 'amount']),
            description='Bend the named branch partway along it, not at a joint: the part beyond the chosen point '
                '(one_quarter, middle or three_quarters of its free span) turns with its attached children. '
                'azimuth_plus/azimuth_minus turn it sideways by the amount, raise/lower tilt it. '
                'A branch bent before bends again only beyond its latest crease, so two bends make a curve. '
                'The paper before the point stays in place.',
            eligibility=dict(available=bool(names), elements=names,
                condition='Exact crease on the current paper with full local endpoint admission.',
                evidence='Admission is checked on execution; full layers and continuous folding motion remain unproved.')))
    return tools


def execute_tool(state, name, arguments, *, deadline=None, photo_target=False):
    """Strict semantic dispatch; failures retain the accepted state untouched."""
    try:
        _need(type(arguments) is dict, 'tool arguments must be an object')
        if name == 'bend_at_joint':
            _need(set(arguments) == {'element_name', 'joint_name', 'bend'}, 'joint bend needs only element_name, joint_name and bend')
            return state.apply_joint_bend(**arguments, deadline=deadline)
        if name == 'rotation_3d':
            _need(set(arguments) == {'rotations'}, 'rotation_3d supports only the listed rotations')
            if photo_target:
                _need(all(type(row) is dict and 'az' in row and 'el' in row for row in arguments['rotations']),
                      'photo-directed rotation requires explicit semantic azimuth and elevation')
            return state.apply_rotation(arguments['rotations'], deadline=deadline)
        if name == 'bend_along_branch':
            _need(branch_bend_enabled(), 'bend_along_branch is not enabled')
            _need(set(arguments) == {'element_name', 'position', 'turn', 'amount'},
                  'branch bend needs only element_name, position, turn and amount')
            return state.apply_branch_bend(**arguments, deadline=deadline)
        if name == 'narrow_branch':
            _need(set(arguments) == {'element_name', 'recipe'}, 'narrowing needs only element_name and recipe')
            return state.apply_narrowing(**arguments, deadline=deadline)
        raise ValueError('unsupported original-material shaping tool: ' + str(name))
    except (PoseStop, ValueError, KeyError, TypeError, IndexError) as error:
        return state, dict(ok=False, tool=name, reason=str(error), stage=getattr(error, 'stage', 'tool_arguments'),
                           witness=getattr(error, 'witness', None), accepted_state_unchanged=True)


def describe(state):
    return state.describe()

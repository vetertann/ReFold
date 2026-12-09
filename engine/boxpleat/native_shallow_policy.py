"""Deterministic frame policy for retained-material shallow folds.

This plans rotations, not material support or foldability.  The ordinary crease
executor must emit and admit every step.  No upstream backend is imported.
"""

import math

import numpy as np

from .native_internal_bend import _panel_map

TOL = 1e-8

LARGE_ANGLE = math.pi - math.radians(10.) + .05

def _need(ok, message):
    from .native_pose import PoseStop
    if not ok:
        raise PoseStop('geometric_fold_strategy', message, unknown=True)

def _unit(value, label):
    value = np.asarray(value, dtype=float)
    _need(value.shape == (3,) and np.isfinite(value).all()
          and abs(np.linalg.norm(value)-1.) < TOL, label+' must be a finite unit vector')
    return value.copy()

def _rotation(axis, degrees):
    angle = math.radians(degrees)
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return (math.cos(angle)*np.eye(3)+(1-math.cos(angle))*np.outer(axis, axis)
            +math.sin(angle)*skew)

def measure_owner_width(bound, state, branch, initial, normal):
    """Measure effective pleat width in the current folded owner chart.

    The source paper may accordion-fold many original units onto one effective
    transverse unit.  Using its unfolded bounding box would overestimate the
    zigzag's occupied depth.  Every retained source panel must still map
    isometrically into the measured chart; numeric width metadata is ignored.
    """
    initial, normal = _unit(initial, 'initial tangent'), _unit(normal, 'normal')
    _need(abs(float(initial@normal)) < TOL, 'material tangent and normal are not orthogonal')
    pieces = bound['pieces']
    _need(len(pieces) == len(state), 'width state does not bind every source panel')
    ids = [i for i, p in enumerate(pieces) if p['owner'] == branch]
    _need(bool(ids), 'width owner has no retained source paper')
    flat, posed, source = [], [], []
    source_transverse = None
    transverse = np.cross(initial, normal)
    for i in ids:
        panel, xyz = pieces[i], np.asarray(state[i], dtype=float)
        src = np.asarray(panel['source'], dtype=float)
        chart = np.asarray(panel['flat'], dtype=float)
        _need(src.ndim == 2 and src.shape[1] == 2 and xyz.shape == (len(src), 3)
              and chart.shape == xyz.shape and np.isfinite(xyz).all()
              and np.isfinite(chart).all(), 'width panel has inconsistent material vertices')
        try:
            mapping = _panel_map(panel, xyz)
        except ValueError:
            _need(False, 'width panel has no positive-area source basis')
        origin = mapping((0, 0))
        rows = np.asarray([mapping((1, 0))-origin, mapping((0, 1))-origin])
        _need(np.max(abs(rows@rows.T-np.eye(2))) < TOL
              and np.max(abs(np.asarray([mapping(q) for q in panel['source']])-xyz)) < TOL,
              'width measurement rejects nonisometric original source material')
        if source_transverse is None:
            source_transverse = rows@transverse
        flat.extend(chart[:, :2])
        posed.extend(xyz)
        source.extend(src)
    flat, posed, source = np.asarray(flat), np.asarray(posed), np.asarray(source)
    basis = np.column_stack((flat, np.ones(len(flat))))
    frame, _, rank, _ = np.linalg.lstsq(basis, posed, rcond=None)
    _need(rank == 3 and np.max(abs(basis@frame-posed)) < TOL
          and np.max(abs(frame[:2]@frame[:2].T-np.eye(2))) < TOL,
          'width owner has no single rigid current paper chart')
    chart_normal = np.cross(frame[0], frame[1])
    _need(float(chart_normal@normal) > 1.-TOL
          and abs(float(frame[0]@initial)) > 1.-TOL,
          'requested frame does not match the current owner material chart')
    projected = posed@transverse
    width = float(np.ptp(projected))
    _need(math.isfinite(width) and width > TOL, 'width owner has no positive transverse material span')
    return dict(width_grid=width, measurement='current_owner_vertex_transverse_span',
                transverse_xyz=transverse.tolist(), owner_piece_ids=ids,
                original_source_span_in_first_panel_transverse_chart_grid=float(np.ptp(source@source_transverse)),
                original_source_material_isometric=True, width_metadata_used=False)

def plan_shallow_folds(initial, normal, target, *, bound, state, branch,
                       strategy='shallow_folds', angle_policy='exact', base_inset=.1):
    """Plan planar half-turns then a transverse out-of-plane bend.

    ``exact`` preserves the requested direction.  ``upstream_legacy`` exposes
    the pinned upstream acute remainder and its 20 degree minimum literally;
    its measured target drift is diagnostic and cannot be admitted as exact.
    ``no_flip`` and enum value 2 are aliases of ``rotate_bend``.

    The bend inset is the caller's positive base inset plus the final planar
    crease's absolute longitudinal/transverse slope (and .05 clearance) times
    the measured effective folded width.  Slopes above 10 add no clearance.
    """
    aliases = {'no_flip': 'rotate_bend', 'NO_FLIP': 'rotate_bend',
               'ROTATE_BEND': 'rotate_bend', 'SHALLOW_FOLDS': 'shallow_folds',
               1: 'shallow_folds', 2: 'rotate_bend'}
    strategy = aliases.get(strategy, strategy)
    _need(strategy in ('shallow_folds', 'rotate_bend'), 'unknown shallow fold strategy')
    _need(angle_policy in ('exact', 'upstream_legacy'), 'unknown shallow angle policy')
    _need(math.isfinite(base_inset) and base_inset > 0., 'shallow base inset must be positive and finite')
    y, z, target = _unit(initial, 'initial tangent'), _unit(normal, 'normal'), _unit(target, 'target')
    width = measure_owner_width(bound, state, branch, y, z)
    requested = target.copy()
    projected = target-float(target@z)*z
    projection_norm = float(np.linalg.norm(projected))
    steps, last_slope = [], None

    def append(axis, angle, kind, inset):
        nonlocal y, z, last_slope
        axis = axis/np.linalg.norm(axis)
        before_y, before_z = y.copy(), z.copy()
        x = np.cross(y, z)
        slope = float(axis@y)/float(axis@x) if abs(float(axis@x)) > TOL else None
        rotation = _rotation(axis, angle)
        y, z = rotation@y, rotation@z
        steps.append(dict(kind=kind, direction_xyz=y.tolist(), axis_direction=axis.tolist(),
                          turn_degrees=float(angle), inset_grid=float(inset),
                          initial_direction_xyz=before_y.tolist(), initial_normal_xyz=before_z.tolist(),
                          final_normal_xyz=z.tolist(), axis_local_slope=slope))
        if kind == 'planar_half_turn':
            last_slope = slope

    planar_angle = 0.
    legacy_clamped = False
    if projection_norm > TOL:
        planar = projected/projection_norm
        planar_angle = math.acos(float(np.clip(y@planar, -1., 1.)))
        if planar_angle > TOL:
            if strategy == 'shallow_folds' and planar_angle < math.pi/2-TOL:
                x = np.cross(y, z)
                side = 1. if float(planar@x) >= 0 else -1.
                append(x+side/math.tan(LARGE_ANGLE/2)*y, -180., 'planar_half_turn', base_inset)
                if angle_policy == 'upstream_legacy':
                    legacy_clamped = planar_angle < math.radians(20.)
                    remainder = 2*math.pi-max(math.radians(20.), planar_angle)-LARGE_ANGLE
                    append(np.cross(y, z)+side/math.tan(remainder/2)*y,
                           180., 'planar_half_turn', base_inset)
                else:
                    # The second crease is determined from the actual transported
                    # frame and original target, preserving the two-flip normal.
                    axis = y+planar
                    if float(axis@np.cross(y, z)) < 0:
                        axis = -axis
                    append(axis, 180., 'planar_half_turn', base_inset)
            else:
                append(np.cross(z, planar-y), 180., 'planar_half_turn', base_inset)
    additional = ((abs(last_slope)+.05)*width['width_grid']
                  if last_slope is not None and abs(last_slope) <= 10. else 0.)
    # Projected target and normal component are taken in the original material
    # plane. After an odd half-turn its normal is reversed; this changes the
    # signed bend, while the final transverse axis carries the actual frame.
    normal_component = float(target@z)
    bend = math.degrees(math.atan2(normal_component, projection_norm))
    if abs(bend) > math.degrees(TOL):
        append(np.cross(y, z), bend, 'transverse_bend', base_inset+additional)
    error = float(np.linalg.norm(y-requested))
    return dict(strategy=strategy, angle_policy=angle_policy, steps=steps,
                requested_direction_xyz=requested.tolist(), effective_direction_xyz=y.tolist(),
                final_normal_xyz=z.tolist(), target_error_norm=error, exact_target=error < TOL,
                original_planar_angle_degrees=math.degrees(planar_angle),
                upstream_minimum_angle_applied=legacy_clamped,
                width_measurement=width, final_planar_axis_slope=last_slope,
                additional_bend_inset_grid=float(additional),
                continuous_stack_motion_verified=False)

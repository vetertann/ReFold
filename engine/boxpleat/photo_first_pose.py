"""Photo-selected semantic headings, with rigid world posture kept separate from folds."""
from copy import deepcopy
import math

import numpy as np


def direction(az, el):
    az, el = map(math.radians, (az, el))
    return np.array([math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)])


def angles(vector):
    x, y, z = vector
    return dict(az=math.degrees(math.atan2(y, x)),
                el=math.degrees(math.atan2(z, math.hypot(x, y))))


def world_rotation(orientation):
    """Proper rotation from the fixed anchor frame to global semantic axes.

    Roll is fixed: yaw then pitch keeps the lateral axis level. The anchor's
    visible incline is a whole-paper posture, never an internal body fold.
    """
    if not orientation:
        return np.eye(3)
    if orientation.get('kind') != 'rigid_global_posture_v1':
        raise ValueError('Unknown photo world posture.')
    az, el = orientation['az'], orientation['el']
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in (az, el)) or not (-180 <= az <= 180 and -90 <= el <= 90):
        raise ValueError('Invalid photo world posture.')
    yaw = math.radians(az-orientation['anchor_semantic_azimuth'])
    pitch = math.radians(el)
    c, s, ce, se = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[c*ce, -s, -c*se], [s*ce, c, -s*se], [se, 0., ce]])


def local_heading(az, el, orientation):
    anchor = orientation['anchor_semantic_azimuth']
    vector = world_rotation(orientation).T @ direction(az-anchor, el)
    result = angles(vector)
    result['az'] = (result['az']+anchor+180)%360-180
    return result


def global_heading(az, el, orientation):
    anchor = orientation['anchor_semantic_azimuth']
    result = angles(world_rotation(orientation) @ direction(az-anchor, el))
    result['az'] = (result['az']+anchor+180)%360-180
    return result


def validate_targets(result, tree, anchor):
    """The model supplies headings and observations only, for every frozen name."""
    from .llm_shaping import contains_forbidden_geometry
    if not isinstance(result, dict) or set(result) != {'description', 'body_orientation', 'branches'}:
        raise ValueError('Photo first pose requires description, body_orientation and branches.')
    if not isinstance(result['description'], str) or not result['description'].strip():
        raise ValueError('Photo first pose description is missing.')
    names = [row['name'] for row in tree['children']]
    rows = result['branches']
    if not isinstance(rows, list) or len(rows) != len(names) or any(not isinstance(row, dict) for row in rows):
        raise ValueError('Photo first pose must cover every frozen original branch.')
    if sorted(row.get('branch', '') for row in rows) != sorted(names):
        raise ValueError('Photo first pose branch names differ from the frozen tree.')
    if contains_forbidden_geometry(result):
        raise ValueError('Photo first pose must contain semantic headings only.')
    for row in [result['body_orientation'], *rows]:
        expected = {'az', 'el'} if row is result['body_orientation'] else {'branch', 'az', 'el', 'observation'}
        if not isinstance(row, dict) or set(row) != expected:
            raise ValueError('Photo first pose contains unsupported parameters.')
        if any(type(row[k]) not in (int, float) or not math.isfinite(row[k]) for k in ('az', 'el')) or not (-180 <= row['az'] <= 180 and -90 <= row['el'] <= 90):
            raise ValueError('Photo first pose requires finite semantic azimuth/elevation.')
        if 'branch' in row and (not isinstance(row['observation'], str) or not row['observation'].strip()):
            raise ValueError('Every photo heading needs a visible or uncertain observation.')
    body = next(row for row in rows if row['branch'] == anchor)
    if np.linalg.norm(direction(body['az'], body['el'])-direction(**result['body_orientation'])) > 1e-8:
        raise ValueError('Photo body orientation disagrees with the anchor branch heading.')
    return deepcopy(result)


def position_from_photo(state, targets, output, *, deadline=None):
    from .tree_position_start import position_original_from_tree
    orientation = dict(targets['body_orientation'], kind='rigid_global_posture_v1',
                       anchor_branch=state.bound['anchor'], anchor_semantic_azimuth=state.bound['anchor_azimuth'])
    rotations = []
    by_name = {row['branch']: row for row in targets['branches']}
    # Preserve the deterministic parent-first ordering used by exact positioning.
    from .native_pose import _requests
    for request in _requests(state.bound, [], allow_elevation=True):
        row = by_name[request['branch']]
        local = local_heading(row['az'], row['el'], orientation)
        rotations.append(dict(branch=row['branch'], azimuth_angle=local['az'], elevation_angle=local['el']))
    candidate, report = position_original_from_tree(state, output, deadline=deadline, movements=rotations)
    candidate.bound['photo_world_orientation'] = orientation
    candidate._validate(deadline=deadline)
    return candidate, report


def measure_targets(checks, targets, *, tolerance_degrees=.05):
    """Compare independent saved-mesh distal samples with the frozen photo choices."""
    wanted = {row['branch']: row for row in targets['branches']}
    measured = {row['branch']: row for row in checks['branches']}
    rows = []
    for name, target in wanted.items():
        samples = measured.get(name, {}).get('distal_heading_samples_deg', [])
        errors = [math.degrees(math.atan2(np.linalg.norm(np.cross(direction(az, el), direction(target['az'], target['el']))),
                 float(direction(az, el) @ direction(target['az'], target['el'])))) for az, el in samples]
        rows.append(dict(branch=name, target=dict(az=target['az'], el=target['el']), measured_headings=samples,
                         errors_deg=errors, attained=bool(errors) and max(errors) <= tolerance_degrees))
    return dict(valid=checks.get('valid') is True and all(row['attained'] for row in rows),
                branches=rows, attained=sum(row['attained'] for row in rows), requested=len(rows),
                tolerance_degrees=tolerance_degrees, evidence='Independent reopened mesh distal heading samples; useful photo resemblance remains model assessment.')

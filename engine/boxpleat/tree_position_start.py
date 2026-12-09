"""Transfer exact original-tree positioning into the current VLM paper state."""
from copy import deepcopy


def position_original_from_tree(state, output, *, deadline=None, movements=None):
    """Keep the exact kernel's refined paper and history; never restart flat.

    The caller must have admitted the signed base and must independently export
    and read back the returned state before presenting it to the model.
    """
    from .native_geometric_pose import continue_geometric_pose
    from .native_pose import _requests
    from .original_branch_pose import OriginalBranchPoseState
    import numpy as np

    if state.movements or any(not np.array_equal(xyz, piece['flat'])
                              for piece, xyz in zip(state.bound['pieces'], state.positions)):
        raise ValueError('Tree positioning is only available at the admitted signed-base start; current edits cannot be reset.')
    requests = _requests(state.bound, movements or [], allow_elevation=True)
    source = dict(status='STATIC_BASE_GLOBAL_CHECK_ACCEPTED', stage='admitted_signed_base',
        requested_actions=[dict(id=r['id'], input_index=r['input_index'], branch=r['branch'],
            target_degrees=r['target'], azimuth_angle=r['azimuth_angle'],
            elevation_angle=r['elevation_angle']) for r in requests])
    accepted = []
    def retain(bound, positions, report):
        accepted.append(OriginalBranchPoseState(deepcopy(bound), [p.copy() for p in positions],
            deepcopy(report['movements']), deepcopy(state.source_hashes),
            deepcopy(report.get('local_shaped_cp_check', {}))))
    report = continue_geometric_pose(deepcopy(state.bound), movements or [], output,
        deepcopy(state.source_hashes), deadline, source, profile='oriented',
        axis_policy='exact_target', strategy='auto', angle_policy='exact',
        accepted_state_callback=retain)
    if (report.get('valid') is not True or
            report.get('local_shaped_cp_check', {}).get('valid') is not True or
            len(report.get('attained_requested_action_ids', [])) != len(requests) or len(accepted) != 1):
        raise ValueError('Tree positioning did not attain and admit every original target: ' +
                         str(report.get('first_failure', report.get('status'))))
    candidate = accepted[0]
    candidate._validate(deadline=deadline)
    return candidate, report

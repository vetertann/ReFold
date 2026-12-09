"""Declared semantic shaping choices, kept outside the input tree geometry."""

def resolve_branch_shaping_policy(policies, branch, *, strategy='auto', angle_policy='exact', inset_grid=.1):
    policy = dict(strategy=strategy, angle_policy=angle_policy, inset_grid=float(inset_grid))
    policy.update((policies or {}).get(branch, {}))
    if policy['angle_policy'] == 'upstream_legacy' and policy['strategy'] != 'shallow_folds':
        raise ValueError('legacy angle policy requires resolved shallow_folds strategy')
    return policy

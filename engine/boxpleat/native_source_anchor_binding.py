"""Bind finite source-contour choices to the existing clipped-paper operator."""

from fractions import Fraction as Q

from dataclasses import dataclass

from hashlib import sha256

import json

from .native_pose import PoseStop, _deadline

def source_owner_banks(bound, branch):
    """All actual named owner banks, without selecting a guessed outer bank.

    Original allocations provide finite source interfaces. A restored original
    segment instead uses its own current material ownership interfaces and the
    common original semantic node. Each real segment is an open path; both
    directions and its terminal inscriptions are enumerated by the planner.
    """
    context = bound.get('shaping_source') or bound.get('central_shaping_source')
    if context is None:
        return []
    spec = bound['branches'][branch]
    packed = spec.get('packed_owner',branch)
    rows = next((a for a in context['allocations'] if a['branch'] == packed),None)
    if rows is None:
        raise PoseStop('source_anchor_policy','original owner allocation absent',unknown=True)
    lines = [(tuple(map(Q,s['p1'])),tuple(map(Q,s['p2'])),s['joint'])
             for s in rows.get('root_sides',())]
    if packed != branch:
        endpoints = {spec['start'],spec['end']}
        lines = []
        for edge,ids in bound.get('edges',{}).items():
            owners = {bound['pieces'][i].get('original_semantic_owner',bound['pieces'][i]['owner']) for i in ids}
            if branch not in owners:
                continue
            for other in owners-{branch}:
                if other not in bound['branches']:
                    continue
                other_spec = bound['branches'][other]
                common = endpoints & {other_spec['start'],other_spec['end']}
                if len(common) == 1:
                    lines.append((edge[0],edge[1],next(iter(common))))
    root = spec.get('material_root_joint',spec.get('start'))
    tip = spec.get('material_tip_semantic_node',spec.get('end'))
    return [dict(name=str(joint)+':'+str(i),joint=joint,
                 role='root' if joint == root else 'distal' if joint == tip else 'other',
                 segments=[dict(p1=a,p2=b)])
            for i,(a,b,joint) in enumerate(sorted(set(lines)))]

def branch_source_windows(bound,branch,*,deadline=None):
    """Actual owner support for ordinary branches; central contraction only there."""
    _deadline(deadline)
    if bound.get('central_shaping_source') is not None:
        from .native_central_shaping import central_source_windows
        central = central_source_windows(bound,branch,deadline=deadline)
        if central:
            return central
    context = bound.get('shaping_source') or bound.get('central_shaping_source')
    if context is None:
        return []
    packed = bound['branches'][branch].get('packed_owner',branch)
    allocation = next((a for a in context['allocations'] if a['branch'] == packed),None)
    if allocation is None:
        raise PoseStop('source_anchor_policy','ordinary source window lacks original owner',unknown=True)
    rectangles = [list(map(str,row)) for row in allocation['owned_rectangles']]
    return [dict(schema='native_original_owner_source_window_v1',branch=branch,
        packed_source_owner=packed,source_unit_grid=context['source_unit_grid'],
        window_rectangles_exact=rectangles,method='complete original owner support intersected with actual retained MAIN',
        actual_owner_intersection_required=True,central_contraction_applied=False,
        original_owner_retained=True,original_lengths_retained=True)]

def _source_signature(bound):
    return (Q(bound['n']),tuple((p['owner'],p.get('original_semantic_owner',p['owner']),
        p.get('material_role'),p.get('auxiliary_id'),tuple(tuple(q) for q in p['source'])) for p in bound['pieces']))

@dataclass(frozen=True)
class _PreparedAnchors:
    branch: str
    inset: Q
    domain_sha256: str
    source_signature: tuple
    candidates: tuple

def bind_source_anchor(bound, branch, hint, *, inset, deadline=None):
    """Bind an immutable internal choice, without regenerating its planner.

    Preparing a cold/resumed domain performs exact source atomization once.
    The current consumer additionally checks actual panel maps, shared seams,
    window plane and all fixed/distal supports. Those physical checks are
    independent of the anchor-selection recipe.
    """
    _deadline(deadline)
    try:
        domain,index = hint
        if (not isinstance(domain,_PreparedAnchors) or domain.branch != branch or
                domain.inset != Q(str(inset)) or domain.source_signature != _source_signature(bound)):
            raise ValueError('prepared source anchor domain does not bind this original material')
        row = next(json.loads(row) for i,row in domain.candidates if i == index)
        row['source_anchor'] = tuple(map(Q,row['source_anchor']))
        row['domain_sha256'] = domain.domain_sha256
        return row
    except (KeyError,TypeError,ValueError,StopIteration) as error:
        raise PoseStop('source_anchor_policy',str(error),unknown=True) from error

def fold_branch_at_source_anchors(bound,state,branch,target,elevation,window_rectangles_exact,*,
                                  source_unit_grid,banks=None,inset=.1,deadline=None,validator=None,
                                  cursor=0,expected_domain_sha256=None,
                                  expected_continuation_sha256=None,charge=None):
    """Try finite source choices on fresh original material; keep all gates.

    The shared wall-clock deadline controls the attempt loop. Each visited
    inscription costs one recorded candidate unit, including outside-MAIN or
    duplicate-axis choices. An optional shared work-counter callback receives
    those same units. Failure witnesses retain the domain and next cursor.
    """
    from .native_source_anchor_policy import plan_source_anchors
    from .native_window_branch_fold import fold_branch_in_source_window
    banks = source_owner_banks(bound,branch) if banks is None else banks
    continuation = sha256(json.dumps(dict(source=_source_signature(bound),
        state=[[[float(v).hex() for v in q] for q in xyz] for xyz in state],
        branch=branch,target=target,elevation=elevation,window=window_rectangles_exact,
        inset=inset,unit=source_unit_grid),sort_keys=True,default=str).encode()).hexdigest()
    if (expected_continuation_sha256 is not None and expected_continuation_sha256 != continuation or
            cursor and expected_continuation_sha256 is None):
        raise PoseStop('source_anchor_policy','anchor cursor does not bind current maps, window and request',unknown=True)
    failures,levels,charged = [],set(),0
    domain = expected_domain_sha256
    page = plan_source_anchors(bound,branch,source_unit_grid=source_unit_grid,inset_grid=inset,
        banks=banks,cursor=cursor,deadline=deadline,expected_domain_sha256=domain,charge=charge)
    domain = page['domain_sha256']
    charged = page['charged_candidate_units']
    prepared = _PreparedAnchors(branch,Q(str(inset)),domain,_source_signature(bound),
        tuple((c['index'],json.dumps(c,sort_keys=True,default=str)) for c in page['candidates']))
    candidates = iter(page['candidates'])
    while True:
        try:
            _deadline(deadline)
            candidate = next(candidates,None)
            if candidate is not None:
                cursor = candidate['index']+1
                try:
                    result,endpoint,event = fold_branch_in_source_window(bound,state,branch,target,elevation,
                        window_rectangles_exact,inset=inset,deadline=deadline,_source_anchor_hint=(prepared,candidate['index']))
                    # Distinct source anchors can define the same physical
                    # line. A locally rejected line need not be checked twice.
                    key = float(event['crease_normal_level_grid']).hex()
                    if key in levels:
                        continue
                    levels.add(key)
                    if validator is not None:
                        _deadline(deadline)
                        validator(result,endpoint,event)
                        _deadline(deadline)
                    event['source_anchor_search'] = dict(domain_sha256=domain,next_cursor=cursor,
                        continuation_sha256=continuation,
                        total_candidate_units=page['total_candidates'],charged_candidate_units=charged,
                        previous_failures=failures,exhausted=cursor == page['total_candidates'])
                    return result,endpoint,event
                except PoseStop as error:
                    if error.stage in ('pose_budget','source_anchor_policy'):
                        raise
                    failures.append(dict(candidate_index=candidate['index'],stage=error.stage,reason=str(error)))
            else:
                cursor = page['next_cursor']
                raise PoseStop('source_anchor_exhausted','no finite actual-source inscription passed all gates',
                    unknown=True,witness=dict(domain_sha256=domain,next_cursor=cursor,
                    continuation_sha256=continuation,
                    total_candidate_units=page['total_candidates'],charged_candidate_units=charged,attempts=failures))
        except PoseStop as error:
            if error.stage == 'pose_budget':
                error.witness = dict(domain_sha256=domain,next_cursor=cursor,charged_candidate_units=charged,
                                     continuation_sha256=continuation,attempts=failures,resource_limit=True)
            raise

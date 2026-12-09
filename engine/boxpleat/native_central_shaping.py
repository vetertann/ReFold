"""Temporary source windows after an admitted native central opening.

Windows limit new crease insertion. They never replace original ownership,
requested lengths, joint contours or the paper propagated by the endpoint.
Banks are the actual named original-joint source interfaces, rather than an
inferred box around bent material.
"""

from fractions import Fraction as Q

from .internal_edge_allocation_audit import _area

def _rect(raw):
    result = tuple(Q(str(v)) for v in raw)
    if len(result) != 4 or not (result[0] < result[2] and result[1] < result[3]):
        raise ValueError('central shaping source rectangle is empty or malformed')
    return result

def _polygon(rect):
    a,b,c,d = rect
    return [(a,b),(c,b),(c,d),(a,d)]

def _subtract(rect, removed):
    x0,y0,x1,y1 = rect
    a,b,c,d = max(x0,removed[0]),max(y0,removed[1]),min(x1,removed[2]),min(y1,removed[3])
    if a >= c or b >= d:
        return [rect]
    return [r for r in ((x0,y0,a,y1),(c,y0,x1,y1),(a,y0,c,b),(a,d,c,y1))
            if r[0] < r[2] and r[1] < r[3]]

def central_source_window(bound, branch, *, deadline=None, bank_joint=None):
    """Derive a finite source support from original owned paper and real banks."""
    from .native_pose import _deadline
    _deadline(deadline)
    context = bound.get('central_shaping_source')
    if context is None:
        return None
    source_owner = bound.get('branches', {}).get(branch, {}).get('packed_owner', branch)
    row = next((row for row in context['allocations'] if row['branch'] == source_owner), None)
    if row is None:
        raise ValueError('central shaping window lacks the original owner')
    rects = list(map(_rect, row['owned_rectangles']))
    n = Q(context['grid_size'])
    if any(not all(0 <= v <= n for v in r) for r in rects):
        raise ValueError('central shaping owner leaves original paper')
    axis = 0 if context['axis'] == 'vertical' else 1
    center = n/2
    unit = Q(context['source_unit_grid'])
    if unit <= 0 or branch not in bound.get('branches', {}):
        raise ValueError('central shaping requires an original branch and positive source unit')
    spec = bound['branches'][branch]
    sides = row.get('root_sides', ())
    bank_lines = [(tuple(map(Q,s['p1'])),tuple(map(Q,s['p2'])),s['joint']) for s in sides]
    bank_source = 'original named source interfaces'
    if source_owner != branch:
        # A restored private segment uses its own actual ownership interfaces,
        # not the two remote endpoint banks of its packed parent. These source
        # contours do not assert that a paper crease already exists there.
        pieces = bound.get('pieces', ())
        interfaces = []
        endpoints = {bound['branches'][branch]['start'],bound['branches'][branch]['end']}
        for edge, ids in bound.get('edges', {}).items():
            _deadline(deadline)
            names = {pieces[i]['owner'] for i in ids}
            if branch not in names:
                continue
            for other in names-{branch}:
                if other not in bound['branches']:
                    continue
                common = endpoints & {bound['branches'][other]['start'],bound['branches'][other]['end']}
                if len(common) == 1:
                    interfaces.append((edge[0],edge[1],next(iter(common))))
        if not interfaces:
            raise ValueError('central restored segment lacks actual original-node source banks')
        bank_lines = sorted(set(interfaces))
        bank_source = 'actual restored original-segment ownership interfaces; no existing-crease claim'
    touches = lambda a,b: a[axis] == b[axis] == center
    if not any(touches(a,b) for a,b,_ in bank_lines):
        return None
    root_joint = spec.get('material_root_joint', spec['start'])
    tip_joint = spec.get('material_tip_semantic_node', spec['end'])
    tip_degree = sum(tip_joint in (edge['start'],edge['end']) for edge in bound['branches'].values())
    internal = tip_degree > 1
    outer_joint = tip_joint if internal else root_joint
    if bank_joint is not None:
        if bank_joint not in (root_joint,tip_joint):
            raise ValueError('alternate window bank is not an original material endpoint')
        outer_joint = bank_joint
    outer_lines = [(a,b) for a,b,joint in bank_lines if joint == outer_joint]
    if not outer_lines:
        which = 'distal' if internal else 'root'
        raise ValueError('central source window lacks its actual '+which+' original-joint bank')
    windows = list(rects)
    for a,b in outer_lines:
        _deadline(deadline)
        if a == b or (a[0] != b[0] and a[1] != b[1]):
            raise ValueError('central source bank is not an actual finite axial contour')
        # The finite-segment L-infinity offset is the same source-distance
        # primitive used by native contour landmarks. For a terminal source
        # this contracts real root sides without inventing an edge at B. For
        # an internal strip it contracts the actual distal/outer bank.
        removed = (min(a[0],b[0])-unit,min(a[1],b[1])-unit,
                   max(a[0],b[0])+unit,max(a[1],b[1])+unit)
        windows = [part for rect in windows for part in _subtract(rect, removed)]
    bank_role = 'root' if outer_joint == root_joint else 'distal'
    method = 'actual named '+bank_role+' bank finite-segment inset'
    return dict(schema='native_central_shape_window_v1', branch=branch, packed_source_owner=source_owner,
        axis=context['axis'],
        source_unit_grid=str(unit), method=method, original_rectangles_exact=[list(map(str,r)) for r in rects],
        window_rectangles_exact=[list(map(str,r)) for r in windows],
        adjusted_bank_joint=outer_joint, bank_role=bank_role,
        adjusted_bank_segments_exact=[dict(p1=list(map(str,a)),p2=list(map(str,b))) for a,b in outer_lines],
        outer_bank_joint=outer_joint if internal else None,
        outer_bank_segments_exact=[dict(p1=list(map(str,a)),p2=list(map(str,b))) for a,b in outer_lines] if internal else [],
        bank_source=bank_source,
        original_area_exact=str(sum((abs(_area(_polygon(r))) for r in rects),Q(0))),
        window_area_exact=str(sum((abs(_area(_polygon(r))) for r in windows),Q(0))),
        original_owner_retained=True, original_lengths_retained=True,
        empty_window_skips_crease_insertion=not windows)

def central_source_windows(bound,branch,*,deadline=None):
    """Default support first, then each other actual original endpoint bank.

    Free paper-border tips do not become invented banks. Alternative windows
    use the same finite-segment source-distance operation on the same complete
    original owner; they never change ownership, length or source dimensions.
    """
    first = central_source_window(bound,branch,deadline=deadline)
    if first is None:
        return []
    from .native_source_anchor_binding import source_owner_banks
    records = [first]
    seen = {tuple(sorted(tuple(map(Q,row)) for row in first['window_rectangles_exact']))}
    spec = bound['branches'][branch]
    endpoints = {spec.get('material_root_joint',spec['start']),spec.get('material_tip_semantic_node',spec['end'])}
    banks = {bank['joint'] for bank in source_owner_banks(bound,branch)} & endpoints
    for joint in sorted(banks,key=str):
        if joint == first['adjusted_bank_joint']:
            continue
        record = central_source_window(bound,branch,deadline=deadline,bank_joint=joint)
        key = tuple(sorted(tuple(map(Q,row)) for row in record['window_rectangles_exact']))
        if key not in seen:
            records.append(record)
            seen.add(key)
    return records

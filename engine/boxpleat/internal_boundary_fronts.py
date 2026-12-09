"""Optional PROXY return fronts, distinct from real material attachments.

The full-span return uses a true square side opposite a real root at span 2k.
The mode preference is structural, not a calibrated quality metric.
An independent clipped-return option keeps the zero support outside the sheet
at original root distance 2k, admitting only the strict span window k<W<2k.
"""
from fractions import Fraction as Q

SIDE_NAMES = ('left', 'right', 'bottom', 'top')


def side_rows(rect, n):
    x0, y0, x1, y1 = rect
    return ((x0 != 0, (x0,y0), (x0,y1), (1,0,-x0)),
            (x1 != n, (x1,y0), (x1,y1), (-1,0,x1)),
            (y0 != 0, (x0,y0), (x1,y0), (0,1,-y0)),
            (y1 != n, (x0,y1), (x1,y1), (0,-1,y1)))


def maximum_depth(rect, forms):
    # For complete rectangle-side fronts, independent x/y pairs attain their
    # one-dimensional maxima simultaneously. No sampled ceiling is used.
    limits=[]
    for axis in (0,1):
        count=sum(bool(f[axis]) for f in forms)
        if count:limits.append(Q(rect[axis+2]-rect[axis], count))
    return min(limits) if limits else None


def _clipped_chart(rect,n,k,index,rows):
    attached,p,q,_=rows[index];axis=index//2;opposite=index^1
    if attached or not rows[opposite][0]:return None
    span=rect[axis+2]-rect[axis]
    if not k<span<2*k:return None
    tangent=1-axis;lo,hi=rect[tangent],rect[tangent+2]
    tangent_sides=(2,3) if axis==0 else (0,1)
    count=sum(rows[i][0] for i in tangent_sides)
    # The opposed pair caps depth at k. Attainment is exactly feasibility of
    # f=k with all tangent real fronts >=k; span/count ignores the offset.
    if count and hi-lo<count*k:return None
    real=tuple(map(Q,rows[opposite][3]))
    virtual=(-real[0],-real[1],2*Q(k)-real[2])
    boundary_depth=2*k-span
    seed_lo=lo+boundary_depth*rows[tangent_sides[0]][0]
    seed_hi=hi-boundary_depth*rows[tangent_sides[1]][0]
    if seed_lo>=seed_hi:return None
    seed_p=list(p);seed_q=list(q)
    seed_p[tangent]=seed_lo;seed_q[tangent]=seed_hi
    support_coordinate=(Q(k)-real[2])/real[axis]
    support_p=list(p);support_q=list(q)
    support_p[axis]=support_q[axis]=support_coordinate
    return {'front_mode':'CLIPPED_ONE_B_RETURN',
        'selected_boundary_front':{'side':SIDE_NAMES[index],
            'p1':list(map(str,p)),'p2':list(map(str,q))},
        'virtual_return_front':{'opposite_real_side':SIDE_NAMES[opposite],
            'affine':list(map(str,virtual)),'normal_span':str(span),'return_depth':str(k),
            'definition':'2k_minus_opposite_real_root_distance','support_location':'outside_actual_sheet'},
        'return_tie_seam':{'p1':list(map(str,support_p)),'p2':list(map(str,support_q)),'role':'support'},
        'active_boundary_axis_seed':{'p1':list(map(str,seed_p)),'p2':list(map(str,seed_q)),
            'role':'boundary','provenance':'virtual_front_minimum_on_actual_B'},
        'front_provenance':'clipped_exterior_return_2k_minus_real_root'}


def leaf_charts(rect, n, k, enabled, *, invariant=False,allow_clipped_return_fronts=False,
                spend=lambda count=1:None):
    rows=side_rows(rect,n)
    real=[row[3] for row in rows if row[0]]
    choices=[]
    if allow_clipped_return_fronts:
        for index in range(len(rows)):
            spend()
            if invariant and index<2:continue
            chart=_clipped_chart(rect,n,k,index,rows)
            if chart is not None:choices.append(chart)
    if enabled:
        for index,(attached,p,q,form) in enumerate(rows):
            axis=index//2
            if attached or not rows[index ^ 1][0]:continue
            if rect[axis+2]-rect[axis] != 2*k:continue
            # A fixed chart under x reflection cannot select just one x side.
            if invariant and index<2:continue
            if maximum_depth(rect, real+[form]) != k:continue
            choices.append({'front_mode':'PAIRED_ONE_B',
                'selected_boundary_front':{'side':SIDE_NAMES[index],
                    'p1':list(map(str,p)), 'p2':list(map(str,q))},
                'front_provenance':'actual_original_square_B_return'})
    if maximum_depth(rect,real)==k:
        real_choice={'front_mode':'REAL_ROOT','front_provenance':'complete_real_roots'}
        if allow_clipped_return_fronts:
            # Preserve full-span paired priority. An already sufficient real
            # chart precedes a redundant clipped chart, without deleting either.
            paired=[];clipped=[]
            for choice in choices:
                spend()
                (paired if choice['front_mode']=='PAIRED_ONE_B' else clipped).append(choice)
            choices=paired+[real_choice]+clipped
        else:choices.append(real_choice)
    return tuple(choices)


def allocation_forms(allocation,n):
    rows=side_rows(allocation['outer_rect'],n)
    forms=[tuple(map(Q,row[3])) for row in rows if row[0]]
    if allocation.get('front_mode')=='PAIRED_ONE_B':
        index=SIDE_NAMES.index(allocation['selected_boundary_front']['side'])
        forms.append(tuple(map(Q,rows[index][3])))
    elif allocation.get('front_mode')=='CLIPPED_ONE_B_RETURN':
        index=SIDE_NAMES.index(allocation['selected_boundary_front']['side'])
        real=tuple(map(Q,rows[index^1][3]))
        forms.append((-real[0],-real[1],2*Q(allocation['grid_length'])-real[2]))
    return forms

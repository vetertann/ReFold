"""Default-off finite recursive rectangular/staircase subtree grammar (PROXY).

A joint may have any number of recursively rectangular child footprints and
one residual monotone staircase child.  Coordinates are enumerated by code;
only real incoming/sibling material can create its steps.  No source layout,
animal identity, M/V choice, assignment or simulator is an input.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from fractions import Fraction as Q
from itertools import combinations
from time import monotonic

from . import internal_edge_allocation as old
from .general_metric_rectangular_packing import _parse
from .internal_boundary_fronts import leaf_charts
from .metric_rectangular_packing import GRID_CAP, MetricPackingError, MetricRectangularPacking
from .regional_pleats import Packing, Construction, Region, Segment, RegionalPleatError

VERSION = 'stepped_complete_contour_v1'
POLICY = 'recursive_rectangular_siblings_and_one_residual_monotone_child_v1'
SIDE_POLICY = 'whole_side_groups_and_reserved_continuation_v1'
CHILD_POLICY = 'real_child_bands_backwards_collar_and_single_event_recesses_v1'
CHAIN_GROUP_POLICY = 'absolute_square_continuation_and_recursive_complement_v1'
SHARED_ROW_POLICY = 'true_square_edge_terminal_row_before_recursive_rectangles_v1'


def _opening_profile(mask,n,spend=lambda count=1:None,*,require_full_end=True):
    """Actual connected row-convex paper, widening to the true square side.

    A bounding box or a local pocket edge never becomes a free paper side.
    """
    if not mask:return None
    spend(len(mask));rows=defaultdict(list)
    for x,y in mask:
        if not (0<=x<n and 0<=y<n):return None
        rows[y].append(x)
    a=min(rows);profile=[]
    for y in range(a,n):
        spend();xs=rows.get(y,())
        if not xs:return None
        l,r=min(xs),max(xs)+1
        if len(xs)!=r-l:return None
        if profile and (l>profile[-1][0] or r<profile[-1][1]):return None
        profile.append((l,r))
    if require_full_end and profile[-1]!=(0,n):return None
    return a,tuple(profile)


def _positive_continuation_passage(opening,n,k,spend=lambda count=1:None):
    """Necessary top offset gap for either supported recipient chart.

    Monotone widening makes the top interval the narrowest. Every real x
    frontier costs k; a true square side costs zero. Further subtraction
    cannot improve this gap. Defer staircase wall-end height tests: later
    side groups reaching N can legitimately leave a rectangular recipient.
    """
    spend();a,profile=opening;l,r=profile[0]
    return r-l-k*((l!=0)+(r!=n))>0 and (a==0 or a+k<n)


def _side_event_slots(opening,side,previous_end=None,spend=lambda count=1:None):
    """Maximal constant *own* frontiers, including opposite-only events.

    A sequence starts at a real outward event, or immediately below its last
    rectangle. It cannot skip cells and restart within an unchanged frontier.
    Returned end bounds are exclusive row heights, not constructor geometry.
    """
    a,profile=opening;offset=0
    while offset<len(profile):
        spend();end=offset+1;anchor=profile[offset][side]
        while end<len(profile) and profile[end][side]==anchor:
            spend();end+=1
        start=a+offset;stop=a+end
        if previous_end is None or start>=previous_end:
            yield anchor,start,stop
        elif start<previous_end<stop:
            yield anchor,previous_end,stop
        offset=end


def _ordered_subsets(indices,signatures,spend=lambda count=1:None):
    """Finite label-canonical ordered subsets; only proven equal signatures.

    Caller controls size ordering. No dimensions or author placements enter.
    """
    def choose(remaining,count,prefix):
        if not count:
            yield prefix;return
        represented=set()
        for index in remaining:
            spend();key=signatures[index]
            if key in represented:continue
            represented.add(key)
            yield from choose(tuple(i for i in remaining if i!=index),count-1,prefix+(index,))
    for count in range(1,len(indices)+1):
        yield from choose(indices,count,())


def _side_orders(indices,signatures,spend=lambda count=1:None):
    """Canonical ordered left/right partitions of every real remaining child."""
    if not indices:
        yield (),();return
    for order in _ordered_subsets(indices,signatures,spend):
        if len(order)!=len(indices):continue
        for split in range(len(order)+1):
            spend();yield order[:split],order[split:]


def _joint_recipient_choices(rows, prefer_neighbours):
    """Try each actual internal recipient, then the complete legacy traversal."""
    return tuple(i for i,(_,child) in enumerate(rows) if child is not None)+(None,) if prefer_neighbours else (None,)


def _joint_branch_choices(remaining, recipient):
    return tuple(i for i in remaining if i!=recipient) if recipient in remaining and len(remaining)>1 else remaining


def _rectangle_frontier_counts(mask,spend):
    """Necessary rectangle-cover bound, using four separate actual frontiers.

    Every exposed row/column endpoint is a side of some covering rectangle.
    Passing these counts is not sufficient for a rectangle cover or foldability.
    """
    spend(len(mask));rows={};columns={}
    for x,y in mask:
        if y not in rows:rows[y]=[x,x+1]
        else:rows[y]=[min(rows[y][0],x),max(rows[y][1],x+1)]
        if x not in columns:columns[x]=[y,y+1]
        else:columns[x]=[min(columns[x][0],y),max(columns[x][1],y+1)]
    return dict(row_left=len({p[0] for p in rows.values()}),
                row_right=len({p[1] for p in rows.values()}),
                column_bottom=len({p[0] for p in columns.values()}),
                column_top=len({p[1] for p in columns.values()}))


def require(ok, reason):
    if not ok:
        raise MetricPackingError(reason)


def cells(rect):
    x0,y0,x1,y1=rect
    return frozenset((x,y) for y in range(y0,y1) for x in range(x0,x1))


def bounds(mask):
    xs,ys=zip(*mask)
    return min(xs),min(ys),max(xs)+1,max(ys)+1


def rectangles(mask):
    """Unique row-run serialization, merging equal consecutive runs only."""
    runs=defaultdict(list)
    for y in sorted({y for _,y in mask}):
        xs=sorted(x for x,v in mask if v==y)
        start=last=xs[0]
        for x in xs[1:]:
            if x!=last+1:runs[start,last+1].append(y);start=x
            last=x
        runs[start,last+1].append(y)
    result=[]
    for (a,b),ys in sorted(runs.items()):
        start=last=ys[0]
        for y in ys[1:]:
            if y!=last+1:result.append((a,start,b,last+1));start=y
            last=y
        result.append((a,start,b,last+1))
    return tuple(sorted(result,key=lambda r:(r[1],r[0],r[3],r[2])))


def connected(mask):
    if not mask:return False
    todo=[next(iter(mask))];seen=set()
    while todo:
        p=todo.pop()
        if p in seen:continue
        seen.add(p);x,y=p
        todo.extend(q for q in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)) if q in mask and q not in seen)
    return len(seen)==len(mask)


def _transform(point,n,orientation):
    """D4 coordinates, applied to vertices rather than treating pockets as paper."""
    x,y=point
    if orientation&4:x=n-x
    for _ in range(orientation&3):x,y=n-y,x
    return x,y


def _transformed_cells(mask,n,orientation):
    return frozenset(tuple(int(v-Q(1,2)) for v in _transform((Q(x)+Q(1,2),Q(y)+Q(1,2)),n,orientation))
                     for x,y in mask)


def _global_form(form,n,orientation):
    origin=_transform((0,0),n,orientation)
    ex=_transform((1,0),n,orientation);ey=_transform((0,1),n,orientation)
    a,b,c=form
    return (Q(a*(ex[0]-origin[0])+b*(ex[1]-origin[1])),
            Q(a*(ey[0]-origin[0])+b*(ey[1]-origin[1])),Q(a*origin[0]+b*origin[1]+c))


def _stair_chart(mask,n,k,spend):
    """Recognize the finite grammar; never enumerate arbitrary owner masks."""
    for orientation in range(8):
        spend();transformed=_transformed_cells(mask,n,orientation)
        a=min(y for _,y in transformed);profile=[];valid=True
        for y in range(a,n):
            spend();xs=sorted(x for x,v in transformed if v==y)
            if not xs or xs!=list(range(xs[0],xs[-1]+1)):
                valid=False;break
            profile.append((xs[0],xs[-1]+1))
        if not valid or any(l1>l0 or r1<r0 for (l0,r0),(l1,r1) in zip(profile,profile[1:])):
            continue
        if profile[-1]!=(0,n):continue
        left=[];right=[]
        # Each drop of an exposed wall ends one maximal real side block.
        for index,(l,r) in enumerate(profile):
            next_l,next_r=profile[index+1] if index+1<len(profile) else (0,n)
            h=a+index+1
            if l and next_l<l:left.append((l,h))
            if r<n and next_r>r:right.append((r,h))
        if not left and not right:continue
        if left and right and a==0:continue  # opposed walls require a real cap
        h=max([a]+[v for _,v in left+right])
        if h+k>=n:continue
        expanded=[]
        # A true square edge has no attached cap, matching distance_terms below.
        for y in range(a+k if a else 0,n):
            spend();l=max([0]+[b+k for b,t in left if y<t+k])
            r=min([n]+[c-k for c,t in right if y<t+k])
            if l>=r:valid=False;break
            expanded.extend((x,y) for x in range(l,r))
        if not valid:continue
        pocket_local=frozenset(expanded)
        # Return to original coordinates without rounding any vertex.
        inverse=next(i for i in range(8) if all(_transform(_transform(p,n,orientation),n,i)==p
                                              for p in ((0,0),(n,0),(0,n))))
        inside=_transformed_cells(pocket_local,n,inverse)
        strip=mask-inside
        if not inside<=mask or not connected(strip) or not connected(inside):continue
        terms=[]
        if a:terms.append([(0,1,-a)])
        terms.extend([[(1,0,-b),(0,1,-t),(0,0,0)] for b,t in left])
        terms.extend([[(-1,0,c),(0,1,-t),(0,0,0)] for c,t in right])
        global_terms=[[_global_form(f,n,orientation) for f in term] for term in terms]
        return dict(version=VERSION,orientation=orientation,top_cap=a,left_blocks=left,right_blocks=right,
                    distance_terms=[[list(map(str,f)) for f in term] for term in global_terms],
                    provenance='complete actual incoming and already constructed sibling branch groups',
                    sufficient_height=h,positive_expanded_passage=True),inside,strip
    return None


def terms(allocation,n):
    if allocation.get('contour_chart',{}).get('version')==VERSION:
        return [[tuple(map(Q,f)) for f in term] for term in allocation['contour_chart']['distance_terms']]
    return [[f] for f in old._forms(allocation,n)]


def _front(allocation,n,p):
    options=[]
    for term in terms(allocation,n):
        maximum=max(old._value(f,p) for f in term)
        options.extend((maximum,f) for f in term if old._value(f,p)==maximum)
    value=min(v for v,_ in options)
    chosen=sorted({f for v,f in options if v==value})
    return chosen[0],value


def _motion(allocation,n,level,p):
    f,_=_front(allocation,n,p)
    require(abs(f[0])+abs(f[1])==1,'unsupported constant controlling sector')
    tangent=1 if f[0] else 0
    coordinate=p[tangent];band=coordinate.numerator//coordinate.denominator
    phase=f[2]+level
    require(phase.denominator==1,'nonintegral inherited contour phase')
    slope=1 if (band+int(phase))%2==0 else -1
    matrix=[[int(f[0]),int(f[1])],[0,0]];matrix[1][tangent]=slope
    return dict(branch=allocation['branch'],matrix=matrix,
                translation=[str(level+f[2]),str(-band if slope==1 else band+1)],
                transverse_phase_mod2=int(phase)%2,
                transverse_phase_source='front_constant_plus_original_joint_level'),f


def _trace_values(allocation,n,level,p):
    """All controlling sectors at a tie must agree, including every vertex."""
    values=set();terms_here=terms(allocation,n)
    maxima=[max(old._value(f,p) for f in term) for term in terms_here]
    depth=min(maxima)
    for maximum,term in zip(maxima,terms_here):
        if maximum!=depth:continue
        for f in term:
            if old._value(f,p)!=depth or abs(f[0])+abs(f[1])!=1:continue
            tangent=1 if f[0] else 0;z=p[tangent]+f[2]+level
            tau=z-2*(z//2);tau=min(tau,2-tau)
            values.add((level+depth,tau))
    require(len(values)==1,'inconsistent complete contour tie or attachment map')
    return next(iter(values))


def _trace_match(a,b,line,n,levels,spend):
    p,q=line;axis=0 if p[0]!=q[0] else 1
    cuts={tuple(map(Q,p)),tuple(map(Q,q))}
    for record in (a,b):
        forms={f for term in terms(record,n) for f in term}
        for f,g in combinations(sorted(forms),2):
            coefficient=f[axis]-g[axis]
            if not coefficient:continue
            point=list(map(Q,p));other=1-axis
            point[axis]=-(f[other]*point[other]+f[2]-g[other]*point[other]-g[2])/coefficient
            if min(p[axis],q[axis])<=point[axis]<=max(p[axis],q[axis]):cuts.add(tuple(point))
    for value in range(min(p[axis],q[axis]),max(p[axis],q[axis])+1):
        point=list(map(Q,p));point[axis]=Q(value);cuts.add(tuple(point))
    cuts=sorted(cuts,key=lambda z:z[axis]);probes=cuts+[
        tuple((p[i]+q[i])/2 for i in (0,1)) for p,q in zip(cuts,cuts[1:])]
    for point in probes:
        spend()
        if _trace_values(a,n,Q(levels[a['parent_joint']]),point)!=_trace_values(b,n,Q(levels[b['parent_joint']]),point):
            return False
    return True


def _record_mask(record):
    return frozenset().union(*(cells(rect) for rect in record['owned_rectangles']))


def _admit_partial(record,placed,n,levels,spend):
    """Enforce real incidence, complete shared traces and point contacts now."""
    lookup={a['branch']:a for a in placed};occupied={cell:a['branch'] for a in placed for cell in _record_mask(a)}
    endpoints={a['branch']:{a['start'],a['end']} for a in [record]+list(placed)}
    mask=_record_mask(record);name=record['branch'];seen_lines=set();seen_points=set()
    for x,y in mask:
        spend()
        if (x,y) in occupied:return False
        for neighbor,p,q in (((x-1,y),(x,y),(x,y+1)),((x+1,y),(x+1,y),(x+1,y+1)),
                             ((x,y-1),(x,y),(x+1,y)),((x,y+1),(x,y+1),(x+1,y+1))):
            other=occupied.get(neighbor)
            if other is None:continue
            shared=endpoints[name]&endpoints[other]
            if len(shared)!=1:return False
            key=(other,p,q)
            if key not in seen_lines:
                seen_lines.add(key)
                if not _trace_match(record,lookup[other],(p,q),n,levels,spend):return False
        for point in ((x,y),(x+1,y),(x,y+1),(x+1,y+1)):
            if point in seen_points:continue
            seen_points.add(point);u,v=point
            owners={name}|{occupied[c] for c in ((u-1,v-1),(u,v-1),(u-1,v),(u,v)) if c in occupied}
            joints=set()
            for a,b in combinations(sorted(owners),2):
                shared=endpoints[a]&endpoints[b]
                if len(shared)!=1:return False
                joints.update(shared)
            if len(joints)>1:return False
            point_maps={_trace_values(record if owner==name else lookup[owner],n,
                        Q(levels[(record if owner==name else lookup[owner])['parent_joint']]),tuple(map(Q,point)))
                        for owner in owners}
            spend(len(owners))
            if len(point_maps)!=1:return False
    return True


def _footprint_parent_boundary(mask,joint,placed,n,spend):
    occupied={cell:a for a in placed for cell in _record_mask(a)}
    for x,y in mask:
        for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            if p in mask or not (0<=p[0]<n and 0<=p[1]<n):continue
            spend();neighbor=occupied.get(p)
            # Remaining direct siblings are unresolved constraints at this same
            # joint. Every already present non-paper neighbour must be incident.
            if neighbor is not None and joint not in (neighbor['start'],neighbor['end']):return False
    return True


def _partial_joint_interfaces(joint,records,spend):
    """Read occupied shared edges after partial admission and joint checks.

    Records must already be admitted and nonoverlapping.  This uses the same
    occupied-neighbor scan as _complete_joint, without requiring descendant
    pockets to be filled; it does not replace any validity or coverage check.
    """
    occupied={cell:a for a in records for cell in _record_mask(a)}
    interfaces=[]
    for (x,y),record in occupied.items():
        if joint not in (record['start'],record['end']):continue
        for neighbor,p,q in (((x+1,y),(x+1,y),(x+1,y+1)),((x,y+1),(x,y+1),(x+1,y+1))):
            other=occupied.get(neighbor)
            if other is None or other['branch']==record['branch']:continue
            spend()
            shared={record['start'],record['end']}&{other['start'],other['end']}
            if shared=={joint}:
                interfaces.append((tuple(sorted((record['branch'],other['branch']))),(p,q)))
    return interfaces


def _complete_joint(joint,records,incident_names,n,spend):
    """A completed pocket's whole original joint must be one edge component.

    This is a candidate admission rule inside the backtracking generator, not
    a terminal assertion after the first allocation has already been selected.
    """
    occupied={cell:a for a in records for cell in _record_mask(a)}
    graph=defaultdict(set);attached=set()
    for (x,y),record in occupied.items():
        if joint not in (record['start'],record['end']):continue
        for neighbor,p,q in (((x+1,y),(x+1,y),(x+1,y+1)),((x,y+1),(x,y+1),(x+1,y+1))):
            other=occupied.get(neighbor)
            if other is None or other['branch']==record['branch']:continue
            spend()
            shared={record['start'],record['end']}&{other['start'],other['end']}
            if shared=={joint}:
                graph[p].add(q);graph[q].add(p)
                attached.update((record['branch'],other['branch']))
    if attached!=incident_names or not graph:return False
    seen=set();todo=[next(iter(graph))]
    while todo:
        spend();p=todo.pop()
        if p not in seen:seen.add(p);todo.extend(graph[p]-seen)
    return seen==set(graph)


def build_stepped_packing(tree,*,square_grid_size,max_search_states=old.DEFAULT_SEARCH_STATES,
                          allow_boundary_return_fronts=False,allow_clipped_return_fronts=False,
                          prefer_stepped_residual_neighbours=False,
                          allow_stepped_side_placement=False,
                          allow_child_requirement_placement=False,progress_callback=None,
                          allow_terminal_rectangle_frontier_pruning=False,
                          allow_reverse_profile_requirements=False,
                          allow_zero_bend_profile_requirements=False,
                          allow_zero_bend_terminal_endpoint_roles=False,
                          allow_star_partition_requirements=False,
                          allow_bilateral_chain_requirements=False,
                          allow_path_slab_requirements=False,
                          require_bilateral_axis_slabs=False,
                          allow_recursive_region_requirements=False,
                          allow_child_first_rectangle_tiling=False,
                          prefer_structural_construction_families=False,
                          prefer_shared_edge_terminal_rows=False,
                          chain_group_layout_policy=None,
                          allocation_arrangement_contract=None,allow_odd_square=False):
    n=square_grid_size
    require(type(require_bilateral_axis_slabs) is bool,'bilateral axis slab requirement must be boolean')
    require(not require_bilateral_axis_slabs or
            (allow_child_requirement_placement and allocation_arrangement_contract is None),
            'bilateral axis slabs require child requirements without arrangements')
    require(type(allow_odd_square) is bool,'allow_odd_square must be boolean')
    require(type(n) is int and 2<=n<=GRID_CAP and (n%2==0 or allow_odd_square),
            'UNSUPPORTED_DOMAIN: fixed square must be even unless odd-square unit charts are explicitly enabled, and within GRID_CAP')
    require(type(max_search_states) is int and max_search_states>0,'finite work limit must be a positive integer')
    require(chain_group_layout_policy in (None,'PREFER','ONLY'),
            'chain group layout policy must be None, PREFER or ONLY')
    require(chain_group_layout_policy is None or (allow_recursive_region_requirements and allocation_arrangement_contract is None),
            'chain group layout policy requires recursive regions without arrangements')
    require(type(prefer_shared_edge_terminal_rows) is bool,'shared-edge row preference must be boolean')
    require(not prefer_shared_edge_terminal_rows or (allow_recursive_region_requirements and allocation_arrangement_contract is None),
            'shared-edge row preference requires recursive regions without arrangements')
    require(type(prefer_structural_construction_families) is bool,'structural construction preference must be boolean')
    require(not prefer_structural_construction_families or allocation_arrangement_contract is None,
            'UNSUPPORTED_CONTRACT: structural construction preference does not support arrangements')
    require(type(allow_boundary_return_fronts) is bool and type(allow_clipped_return_fronts) is bool,'front options must be boolean')
    require(type(prefer_stepped_residual_neighbours) is bool,'residual neighbour preference must be boolean')
    require(type(allow_stepped_side_placement) is bool,'side placement option must be boolean')
    require(type(allow_child_requirement_placement) is bool,'child requirement option must be boolean')
    require(type(allow_terminal_rectangle_frontier_pruning) is bool,'terminal rectangle frontier pruning option must be boolean')
    require(type(allow_reverse_profile_requirements) is bool,'reverse profile option must be boolean')
    require(type(allow_star_partition_requirements) is bool,'star partition option must be boolean')
    require(type(allow_bilateral_chain_requirements) is bool,'bilateral chain option must be boolean')
    require(not allow_bilateral_chain_requirements or allow_stepped_side_placement,
            'bilateral chain requirements require side placement')
    require(type(allow_path_slab_requirements) is bool,'path slab option must be boolean')
    require(not allow_path_slab_requirements or allow_child_requirement_placement,
            'path slab requirements require child requirement placement')
    require(type(allow_child_first_rectangle_tiling) is bool,'child-first rectangle tiling must be boolean')
    require(not allow_child_first_rectangle_tiling or chain_group_layout_policy != 'ONLY',
            'child-first rectangle tiling conflicts with chain-only layout policy')
    require(not allow_child_first_rectangle_tiling or (allow_recursive_region_requirements and allocation_arrangement_contract is None),
            'child-first rectangle tiling requires recursive regions without arrangements')
    require(type(allow_recursive_region_requirements) is bool,'recursive region option must be boolean')
    require(not allow_recursive_region_requirements or allow_child_requirement_placement,
            'recursive region requirements require child requirement placement')
    require(type(allow_zero_bend_profile_requirements) is bool,'zero bend profile option must be boolean')
    require(type(allow_zero_bend_terminal_endpoint_roles) is bool,'zero bend endpoint role option must be boolean')
    require(not allow_zero_bend_terminal_endpoint_roles or
            (allow_zero_bend_profile_requirements and allow_reverse_profile_requirements),
            'zero bend endpoint roles require zero bend and reverse profile requirements')
    require(not allow_zero_bend_profile_requirements or allow_reverse_profile_requirements,
            'zero bend profiles require reverse profile requirements')
    require(not allow_reverse_profile_requirements or allow_child_requirement_placement,
            'reverse profiles require child requirement placement')
    require(not allow_child_requirement_placement or allow_stepped_side_placement,
            'child requirements require stepped side placement')
    require(progress_callback is None or callable(progress_callback),'progress callback must be callable')
    edges,adjacency,other=_parse(tree);root=tree['root']
    require(len(adjacency[root])>1,'stepped grammar requires the declared root to be an original joint')
    for edge in edges:
        k=Q(str(edge['length']))*5
        require(k.denominator==1 and k>0 and k==edge['grid_length'],'UNSUPPORTED_DOMAIN: exact original integer grid lengths required')
    if n%2:
        # The released odd domain is one whole-square terminal strip split.
        # This is a sufficient chart family, not a claim that nested odd paper
        # is impossible. Existing integral-event/map checks remain mandatory.
        require(len(edges)==2 and len(adjacency[root])==2 and
                all(len(adjacency[other(edge,root)])==1 for edge in edges) and
                sum(edge['grid_length'] for edge in edges)==n,
                'UNSUPPORTED_DOMAIN: odd-square release requires two root terminals whose original grid lengths sum to the fixed square')
    levels={root:0};oriented={};states=0;last={};stats=defaultdict(int)
    started=monotonic();reported_at=started;reported_stage=None;next_progress_work=10000
    instrument=prefer_stepped_residual_neighbours or allow_stepped_side_placement or allow_star_partition_requirements or progress_callback is not None
    if instrument:
        for counter in ('residual_descriptors_considered','residual_descriptors_chart_admitted',
                        'residual_descriptors_admitted','residual_descriptors_rejected','residual_completed_child_groups',
                        'nonrectangular_residuals_considered','nonrectangular_residuals_admitted','nonrectangular_residuals_rejected'):
            stats[counter]=0
    if allow_terminal_rectangle_frontier_pruning:
        stats['terminal_rectangle_pockets_checked']=0
        stats['terminal_rectangle_frontier_rejections']=0
    if allow_reverse_profile_requirements:
        for counter in ('reverse_profile_bends_considered','reverse_profile_carried_pairs',
                        'reverse_profile_root_pairs_supported','reverse_profile_numeric_plans',
                        'reverse_profile_native_attempts','reverse_profile_pocket_rejections',
                        'reverse_profile_roundtrip_rejections'):
            stats[counter]=0
    if allow_zero_bend_profile_requirements:
        stats['zero_bend_profile_numeric_plans']=0
    if allow_path_slab_requirements:
        for counter in ('path_slab_numeric_plans','path_slab_native_attempts',
                        'path_slab_pocket_rejections','path_slab_roundtrip_rejections'):
            stats[counter]=0
    if allow_recursive_region_requirements:
        stats['star_numeric_tables']=0
        stats['recursive_region_root_numeric_supported']=None
        for counter in ('recursive_region_numeric_layouts','recursive_region_native_attempts',
                        'recursive_region_collar_rejections','recursive_region_pocket_rejections',
                        'recursive_region_roundtrip_rejections'):
            stats[counter]=0
    if prefer_shared_edge_terminal_rows:
        for counter in ('shared_edge_row_candidates','shared_edge_row_native_attempts',
                        'shared_edge_row_complete_groups'):
            stats[counter]=0
    if allow_star_partition_requirements:
        stats['star_root_numeric_supported']=None
        stats['star_numeric_tables']=0
        stats['star_native_attempts']=0
    if allow_bilateral_chain_requirements:
        stats['star_numeric_tables']=0
        for counter in ('bilateral_chain_offset_pairs','bilateral_chain_minimum_rejections',
                        'bilateral_chain_matrix_layers','bilateral_chain_numeric_plans',
                        'bilateral_chain_native_attempts','bilateral_chain_pocket_rejections',
                        'bilateral_chain_roundtrip_rejections'):
            stats[counter]=0
    def progress(stage='ALLOCATION_SEARCH',force=False,**context):
        nonlocal reported_at,reported_stage
        if not instrument:return
        if stage!=reported_stage and stage!='ALLOCATION_SEARCH':last.clear()
        last.update(context)
        if progress_callback is None:return
        now=monotonic()
        if force or stage!=reported_stage or now-reported_at>=5:
            progress_callback(dict(stage=stage,charged_work=states,total_work_limit=max_search_states,
                elapsed_seconds=now-started,last_context=dict(last),counters=dict(stats)))
            reported_at=now;reported_stage=stage
    def spend(count=1):
        nonlocal states,next_progress_work
        states+=count
        if progress_callback is not None and states>=next_progress_work:
            next_progress_work=states+10000;progress()
        if states>max_search_states:
            progress(force=True)
            exc=MetricPackingError('UNSUPPORTED_SEARCH_BUDGET: finite stepped allocation work budget exhausted')
            exc.packing_failure_kind = 'work_limit'
            exc.search_diagnostics=dict(result='RESOURCE_UNKNOWN',charged_work=states,total_work_limit=max_search_states,
                                        policy=SIDE_POLICY if allow_stepped_side_placement else POLICY,
                                        last_context=dict(last),counters=dict(stats))
            raise exc
    def orient(joint,incoming=None):
        rows=[]
        for edge in sorted(adjacency[joint],key=lambda e:(e['grid_length'],e['name'])):
            if edge is incoming:continue
            child=other(edge,joint);internal=child if len(adjacency[child])>1 else None
            rows.append((edge,internal))
            if internal is not None:levels[internal]=levels[joint]+edge['grid_length'];orient(internal,edge)
        oriented[joint]=tuple(rows)
    orient(root)
    arrangement=None
    if allocation_arrangement_contract is not None:
        raise MetricPackingError('UNSUPPORTED_CONTRACT: historical prescribed-arrangement adapter is not restored')
    signatures={}
    def signature(joint):
        rows=[]
        for edge,child in oriented[joint]:
            key=(edge['grid_length'],signature(child) if child else ())
            if arrangement is not None:
                # IDs are deliberately retained: equal lengths/topologies do
                # not prove interchangeable arm, orbit, order or residual roles.
                key=(key,tuple(allocation_arrangement_contract['edge_roles'][edge['name']]))
            signatures[edge['name']]=key;rows.append(key)
        return tuple(sorted(rows))
    signature(root)
    region_family=None;region_demand_kind=None
    if allow_recursive_region_requirements and arrangement is None:
        from .recursive_region_requirements import RecursiveRegionRequirements,DEMAND
        region_demand_kind=DEMAND
        region_family=RecursiveRegionRequirements(oriented,root,n,allow_boundary_return_fronts,
            allow_clipped_return_fronts,spend,stats)
    chain_family=None
    if chain_group_layout_policy is not None:
        from .chain_multirow_requirements import ChainMultirowRequirements
        chain_family=ChainMultirowRequirements(oriented,root,n,allow_boundary_return_fronts,
            allow_clipped_return_fronts,spend,stats)
    path_family=None;path_demand_kind=None
    if allow_path_slab_requirements and arrangement is None:
        from .path_slab_requirements import PathSlabRequirements,DEMAND
        path_demand_kind=DEMAND
        path_family=PathSlabRequirements(oriented,root,n,allow_boundary_return_fronts,
            allow_clipped_return_fronts,spend,stats,
            allow_terminal_endpoint_roles=allow_zero_bend_terminal_endpoint_roles)
    axis_slab_family=None
    if require_bilateral_axis_slabs:
        from .bilateral_axis_slabs import BilateralAxisSlabs
        from .path_slab_requirements import DEMAND
        path_demand_kind=DEMAND
        axis_slab_family=BilateralAxisSlabs(tree,oriented,root,n,
            allow_boundary_return_fronts,allow_clipped_return_fronts,spend,stats)
        path_family=axis_slab_family
    def path_mask(rect,orientation):
        mask=cells(rect);spend(2*len(mask))
        return _transformed_cells(mask,n,orientation)
    reverse_family=None;reverse_demand_kind=None;reverse_profile_rectangles=None
    if allow_reverse_profile_requirements and arrangement is None:
        from .reverse_profile_requirements import ReverseProfileRequirements,DEMAND,profile_rectangles
        reverse_demand_kind=DEMAND;reverse_profile_rectangles=profile_rectangles
        reverse_family=ReverseProfileRequirements(oriented,root,n,allow_boundary_return_fronts,
            allow_clipped_return_fronts,spend,stats,allow_zero_bend=allow_zero_bend_profile_requirements,
            allow_terminal_endpoint_roles=allow_zero_bend_terminal_endpoint_roles)
    bilateral_family=None;bilateral_demand_kind=None;bilateral_rectangles=None
    if allow_bilateral_chain_requirements and arrangement is None:
        from .bilateral_chain_requirements import BilateralChainRequirements,DEMAND,profile_rectangles
        bilateral_demand_kind=DEMAND;bilateral_rectangles=profile_rectangles
    def reverse_mask(profile,orientation):
        mask=frozenset().union(*(cells(rect) for rect in reverse_profile_rectangles(profile,n)))
        spend(len(mask))  # Materialized actual profile cells.
        spend(len(mask))  # Transform every actual cell in the complete Q frame.
        return _transformed_cells(mask,n,orientation)
    def bilateral_mask(profile,orientation):
        mask=frozenset().union(*(cells(rect) for rect in bilateral_rectangles(profile,n)))
        spend(2*len(mask))
        return _transformed_cells(mask,n,orientation)
    floors={}
    def subtree_floor(joint):
        total=0
        for edge,child in oriented[joint]:
            floor=1+subtree_floor(child) if child else edge['grid_length']**2
            floors[edge['name']]=floor;total+=floor
        return total
    if allow_stepped_side_placement:subtree_floor(root)
    def record_for(edge,joint,child,footprint):
        spend();k=edge['grid_length'];rect=bounds(footprint)
        base=dict(branch=edge['name'],start=edge['start'],end=edge['end'],requested_length=edge['length'],
                  grid_length=k,parent_joint=joint,kind='river' if child else 'flap',outer_rect=rect,
                  outer_footprint_rectangles=rectangles(footprint))
        if child is None:
            if cells(rect)!=footprint:return
            for chart in leaf_charts(rect,n,k,allow_boundary_return_fronts,
                                     allow_clipped_return_fronts=allow_clipped_return_fronts,spend=spend):
                yield dict(base,owned_rectangles=[rect],**chart),None
            return
        if cells(rect)==footprint:
            inner=old._inner(rect,n,k)
            if inner[0]>=inner[2] or inner[1]>=inner[3]:return
            inside=cells(inner);owned=footprint-inside
            if not connected(owned):return
            if allow_stepped_side_placement and len(inside)<sum(floors[e['name']] for e,_ in oriented[child]):return
            yield dict(base,child_joint=child,inner_rect=inner,inner_footprint_rectangles=[inner],
                       owned_rectangles=rectangles(owned)),inside
        else:
            if arrangement is not None and edge['name'] not in arrangement.rank:return
            result=_stair_chart(footprint,n,k,spend)
            if result is None:return
            chart,inside,owned=result
            if allow_stepped_side_placement and len(inside)<sum(floors[e['name']] for e,_ in oriented[child]):return
            yield dict(base,child_joint=child,inner_rect=bounds(inside),
                       inner_footprint_rectangles=rectangles(inside),owned_rectangles=rectangles(owned),
                       contour_chart=chart,chart_version=VERSION),inside
    def records_in_context(iterator):
        # A leaf chart generator can resume after a whole descendant search.
        # Restore its own descriptor before the next internal charged work.
        context=dict(last)
        while True:
            last.clear();last.update(context)
            try:item=next(iterator)
            except StopIteration:return
            yield item
    def orientations(joint):
        return arrangement.orientations(joint) if arrangement is not None else range(8)
    def side_orders(joint,rows,indices,keys,orientation):
        fallback=lambda:_side_orders(indices,keys,spend)
        if arrangement is None:yield from fallback()
        else:yield from arrangement.side_orders(joint,rows,indices,orientation,fallback)
    def descriptor_ok(joint,rows,index,mask,selected=()):
        return arrangement is None or arrangement.mask_ok(joint,rows,index,mask,selected)
    def row_layout(indices,rect,rows,axis):
        """Known real rectangle, whole rows/columns; interval sum, no tiler.

        Absolute Q sides determine every B flag. Materialization below still
        retains each actual selected B and clipped seed from leaf_charts.
        """
        from .child_row_requirements import span_domains,sum_witnesses
        fixed_axis=1-axis;fixed=rect[fixed_axis+2]-rect[fixed_axis]
        fixed_b=(rect[fixed_axis]==0,rect[fixed_axis+2]==n)
        domains=[]
        for position,index in enumerate(indices):
            spend();edge,child=rows[index]
            if child is not None:return
            variable_b=(position==0 and rect[axis]==0,
                        position==len(indices)-1 and rect[axis+2]==n)
            domains.append(span_domains(edge['grid_length'],fixed,2-sum(fixed_b),
                2-sum(variable_b),fixed_b,variable_b,n,allow_boundary_return_fronts,
                allow_clipped_return_fronts))
        for spans in sum_witnesses(domains,rect[axis+2]-rect[axis],spend):
            cursor=rect[axis];result=[]
            for index,span in zip(indices,spans):
                part=list(rect);part[axis]=cursor;part[axis+2]=cursor+span
                footprint=cells(tuple(part));spend(len(footprint))
                result.append((index,footprint));cursor+=span
            yield tuple(result)
    def incoming_demands(edge,child):
        """Two supported inversions, symbolic before any envelope cells.

        Terminal REAL bands -> rectangular collar. One further joint with
        one such continuation and any terminal side children -> single-event
        stepped collar. This is a sufficient route, not a full row compiler.
        """
        from .child_row_requirements import band_requirements,invert_collar
        children=oriented[child]
        if all(c is None for _,c in children):
            lengths=tuple(e['grid_length'] for e,_ in children)
            for band in band_requirements(lengths,n,spend):
                outer=invert_collar(band,edge['grid_length'])
                if outer['width']<n and outer['min_height']<n:
                    yield dict(outer,shape='RECTANGLE',child_demand=band)
            return
        internal=[i for i,(_,c) in enumerate(children) if c is not None]
        if len(internal)!=1:return
        index=internal[0];continuation,grandchild=children[index]
        if not all(c is None for _,c in oriented[grandchild]):return
        for inner in incoming_demands(continuation,grandchild):
            if inner['shape']!='RECTANGLE':continue
            outer=invert_collar(inner,edge['grid_length'])
            if outer['width']<n and outer['min_height']<n:
                yield dict(outer,shape='SINGLE_EVENT_STAIR',child_demand=dict(
                    kind='CENTRAL_RECTANGLE_AND_RECESSES',continuation=index,
                    width=inner['width'],min_height=inner['min_height'],
                    child_demand=inner['child_demand']))
    def demanded_terminal(joint,pocket,placed,demand):
        """A REAL band witness, followed by all normal original-joint maps."""
        rows=oriented[joint];orientation=demand['orientation']
        local=_transformed_cells(pocket,n,orientation);rect=bounds(local);x0,y0,x1,y1=rect
        inverse=next(i for i in range(8) if all(_transform(_transform(p,n,orientation),n,i)==p
                                              for p in ((0,0),(n,0),(0,n))))
        if (cells(rect)!=local or not (0<x0<x1<n and 0<y0<y1==n) or
                x1-x0!=demand['width'] or y1-y0<demand['min_height']):return
        order=demand['closed']+demand['final']
        if sorted(order)!=list(range(len(rows))) or any(c is not None for _,c in rows):return
        envelopes=[];cursor=y0
        for index in demand['closed']:
            end=cursor+2*rows[index][0]['grid_length']
            envelopes.append((index,cells((x0,cursor,x1,end))));cursor=end
        end=x0
        for index in demand['final']:
            stop=end+2*rows[index][0]['grid_length']
            envelopes.append((index,cells((end,cursor,stop,n))));end=stop
        if end!=x1 or frozenset().union(*(mask for _,mask in envelopes))!=local:return
        envelopes=tuple((i,_transformed_cells(mask,n,inverse)) for i,mask in envelopes)
        stats['row_domain_witnesses']+=1
        yield from admit_envelopes(joint,pocket,placed,rows,tuple(envelopes),{},real_only=True)
    def demanded_recesses(joint,pocket,placed,demand):
        """Exact whole incoming profile = central rectangle + real recesses."""
        rows=oriented[joint];orientation=demand['orientation']
        local=_transformed_cells(pocket,n,orientation);opening=_opening_profile(local,n,spend)
        if opening is None:return
        inverse=next(i for i in range(8) if all(_transform(_transform(p,n,orientation),n,i)==p
                                              for p in ((0,0),(n,0),(0,n))))
        a,profile=opening;l,r=profile[0]
        if a<=0 or not (0<l<r<n) or r-l!=demand['width'] or n-a<demand['min_height']:return
        center=cells((l,a,r,n));left=local-center
        left_mask=frozenset(p for p in left if p[0]<l)
        right_mask=frozenset(p for p in left if p[0]>=r)
        if center|left_mask|right_mask!=local:return
        # Each side is one actual lower recess. No bounding-box substitution
        # for a multi-event region, no donated paper and no invented filler.
        if any(mask and cells(bounds(mask))!=mask for mask in (left_mask,right_mask)):return
        index=demand['continuation'];others=tuple(i for i in range(len(rows)) if i!=index)
        keys={i:signatures[e['name']] for i,(e,_) in enumerate(rows)}
        for ls,rs in side_orders(joint,rows,others,keys,orientation):
            def fill(order,mask):
                if not order:
                    if not mask:yield ()
                elif mask:yield from row_layout(order,bounds(mask),rows,1)
            for first in fill(ls,left_mask):
                for second in fill(rs,right_mask):
                    envelopes=first+second+((index,center),)
                    if frozenset().union(*(mask for _,mask in envelopes))!=local:continue
                    envelopes=tuple((i,_transformed_cells(mask,n,inverse)) for i,mask in envelopes)
                    stats['exact_recess_union_witnesses']+=1
                    yield from admit_envelopes(joint,pocket,placed,rows,envelopes,
                                               {index:dict(demand['child_demand'],orientation=orientation)})
    def requirement_descriptors(joint,pocket,rows):
        """Replace side dimensions by a backwards-demanded central interval.

        Only one left translation remains: R=L+required_width. In the
        stepped branch all side widths are complements of that interval;
        end heights come from exact leaf span intervals. The cap interval
        already uses the demanded height before headers/cells are proposed.
        """
        from .child_row_requirements import span_domains,sum_witnesses
        keys={i:signatures[e['name']] for i,(e,_) in enumerate(rows)}
        recipients=[i for i,(_,child) in enumerate(rows) if child is not None]
        if arrangement is not None:recipients=arrangement.recipients(joint,rows,recipients)
        for orientation in orientations(joint):
            spend(len(pocket))
            local=_transformed_cells(pocket,n,orientation);opening=_opening_profile(local,n,spend)
            if opening is None:continue
            a,profile=opening
            inverse=next(i for i in range(8) if all(_transform(_transform(p,n,orientation),n,i)==p
                                                  for p in ((0,0),(n,0),(0,n))))
            for recipient in recipients:
                edge,child=rows[recipient];others=tuple(i for i in range(len(rows)) if i!=recipient)
                if any(rows[i][1] is not None for i in others):continue
                for demand in incoming_demands(edge,child):
                    stats['backwards_dimension_demands']+=1
                    def headers():
                        if n-a>=demand['min_height']:yield (),local,others,a
                        if profile[0]!=(0,n):return
                        slab_end=a+next((i for i,p in enumerate(profile) if p!=(0,n)),len(profile))
                        # Required height removes inadmissible cap choices now.
                        cap_end=min(slab_end,n-demand['min_height'])
                        for order in _ordered_subsets(others,keys,spend):
                            rest=tuple(i for i in others if i not in order)
                            for h in range(a+1,cap_end+1):
                                for layout in row_layout(order,(0,a,n,h),rows,0):
                                    yield layout,local-cells((0,a,n,h)),rest,h
                    for header,source,rest,cap in headers():
                        source_opening=_opening_profile(source,n,spend)
                        if source_opening is None or cap<=0:continue
                        top_l,top_r=source_opening[1][0];width=demand['width']
                        for l in range(max(1,top_l),min(top_r-width,n-width-1)+1):
                            r=l+width # replaces independent right width loop
                            if arrangement is not None and arrangement.fixed_joint(joint) and l+r!=n:continue
                            last.update(joint=joint,branch=edge['name'],placement_policy=CHILD_POLICY,
                                descriptor='backwards_central_interval',orientation=orientation,
                                required_width=width,required_min_height=demand['min_height'],
                                central_interval=(l,r),header_bottom=cap,
                                child_requirement=demand['child_demand']['kind'])
                            spend()
                            def emit(layout,residual):
                                spend(sum(len(mask) for _,mask in layout)+len(residual))
                                actual=tuple((i,_transformed_cells(mask,n,inverse)) for i,mask in layout)
                                full=actual+((recipient,_transformed_cells(residual,n,inverse)),)
                                if arrangement is not None and not arrangement.envelopes_ok(joint,pocket,rows,full):return
                                # Demand coordinates are local to this whole-Q
                                # orientation; recurse only after transforming
                                # the whole actual context (below).
                                yield full,recipient,orientation,dict(demand['child_demand'],orientation=orientation)
                            if demand['shape']=='RECTANGLE':
                                center=cells((l,cap,r,n))
                                if not center<=source:continue
                                recess=source-center
                                lm=frozenset(p for p in recess if p[0]<l)
                                rm=frozenset(p for p in recess if p[0]>=r)
                                if center|lm|rm!=source or any(m and cells(bounds(m))!=m for m in (lm,rm)):continue
                                for ls,rs in side_orders(joint,rows,rest,keys,orientation):
                                    def fill(order,mask):
                                        if not order:
                                            if not mask:yield ()
                                        elif mask:yield from row_layout(order,bounds(mask),rows,1)
                                    for first in fill(ls,lm):
                                        for second in fill(rs,rm):yield from emit(header+first+second,center)
                            else:
                                # The supported predecessor is a full-width
                                # incoming rectangle; more events use fallback.
                                if source!=cells((0,cap,n,n)):continue
                                for ls,rs in side_orders(joint,rows,rest,keys,orientation):
                                    def upper(order,x0,x1):
                                        if not order:
                                            if x0==x1:yield ()
                                            return
                                        if x0>=x1:return
                                        domains=[]
                                        for position,index in enumerate(order):
                                            k=rows[index][0]['grid_length']
                                            b=(x0==0,x1==n)
                                            domains.append(span_domains(k,x1-x0,2-sum(b),2,b,
                                                (False,False),n,allow_boundary_return_fronts,
                                                allow_clipped_return_fronts))
                                        for total in range(1,n-edge['grid_length']-cap):
                                            for spans in sum_witnesses(domains,total,spend):
                                                cursor=cap;result=[]
                                                for index,h in zip(order,spans):
                                                    mask=cells((x0,cursor,x1,cursor+h));spend(len(mask))
                                                    result.append((index,mask));cursor+=h
                                                yield tuple(result)
                                    for first in upper(ls,0,l):
                                        for second in upper(rs,r,n):
                                            layout=header+first+second
                                            removed=frozenset().union(*(mask for _,mask in first+second))
                                            residual=source-removed
                                            chart=_stair_chart(residual,n,edge['grid_length'],spend)
                                            if chart is None:continue
                                            _,inside,_=chart
                                            # Exact finite row union with real
                                            # lower recesses is checked before
                                            # any descendant solve is entered.
                                            inner_open=_opening_profile(inside,n,spend)
                                            if inner_open is None:continue
                                            inner_a,inner_profile=inner_open
                                            il,ir=inner_profile[0]
                                            if ir-il!=demand['child_demand']['width']:continue
                                            core=cells((il,inner_a,ir,n))
                                            extras=inside-core
                                            parts=(frozenset(p for p in extras if p[0]<il),
                                                   frozenset(p for p in extras if p[0]>=ir))
                                            if core|parts[0]|parts[1]!=inside or any(
                                                m and cells(bounds(m))!=m for m in parts):continue
                                            yield from emit(layout,residual)
    def side_descriptors(joint,pocket,rows):
        """Reserve whole groups before materializing any incoming owner chart.

        Each branch envelope is in the real square coordinate system. The
        local profile exists only to enumerate the D4-equivalent side rule.
        """
        indices=tuple(range(len(rows)));keys={i:signatures[e['name']] for i,(e,_) in enumerate(rows)}
        recipients=sorted((i for i,(_,child) in enumerate(rows) if child is not None),
                          key=lambda i:(keys[i],rows[i][0]['name']))
        if arrangement is not None and arrangement.fixed_joint(joint):
            recipients=arrangement.recipients(joint,rows,range(len(rows)))
        def area_floor(remaining):return sum(floors[rows[i][0]['name']] for i in remaining)
        def frontier(**context):
            last.update(joint=joint,placement_policy=SIDE_POLICY,source_atom=None,
                        nonrectangular_residual=False,**context)
        for orientation in orientations(joint):
            frontier(orientation=orientation,branch=None,residual_recipient=None,descriptor='incoming_profile',
                     side=None,anchor=None,dimensions=None,header_bottom=None,unfilled_cells=len(pocket))
            spend();local=_transformed_cells(pocket,n,orientation);opening=_opening_profile(local,n,spend)
            if opening is None:continue
            inverse=next(i for i in range(8) if all(_transform(_transform(p,n,orientation),n,i)==p
                                                  for p in ((0,0),(n,0),(0,n))))
            def global_mask(mask):
                spend(len(mask));return _transformed_cells(mask,n,inverse)
            def domain(index,rect):
                spend();edge,child=rows[index]
                # Transform actual vertices, never the local pocket boundary.
                vertices=[_transform(p,n,inverse) for p in
                          ((rect[0],rect[1]),(rect[2],rect[1]),(rect[0],rect[3]),(rect[2],rect[3]))]
                actual=(min(p[0] for p in vertices),min(p[1] for p in vertices),
                        max(p[0] for p in vertices),max(p[1] for p in vertices))
                return old.local_rectangle_reason(actual,n,edge['grid_length'],child is not None,False,
                    descendant_area_floor=sum(floors[e['name']] for e,_ in oriented[child]) if child else 0,
                    allow_boundary_return_fronts=allow_boundary_return_fronts,
                    allow_clipped_return_fronts=allow_clipped_return_fronts,allocation_stride=1,spend=spend) is None
            a,profile=opening
            for recipient in recipients:
                frontier(orientation=orientation,residual_recipient=rows[recipient][0]['name'],branch=None,
                         descriptor='header_and_side_schedule',side=None,anchor=None,dimensions=None)
                remaining=tuple(i for i in indices if i!=recipient)
                def headers():
                    yield (),local,remaining
                    if profile[0]!=(0,n):return
                    # A full-width row must lie wholly in the initial slab.
                    slab_end=a+next((i for i,p in enumerate(profile) if p!=(0,n)),len(profile))
                    for h in range(a+1,slab_end+1):
                        frontier(orientation=orientation,residual_recipient=rows[recipient][0]['name'],
                                 branch=None,descriptor='header_schedule',header_bottom=h,side=None,anchor=None,dimensions=None)
                        for order in _ordered_subsets(remaining,keys,spend):
                            rest=tuple(i for i in remaining if i not in order)
                            if len(local)-n*(h-a)<area_floor(rest+(recipient,)):continue
                            def row_widths(position,x,envelopes):
                                frontier(orientation=orientation,residual_recipient=rows[recipient][0]['name'],
                                         descriptor='header_widths',header_bottom=h,side=None,anchor=(x,a),dimensions=None,
                                         branch=rows[order[position]][0]['name'] if position<len(order) else None)
                                spend()
                                if position==len(order):
                                    if x==n:
                                        residual=local-cells((0,a,n,h));spend(n*(h-a))
                                        yield tuple(envelopes),residual,rest
                                    return
                                index=order[position];count=len(order)-position-1
                                ends=(n,) if not count else range(x+1,n-count+1)
                                for end in ends:
                                    rect=(x,a,end,h)
                                    frontier(orientation=orientation,residual_recipient=rows[recipient][0]['name'],
                                             branch=rows[index][0]['name'],descriptor='header_rectangle',
                                             header_bottom=h,side=None,anchor=(x,a),dimensions=rect)
                                    if not domain(index,rect):continue
                                    footprint=cells(rect);spend(len(footprint))
                                    if arrangement is not None:
                                        actual=global_mask(footprint)
                                        selected=tuple((i,global_mask(m)) for i,m in envelopes)
                                        if not descriptor_ok(joint,rows,index,actual,selected):continue
                                    yield from row_widths(position+1,end,envelopes+[(index,footprint)])
                            yield from row_widths(0,0,[])
                for header,residual,rest in headers():
                    source_opening=_opening_profile(residual,n,spend)
                    if source_opening is None:continue
                    for left,right in side_orders(joint,rows,rest,keys,orientation):
                        # Independent sequences; anchors always refer to the
                        # incoming contour after the complete optional header.
                        tasks=tuple((0,i) for i in left)+tuple((1,i) for i in right)
                        def sides(position,unfilled,envelopes,ends):
                            frontier(orientation=orientation,residual_recipient=rows[recipient][0]['name'],
                                     branch=rows[tasks[position][1]][0]['name'] if position<len(tasks) else None,
                                     descriptor='side_sequence',side=tasks[position][0] if position<len(tasks) else None,
                                     anchor=None,dimensions=None,unfilled_cells=len(unfilled))
                            spend()
                            if len(unfilled)<area_floor(tuple(i for _,i in tasks[position:])+(recipient,)):return
                            residual_opening=_opening_profile(unfilled,n,spend,require_full_end=False)
                            if residual_opening is None or not _positive_continuation_passage(
                                    residual_opening,n,rows[recipient][0]['grid_length'],spend):return
                            if position==len(tasks):
                                actual=tuple((i,global_mask(mask)) for i,mask in envelopes)
                                full=actual+((recipient,global_mask(unfilled)),)
                                if arrangement is None or arrangement.envelopes_ok(joint,pocket,rows,full):
                                    yield full,recipient,orientation
                                return
                            side,index=tasks[position]
                            mate_rect=None
                            if arrangement is not None and arrangement.fixed_joint(joint):
                                selected=tuple((i,global_mask(m)) for i,m in envelopes)
                                expected=arrangement.mate_mask(rows,index,selected)
                                if expected is not None:
                                    expected=_transformed_cells(expected,n,orientation)
                                    mate_rect=bounds(expected)
                                    if cells(mate_rect)!=expected:return
                            for anchor,u,stop in _side_event_slots(source_opening,side,ends[side],spend):
                                if mate_rect is not None and (mate_rect[1]!=u or
                                        (mate_rect[0] if side==0 else mate_rect[2])!=anchor):continue
                                widths=(mate_rect[2]-mate_rect[0],) if mate_rect is not None else range(1,n)
                                for width in widths:
                                    ends_at=(mate_rect[3],) if mate_rect is not None else range(u+1,stop+1)
                                    for v in ends_at:
                                        if not u<v<=stop:continue
                                        rect=(anchor,u,anchor+width,v) if side==0 else (anchor-width,u,anchor,v)
                                        frontier(orientation=orientation,residual_recipient=rows[recipient][0]['name'],
                                                 branch=rows[index][0]['name'],descriptor='side_rectangle',side=side,
                                                 anchor=(anchor,u),dimensions=rect,unfilled_cells=len(unfilled))
                                        spend()
                                        if rect[0]<0 or rect[2]>n or not domain(index,rect):continue
                                        footprint=cells(rect);spend(len(footprint))
                                        if not footprint<=unfilled:continue
                                        if arrangement is not None:
                                            actual=global_mask(footprint)
                                            selected=tuple((i,global_mask(m)) for i,m in envelopes)
                                            if not descriptor_ok(joint,rows,index,actual,selected):continue
                                        new=unfilled-footprint
                                        # Residuals need positive widening rows,
                                        # but may end at a narrower true-N side.
                                        # The final recipient recognizer decides
                                        # rectangle versus supported staircase.
                                        if _opening_profile(new,n,spend,require_full_end=False) is None:continue
                                        next_ends=list(ends);next_ends[side]=v
                                        yield from sides(position+1,new,envelopes+[(index,footprint)],tuple(next_ends))
                        yield from sides(0,residual,list(header),(None,None))
    def admit_envelopes(joint,pocket,placed,rows,envelopes,demands,real_only=False,profile_step=None,star_step=None,
                        bilateral_step=None,path_step=None,region_step=None):
        """New route uses the same all-direct-first admission primitives.

        No symbolic requirement certifies a map or original-joint connection.
        The old ordinary traversal below is intentionally source-unchanged.
        """
        if arrangement is not None and arrangement.fixed_joint(joint):
            yield from arrangement.admit(joint,pocket,placed,rows,envelopes,demands,record_for,solve,stats,real_only=real_only)
            return
        if (len(envelopes)!=len(rows) or sorted(i for i,_ in envelopes)!=list(range(len(rows))) or
                sum(len(mask) for _,mask in envelopes)!=len(pocket) or
                frozenset().union(*(mask for _,mask in envelopes))!=pocket):return
        def direct(position,records,inners):
            spend()
            if position==len(envelopes):
                if _complete_joint(joint,list(placed)+records,{e['name'] for e in adjacency[joint]},n,spend):
                    yield records,inners
                else:stats['requirement_direct_joint_rejections']+=1
                return
            index,footprint=envelopes[position];edge,child=rows[index]
            context=list(placed)+records
            if not _footprint_parent_boundary(footprint,joint,context,n,spend):return
            for record,inside in records_in_context(record_for(edge,joint,child,footprint)):
                if real_only and record.get('front_mode')!='REAL_ROOT':continue
                required=demands.get(index)
                if allow_reverse_profile_requirements and required is not None and required.get('kind')==reverse_demand_kind:
                    expected=required['plan']['joints'][child]['pocket']
                    if inside!=reverse_mask(expected,required['orientation']):
                        stats['reverse_profile_roundtrip_rejections']+=1;continue
                if allow_bilateral_chain_requirements and required is not None and required.get('kind')==bilateral_demand_kind:
                    expected=required['plan']['joints'][child]['pocket']
                    if inside!=bilateral_mask(expected,required['orientation']):
                        stats['bilateral_chain_roundtrip_rejections']+=1;continue
                if (allow_path_slab_requirements or require_bilateral_axis_slabs) and required is not None and required.get('kind')==path_demand_kind:
                    expected=required['plan']['joints'][child]['pocket']
                    if inside!=path_mask(expected,required['orientation']):
                        stats['path_slab_roundtrip_rejections']+=1;continue
                if allow_recursive_region_requirements and required is not None and required.get('kind')==region_demand_kind:
                    expected=cells(required['pocket_rect']);spend(len(expected))
                    if child!=required['joint'] or inside!=expected:
                        stats['recursive_region_roundtrip_rejections']+=1;continue
                if axis_slab_family is not None and not axis_slab_family.chart_compatible(record,records):
                    stats['bilateral_axis_chart_rejections']+=1;continue
                if not _admit_partial(record,context,n,levels,spend):
                    stats['requirement_map_rejections']+=1;continue
                record=dict(record,allocation_proposal_policy=CHILD_POLICY)
                if profile_step is not None:
                    record['reverse_profile_step']=profile_step
                    record['allocation_proposal_policy']=profile_step['family']
                if star_step is not None:
                    record['star_partition_step']=star_step
                    record['allocation_proposal_policy']=star_step['family']
                if bilateral_step is not None:
                    record['bilateral_chain_step']=bilateral_step
                    record['allocation_proposal_policy']=bilateral_step['family']
                if path_step is not None:
                    record['path_slab_step']=path_step
                    record['allocation_proposal_policy']=path_step['family']
                if region_step is not None:
                    record['recursive_region_step']=region_step
                    record['allocation_proposal_policy']=region_step['family']
                if real_only:record['row_requirement_family']='REAL_BANDS_FINAL_ROW'
                yield from direct(position+1,records+[record],inners+[(index,child,inside)])
        for records,inners in direct(0,[],[]):
            stats['requirement_all_direct_contexts_admitted']+=1
            def descendants(position,completed):
                spend()
                if position==len(records):
                    full=records+completed;context=list(placed)
                    for record in full:
                        if not _admit_partial(record,context,n,levels,spend):return
                        context.append(record)
                    if _complete_joint(joint,context,{e['name'] for e in adjacency[joint]},n,spend):
                        stats['requirement_completed_joint_groups']+=1;yield tuple(full)
                    return
                index,child,inside=inners[position]
                if child is None:
                    yield from descendants(position+1,completed);return
                context=list(placed)+records+completed
                for group in solve(child,inside,context,demands.get(index)):
                    yield from descendants(position+1,completed+list(group))
            yield from descendants(0,[])
    def terminal_family(joint,indices):
        from .star_partition_requirements import StarPartitionRequirements
        from json import dumps
        # Include raw extra roles and directed endpoint polarity as well as k.
        # Arrangement contracts are excluded. Relabeling terminal endpoints
        # changes identity only; every label remains in the emitted ledger.
        raw={edge['name']:edge for edge in tree['children']}
        keys=[]
        rows=oriented[joint]
        for index in indices:
            edge,child=rows[index]
            spend()
            roles={key:value for key,value in raw[edge['name']].items()
                   if key not in ('name','start','end','length')}
            keys.append((edge['grid_length'],edge['start']==joint,
                         dumps(roles,sort_keys=True,separators=(',',':'))))
        return StarPartitionRequirements(keys,tuple(rows[i][0]['grid_length'] for i in indices),
            n,allow_boundary_return_fronts,allow_clipped_return_fronts,spend,stats)
    def compile_star(joint,pocket,placed,rows):
        from .star_partition_requirements import FAMILY
        family=terminal_family(joint,tuple(range(len(rows))))
        last.update(placement_policy=FAMILY,descriptor='whole_star_numeric_support')
        for layout,cuts in records_in_context(family.layouts()):
            envelopes=[];valid=True
            for index,rect in layout:
                spend();k=rows[index][0]['grid_length']
                if old.local_rectangle_reason(rect,n,k,False,False,
                        allow_boundary_return_fronts=allow_boundary_return_fronts,
                        allow_clipped_return_fronts=allow_clipped_return_fronts,allocation_stride=1,spend=spend):
                    valid=False;break
                footprint=cells(rect);spend(len(footprint));envelopes.append((index,footprint))
            if not valid:continue
            stats['star_native_attempts']+=1
            last.update(placement_policy=FAMILY,descriptor='whole_star_native_admission')
            tag=dict(family=FAMILY,partition_cuts=[dict(axis=axis,coordinate=cut) for axis,cut in cuts])
            yield from admit_envelopes(joint,pocket,placed,rows,tuple(envelopes),{},star_step=tag)
    def shared_edge_row_layouts(family,rect,rows):
        """A sufficient ordering prefix; all other slicing layouts remain below.

        Only actual square sides qualify. Existing exact row length domains and
        complete recursive supports fill the two complementary rectangles.
        """
        terminals=tuple(sorted((i for i,(_,child) in enumerate(rows) if child is None),
                               key=lambda i:(rows[i][0]['grid_length'],rows[i][0]['name'])))
        internal={i for i,(_,child) in enumerate(rows) if child is not None}
        spend(len(rows)*(len(rows).bit_length()+3))
        if not terminals or not internal:return
        counts=tuple(sum(i in internal for i in group) for group in family.groups)
        labels=tuple(tuple(i for i in group if i in internal) for group in family.groups)
        for axis in (0,1):
            for side in (0,1):
                spend()
                if rect[axis+2*side] != (n if side else 0):continue
                for thickness in range(1,rect[axis+2]-rect[axis]):
                    spend();band=list(rect);rest=list(rect)
                    cut=rect[axis]+thickness if side==0 else rect[axis+2]-thickness
                    band[axis+2 if side==0 else axis]=cut
                    rest[axis if side==0 else axis+2]=cut
                    band=tuple(band);rest=tuple(rest)
                    flags=(rest[0]==0,rest[2]==n,rest[1]==0,rest[3]==n)
                    supported=family.packed.contains(family.table(counts,flags)[0][rest[3]-rest[1]],rest[2]-rest[0])
                    if not supported:continue
                    # Enumerate each complementary internal layout once per
                    # thickness; its support does not depend on tip widths.
                    for remaining,cuts in family.layouts_in(rest,counts=counts,labels=labels):
                        for terminal_envelopes in row_layout(terminals,band,rows,1-axis):
                            terminal_layout=tuple((i,bounds(mask)) for i,mask in terminal_envelopes)
                            spend(len(remaining)+len(cuts)+len(terminals))
                            stats['shared_edge_row_candidates']+=1
                            row_cuts=tuple((1-axis,part[1][3-axis]) for part in terminal_layout[:-1])
                            tag=dict(policy=SHARED_ROW_POLICY,axis=axis,side=side,thickness=thickness,
                                     terminal_branches=tuple(rows[i][0]['name'] for i in terminals),
                                     terminal_band=band,remaining_rectangle=rest)
                            yield terminal_layout+remaining,((axis,cut),)+row_cuts+cuts,tag
    def chain_group_layouts(joint,rect,state):
        # Numeric acceptance and recovery share the restricted D/M tables.
        # The generic recursive family is used only by the separate fallback.
        family=chain_family.joint(joint)
        for layout,cuts,chain in family.chain_layouts_in(rect,state):
            yield layout,cuts,dict(chain,policy=CHAIN_GROUP_POLICY)
    def compile_child_first_rectangles(joint,pocket,placed,rows):
        from .child_first_rectangle_tiling import FAMILY,layouts_in
        rect=bounds(pocket);actual=cells(rect);spend(len(actual))
        if actual!=pocket:return
        family=region_family.joint(joint)
        last.update(joint=joint,placement_policy=FAMILY,descriptor='complete_child_supported_tiling')
        for layout,witness in records_in_context(layouts_in(rect,family,spend,stats)):
            envelopes=[];demands={};descriptors=[];valid=True
            for index,outer in layout:
                edge,child=rows[index];mask=cells(outer);spend(len(mask))
                envelopes.append((index,mask));inner=None
                if child is not None:
                    inner=old._inner(outer,n,edge['grid_length'])
                    if inner[0]>=inner[2] or inner[1]>=inner[3]:
                        valid=False;break
                    flags=(inner[0]==0,inner[2]==n,inner[1]==0,inner[3]==n)
                    demands[index]=dict(kind=region_demand_kind,joint=child,pocket_rect=inner,boundary_flags=flags)
                descriptors.append(dict(branch=edge['name'],child_joint=child,
                    footprint_rectangles=[outer],child_pocket_rectangles=[inner] if inner else None))
            if not valid:continue
            tag=dict(family=FAMILY,joint=joint,joint_level=levels[joint],semantic_root=root,
                atom_policy='unique_original_edge_ids_v1',pocket_rectangles=[rect],
                boundary_flags=(rect[0]==0,rect[2]==n,rect[1]==0,rect[3]==n),
                tiling_witness=witness,envelopes=descriptors)
            stats['child_first_native_attempts']+=1
            last.update(joint=joint,placement_policy=FAMILY,descriptor=witness)
            for group in admit_envelopes(joint,pocket,placed,rows,tuple(envelopes),demands,region_step=tag):
                stats['child_first_complete_groups']+=1
                yield group
    def compile_recursive_region(joint,pocket,placed,demand=None,*,policy_prefix=False,skip_policy=False):
        rect=bounds(pocket);flags=(rect[0]==0,rect[2]==n,rect[1]==0,rect[3]==n)
        actual=cells(rect);spend(len(actual))
        if actual!=pocket or (demand is not None and
                (demand['joint']!=joint or tuple(demand['pocket_rect'])!=rect or
                 tuple(demand['boundary_flags'])!=flags)):
            stats['recursive_region_pocket_rejections']+=1;return
        family=region_family.joint(joint);rows=oriented[joint]
        last.update(joint=joint,placement_policy='recursive_rectangular_child_requirements_v1',
                    descriptor='recursive_complete_rectangle_support',source_atom=None)
        from .recursive_region_requirements import FAMILY
        active_state=demand.get('chain_group_state') if demand is not None else None
        mandatory=bool(demand is not None and demand.get('chain_group_required'))
        def layouts():
            if chain_group_layout_policy is not None and not skip_policy:
                for layout,cuts,chain in chain_group_layouts(joint,rect,active_state):
                    if joint==root:stats['recursive_region_root_numeric_supported']=1
                    yield layout,cuts,None,chain
                if policy_prefix or mandatory or chain_group_layout_policy=='ONLY':return
            if prefer_shared_edge_terminal_rows:
                for layout,cuts,tag in shared_edge_row_layouts(family,rect,rows):
                    if joint==root:stats['recursive_region_root_numeric_supported']=1
                    yield layout,cuts,tag,None
            supported=family.packed.contains(family.table(family.counts,flags)[0][rect[3]-rect[1]],rect[2]-rect[0])
            if joint==root:stats['recursive_region_root_numeric_supported']=int(supported)
            if supported:
                for layout,cuts in family.layouts_in(rect):yield layout,cuts,None,None
        for layout,cuts,shared_row,chain in records_in_context(layouts()):
            stats['recursive_region_numeric_layouts']+=1
            envelopes=[];demands={};descriptors=[];valid=True
            for index,outer in layout:
                spend();edge,child=rows[index];mask=cells(outer);spend(len(mask))
                envelopes.append((index,mask));expected=None
                if child is not None:
                    inner=old._inner(outer,n,edge['grid_length'])
                    child_flags=(inner[0]==0,inner[2]==n,inner[1]==0,inner[3]==n)
                    outer_flags=(outer[0]==0,outer[2]==n,outer[1]==0,outer[3]==n)
                    if inner[0]>=inner[2] or inner[1]>=inner[3] or child_flags!=outer_flags:
                        valid=False;break
                    expected=[inner]
                    demands[index]=dict(kind=region_demand_kind,joint=child,pocket_rect=inner,
                                        boundary_flags=child_flags)
                    if chain is not None:
                        demands[index]['chain_group_required']=True
                        if index==chain['continuation_index']:
                            demands[index]['chain_group_state']=chain['absolute_q_state']
                descriptors.append(dict(branch=edge['name'],child_joint=child,
                    footprint_rectangles=[outer],child_pocket_rectangles=expected))
            if not valid:
                stats['recursive_region_pocket_rejections']+=1;continue
            tag=dict(family=FAMILY,joint=joint,joint_level=levels[joint],semantic_root=root,
                atom_policy='unique_original_edge_ids_v1',pocket_rectangles=rectangles(pocket),
                boundary_flags=flags,partition_cuts=tuple(dict(axis=axis,coordinate=cut) for axis,cut in cuts),
                envelopes=tuple(descriptors))
            if chain is not None:
                tag['family']=chain['requirements_family']
                tag['chain_group_step']=chain
            if shared_row is not None:
                tag['shared_edge_terminal_row']=shared_row
                stats['shared_edge_row_native_attempts']+=1
            stats['recursive_region_native_attempts']+=1
            last.update(joint=joint,placement_policy=tag['family'],descriptor='recursive_rectangle_native_admission')
            if prefer_shared_edge_terminal_rows:last['shared_edge_terminal_row_candidate']=shared_row
            for group in admit_envelopes(joint,pocket,placed,rows,tuple(envelopes),demands,region_step=tag):
                if shared_row is not None:stats['shared_edge_row_complete_groups']+=1
                yield group
    def compile_bilateral(joint,pocket,placed,plan,orientation):
        data=plan['joints'][joint];rows=oriented[joint]
        if bilateral_mask(data['pocket'],orientation)!=pocket:
            stats['bilateral_chain_pocket_rejections']+=1;return
        index=data['continuation_index']
        outgoing=bilateral_mask(data['outer'],orientation) if index is not None else None
        child_pocket=bilateral_mask(data['child_pocket'],orientation) if index is not None else None
        last.update(joint=joint,placement_policy=plan['family'],orientation=orientation,
                    descriptor='mixed_root_bilateral_chain_native',source_atom=None)
        for layout,groups in records_in_context(bilateral_family.layouts(joint,data)):
            envelopes=[]
            for i,rect in layout:
                footprint=cells(rect);spend(2*len(footprint))
                envelopes.append((i,_transformed_cells(footprint,n,orientation)))
            group_tags=[]
            for group in groups:
                footprint=cells(group['rect']);spend(2*len(footprint))
                actual=_transformed_cells(footprint,n,orientation)
                group_tags.append(dict(group,branches=tuple(rows[i][0]['name'] for i in group['indices']),
                                       footprint_rectangles=rectangles(actual)))
            demands={}
            if index is not None:
                envelopes.append((index,outgoing))
                demands[index]=dict(kind=bilateral_demand_kind,plan=plan,orientation=orientation)
            tag=dict(family=plan['family'],joint_index=data['joint_index'],chain_depth=plan['chain_depth'],
                operation=data['operation'],orientation=orientation,pocket_profile=data['pocket'],
                pocket_rectangles=rectangles(pocket),outgoing_profile=data['outer'],
                outgoing_footprint_rectangles=rectangles(outgoing) if outgoing is not None else None,
                demanded_child_profile=data['child_pocket'],
                demanded_child_pocket_rectangles=rectangles(child_pocket) if child_pocket is not None else None,
                terminal_groups=tuple(group_tags),initial_left_offset=plan['initial_left_offset'],
                initial_right_offset=plan['initial_right_offset'],root_header_height=plan['root_header_height'])
            yield from admit_envelopes(joint,pocket,placed,rows,tuple(envelopes),demands,bilateral_step=tag)
    def compile_requirements(joint,pocket,placed,rows):
        for envelopes,recipient,orientation,demand in records_in_context(requirement_descriptors(joint,pocket,rows)):
            stats['requirement_joint_descriptors']+=1
            yield from admit_envelopes(joint,pocket,placed,rows,envelopes,{recipient:demand})
    def compile_reverse_plans(joint,pocket,placed,plans):
        for plan in records_in_context(plans):
            for orientation in range(8):
                spend();stats['reverse_profile_native_attempts']+=1
                last.update(joint=joint,placement_policy=plan['family'],
                            descriptor='child_first_profile_plan',orientation=orientation)
                yield from compile_reverse_profile(joint,pocket,placed,plan,orientation)
    def compile_reverse_profile(joint,pocket,placed,plan,orientation):
        data=plan['joints'][joint];rows=oriented[joint]
        if reverse_mask(data['pocket'],orientation)!=pocket:
            stats['reverse_profile_pocket_rejections']+=1;return
        tag=dict(family=plan['family'],operation=data['operation'],orientation=orientation,
                 pocket_profile=data['pocket'],chain_inversions=data['chain_inversions'],
                 demanded_child_profile=data['child_profile'])
        indices=data['terminal_indices']
        from .reverse_profile_requirements import ORIGINAL_ORDERS,TERMINAL_ENDPOINT_ROLES,row_boundary_flags
        policy=plan.get('ordering_policy',ORIGINAL_ORDERS)
        if policy==TERMINAL_ENDPOINT_ROLES:
            fixed_b,variable_b=row_boundary_flags(data['row_rect'],data['row_axis'],n)
            if (fixed_b!=data['numeric_normal_b'] or variable_b!=data['numeric_tangent_b']):return
            order_choices=reverse_family.row_orders(indices,data['row_rect'],data['row_axis'],rows,policy)
        else:order_choices=(indices,) if indices==indices[::-1] else (indices,indices[::-1])
        for order in order_choices:
            row_tag=tag
            if policy==TERMINAL_ENDPOINT_ROLES:
                row_tag=dict(tag,ordering_policy=policy,terminal_row_indices=order,
                    terminal_row_order=tuple(rows[i][0]['name'] for i in order),
                    canonical_tangent_endpoint_ids=dict(
                        low=rows[order[0]][0]['name'] if variable_b[0] and order else None,
                        high=rows[order[-1]][0]['name'] if variable_b[1] and order else None),
                    row_rect=data['row_rect'],row_axis=data['row_axis'],
                    normal_boundary_flags=fixed_b,tangent_boundary_flags=variable_b)
            layouts=row_layout(order,data['row_rect'],rows,data['row_axis']) if order else ((),)
            for layout in layouts:
                envelopes=tuple((i,_transformed_cells(mask,n,orientation)) for i,mask in layout)
                demands={};index=data['continuation_index']
                if index is not None:
                    envelopes+=((index,reverse_mask(data['outer'],orientation)),)
                    demands[index]=dict(kind=reverse_demand_kind,plan=plan,orientation=orientation)
                yield from admit_envelopes(joint,pocket,placed,rows,envelopes,demands,profile_step=row_tag)
    def compile_path_slab(joint,pocket,placed,plan,orientation):
        data=plan['joints'][joint];rows=oriented[joint]
        if path_mask(data['pocket'],orientation)!=pocket:
            stats['path_slab_pocket_rejections']+=1;return
        from .reverse_profile_requirements import row_boundary_flags
        if row_boundary_flags(data['row_rect'],0,n)!=(data['numeric_normal_b'],data['numeric_tangent_b']):return
        policy=plan['ordering_policy'];indices=data['terminal_indices']
        last.update(joint=joint,placement_policy=plan['family'],orientation=orientation,
                    descriptor='original_root_path_slab_native',source_atom=None)
        orders=iter((indices,)) if axis_slab_family is not None else path_family.row_orders(indices,data['row_rect'],0,rows,policy)
        for order in records_in_context(orders):
            native_layouts=(tuple((i,cells(rect)) for i,rect in layout)
                            for layout in axis_slab_family.layouts(joint,data['row_rect'])) if axis_slab_family is not None else row_layout(order,data['row_rect'],rows,0)
            for layout in records_in_context(native_layouts):
                envelopes=tuple((index,_transformed_cells(mask,n,orientation)) for index,mask in layout)
                spend(sum(len(mask) for _,mask in layout))
                demands={};outgoing=[]
                for child in data['outgoing']:
                    index=child['index'];edge,actual_child=rows[index]
                    if actual_child!=child['child_joint']:return
                    outer=path_mask(child['outer'],orientation)
                    expected=path_mask(child['child_pocket'],orientation)
                    envelopes+=((index,outer),)
                    demands[index]=dict(kind=path_demand_kind,plan=plan,orientation=orientation)
                    outgoing.append(dict(branch=edge['name'],child_joint=actual_child,
                        outer_footprint_rectangles=rectangles(outer),
                        child_pocket_rectangles=rectangles(expected)))
                tag=dict(family=plan['family'],path_index=data['path_index'],
                    path_nodes=plan['path_nodes'],semantic_root=plan['semantic_root'],
                    operation='ORIGINAL_ROOT_PATH_SLAB',orientation=orientation,
                    pocket_rectangles=rectangles(pocket),row_rect=data['row_rect'],row_axis=0,
                    terminal_row_indices=order,terminal_row_order=tuple(rows[i][0]['name'] for i in order),
                    terminal_band_rectangles=rectangles(path_mask(data['row_rect'],orientation)),
                    normal_boundary_flags=data['numeric_normal_b'],tangent_boundary_flags=data['numeric_tangent_b'],
                    ordering_policy=policy,outgoing=tuple(outgoing))
                yield from admit_envelopes(joint,pocket,placed,rows,envelopes,demands,path_step=tag)
    def compile_sides(joint,pocket,placed,rows):
        last.update(joint=joint,branch=None,residual_recipient=None,placement_policy=SIDE_POLICY,
                    descriptor='side_descriptor_schedule',orientation=None,side=None,anchor=None,
                    dimensions=None,header_bottom=None,unfilled_cells=len(pocket),source_atom=None)
        # A descriptor generator resumes after potentially deep descendant
        # work. Restore the parent schedule before its next charged operation.
        descriptors=records_in_context(side_descriptors(joint,pocket,rows))
        for envelopes,recipient,orientation in descriptors:
            stats['side_joint_descriptors']+=1
            last.update(joint=joint,branch=None,residual_recipient=rows[recipient][0]['name'],
                        placement_policy=SIDE_POLICY,orientation=orientation,
                        descriptor='whole_joint_envelopes',unfilled_cells=len(pocket))
            if arrangement is not None:
                yield from admit_envelopes(joint,pocket,placed,rows,envelopes,{})
                continue
            # No descendants are allowed to stand in for any direct incoming
            # owner. Materialize/check every direct chart first.
            def direct(position,records,inners):
                spend()
                if position==len(envelopes):
                    if not _complete_joint(joint,list(placed)+list(records),
                            {e['name'] for e in adjacency[joint]},n,spend):
                        stats['side_direct_joint_rejections']+=1;return
                    yield tuple(records),tuple(inners);return
                index,footprint=envelopes[position];edge,child=rows[index]
                last.update(joint=joint,branch=edge['name'],descriptor='direct_owner_chart')
                context=list(placed)+list(records)
                if not _footprint_parent_boundary(footprint,joint,context,n,spend):return
                for record,inside in records_in_context(record_for(edge,joint,child,footprint)):
                    if not _admit_partial(record,context,n,levels,spend):
                        stats['side_direct_map_or_incidence_rejections']+=1;continue
                    yield from direct(position+1,records+[record],inners+[(child,inside)])
            for records,inners in direct(0,[],[]):
                stats['side_all_direct_contexts_admitted']+=1
                # All direct owners, continuation included, are present before
                # the first child call. Downstream children backtrack together.
                def descendants(position,completed):
                    spend()
                    if position==len(records):
                        full=list(records)+list(completed);context=list(placed)
                        for record in full:
                            if not _admit_partial(record,context,n,levels,spend):return
                            context.append(record)
                        if _complete_joint(joint,context,{e['name'] for e in adjacency[joint]},n,spend):
                            stats['side_completed_joint_groups']+=1;yield tuple(full)
                        else:stats['complete_joint_rejections']+=1
                        return
                    child,inside=inners[position]
                    if child is None:
                        yield from descendants(position+1,completed);return
                    context=list(placed)+list(records)+list(completed)
                    for group in solve(child,inside,context):
                        yield from descendants(position+1,completed+list(group))
                yield from descendants(0,[])
    def solve(joint,pocket,placed,demand=None):
        nonlocal bilateral_family
        if instrument:last.update(joint=joint,branch=None,residual_recipient=None,placement_policy='joint_entry',unfilled_cells=len(pocket),
                                  descriptor=None,nonrectangular_residual=False,source_atom=None)
        spend();stats['joint_entries']+=1
        if not connected(pocket):return
        rows=oriented[joint]
        if require_bilateral_axis_slabs:
            if demand is not None and demand.get('kind')==path_demand_kind:
                yield from compile_path_slab(joint,pocket,placed,demand['plan'],demand['orientation'])
            elif joint==root and not placed and demand is None:
                for plan in records_in_context(axis_slab_family.plans()):
                    # One vertical mirror axis; do not rotate into an unrelated
                    # semantic direction or switch to asymmetric fallback.
                    yield from compile_path_slab(joint,pocket,placed,plan,0)
            return
        if allow_terminal_rectangle_frontier_pruning and all(child is None for _,child in rows):
            stats['terminal_rectangle_pockets_checked']+=1
            counts=_rectangle_frontier_counts(pocket,spend)
            rejected=any(count>len(rows) for count in counts.values())
            last['terminal_rectangle_frontier']=dict(joint=joint,terminal_children=len(rows),
                                                      distinct_counts=counts,rejected=rejected)
            if rejected:
                stats['terminal_rectangle_frontier_rejections']+=1
                return
        if allow_child_first_rectangle_tiling and not (demand and demand.get('chain_group_required')):
            yield from compile_child_first_rectangles(joint,pocket,placed,rows)
        if allow_recursive_region_requirements and demand is not None and demand.get('kind')==region_demand_kind:
            yield from compile_recursive_region(joint,pocket,placed,demand)
            return
        if (chain_group_layout_policy is not None and region_family is not None and joint==root and
                demand is None and not placed and pocket==cells((0,0,n,n))):
            yield from compile_recursive_region(joint,pocket,placed,policy_prefix=True)
            if chain_group_layout_policy=='ONLY':return
        specialized_root=(prefer_structural_construction_families and arrangement is None and
                          joint==root and demand is None and not placed and pocket==cells((0,0,n,n)))
        if specialized_root:
            # Prepare each enabled sufficient family before generic root support.
            # Exhaust complete iterators normally; budget errors propagate from
            # the one shared spend closure, without a fallback reset or quota.
            if allow_star_partition_requirements and all(child is None for _,child in rows):
                yield from compile_star(joint,pocket,placed,rows)
            if reverse_family is not None and reverse_family.eligible:
                yield from compile_reverse_plans(joint,pocket,placed,reverse_family.one_bend_plans())
            if path_family is not None and path_family.eligible:
                last.update(joint=joint,placement_policy='original_root_path_slab_requirements_v1',
                            descriptor='whole_unrooted_path_dimension_support')
                for plan in records_in_context(path_family.plans()):
                    for orientation in range(8):
                        spend();stats['path_slab_native_attempts']+=1
                        yield from compile_path_slab(joint,pocket,placed,plan,orientation)
            if allow_bilateral_chain_requirements:
                if bilateral_family is None:
                    bilateral_family=BilateralChainRequirements(oriented,root,n,terminal_family,spend,stats)
                last.update(joint=joint,placement_policy='mixed_root_bilateral_chain_requirements_v1',
                            descriptor='whole_chain_dimension_support')
                for plan in records_in_context(bilateral_family.plans()):
                    for orientation in range(8):
                        spend();stats['bilateral_chain_native_attempts']+=1
                        yield from compile_bilateral(joint,pocket,placed,plan,orientation)
            # One-bend eligibility does not cover valid depth-one zero-bend rows.
            if (reverse_family is not None and reverse_family.allow_zero_bend and
                    reverse_family.depth>=1 and all(reverse_family.terminals)):
                yield from compile_reverse_plans(joint,pocket,placed,reverse_family.zero_bend_plans())
        if (region_family is not None and joint==root and demand is None and not placed and
                pocket==cells((0,0,n,n))):
            yield from compile_recursive_region(joint,pocket,placed,skip_policy=chain_group_layout_policy is not None)
        if allow_path_slab_requirements and demand is not None and demand.get('kind')==path_demand_kind:
            yield from compile_path_slab(joint,pocket,placed,demand['plan'],demand['orientation'])
            return
        if (not specialized_root and path_family is not None and joint==root and demand is None and not placed and
                pocket==cells((0,0,n,n))):
            last.update(joint=joint,placement_policy='original_root_path_slab_requirements_v1',
                        descriptor='whole_unrooted_path_dimension_support')
            for plan in records_in_context(path_family.plans()):
                for orientation in range(8):
                    spend();stats['path_slab_native_attempts']+=1
                    yield from compile_path_slab(joint,pocket,placed,plan,orientation)
        if allow_bilateral_chain_requirements and demand is not None and demand.get('kind')==bilateral_demand_kind:
            yield from compile_bilateral(joint,pocket,placed,demand['plan'],demand['orientation'])
            return
        if (not specialized_root and allow_bilateral_chain_requirements and arrangement is None and joint==root and
                demand is None and not placed and pocket==cells((0,0,n,n))):
            if bilateral_family is None:
                bilateral_family=BilateralChainRequirements(oriented,root,n,terminal_family,spend,stats)
            last.update(joint=joint,placement_policy='mixed_root_bilateral_chain_requirements_v1',
                        descriptor='whole_chain_dimension_support')
            for plan in records_in_context(bilateral_family.plans()):
                for orientation in range(8):
                    spend();stats['bilateral_chain_native_attempts']+=1
                    yield from compile_bilateral(joint,pocket,placed,plan,orientation)
        if allow_reverse_profile_requirements and demand is not None and demand.get('kind')==reverse_demand_kind:
            yield from compile_reverse_profile(joint,pocket,placed,demand['plan'],demand['orientation'])
            return
        if (not specialized_root and allow_star_partition_requirements and arrangement is None and joint==root and
                demand is None and not placed and all(child is None for _,child in rows) and
                len(pocket)==n*n and pocket==cells((0,0,n,n))):
            yield from compile_star(joint,pocket,placed,rows)
        if not specialized_root and joint==root and demand is None and reverse_family is not None:
            yield from compile_reverse_plans(joint,pocket,placed,reverse_family.plans())
        if allow_child_requirement_placement:
            # Sparse progress retains the real active pocket and every outside
            # owner/map, including incoming ancestor charts, without a new log.
            last.update(latest_joint_entry=dict(joint=joint,pocket_rectangles=rectangles(pocket),
                        outside_context=deepcopy(placed),child_demand=deepcopy(demand)))
            if demand is not None:
                if demand['kind']=='REAL_BANDS_FINAL_ROW':
                    yield from demanded_terminal(joint,pocket,placed,demand)
                elif demand['kind']=='CENTRAL_RECTANGLE_AND_RECESSES':
                    yield from demanded_recesses(joint,pocket,placed,demand)
                return # Exhausts this selected route only, never legacy.
            yield from compile_requirements(joint,pocket,placed,rows)
        if allow_stepped_side_placement:
            if len(pocket)<sum(floors[e['name']] for e,_ in rows):return
            if not _footprint_parent_boundary(pocket,joint,placed,n,spend):return
            yield from compile_sides(joint,pocket,placed,rows)
        if arrangement is not None and arrangement.fixed_joint(joint):
            for envelopes in arrangement.tilings(joint,pocket,rows,floors,
                    allow_boundary_return_fronts,allow_clipped_return_fronts):
                yield from admit_envelopes(joint,pocket,placed,rows,envelopes,{})
            return
        def tile(remaining,unfilled,chosen,recipient):
            if instrument:last.update(joint=joint,branch=None,residual_recipient=rows[recipient][0]['name'] if recipient is not None else None,
                                      placement_policy='neighbours_first' if recipient is not None else 'legacy',unfilled_cells=len(unfilled),
                                      descriptor=None,nonrectangular_residual=False,source_atom=None)
            spend();stats['tile_entries']+=1
            if not remaining:
                if not unfilled and _complete_joint(joint,list(placed)+list(chosen),
                        {e['name'] for e in adjacency[joint]},n,spend):
                    yield tuple(chosen)
                elif not unfilled:stats['complete_joint_rejections']+=1
                return
            if not unfilled:return
            # A positive branch needs material and an internal branch also
            # needs descendants. This is a necessary floor, not a fitness gate.
            if len(unfilled)<len(remaining):return
            if allow_stepped_side_placement and len(unfilled)<sum(floors[rows[i][0]['name']] for i in remaining):return
            x0,y0=min(unfilled,key=lambda p:(p[1],p[0]))
            descriptors=[]
            for x1 in range(x0+1,n+1):
                if (x1-1,y0) not in unfilled:break
                for y1 in range(y0+1,n+1):
                    spend();descriptors.append((-(x1-x0)*(y1-y0),-(y1-y0),-(x1-x0),(x0,y0,x1,y1)))
            descriptors.sort()
            represented=set()
            for index in _joint_branch_choices(remaining,recipient):
                edge,child=rows[index];k=edge['grid_length']
                key=signatures[edge['name']]
                if key in represented:
                    stats['interchangeable_label_trials_skipped']+=1;continue
                represented.add(key)
                last.update(joint=joint,branch=edge['name'],unfilled_cells=len(unfilled))
                def proposals():
                    residual_used=len(remaining)==1 and child is not None
                    if residual_used:
                        # Unique for these actual sibling groups. Recognition
                        # rejects all contours outside the finite grammar.
                        if instrument:stats['residual_descriptors_considered']+=1
                        yield unfilled,True
                    for _,_,_,rect in descriptors:
                        if instrument:last.update(joint=joint,branch=edge['name'],residual_recipient=rows[recipient][0]['name'] if recipient is not None else None,
                                                  placement_policy='neighbours_first' if recipient is not None else 'legacy',unfilled_cells=len(unfilled),
                                                  descriptor='rectangle',nonrectangular_residual=False,source_atom=None)
                        spend();stats['rectangle_descriptors']+=1
                        if child is None:
                            reason=old.local_rectangle_reason(rect,n,k,False,False,
                                allow_boundary_return_fronts=allow_boundary_return_fronts,
                                allow_clipped_return_fronts=allow_clipped_return_fronts,allocation_stride=1,spend=spend)
                            if reason is not None:continue
                        else:
                            inner=old._inner(rect,n,k)
                            if inner[0]>=inner[2] or inner[1]>=inner[3]:continue
                        footprint=cells(rect);spend(len(footprint))
                        if footprint<=unfilled and not (residual_used and footprint==unfilled):yield footprint,False
                for footprint,is_residual in proposals():
                    nonrectangular=instrument and is_residual and cells(bounds(footprint))!=footprint
                    if nonrectangular:stats['nonrectangular_residuals_considered']+=1
                    if instrument:last.update(joint=joint,branch=edge['name'],residual_recipient=rows[recipient][0]['name'] if recipient is not None else None,
                                              placement_policy='neighbours_first' if recipient is not None else 'legacy',unfilled_cells=len(unfilled),
                                              descriptor='residual' if is_residual else 'rectangle',nonrectangular_residual=bool(nonrectangular),source_atom=None)
                    spend();current=list(placed)+list(chosen)
                    if not _footprint_parent_boundary(footprint,joint,current,n,spend):
                        if is_residual and instrument:stats['residual_descriptors_rejected']+=1
                        if nonrectangular:stats['nonrectangular_residuals_rejected']+=1
                        continue
                    descriptor_admitted=False
                    records=record_for(edge,joint,child,footprint)
                    for record,inside in (records_in_context(records) if instrument else records):
                        if is_residual and instrument:stats['residual_descriptors_chart_admitted']+=1
                        if not _admit_partial(record,current,n,levels,spend):
                            stats['partial_incidence_or_map_rejections']+=1;continue
                        if is_residual:
                            descriptor_admitted=True
                            if instrument:stats['residual_descriptors_admitted']+=1
                            if nonrectangular:stats['nonrectangular_residuals_admitted']+=1
                        if child is None:
                            alternatives=[(record,)]
                        else:
                            alternatives=((record,)+descendants for descendants in solve(child,inside,current+[record]))
                        for group in alternatives:
                            if is_residual and instrument:stats['residual_completed_child_groups']+=1
                            rest=unfilled-footprint
                            for result in tile(tuple(i for i in remaining if i!=index),rest,list(chosen)+list(group),recipient):
                                yield result
                    if is_residual and instrument and not descriptor_admitted:stats['residual_descriptors_rejected']+=1
                    if nonrectangular and not descriptor_admitted:stats['nonrectangular_residuals_rejected']+=1
        for recipient in _joint_recipient_choices(rows,prefer_stepped_residual_neighbours):
            yield from tile(tuple(range(len(rows))),pocket,[],recipient)
    progress(force=True,joint=root,branch=None,residual_recipient=None,placement_policy='initial')
    solution=next(solve(root,cells((0,0,n,n)),[]),None)
    if solution is None:
        exc=MetricPackingError('UNSUPPORTED_ALLOCATION: finite recursive staircase grammar exhausted')
        exc.packing_failure_kind = 'no_layout'
        exc.search_diagnostics=dict(result='NO_ALLOCATION_IN_SUPPORTED_GRAMMAR' if arrangement is not None else 'UNSUPPORTED_CONSTRUCTION',charged_work=states,total_work_limit=max_search_states,
                                    policy=SIDE_POLICY if allow_stepped_side_placement else POLICY,
                                    last_context=last,counters=dict(stats));raise exc
    progress(stage='ALLOCATION_COMPLETE',force=True,joint=None,branch=None,residual_recipient=None,placement_policy=None)
    allocations=[deepcopy(a) for a in solution]
    interfaces=old._interfaces(allocations,n)
    expected={j for j in adjacency if len(adjacency[j])>1}
    require({j for j,_,_ in interfaces}==expected,'complete original joint identity coverage failed')
    joints=defaultdict(list)
    for j,_,segment in interfaces:joints[j].append(segment)
    for allocation in allocations:
        allocation['root_sides']=[dict(**old._js(s),joint=j) for j,pair,s in interfaces if allocation['branch'] in pair]
        allocation['free_sides']=[]
        for x,y in _record_mask(allocation):
            for p,q in (((x,y),(x+1,y)),((x,y+1),(x+1,y+1)),((x,y),(x,y+1)),((x+1,y),(x+1,y+1))):
                if any(p[i]==q[i] and p[i] in (0,n) for i in (0,1)):
                    allocation['free_sides'].append(dict(p1=old._point(p),p2=old._point(q)))
    # The emitter constructs the map-derived natural sources.  Empty initial
    # source tuples cannot be exported as an admitted CP.
    recovery=dict(method='PROXY finite recursive whole-contour staircase allocation v1',construction_family=old.FAMILY,
        chart_version=VERSION,construction_root=root,source_tree=deepcopy(tree),source_to_grid_scale='5',
        joint_levels=levels,internal_edge_allocations=allocations,transverse_phase_rule=dict(old.UNIT_PHASE_RULE),
        options=dict(allow_stepped_subtree_allocation=True,allow_unit_grid_allocation=True,
            allow_boundary_return_fronts=allow_boundary_return_fronts,allow_clipped_return_fronts=allow_clipped_return_fronts,
            preserve_owner_pair_hinges=True,hinge_source_policy=old.OWNER_PAIR_HINGE_POLICY,
            square_grid_size=n,max_search_states=max_search_states),
        search=dict(policy=POLICY,states_visited=states,domain='recursive rectangular siblings plus one residual monotone staircase child per joint',
            ordering='original (grid_length,name); first empty (y,x); descending rectangle area,height,width; unique residual before rectangle',
            counters=dict(stats),domain_exhaustion_is_physical_impossibility=False),
        physical_validity='UNKNOWN',mv_assignments=0,layer_searches=0,simulations=0)
    if allow_odd_square:recovery['options']['allow_odd_square']=True
    result=MetricRectangularPacking(Packing((),n,recovery),tuple(allocations),{j:tuple(rows) for j,rows in joints.items()})
    if require_bilateral_axis_slabs:
        recovery['options']['require_bilateral_axis_slabs']=True
        recovery['reflection']=deepcopy(axis_slab_family.reflection)
        recovery['search'].update(bilateral_axis_family='numeric_bilateral_axis_slabs_v1',
            ordering='numeric semantic reflection; palindromic terminal spans; reflected native charts; no asymmetric fallback')
    if prefer_stepped_residual_neighbours:
        recovery['options']['prefer_stepped_residual_neighbours']=True
        recovery['search']['ordering']='actual internal residual recipient; real siblings first; original complete traversal fallback'
    if allow_stepped_side_placement:
        recovery['options']['allow_stepped_side_placement']=True
        recovery['search'].update(policy=SIDE_POLICY,
            ordering='D4; actual internal recipient; optional full-width row; ordered side groups at actual frontier events; complete previous schedules fallback',
            domain='whole rectangular side/header subtrees and one complete rectangular or supported monotone continuation')
    if allow_child_requirement_placement:
        recovery['options']['allow_child_requirement_placement']=True
        recovery['search']['child_requirement_family']=CHILD_POLICY
    if allow_terminal_rectangle_frontier_pruning:
        recovery['options']['allow_terminal_rectangle_frontier_pruning']=True
    if allow_reverse_profile_requirements:
        recovery['options']['allow_reverse_profile_requirements']=True
        recovery['search']['reverse_profile_family']='child_first_one_bend_profile_v1'
    if allow_zero_bend_profile_requirements:
        recovery['options']['allow_zero_bend_profile_requirements']=True
        recovery['search']['zero_bend_profile_family']='child_first_zero_bend_profile_v1'
    if allow_zero_bend_terminal_endpoint_roles:
        recovery['options']['allow_zero_bend_terminal_endpoint_roles']=True
        recovery['search']['zero_bend_terminal_ordering_policy']='terminal_endpoint_roles_v1'
    if allow_star_partition_requirements:
        recovery['options']['allow_star_partition_requirements']=True
        recovery['search']['star_partition_family']='whole_square_terminal_star_slicing_v1'
    if allow_bilateral_chain_requirements:
        recovery['options']['allow_bilateral_chain_requirements']=True
        recovery['search']['bilateral_chain_family']='mixed_root_bilateral_chain_requirements_v1'
    if allow_path_slab_requirements:
        recovery['options']['allow_path_slab_requirements']=True
        recovery['search']['path_slab_family']='original_root_path_slab_requirements_v1'
    if allow_recursive_region_requirements:
        recovery['options']['allow_recursive_region_requirements']=True
        recovery['search']['recursive_region_family']='recursive_rectangular_child_requirements_v1'
    if allow_child_first_rectangle_tiling:
        recovery['options']['allow_child_first_rectangle_tiling']=True
        recovery['search']['child_first_rectangle_family']='child_first_supported_rectangle_tiling_v1'
    if chain_group_layout_policy is not None:
        recovery['options']['chain_group_layout_policy']=chain_group_layout_policy
        recovery['search']['chain_group_layout_policy']=CHAIN_GROUP_POLICY
    if prefer_shared_edge_terminal_rows:
        recovery['options']['prefer_shared_edge_terminal_rows']=True
        recovery['search']['shared_edge_row_policy']=SHARED_ROW_POLICY
        recovery['search']['selected_shared_edge_row_joints']=sorted({
            a['parent_joint'] for a in allocations
            if a.get('recursive_region_step',{}).get('shared_edge_terminal_row') is not None})
    if prefer_structural_construction_families:
        recovery['options']['prefer_structural_construction_families']=True
        recovery['search']['ordering']='eligible root star, one-bend, path slab, bilateral, zero-bend; recursive regions and original complete fallback'
    if arrangement is not None:
        recovery['allocation_arrangement']=deepcopy(allocation_arrangement_contract)
        recovery['allocation_arrangement_frames']=arrangement.frames(allocations,interfaces)
        recovery['allocation_arrangement_axis_spans']=arrangement.axis_spans(allocations)
        recovery['reflection']=deepcopy(arrangement.reflection)
        recovery['options'].update(allocation_arrangement=deepcopy(allocation_arrangement_contract['request']),
            require_reflection_symmetry=True,reflection_axis='vertical',allow_topology_only_reflection=True,
            reflection_pairing=dict(arrangement.sigma))
        if allocation_arrangement_contract['semantic_target_mapping'] is not None:
            recovery['semantic_target_context']=deepcopy(allocation_arrangement_contract['semantic_target_mapping'])
        recovery['search'].update(arrangement_mode='EXACT_REFLECTION',arrangement_requirement='REQUIRED',
            arrangement_status='REQUIRED_MODE_MET',
            ordering='declared MAIN recipients and transported ordered side orbits; whole direct chart context; representative complete subtree regenerated at its mate; constrained retained tilings fallback')
    result=_finish_packing(result,progress=progress if progress_callback is not None else None)
    progress(stage='COMPLETE_MAPS_AND_SOURCES',force=True,branch=None)
    return result


def _pieces(allocation,n,levels):
    """Conforming arrangement of every min/max change and integer tau bend.

    Extra affine-order cuts are bookkeeping subdivisions only. Only changes
    in the actual two-sided maps become physical sources below.
    """
    forms=sorted({f for term in terms(allocation,n) for f in term})
    lines=set()
    for f,g in combinations(forms,2):
        a,b,c=f[0]-g[0],f[1]-g[1],g[2]-f[2]
        if a or b:lines.add((a,b,c))
    for rect in allocation['owned_rectangles']:
        x0,y0,x1,y1=map(Q,rect);polys=[[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]]
        for a,b,c in sorted(lines):
            next_polys=[]
            for poly in polys:
                values=[a*p[0]+b*p[1]-c for p in poly]
                if min(values)<0<max(values):
                    for aa,bb,cc in ((a,b,c),(-a,-b,-c)):
                        part=old._clip(poly,aa,bb,cc)
                        if old._area(part):next_polys.append(part)
                else:next_polys.append(poly)
            polys=next_polys
        sectors=[]
        for poly in polys:
            center=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
            _,front=_motion(allocation,n,Q(levels[allocation['parent_joint']]),center)
            tangent=1 if front[0] else 0
            pieces=[poly]
            low=min(p[tangent] for p in poly);high=max(p[tangent] for p in poly)
            for value in range(int(low//1)+1,int(-(-high//1))):
                next_pieces=[]
                for piece in pieces:
                    if min(p[tangent] for p in piece)<value<max(p[tangent] for p in piece):
                        line=[Q(0),Q(0),Q(value)];line[tangent]=1
                        for sign in (1,-1):
                            part=old._clip(piece,sign*line[0],sign*line[1],sign*line[2])
                            if old._area(part):next_pieces.append(part)
                    else:next_pieces.append(piece)
                pieces=next_pieces
            sectors.extend(pieces)
        for poly in sectors:
            center=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
            motion,front=_motion(allocation,n,Q(levels[allocation['parent_joint']]),center)
            # Whole piece affineness is proved by the complete ordering cuts.
            for point in poly:
                require(old._mapped(motion,point)==_trace_values(allocation,n,Q(levels[allocation['parent_joint']]),point),
                        'whole sector/tau map disagrees on its actual boundary')
            yield dict(poly=poly,map=motion,front=front)


def _merge_sources(rows):
    groups=defaultdict(list)
    for segment,cause in rows:
        p,q=segment.p1,segment.p2;dx=q[0]-p[0];dy=q[1]-p[1]
        if not dx:key=('v',p[0]);axis=1
        elif not dy:key=('h',p[1]);axis=0
        else:key=('d',dy/dx,p[1]-dy/dx*p[0]);axis=0
        groups[(segment.role,repr(cause),key)].append((p[axis],q[axis],segment,cause))
    result=[]
    for key,parts in sorted(groups.items(),key=lambda row:repr(row[0])):
        parts.sort(key=lambda row:(row[0],row[1]));_,_,first,cause=parts[0];p,q=first.p1,first.p2
        for _,_,segment,_ in parts[1:]:
            if segment.p1<=q:q=max(q,segment.p2)
            else:result.append((old._segment(p,q,first.role),cause));p,q=segment.p1,segment.p2
        result.append((old._segment(p,q,first.role),cause))
    return result


def _finish_packing(result,progress=None):
    """Derive complete physical sources from actual relative face maps."""
    from .regional_pleats import _planarize,_arrangement,_inside
    n=result.packing.grid_size;recovery=deepcopy(result.packing.recovery)
    allocations=list(result.allocations);levels=recovery['joint_levels']
    atlas=[]
    for allocation in allocations:
        if progress is not None:progress(stage='FINISH_MAPS',branch=allocation['branch'])
        atlas.extend(_pieces(allocation,n,levels))
    if progress is not None:progress(stage='FINISH_SOURCE_ARRANGEMENT',branch=None)
    subdivisions=tuple({old._segment(p,q,'boundary' if any(p[i]==q[i] and p[i] in (0,n) for i in (0,1)) else 'ridge')
                        for piece in atlas for p,q in zip(piece['poly'],piece['poly'][1:]+piece['poly'][:1]) if p!=q})
    atoms=_planarize(subdivisions);polygons,half_faces,_=_arrangement(atoms,n)
    def at(poly):
        center=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
        candidates=[piece for piece in atlas if _inside(center,piece['poly'])]
        require(len(candidates)==1,'whole-sheet sector arrangement has ambiguous ownership')
        return candidates[0]
    regions=[at(poly) for poly in polygons];physical=[]
    if progress is not None:progress(stage='FINISH_NATURAL_SOURCES',branch=None)
    for segment_id,segment in enumerate(atoms):
        if progress is not None and segment_id%1000==0:progress(stage='FINISH_NATURAL_SOURCES',source_atom=segment_id)
        incident=[half_faces[h] for h in ((segment.p1,segment.p2),(segment.p2,segment.p1)) if h in half_faces]
        if len(incident)==1:
            require(any(segment.p1[i]==segment.p2[i] and segment.p1[i] in (0,n) for i in (0,1)),
                    'bookkeeping subdivision exposes an internal paper boundary')
            continue
        require(len(incident)==2,'nonmanifold whole-sheet sector arrangement')
        left,right=(regions[i] for i in incident);lm,rm=left['map'],right['map']
        require(all(old._mapped(lm,p)==old._mapped(rm,p) for p in (segment.p1,segment.p2)),
                'complete natural source attachment map disagrees')
        same=lm['matrix']==rm['matrix'] and lm['translation']==rm['translation']
        if lm['branch']!=rm['branch']:
            # Original hinge intervals come independently from actual ownership.
            continue
        if same:continue
        # Orthogonal relative derivatives with a continuous common line must
        # be reflections; check rather than presuming all changes are folds.
        a,b=lm['matrix'],rm['matrix']
        relative=[[sum(a[k][i]*b[k][j] for k in (0,1)) for j in (0,1)] for i in (0,1)]
        require(relative[0][0]*relative[1][1]-relative[0][1]*relative[1][0]==-1,
                'inconsistent nonreflection relative sector maps')
        front_pair=tuple(sorted((left['front'],right['front'])))
        role='pleat' if left['front']==right['front'] else 'ridge'
        cause=dict(owner=lm['branch'],kind='tau_bend' if role=='pleat' else 'complete_contour_front_switch',
                   controlling_fronts=[list(map(str,f)) for f in front_pair])
        physical.append((old._segment(segment.p1,segment.p2,role),cause))
    merged=_merge_sources(physical)
    boundary=[old._segment(p,q,'boundary') for p,q in (((0,0),(n,0)),((n,0),(n,n)),((n,n),(0,n)),((0,n),(0,0)))]
    interfaces=old._interfaces(allocations,n)
    structural=tuple(sorted(boundary+[s for _,_,s in interfaces]+[s for s,_ in merged if s.role=='ridge'],
                            key=lambda s:(s.p1,s.p2,s.role)))
    pleats=tuple(sorted((s for s,_ in merged if s.role=='pleat'),key=lambda s:(s.p1,s.p2)))
    require(all(v.denominator==1 for s in structural+pleats for p in (s.p1,s.p2) for v in p),
            'UNSUPPORTED_DOMAIN: natural contour/source event is not integral')
    index={s:i for i,s in enumerate(structural)}
    recovery['owner_pair_hinge_sources']=[dict(segment_index=index[s],joint=j,branches=list(pair),**old._js(s))
                                           for j,pair,s in interfaces]
    by_segment=defaultdict(list)
    for segment,cause in merged:by_segment[segment].append(cause)
    hinge_origins={segment:dict(kind='original_joint',joint=joint,branches=list(pair))
                   for joint,pair,segment in interfaces}
    ledger=[]
    for prefix,segments in (('S',structural),('P',pleats)):
        for sid,segment in enumerate(segments):
            origins=([dict(kind='paper_boundary')] if segment.role=='boundary' else
                     [hinge_origins[segment]] if segment.role=='hinge' else by_segment[segment])
            require(bool(origins),'natural source lacks complete construction provenance')
            ledger.append(dict(source_id=f'{prefix}{sid:04d}',**old._js(segment),origins=deepcopy(origins)))
    recovery['stepped_source_ledger']=ledger
    recovery['stepped_tau_sources']=[old._js(s) for s in pleats]
    recovery['stepped_diagnostic_subdivisions_exported_as_folds']=False
    # _pieces is reproducible from the saved versioned charts; no private
    # in-memory geometry is required when the packing is reopened.
    return MetricRectangularPacking(Packing(structural,n,recovery),tuple(allocations),result.joint_hinges)


def construct_stepped_pleats(packing):
    from .regional_assignment import SourceRecord,_atomize
    from .regional_pleats import _arrangement,_inside
    require(packing.recovery.get('chart_version')==VERSION,'unsupported complete-contour chart version')
    n=packing.grid_size;r=packing.recovery;allocations=r['internal_edge_allocations']
    pleats=tuple(old._segment(row['p1'],row['p2'],'pleat') for row in r['stepped_tau_sources'])
    sources=tuple(SourceRecord(f'S{i:04d}',s) for i,s in enumerate(packing.segments))+tuple(
        SourceRecord(f'P{i:04d}',s) for i,s in enumerate(pleats))
    atoms=_atomize(sources,n)
    require(all(v.denominator==1 for s in atoms for p in (s.p1,s.p2) for v in p),
            'UNSUPPORTED_DOMAIN: source intersection is not integral')
    vertices=tuple(sorted({p for s in atoms for p in (s.p1,s.p2)}));index={p:i for i,p in enumerate(vertices)}
    polygons,half_faces,_=_arrangement(tuple(Segment(a.p1,a.p2,a.role) for a in atoms),n)
    atlas=[piece for allocation in allocations for piece in _pieces(allocation,n,r['joint_levels'])]
    maps=[];regions=[]
    for fid,poly in enumerate(polygons):
        turns=[(b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0])
               for a,b,c in zip(poly,poly[1:]+poly[:1],poly[2:]+poly[:2])]
        require(all(turn>=0 for turn in turns) and any(turn>0 for turn in turns),
                'UNSUPPORTED_DOMAIN: natural source arrangement has a nonconvex bounded face')
        center=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
        # A removed flat cut can leave a face crossing multiple bookkeeping
        # sectors; their actual affine maps must all be identical.
        candidates=[piece for piece in atlas if _inside(center,piece['poly']) or any(p==center for p in piece['poly'])]
        if not candidates:
            candidates=[piece for piece in atlas if all((b[0]-a[0])*(center[1]-a[1])-(b[1]-a[1])*(center[0]-a[0])>=0
                                                       for a,b in zip(piece['poly'],piece['poly'][1:]+piece['poly'][:1]))]
        require(bool(candidates),'natural CP face lacks a complete controlling chart')
        motion=candidates[0]['map']
        for piece in atlas:
            intersection=list(poly)
            for a,b in zip(piece['poly'],piece['poly'][1:]+piece['poly'][:1]):
                intersection=old._clip(intersection,b[1]-a[1],a[0]-b[0],(b[1]-a[1])*a[0]+(a[0]-b[0])*a[1]) if intersection else []
            if old._area(intersection):
                require(piece['map']['branch']==motion['branch'] and piece['map']['matrix']==motion['matrix'] and
                        piece['map']['translation']==motion['translation'],'natural face spans inconsistent contour maps')
        maps.append(deepcopy(motion));axis='horizontal' if motion['matrix'][0][0] else 'vertical'
        regions.append(Region(fid,tuple(poly),axis,'PROXY_complete_contour_map_derived_axis'))
    roles=[];joints=[];lookup={a['branch']:{a['start'],a['end']} for a in allocations}
    for atom in atoms:
        incident=[half_faces[h] for h in ((atom.p1,atom.p2),(atom.p2,atom.p1)) if h in half_faces]
        if atom.role=='boundary':roles.append('B')
        else:
            require(len(incident)==2,'natural source lacks two actual material sides')
            left,right=(maps[i] for i in incident)
            require(all(old._mapped(left,p)==old._mapped(right,p) for p in (atom.p1,atom.p2)),
                    'unaveraged shared-interval endpoint maps disagree')
            active=left['matrix']!=right['matrix'] or left['translation']!=right['translation']
            require(active or atom.role=='hinge','inactive diagnostic edge exported as physical fold')
            roles.append('U' if active else 'F')
        owners={maps[i]['branch'] for i in incident}
        joints.append(sorted(set.intersection(*(lookup[o] for o in owners))) if len(owners)==2 else [])
    cp=dict(vertices_exact=[old._point(p) for p in vertices],faces_vertices=[[index[p] for p in poly] for poly in polygons],
            face_maps=maps,edges_vertices=[[index[a.p1],index[a.p2]] for a in atoms],edges_roles=roles,
            edges_source_roles=[a.role for a in atoms],edges_source_ids=[[a.source_id] for a in atoms],
            edges_source_joints=joints,chart_version=VERSION,source_menu_compatibility=dict(status='PENDING_INDEPENDENT_CHECK',assignment_search=False),
            allow_joint_strip_rule=True,physical_validity='UNKNOWN',mv_assignment=None)
    return Construction(packing.segments,pleats,tuple(regions),dict(grid_size=n,recovery=deepcopy(r),chart_version=VERSION,
        map_derived_cp=cp,region_count=len(regions),no_axis_face_ids=[],mixed_hinge_face_ids=[],
        interpretation='PROXY complete inherited min-of-max contour maps; natural physical sources only',
        complete_contour_source_ledger=deepcopy(r['stepped_source_ledger']),assignment_or_motion_claim=False))

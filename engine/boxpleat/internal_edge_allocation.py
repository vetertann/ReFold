"""PROXY finite whole-pocket allocation and map-derived CP.

This is an additional, joint-rooted family. It does not assign M/V, search
layers, or establish a motion. The existing regional source menus are retained.
Rectangle enumeration uses no target labels, fixture dimensions or source CP.
The original even-coordinate mode is preserved; unit coordinates and inherited
transverse phase are an explicit optional domain on the same even square.
"""
from __future__ import annotations

from dataclasses import replace
from copy import deepcopy
from fractions import Fraction as Q
from functools import lru_cache

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import GRID_CAP, MetricPackingError, MetricRectangularPacking
from .regional_pleats import Packing, Segment, RegionalPleatError, construct_regional_pleats
from .native_owner_regions import owner_record, collar_region

FAMILY = 'general_recursive_internal_edge_rectangles_v1'
METHOD = 'PROXY finite even-grid whole-pocket rectangle and complete offset-collar allocation v1'
UNIT_METHOD = 'PROXY finite unit-grid whole-pocket rectangle and complete offset-collar allocation v1'
UNIT_PHASE_RULE = {'rule':'tau(tangent + front_constant + original_joint_level)',
    'phase_modulus':2,'source':'complete real/selected-B front and original ancestor lengths',
    'free_region_phases':False}
DEFAULT_SEARCH_STATES = 200_000
OWNER_PAIR_HINGE_POLICY = 'maximal_original_joint_owner_pair_intervals_v1'


def _point(p):
    return list(map(str, p))


def _segment(p, q, role):
    a, b = sorted((tuple(map(Q, p)), tuple(map(Q, q))))
    return Segment(a, b, role)


def _js(s):
    return {'p1': _point(s.p1), 'p2': _point(s.p2), 'role': s.role}


def _sides(rect, n):
    x0, y0, x1, y1 = rect
    return [(x0 != 0, (x0,y0), (x0,y1), (1,0,-x0)),
            (x1 != n, (x1,y0), (x1,y1), (-1,0,x1)),
            (y0 != 0, (x0,y0), (x1,y0), (0,1,-y0)),
            (y1 != n, (x0,y1), (x1,y1), (0,-1,y1))]


def _depth(rect, n):
    x0,y0,x1,y1 = rect
    a,b,c,d = (row[0] for row in _sides(rect,n))
    limits=[]
    if a or b: limits.append(Q(x1-x0, int(a)+int(b)))
    if c or d: limits.append(Q(y1-y0, int(c)+int(d)))
    return min(limits) if limits else None


def _inner(rect, n, k):
    x0,y0,x1,y1=rect
    return (x0 + k*(x0 != 0), y0 + k*(y0 != 0),
            x1 - k*(x1 != n), y1 - k*(y1 != n))


def local_rectangle_reason(rect, n, k, is_river, is_requested_square,
                           descendant_area_floor=0, allow_boundary_return_fronts=False,
                           allocation_stride=2,allow_clipped_return_fronts=False,
                           spend=lambda count=1:None):
    """Exact local domain, plus a necessary owned-descendant area floor.

    Global n, never the pocket boundary, determines every attached side.
    The floor is measured in cells of the caller's fixed allocation stride.
    Return None on local support; this is not a construction certificate.
    """
    if not is_river:
        if is_requested_square and (rect[2]-rect[0] != 2*k or rect[3]-rect[1] != 2*k):
            return 'square'
        if allow_boundary_return_fronts or allow_clipped_return_fronts:
            from .internal_boundary_fronts import leaf_charts
            return None if leaf_charts(rect,n,k,allow_boundary_return_fronts,
                allow_clipped_return_fronts=allow_clipped_return_fronts,spend=spend) else 'depth'
        return None if _depth(rect, n) == k else 'depth'
    inner = _inner(rect, n, k)
    if inner[0] >= inner[2] or inner[1] >= inner[3]:
        return 'inner_size'
    if collar_region(rect, n, k) is None:
        return 'collar'
    if (inner[2]-inner[0])*(inner[3]-inner[1])//(allocation_stride*allocation_stride) < descendant_area_floor:
        return 'child_area_floor'
    return None


def _collar(outer, inner):
    x0,y0,x1,y1=outer; a,b,c,d=inner
    return [r for r in ((x0,y0,x1,b),(x0,d,x1,y1),(x0,b,a,d),(c,b,x1,d))
            if r[0]<r[2] and r[1]<r[3]]


def _connected_rectangles(rects):
    if not rects:return False
    seen={0};todo=[0]
    while todo:
        i=todo.pop()
        for j,r in enumerate(rects):
            if j not in seen and _touch(rects[i],r):seen.add(j);todo.append(j)
    return len(seen)==len(rects)


def _segments_connected(lines):
    if not lines:return False
    from .regional_pleats import _intersections
    seen={0};todo=[0]
    while todo:
        i=todo.pop()
        for j,s in enumerate(lines):
            if j not in seen and _intersections(lines[i],s):seen.add(j);todo.append(j)
    return len(seen)==len(lines)


def _joint_connected(allocations,joint,pocket,n):
    # Include the ENTIRE incoming collar's inner contour as this joint's
    # attachment, then all sibling-footprint interfaces in the complete pocket.
    lines=[_segment(p,q,'hinge') for attached,p,q,_ in _sides(pocket,n) if attached]
    rects=[a['outer_rect'] for a in allocations if a['parent_joint']==joint]
    for i,a in enumerate(rects):
        for b in rects[i+1:]:
            if a[2]==b[0] or b[2]==a[0]:
                x=a[2] if a[2]==b[0] else b[2];lo=max(a[1],b[1]);hi=min(a[3],b[3])
                if lo<hi:lines.append(_segment((x,lo),(x,hi),'hinge'))
            if a[3]==b[1] or b[3]==a[1]:
                y=a[3] if a[3]==b[1] else b[3];lo=max(a[0],b[0]);hi=min(a[2],b[2])
                if lo<hi:lines.append(_segment((lo,y),(hi,y),'hinge'))
    return _segments_connected(lines)


def _maximal_joint_hinges(interfaces):
    # Legacy policy: straight original-joint sources remain whole across ownership
    # T junctions. Global atomization, not separate menus, retains each owner.
    groups={}
    for joint,_,s in interfaces:
        axis=0 if s.p1[1]==s.p2[1] else 1
        groups.setdefault((joint,axis,s.p1[1-axis]),[]).append((s.p1[axis],s.p2[axis]))
    result={}
    for (joint,axis,line),parts in sorted(groups.items()):
        low,high=sorted(parts)[0];merged=[]
        for a,b in sorted(parts)[1:]:
            if a<=high:high=max(high,b)
            else:merged.append((low,high));low,high=a,b
        merged.append((low,high))
        for a,b in merged:
            p=(a,line) if axis==0 else (line,a);q=(b,line) if axis==0 else (line,b)
            result.setdefault(joint,[]).append(_segment(p,q,'hinge'))
    return {j:tuple(rows) for j,rows in result.items()}


def _touch(a,b):
    return ((a[2]==b[0] or b[2]==a[0]) and max(a[1],b[1])<min(a[3],b[3])
            or (a[3]==b[1] or b[3]==a[1]) and max(a[0],b[0])<min(a[2],b[2]))


def _mixed(allocations, n):
    leaves=[a for a in allocations if a['kind']=='flap']
    closed=[a for a in leaves if all(row[0] for row in _sides(a['outer_rect'],n))]
    boundary=[a for a in leaves if any(not row[0] for row in _sides(a['outer_rect'],n))]
    return any(a['parent_joint']==b['parent_joint'] and _touch(a['outer_rect'],b['outer_rect'])
               for a in closed for b in boundary)


def _ownership(allocations,n):
    cells={}
    for a in allocations:
        for x0,y0,x1,y1 in a['owned_rectangles']:
            for x in range(x0,x1):
                for y in range(y0,y1):
                    if (x,y) in cells: raise MetricPackingError('overlapping branch ownership')
                    cells[x,y]=a['branch']
    if len(cells)!=n*n: raise MetricPackingError('incomplete original square ownership')
    return cells


def _interfaces(allocations,n,*,require_joint_connected=True):
    """Actual material boundaries, grouped only across unchanged owner pairs."""
    cells=_ownership(allocations,n)
    endpoints={a['branch']:{a['start'],a['end']} for a in allocations}
    intervals={}; joint_points={}
    def add(a,b,p,q):
        shared=endpoints[a]&endpoints[b]
        if len(shared)!=1: raise MetricPackingError('nonincident original branches share material')
        joint=next(iter(shared)); p,q=sorted((p,q))
        axis=0 if p[1]==q[1] else 1
        line=p[1-axis]
        key=(joint,tuple(sorted((a,b))),axis,line)
        intervals.setdefault(key,[]).append((p[axis],q[axis]))
        for z in (p,q): joint_points.setdefault(z,set()).add(joint)
    for x in range(n):
        for y in range(n):
            a=cells[x,y]
            if x+1<n and cells[x+1,y]!=a: add(a,cells[x+1,y],(x+1,y),(x+1,y+1))
            if y+1<n and cells[x,y+1]!=a: add(a,cells[x,y+1],(x,y+1),(x+1,y+1))
    if any(len(v)>1 for v in joint_points.values()):
        raise MetricPackingError('different original joint components touch at a point')
    result=[]
    for (joint,owners,axis,line),parts in sorted(intervals.items()):
        low,high=sorted(parts)[0]
        merged=[]
        for a,b in sorted(parts)[1:]:
            if a==high: high=b
            else: merged.append((low,high));low,high=a,b
        merged.append((low,high))
        for a,b in merged:
            p=(a,line) if axis==0 else (line,a)
            q=(b,line) if axis==0 else (line,b)
            result.append((joint,owners,_segment(p,q,'hinge')))
    # Complete components, including interval intersections, must be connected.
    for joint in {r[0] for r in result}:
        rows=[r[2] for r in result if r[0]==joint]
        vertices={z for s in rows for z in (s.p1,s.p2)}
        # Integer material interface points include all topological T junctions.
        graph={p:set() for p in vertices}
        for s in rows:
            points=sorted(p for p in vertices if _on(p,s))
            for a,b in zip(points,points[1:]):graph[a].add(b);graph[b].add(a)
        visited=set();todo=[min(vertices)]
        while todo:
            p=todo.pop()
            if p not in visited:visited.add(p);todo.extend(graph[p]-visited)
        if require_joint_connected and visited!=vertices:raise MetricPackingError('one original joint has disconnected complete hinges')
    return result


def _on(p,s):
    return ((s.p2[0]-s.p1[0])*(p[1]-s.p1[1]) == (s.p2[1]-s.p1[1])*(p[0]-s.p1[0])
            and all(min(a,b)<=c<=max(a,b) for a,b,c in zip(s.p1,s.p2,p)))


def _clip(poly,a,b,c):
    out=[]
    for p,q in zip(poly,poly[1:]+poly[:1]):
        u=a*p[0]+b*p[1]-c;v=a*q[0]+b*q[1]-c
        if u<=0:out.append(p)
        if (u<0<v) or (v<0<u):
            t=u/(u-v);out.append(tuple(p[i]+t*(q[i]-p[i]) for i in (0,1)))
    return list(dict.fromkeys(out))


def _area(poly):
    return abs(sum(p[0]*q[1]-p[1]*q[0] for p,q in zip(poly,poly[1:]+poly[:1]))) if poly else 0


def _forms(allocation,n):
    if allocation.get('front_mode')=='BOUNDED_REPEATED_RETURN' or allocation.get('chart_version')=='bounded_repeated_return_v1':
        raise RegionalPleatError('map','UNSUPPORTED bounded repeated-return chart: use its explicit versioned reader/emitter')
    if allocation.get('front_mode') in ('PAIRED_ONE_B','CLIPPED_ONE_B_RETURN'):
        from .internal_boundary_fronts import allocation_forms
        return allocation_forms(allocation,n)
    return [tuple(map(Q,row[3])) for row in _sides(allocation['outer_rect'],n) if row[0]]


def _value(form,p):
    return form[0]*p[0]+form[1]*p[1]+form[2]


def _ridge_segments(allocation,n,*,forms=None):
    forms=_forms(allocation,n) if forms is None else forms;lines=set()
    for rect in allocation['owned_rectangles']:
        x0,y0,x1,y1=map(Q,rect)
        box=[(x0,y0),(x1,y0),(x1,y1),(x0,y1)]
        for f in forms:
            poly=box[:]
            for g in forms:
                if poly:poly=_clip(poly,f[0]-g[0],f[1]-g[1],g[2]-f[2])
            if not _area(poly):continue
            for p,q in zip(poly,poly[1:]+poly[:1]):
                if p==q:continue
                mid=tuple((a+b)/2 for a,b in zip(p,q))
                if sum(_value(g,mid)==_value(f,mid) for g in forms)>1:
                    lines.add(_segment(p,q,'ridge'))
    return lines


def _merge_ridges(lines, hinges):
    """Join collinear pieces; never duplicate a true ownership hinge."""
    groups={}
    for s in lines:
        mid=tuple((a+b)/2 for a,b in zip(s.p1,s.p2))
        if any(_on(mid,h) for h in hinges):continue
        dx,dy=(b-a for a,b in zip(s.p1,s.p2))
        if dx==0:key=('v',s.p1[0]);axis=1
        elif dy==0:key=('h',s.p1[1]);axis=0
        else:key=('d',dy/dx,s.p1[1]-(dy/dx)*s.p1[0]);axis=0
        groups.setdefault(key,[]).append((s.p1[axis],s.p2[axis],s))
    output=[]
    for rows in groups.values():
        rows.sort();first=rows[0][2];start,end=first.p1,first.p2
        for _,_,s in rows[1:]:
            if s.p1<=end:end=max(end,s.p2)
            else:output.append(_segment(start,end,'ridge'));start,end=s.p1,s.p2
        output.append(_segment(start,end,'ridge'))
    return output


def _source_segments(allocations,n,joints,*,require_integral_events):
    boundary=[_segment(p,q,'boundary') for p,q in (((0,0),(n,0)),((n,0),(n,n)),((n,n),(0,n)),((0,n),(0,0)))]
    hinges=[s for rows in joints.values() for s in rows]
    ridges=_merge_ridges(set().union(*(_ridge_segments(a,n) for a in allocations)),hinges)
    if require_integral_events and any(c.denominator!=1 for s in ridges for p in (s.p1,s.p2) for c in p):
        raise MetricPackingError('UNSUPPORTED_DOMAIN: unit-grid minimum-front event is not integral')
    return tuple(sorted(boundary+hinges+ridges,key=lambda s:(s.p1,s.p2,s.role)))


def apply_owner_pair_hinge_policy(result,*,preserve_owner_pair_hinges=False):
    """Retain natural original-owner boundaries on a complete fixed allocation.

    The disabled route returns the very same object. The enabled route uses
    only original incidence and owned cells; no CP labels or external sources
    select boundaries. Both construction and saved-allocation reuse call here.
    """
    if type(preserve_owner_pair_hinges) is not bool:
        raise MetricPackingError('preserve_owner_pair_hinges must be boolean')
    if not preserve_owner_pair_hinges:return result
    if not isinstance(result,MetricRectangularPacking) or result.packing.recovery.get('construction_family')!=FAMILY:
        raise MetricPackingError('owner-pair hinge policy requires complete internal-edge packing')
    n=result.packing.grid_size;recovery=deepcopy(result.packing.recovery)
    allocations=deepcopy(list(result.allocations));tree=recovery['source_tree']
    edges,adjacency,other=_parse(tree);ledger={e['name']:e for e in edges}
    if (type(n) is not int or n<2 or n>GRID_CAP or n%2 or
        Q(str(recovery.get('source_to_grid_scale'))) != 5 or
        recovery.get('construction_root')!=tree['root'] or len(adjacency[tree['root']])<2 or
        recovery.get('internal_edge_allocations')!=list(result.allocations) or
        len(allocations)!=len(ledger) or {a['branch'] for a in allocations}!=set(ledger)):
        raise MetricPackingError('owner-pair hinge policy has incomplete original allocation ledger')
    rooted={};levels={tree['root']:0};pending=[tree['root']]
    while pending:
        joint=pending.pop()
        for edge in adjacency[joint]:
            child=other(edge,joint)
            if child in levels:continue
            k=Q(str(edge['length']))*5
            if k.denominator!=1 or k<=0 or k!=edge['grid_length']:
                raise MetricPackingError('owner-pair hinge policy requires exact positive original grid lengths')
            levels[child]=levels[joint]+int(k);rooted[edge['name']]=(joint,child);pending.append(child)
    expected_levels={j:level for j,level in levels.items() if len(adjacency[j])>1}
    if recovery.get('joint_levels')!=expected_levels:
        raise MetricPackingError('owner-pair hinge policy lost original joint levels')
    for allocation in allocations:
        edge=ledger[allocation['branch']];parent,child=rooted[allocation['branch']]
        river=len(adjacency[child])>1
        if (allocation['start']!=edge['start'] or allocation['end']!=edge['end'] or
            allocation['grid_length']!=edge['grid_length'] or allocation['parent_joint']!=parent or
            Q(str(allocation['requested_length']))!=Q(str(edge['length'])) or
            allocation['kind']!=('river' if river else 'flap') or
            (river and allocation.get('child_joint')!=child)):
            raise MetricPackingError('owner-pair hinge policy changed original branch incidence or length')
        for rect in allocation['owned_rectangles']:
            if (len(rect)!=4 or any(type(c) is not int for c in rect) or
                not (0<=rect[0]<rect[2]<=n and 0<=rect[1]<rect[3]<=n)):
                raise MetricPackingError('owner-pair hinge policy requires bounded complete original ownership')
    interfaces=_interfaces(allocations,n)
    if {joint for joint,_,_ in interfaces}!=set(expected_levels):
        raise MetricPackingError('owner-pair hinge policy lacks complete original joint coverage')
    joints={}
    for joint,_,segment in interfaces:joints.setdefault(joint,[]).append(segment)
    joints={joint:tuple(rows) for joint,rows in joints.items()}
    options=recovery['options'];options['preserve_owner_pair_hinges']=True
    options['hinge_source_policy']=OWNER_PAIR_HINGE_POLICY
    segments=_source_segments(allocations,n,joints,require_integral_events=(
        options.get('allow_unit_grid_allocation',False) or options.get('allow_clipped_return_fronts',False)))
    segment_indices={segment:i for i,segment in enumerate(segments)}
    recovery['owner_pair_hinge_sources']=[dict(segment_index=segment_indices[segment],joint=joint,
        branches=list(owners),**_js(segment)) for joint,owners,segment in interfaces]
    recovery['internal_edge_allocations']=allocations
    return MetricRectangularPacking(Packing(segments,n,recovery),tuple(allocations),joints)


def build_internal_edge_packing(tree, *, square_grid_size, require_mixed_terminal_roots=False,
                                max_search_states=DEFAULT_SEARCH_STATES, square_terminal_branches=(),
                                allow_stepped_subtree_allocation=False,
                                prefer_stepped_residual_neighbours=False,
                                allow_stepped_side_placement=False,
                                allow_child_requirement_placement=False,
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
                                internal_allocation_progress_callback=None,
                                allow_internal_allocation_pruning=False,
                                allow_unit_grid_allocation=False,
                                allow_odd_square=False,
                                prefer_minimal_closed_terminals=False,
                                prefer_fewer_closed_terminals=False,
                                prefer_global_mixed_terminal_roots=False,
                                preserve_owner_pair_hinges=False,
                                prefer_bounded_repeated_returns=False,
                                allow_boundary_return_fronts=False,
                                allow_clipped_return_fronts=False,
                                require_reflection_symmetry=False, reflection_axis='vertical',
                                reflection_pairing=None,allow_topology_only_reflection=False,
                                allocation_arrangement=None,semantic_target_bundle=None):
    if type(require_bilateral_axis_slabs) is not bool:
        raise MetricPackingError('bilateral axis slab requirement must be boolean')
    if require_bilateral_axis_slabs and not (allow_stepped_subtree_allocation and allow_child_requirement_placement):
        raise MetricPackingError('bilateral axis slabs require stepped child requirement allocation')
    if require_bilateral_axis_slabs and (allocation_arrangement is not None or require_reflection_symmetry or reflection_pairing is not None):
        raise MetricPackingError('bilateral axis slabs cannot combine with other reflection or arrangement selectors')
    if chain_group_layout_policy not in (None, 'PREFER', 'ONLY'):
        raise MetricPackingError('chain group layout policy must be None, PREFER or ONLY')
    if chain_group_layout_policy is not None and not (allow_stepped_subtree_allocation and allow_recursive_region_requirements):
        raise MetricPackingError('chain group layout policy requires recursive stepped allocation')
    if chain_group_layout_policy is not None and (allocation_arrangement is not None and not (isinstance(allocation_arrangement,dict) and allocation_arrangement.get('mode')=='FREE')):
        raise MetricPackingError('chain group layout policy does not support arrangements')
    if type(prefer_shared_edge_terminal_rows) is not bool:
        raise MetricPackingError('shared-edge row preference must be boolean')
    if prefer_shared_edge_terminal_rows and not (allow_stepped_subtree_allocation and allow_recursive_region_requirements):
        raise MetricPackingError('shared-edge row preference requires recursive stepped allocation')
    if prefer_shared_edge_terminal_rows and (allocation_arrangement is not None and not (isinstance(allocation_arrangement,dict) and allocation_arrangement.get('mode')=='FREE')):
        raise MetricPackingError('shared-edge row preference does not support arrangements')
    if type(prefer_structural_construction_families) is not bool:
        raise MetricPackingError('prefer_structural_construction_families must be boolean')
    if prefer_structural_construction_families:
        if not allow_stepped_subtree_allocation:
            raise MetricPackingError('structural construction preference requires stepped allocation')
        if allocation_arrangement is not None and not (isinstance(allocation_arrangement,dict) and
                                                       allocation_arrangement.get('mode')=='FREE'):
            raise MetricPackingError('UNSUPPORTED_CONTRACT: structural construction preference does not support arrangements')
    arrangement_contract=None
    if allocation_arrangement is not None and not (isinstance(allocation_arrangement,dict) and
                                                   allocation_arrangement.get('mode')=='FREE'):
        if not allow_stepped_subtree_allocation:
            raise MetricPackingError('UNSUPPORTED_CONTRACT: allocation arrangement requires the stepped grammar')
        if require_reflection_symmetry or reflection_pairing is not None or allow_topology_only_reflection:
            raise MetricPackingError('INVALID_REQUEST: arrangement and legacy reflection selectors cannot be combined')
        from .allocation_arrangement import validate_allocation_arrangement
        arrangement_contract=validate_allocation_arrangement(tree,allocation_arrangement,semantic_target_bundle)
        tree=arrangement_contract['packing_tree']
    elif semantic_target_bundle is not None:
        raise MetricPackingError('semantic target bundles use the metric dispatcher unless an arrangement is required')
    if type(allow_stepped_subtree_allocation) is not bool:
        raise MetricPackingError('allow_stepped_subtree_allocation must be boolean')
    if type(prefer_stepped_residual_neighbours) is not bool:
        raise MetricPackingError('prefer_stepped_residual_neighbours must be boolean')
    if type(allow_stepped_side_placement) is not bool:
        raise MetricPackingError('allow_stepped_side_placement must be boolean')
    if type(allow_child_requirement_placement) is not bool:
        raise MetricPackingError('allow_child_requirement_placement must be boolean')
    if type(allow_terminal_rectangle_frontier_pruning) is not bool:
        raise MetricPackingError('allow_terminal_rectangle_frontier_pruning must be boolean')
    if type(allow_reverse_profile_requirements) is not bool:
        raise MetricPackingError('allow_reverse_profile_requirements must be boolean')
    if type(allow_star_partition_requirements) is not bool:
        raise MetricPackingError('allow_star_partition_requirements must be boolean')
    if allow_star_partition_requirements and not allow_stepped_subtree_allocation:
        raise MetricPackingError('star partition requirements require stepped allocation')
    if type(allow_bilateral_chain_requirements) is not bool:
        raise MetricPackingError('allow_bilateral_chain_requirements must be boolean')
    if allow_bilateral_chain_requirements and not (allow_stepped_subtree_allocation and allow_stepped_side_placement):
        raise MetricPackingError('bilateral chain requirements require stepped allocation and side placement')
    if type(allow_path_slab_requirements) is not bool:
        raise MetricPackingError('allow_path_slab_requirements must be boolean')
    if allow_path_slab_requirements and not (allow_stepped_subtree_allocation and allow_child_requirement_placement):
        raise MetricPackingError('path slab requirements require stepped allocation and child requirement placement')
    if type(allow_child_first_rectangle_tiling) is not bool:
        raise MetricPackingError('child-first rectangle tiling must be boolean')
    if allow_child_first_rectangle_tiling and chain_group_layout_policy == 'ONLY':
        raise MetricPackingError('child-first rectangle tiling conflicts with chain-only layout policy')
    if allow_child_first_rectangle_tiling and not allow_recursive_region_requirements:
        raise MetricPackingError('child-first rectangle tiling requires recursive region requirements')
    if type(allow_recursive_region_requirements) is not bool:
        raise MetricPackingError('allow_recursive_region_requirements must be boolean')
    if allow_recursive_region_requirements and not (allow_stepped_subtree_allocation and allow_child_requirement_placement):
        raise MetricPackingError('recursive region requirements require stepped allocation and child requirement placement')
    if type(allow_zero_bend_profile_requirements) is not bool:
        raise MetricPackingError('allow_zero_bend_profile_requirements must be boolean')
    if type(allow_zero_bend_terminal_endpoint_roles) is not bool:
        raise MetricPackingError('allow_zero_bend_terminal_endpoint_roles must be boolean')
    if allow_zero_bend_terminal_endpoint_roles and not (allow_zero_bend_profile_requirements and allow_reverse_profile_requirements):
        raise MetricPackingError('zero bend endpoint roles require zero bend and reverse profile requirements')
    if allow_zero_bend_profile_requirements and not allow_reverse_profile_requirements:
        raise MetricPackingError('zero bend profiles require reverse profile requirements')
    if allow_reverse_profile_requirements and not allow_child_requirement_placement:
        raise MetricPackingError('reverse profiles require child requirement placement')
    if allow_terminal_rectangle_frontier_pruning and not allow_stepped_subtree_allocation:
        raise MetricPackingError('terminal rectangle frontier pruning requires stepped allocation')
    if allow_child_requirement_placement and not allow_stepped_side_placement:
        raise MetricPackingError('child requirements require stepped side placement')
    if allow_stepped_side_placement and not allow_stepped_subtree_allocation:
        raise MetricPackingError('side placement requires stepped allocation')
    if (prefer_stepped_residual_neighbours or internal_allocation_progress_callback is not None) and not allow_stepped_subtree_allocation:
        raise MetricPackingError('residual ordering and progress require stepped allocation')
    if type(allow_odd_square) is not bool:
        raise MetricPackingError("allow_odd_square must be boolean")
    if allow_odd_square and not (allow_stepped_subtree_allocation and allow_unit_grid_allocation):
        raise MetricPackingError("odd squares require stepped unit-grid allocation")
    if allow_stepped_subtree_allocation:
        if (not allow_unit_grid_allocation or not preserve_owner_pair_hinges or require_mixed_terminal_roots or
            square_terminal_branches or require_reflection_symmetry or reflection_pairing is not None or
            allow_topology_only_reflection or prefer_bounded_repeated_returns or prefer_minimal_closed_terminals or
            prefer_fewer_closed_terminals or prefer_global_mixed_terminal_roots or allow_internal_allocation_pruning):
            raise MetricPackingError('UNSUPPORTED_DOMAIN: stepped grammar requires unit-grid/owner-pair mode and no additional selectors')
        from .stepped_allocation import build_stepped_packing
        return build_stepped_packing(tree,square_grid_size=square_grid_size,max_search_states=max_search_states,
            allow_odd_square=allow_odd_square,
            allow_boundary_return_fronts=allow_boundary_return_fronts,
            allow_clipped_return_fronts=allow_clipped_return_fronts,
            prefer_stepped_residual_neighbours=prefer_stepped_residual_neighbours,
            allow_stepped_side_placement=allow_stepped_side_placement,
            allow_child_requirement_placement=allow_child_requirement_placement,
            allow_terminal_rectangle_frontier_pruning=allow_terminal_rectangle_frontier_pruning,
            allow_reverse_profile_requirements=allow_reverse_profile_requirements,
            allow_zero_bend_profile_requirements=allow_zero_bend_profile_requirements,
            allow_zero_bend_terminal_endpoint_roles=allow_zero_bend_terminal_endpoint_roles,
            allow_star_partition_requirements=allow_star_partition_requirements,
            allow_bilateral_chain_requirements=allow_bilateral_chain_requirements,
            allow_path_slab_requirements=allow_path_slab_requirements,
            require_bilateral_axis_slabs=require_bilateral_axis_slabs,
            allow_recursive_region_requirements=allow_recursive_region_requirements,
            allow_child_first_rectangle_tiling=allow_child_first_rectangle_tiling,
            prefer_structural_construction_families=prefer_structural_construction_families,
            prefer_shared_edge_terminal_rows=prefer_shared_edge_terminal_rows,
            chain_group_layout_policy=chain_group_layout_policy,
            progress_callback=internal_allocation_progress_callback,
            allocation_arrangement_contract=arrangement_contract)
    if type(square_grid_size) is not int or square_grid_size<2 or square_grid_size>GRID_CAP or square_grid_size%2:
        raise MetricPackingError('UNSUPPORTED_DOMAIN: fixed square must be even, positive and at most GRID_CAP')
    if type(prefer_bounded_repeated_returns) is not bool:
        raise MetricPackingError('prefer_bounded_repeated_returns must be boolean')
    if prefer_bounded_repeated_returns and not (allow_unit_grid_allocation or allow_clipped_return_fronts):
        raise MetricPackingError('bounded return preference requires the existing inherited-phase domain')
    if type(require_mixed_terminal_roots) is not bool:
        raise MetricPackingError('require_mixed_terminal_roots must be boolean')
    if type(allow_internal_allocation_pruning) is not bool:
        raise MetricPackingError('allow_internal_allocation_pruning must be boolean')
    if type(allow_unit_grid_allocation) is not bool:
        raise MetricPackingError('allow_unit_grid_allocation must be boolean')
    if type(prefer_minimal_closed_terminals) is not bool:
        raise MetricPackingError('prefer_minimal_closed_terminals must be boolean')
    if type(prefer_fewer_closed_terminals) is not bool:
        raise MetricPackingError('prefer_fewer_closed_terminals must be boolean')
    if type(prefer_global_mixed_terminal_roots) is not bool:
        raise MetricPackingError('prefer_global_mixed_terminal_roots must be boolean')
    if prefer_global_mixed_terminal_roots and not require_reflection_symmetry:
        raise MetricPackingError('global mixed-root preference requires internal reflection allocation')
    if type(preserve_owner_pair_hinges) is not bool:
        raise MetricPackingError('preserve_owner_pair_hinges must be boolean')
    if type(allow_boundary_return_fronts) is not bool or type(require_reflection_symmetry) is not bool:
        raise MetricPackingError('front and reflection options must be boolean')
    if type(allow_clipped_return_fronts) is not bool:
        raise MetricPackingError('allow_clipped_return_fronts must be boolean')
    if type(allow_topology_only_reflection) is not bool:
        raise MetricPackingError('allow_topology_only_reflection must be boolean')
    if allow_topology_only_reflection and (not require_reflection_symmetry or reflection_pairing is None):
        raise MetricPackingError('topology-only reflection requires reflection symmetry and explicit full pairing')
    if reflection_axis!='vertical':raise MetricPackingError('only the vertical square reflection is supported')
    if reflection_pairing is not None and not require_reflection_symmetry:
        raise MetricPackingError('reflection pairing requires reflection symmetry')
    if type(max_search_states) is not int or max_search_states<1:
        raise MetricPackingError('finite search state budget must be a positive integer')
    edges,adjacency,other=_parse(tree)
    if allow_unit_grid_allocation or allow_clipped_return_fronts:
        # The inherited phase uses the exact original integer length ledger,
        # not the shared legacy parser's near-lattice rounding allowance.
        for edge in edges:
            exact_grid_length=Q(str(edge['length']))*5
            if exact_grid_length.denominator!=1 or exact_grid_length<=0 or exact_grid_length!=edge['grid_length']:
                raise MetricPackingError('UNSUPPORTED_DOMAIN: unit-grid original length is not an exact positive integer grid value')
    if not isinstance(square_terminal_branches,(tuple,list)) or any(type(name) is not str or not name for name in square_terminal_branches) or len(set(square_terminal_branches))!=len(square_terminal_branches):
        raise MetricPackingError('square terminal requests must be distinct nonempty branch identifiers')
    requested=frozenset(square_terminal_branches)
    terminal_names={e['name'] for e in edges if any(len(adjacency[v])==1 for v in (e['start'],e['end']))}
    if not requested<=terminal_names:
        raise MetricPackingError('UNSUPPORTED_ALLOCATION: square request is not an original terminal branch')
    if not allow_unit_grid_allocation and any(e['grid_length']%2 for e in edges):
        raise MetricPackingError('UNSUPPORTED_DOMAIN: original lengths must be even grid values')
    root=tree['root']
    if len(adjacency[root])<2:raise MetricPackingError('UNSUPPORTED_DOMAIN: new family requires original root to be an internal joint')
    n=square_grid_size;states=0
    stride=1 if allow_unit_grid_allocation else 2
    cell_area=stride*stride
    allocation_context=('unit_grid_v1',n,stride,allow_boundary_return_fronts,
        tuple(sorted(requested)),prefer_minimal_closed_terminals,'tau(t+c+J)') if allow_unit_grid_allocation else None
    if allow_clipped_return_fronts:
        allocation_context=(allocation_context,'clipped_return_v2_real_preferred_when_valid',n,stride,allow_boundary_return_fronts,
            tuple(sorted(requested)),prefer_minimal_closed_terminals,'strict_k<W<2k;v=2k-f;tau(t+c+J)')
    if prefer_fewer_closed_terminals:
        from .closed_terminal_preference import (COUNT_POLICY,choose_fewer_closed_completion,
            count_preference_eligible,count_closed_leaf_records,_count_inc)
        allocation_context=(allocation_context,COUNT_POLICY,n,stride,allow_boundary_return_fronts,
            allow_clipped_return_fronts,tuple(sorted(requested)),prefer_minimal_closed_terminals)
    metered_domain=allow_unit_grid_allocation or allow_clipped_return_fronts or prefer_fewer_closed_terminals
    oriented={};levels={root:0}
    def orient(joint,incoming=None):
        children=[]
        for e in sorted(adjacency[joint],key=lambda e:(e['grid_length'],e['name'])):
            if e is incoming:continue
            endpoint=other(e,joint);child=endpoint if len(adjacency[endpoint])>1 else None
            children.append((e,child))
            if child is not None:levels[child]=levels[joint]+e['grid_length'];orient(child,e)
        oriented[joint]=tuple(children)
    orient(root)
    # The old helper is not reused under a new chart/orbit/preference/unit
    # domain. Optional search work keeps the same charged allowance.
    use_pruning=allow_internal_allocation_pruning and not (allow_boundary_return_fronts or require_reflection_symmetry or prefer_minimal_closed_terminals or metered_domain)
    preference_stats=None
    global_mixed_stats={} if prefer_global_mixed_terminal_roots else None
    count_preference_stats=None
    if prefer_fewer_closed_terminals:
        count_preference_stats={'policy':COUNT_POLICY,
            'phase_priority':('COMPACT_CLOSED then UNRESTRICTED; ascending caps within each phase'
                              if prefer_minimal_closed_terminals else 'UNRESTRICTED only; ascending caps'),
            'eligibility_queries':0,'eligibility_branch_work':0,'cap_entry_work':0,'cap_none_work':0,
            'count_record_work':0,'cap_check_work':0,'cap_rejections':0,'selected_record_copy_work':0,
            'cap_entries':{},'cap_completed_none':{},'cap_selected':{},
            'work_units':'eligibility query/branch; cap entry/completed None; original leaf count visit; tile cap check; selected original record copy',
            'exhaustion_scope':'completed local capped leaf-pocket search only; not global or physical impossibility'}
    if prefer_minimal_closed_terminals:
        from .closed_terminal_preference import POLICY, choose_leaf_completion, closed_minimum_reason
        preference_stats={"policy":POLICY,"phase_entries":{},"phase_completed":{},"phase_exhausted":{},
                          "exhaustion_scope":"complete local leaf-pocket phase only; not physical impossibility"}
    diagnostics = None
    if use_pruning:
        import hashlib
        import json
        from .internal_allocation_pruning import RemainingPaperPruner, IMPOSSIBLE
        diagnostics = {'enabled': True, 'total_work_limit': max_search_states,
            'input_tree_sha256': hashlib.sha256(json.dumps(tree, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
            'square_grid_size': n, 'square_terminal_branches': sorted(requested),
            'require_mixed_terminal_roots': require_mixed_terminal_roots,
            'work_units': 'solve entry; pocket cell creation; tile entry; anchor rectangle descriptor; branch predicate; candidate containment cell; cheap area branch aggregate; helper descriptor/predicate/containment/union/aggregate/key unit; subtree branch preprocessing',
            'old_style_trial_slots_definition': 'potential old branch/rectangle trials before containment; skipped local rejects are included, so this is not the historical states counter',
            'old_style_trial_slots': 0, 'tile_entries': 0, 'child_calls': 0,
            'child_entries': 0, 'last_context': {}}
    orbit_context={}
    def inc(key, count=1):
        if diagnostics is not None:diagnostics[key]=diagnostics.get(key,0)+count
    def context(joint, branch, rect, phase):
        if diagnostics is not None:
            diagnostics['last_context']={'joint':joint,'branch':branch,'rectangle':rect,'phase':phase}
        if allow_boundary_return_fronts or require_reflection_symmetry or prefer_minimal_closed_terminals or metered_domain:
            orbit_context.update(joint=joint,branch=branch,rectangle=rect,phase=phase)
    def spend(count=1):
        nonlocal states
        states+=count
        if diagnostics is not None:diagnostics['charged_work']=states
        if states>max_search_states:
            error=MetricPackingError('UNSUPPORTED_SEARCH_BUDGET: finite rectangle allocation state budget exhausted')
            error.packing_failure_kind = 'work_limit'
            raise error
    floors={}
    if use_pruning:
        def subtree_floor(joint):
            total=0
            for e,child in oriented[joint]:
                context(joint,e['name'],None,'subtree_floor')
                spend();inc('subtree_preprocessing_work')
                total += (2*e['grid_length']//stride)**2 if child is None and e['name'] in requested else e['grid_length']//stride
                if child is not None:total += subtree_floor(child)
            floors[joint]=total
            return total
        # This walk is charged before geometric search under the same cap.
        try:subtree_floor(root)
        except MetricPackingError as exc:
            diagnostics['result']='RESOURCE_UNKNOWN'
            exc.search_diagnostics=diagnostics
            raise
        def predicate(joint,index,rect):
            e,child=oriented[joint][index]
            return local_rectangle_reason(rect,n,e['grid_length'],child is not None,
                e['name'] in requested, floors.get(child,0),allocation_stride=stride)
        pruner=RemainingPaperPruner(n,oriented,requested,predicate,spend,diagnostics)
        diagnostics['helper_policy']={'query_work_limit':pruner.query_limit,
            'total_work_limit':pruner.total_limit,'cache_entries':pruner.cache_limit,
            'cache_key_cells':pruner.cell_limit}
    def residual(joint,pocket,remaining,unfilled,phase,branch=None,rect=None):
        context(joint,branch,rect,phase)
        # Keep these cheap necessary area bounds after the bounded scanner is
        # disabled. Floors sum disjoint OWNED material including descendants;
        # upper bounds apply to direct siblings' full OUTER footprints.
        inc('cheap_residual_calls')
        spend(len(remaining));inc('cheap_area_work',len(remaining))
        area=len(unfilled);lower=0;upper=0
        width,height=pocket[2]-pocket[0],pocket[3]-pocket[1]
        for index in remaining:
            e,child=oriented[joint][index];k=e['grid_length']
            square=child is None and e['name'] in requested
            lower += (2*k//stride)**2 if square else k//stride + floors.get(child,0)
            cap=(2*k//stride)**2 if square else min(width*height,2*k*max(width,height))//cell_area
            upper += area if child is not None else min(area,cap)
        if lower>area:
            inc('cheap_low_area_rejections');return True
        if upper<area:
            inc('cheap_high_area_rejections');return True
        return pruner.check(joint,pocket,remaining,unfilled) == IMPOSSIBLE
    @lru_cache(None)
    def solve(joint,pocket,need_mixed,allocation_phase="SELECT",policy_key=None,closed_cap=None):
        count_eligible=False
        if prefer_fewer_closed_terminals:
            count_preference_stats['last_context']={'joint':joint,'pocket':pocket,'phase':allocation_phase,
                'closed_cap':closed_cap,'closed_used':None}
            count_eligible=count_preference_eligible(joint,root,oriented[joint],spend=spend,
                context=lambda branch,event:context(joint,branch,pocket,event),counters=count_preference_stats)
        if metered_domain and not prefer_minimal_closed_terminals:
            context(joint,None,pocket,'clipped_solve_entry' if allow_clipped_return_fronts else 'unit_solve_entry');spend()
        if prefer_minimal_closed_terminals:
            context(joint,None,pocket,"solve_entry:"+allocation_phase)
            spend()
            if allocation_phase=="SELECT" and joint!=root and (count_eligible if prefer_fewer_closed_terminals else all(child is None for _,child in oriented[joint])):
                return choose_leaf_completion(
                    lambda phase:solve(joint,pocket,need_mixed,phase,allocation_context if metered_domain else POLICY),
                    spend=spend,context=lambda phase:context(joint,None,pocket,"closed_phase:"+phase),
                    counters=preference_stats)
        if prefer_fewer_closed_terminals and count_eligible and closed_cap is None:
            phase=allocation_phase if prefer_minimal_closed_terminals else 'UNRESTRICTED'
            return choose_fewer_closed_completion(
                lambda cap:solve(joint,pocket,need_mixed,phase,allocation_context,cap),
                leaf_count=len(oriented[joint]),want_mixed=need_mixed,phase=phase,n=n,spend=spend,
                context=lambda branch,event:context(joint,branch,pocket,event),counters=count_preference_stats)
        if allow_boundary_return_fronts or allow_clipped_return_fronts:context(joint,None,pocket,'solve_entry')
        if use_pruning:
            inc('child_entries')
            context(joint,None,pocket,'solve_entry')
            spend();inc('solve_entry_work')
            if (pocket[2]-pocket[0])*(pocket[3]-pocket[1])//cell_area < floors[joint]:
                inc('solve_area_floor_rejections');return None
        x0,y0,x1,y1=pocket
        if use_pruning or prefer_minimal_closed_terminals or metered_domain:
            cell_count=(x1-x0)*(y1-y0)//cell_area
            spend(cell_count);inc('pocket_cell_work',cell_count)
        available=frozenset((x,y) for x in range(x0,x1,stride) for y in range(y0,y1,stride))
        branches=oriented[joint]
        def tile(remaining,unfilled,chosen,closed_used=0):
            if closed_cap is not None:
                count_preference_stats['last_context']={'joint':joint,'pocket':pocket,'phase':allocation_phase,
                    'closed_cap':closed_cap,'closed_used':closed_used}
            if allow_boundary_return_fronts or allow_clipped_return_fronts:context(joint,None,pocket,'tile_entry')
            if use_pruning:
                context(joint,None,None,'tile_entry');inc('tile_entries')
            spend()
            if closed_cap is not None:
                context(joint,None,pocket,allocation_phase+':closed_cap:'+str(closed_cap)+':used:'+str(closed_used))
                _count_inc(count_preference_stats,'cap_check_work');spend()
                if closed_used>closed_cap:
                    _count_inc(count_preference_stats,'cap_rejections');return None
            if not remaining:
                if unfilled:return None
                if use_pruning:inc('completed_joint_candidates')
                if need_mixed and not _mixed(chosen,n):
                    inc('final_mixed_rejections');return None
                if not _joint_connected(chosen,joint,pocket,n):
                    inc('final_connectivity_rejections');return None
                if joint==root:
                    try:_interfaces(chosen,n)
                    except MetricPackingError:
                        inc('final_interfaces_rejections');return None
                return tuple(chosen)
            if not unfilled:return None
            if use_pruning and residual(joint,pocket,remaining,unfilled,'tile_residual'):
                return None
            x,y=min(unfilled,key=lambda p:(p[1],p[0]))
            candidates=[]
            for right in range(x+stride,x1+1,stride):
                for bottom in range(y+stride,y1+1,stride):
                    rect=(x,y,right,bottom)
                    if use_pruning or prefer_minimal_closed_terminals or metered_domain:
                        if prefer_minimal_closed_terminals or metered_domain:context(joint,None,rect,'anchor_descriptor:'+allocation_phase)
                        spend();inc('anchor_descriptors')
                        candidates.append((-(right-x)*(bottom-y),bottom-y,right-x,rect,None))
                        continue
                    occupied=frozenset((a,b) for a in range(x,right,stride) for b in range(y,bottom,stride))
                    if occupied<=unfilled:candidates.append((-(right-x)*(bottom-y),bottom-y,right-x,rect,occupied))
            candidates.sort(key=lambda row:row[:4])
            for index in remaining:
                e,child=branches[index];k=e['grid_length']
                for _,_,_,rect,occupied in candidates:
                    if prefer_minimal_closed_terminals or metered_domain:
                        context(joint,e['name'],rect,'local_predicate:'+allocation_phase)
                        spend()
                        reason=local_rectangle_reason(rect,n,k,child is not None,e['name'] in requested,
                            allow_boundary_return_fronts=allow_boundary_return_fronts,allocation_stride=stride,allow_clipped_return_fronts=allow_clipped_return_fronts,spend=spend)
                        if reason is not None:continue
                        if prefer_minimal_closed_terminals and child is None and closed_minimum_reason(rect,n,k,allocation_phase) is not None:continue
                        cells=[];fits=True
                        for a in range(rect[0],rect[2],stride):
                            for b in range(rect[1],rect[3],stride):
                                spend()
                                if (a,b) not in unfilled:
                                    fits=False;break
                                cells.append((a,b))
                            if not fits:break
                        if not fits:continue
                        occupied=frozenset(cells)
                    elif use_pruning:
                        context(joint,e['name'],rect,'local_predicate')
                        spend();inc('old_style_trial_slots');inc('local_predicates')
                        reason=predicate(joint,index,rect)
                        if reason is not None:
                            inc('local_reject_'+reason);continue
                        cells=[];fits=True
                        for a in range(rect[0],rect[2],stride):
                            for b in range(rect[1],rect[3],stride):
                                spend();inc('anchor_occupancy_work')
                                if (a,b) not in unfilled:
                                    fits=False;break
                                cells.append((a,b))
                            if not fits:break
                        if not fits:
                            inc('anchor_occupancy_rejections');continue
                        occupied=frozenset(cells)
                        next_remaining=tuple(i for i in remaining if i!=index)
                        rest=unfilled-occupied
                        if residual(joint,pocket,next_remaining,rest,'before_child_residual',e['name'],rect):
                            inc('before_child_residual_rejections');continue
                        context(joint,e['name'],rect,'branch_construction')
                    else:
                        if allow_boundary_return_fronts or allow_clipped_return_fronts:context(joint,e['name'],rect,'local_predicate')
                        spend()
                    record=owner_record(e,joint,rect,child)
                    if child is None:
                        # Restrict the original leaf's finite material domain,
                        # before selecting a completion; never patch its result.
                        if not (use_pruning or prefer_minimal_closed_terminals or metered_domain):
                            if e['name'] in requested and (rect[2]-rect[0]!=2*k or rect[3]-rect[1]!=2*k):continue
                            if local_rectangle_reason(rect,n,k,False,e['name'] in requested,
                                    allow_boundary_return_fronts=allow_boundary_return_fronts,allow_clipped_return_fronts=allow_clipped_return_fronts) is not None:continue
                        record['owned_rectangles']=[rect]
                        if allow_boundary_return_fronts or allow_clipped_return_fronts:
                            from .internal_boundary_fronts import leaf_charts
                            alternatives=[(dict(record,**chart),) for chart in leaf_charts(rect,n,k,allow_boundary_return_fronts,allow_clipped_return_fronts=allow_clipped_return_fronts,spend=spend)]
                        else:alternatives=[(record,)]
                    else:
                        inner=_inner(rect,n,k)
                        if not (use_pruning or prefer_minimal_closed_terminals or metered_domain) and (inner[0]>=inner[2] or inner[1]>=inner[3]):continue
                        collar=_collar(rect,inner)
                        if not (use_pruning or prefer_minimal_closed_terminals or metered_domain) and not _connected_rectangles(collar):continue
                        record.update(child_joint=child,inner_rect=inner,owned_rectangles=collar)
                        alternatives=[]
                        # A needed descendant mixed joint is tried before an
                        # unconstrained child; no branch dimensions are copied.
                        for need in ((True,False) if need_mixed else (False,)):
                            if allow_boundary_return_fronts or allow_clipped_return_fronts:context(joint,e['name'],rect,'child_call')
                            if use_pruning:
                                context(joint,e['name'],rect,'child_call');inc('child_calls')
                            sub=(solve(child,inner,need,"SELECT",allocation_context) if metered_domain else
                                 solve(child,inner,need,"SELECT",POLICY) if prefer_minimal_closed_terminals else
                                 solve(child,inner,need))
                            if sub is not None:
                                option=(record,)+sub
                                if option not in alternatives:alternatives.append(option)
                    for option in alternatives:
                        if closed_cap is not None:
                            added=count_closed_leaf_records(option,n,spend=spend,
                                context=lambda branch,event:context(joint,branch,pocket,event+':'+allocation_phase+':cap:'+str(closed_cap)),
                                counters=count_preference_stats)
                            result=tile(tuple(i for i in remaining if i!=index),unfilled-occupied,chosen+list(option),closed_used+added)
                        else:
                            result=tile(tuple(i for i in remaining if i!=index),unfilled-occupied,chosen+list(option))
                        if result is not None:return result
            return None
        return tile(tuple(range(len(branches))),available,[])
    reflection=None;orbit_cache_hits=0
    leaf_pruning_stats=None
    if allow_internal_allocation_pruning and require_reflection_symmetry:
        leaf_pruning_stats={'enabled':True,'policy':'leaf_mixed_and_completed_label_equivalence_v1',
            'scope_queries':0,'scope_branch_work':0,'mixed_guard_calls':0,'mixed_guard_branch_work':0,
            'mixed_guard_decision_work':0,'mixed_guard_rejections':{},'mixed_guard_unknown':0,
            'mixed_guard_not_applicable':0,'label_key_work':0,'label_duplicates_skipped':0,
            'label_representatives_started':0,'label_representatives_completed_none':0,
            'label_representatives_succeeded':0,'label_failure_key_write_work':0,
            'work_units':'scope query/branch; mixed guard call/branch/decision; label key/write; all through shared spend',
            'negative_scope':'only proved mixed absence or completed interchangeable-label representative None',
            'unproved_queries':'UNKNOWN_FALLBACK; all old geometry and final checks retained'}
    try:
        if require_reflection_symmetry:
            from .internal_reflection_allocation import source_reflection, solve_reflection_allocations
            reflection=source_reflection(tree,oriented,pairing=reflection_pairing,spend=spend,context=context,
                allow_topology_only_reflection=allow_topology_only_reflection)
            # A square request itself must be an original reflection orbit.
            if {reflection['edges'][name] for name in requested}!=set(requested):
                raise MetricPackingError('square requests are not reflection invariant')
            def new_local_reason(rect,n,k,river,square):
                return local_rectangle_reason(rect,n,k,river,square,
                    allow_boundary_return_fronts=allow_boundary_return_fronts,allocation_stride=stride,allow_clipped_return_fronts=allow_clipped_return_fronts,spend=spend)
            allocations,orbit_cache_hits=solve_reflection_allocations(root=root,n=n,oriented=oriented,
                requested=requested,need_mixed=require_mixed_terminal_roots,fronts=allow_boundary_return_fronts,
                reflection=reflection,spend=spend,inner=_inner,collar=_collar,connected=_connected_rectangles,
                mixed=_mixed,joint_connected=_joint_connected,interfaces=_interfaces,local_reason=new_local_reason,
                context=context,prefer_minimal_closed_terminals=prefer_minimal_closed_terminals,
                prefer_fewer_closed_terminals=prefer_fewer_closed_terminals,count_preference_stats=count_preference_stats,
                prefer_global_mixed_terminal_roots=prefer_global_mixed_terminal_roots,global_mixed_stats=global_mixed_stats,
                preference_stats=preference_stats,allow_unit_grid_allocation=allow_unit_grid_allocation,
                allow_clipped_return_fronts=allow_clipped_return_fronts,
                allow_internal_allocation_pruning=allow_internal_allocation_pruning,
                leaf_pruning_stats=leaf_pruning_stats)
        else:
            allocations=(solve(root,(0,0,n,n),require_mixed_terminal_roots,'SELECT',allocation_context) if metered_domain else
                         solve(root,(0,0,n,n),require_mixed_terminal_roots,'SELECT',POLICY) if prefer_minimal_closed_terminals else
                         solve(root,(0,0,n,n),require_mixed_terminal_roots))
        if allocations is None:
            domain='unit-grid' if allow_unit_grid_allocation else 'even-grid'
            error=MetricPackingError('UNSUPPORTED_ALLOCATION: finite '+domain+' whole-pocket domain exhausted')
            error.packing_failure_kind = 'no_layout'
            raise error
    except MetricPackingError as exc:
        if diagnostics is not None:
            diagnostics['result']='RESOURCE_UNKNOWN' if str(exc).startswith('UNSUPPORTED_SEARCH_BUDGET') else 'FIRST_CHILD_SEARCH_EXHAUSTED'
            diagnostics['child_cache_hits']=solve.cache_info().hits
            exc.search_diagnostics=diagnostics
        elif allow_boundary_return_fronts or require_reflection_symmetry or prefer_minimal_closed_terminals or metered_domain:
            exc.search_diagnostics={'charged_work':states,'total_work_limit':max_search_states,
                'result':'RESOURCE_UNKNOWN' if str(exc).startswith('UNSUPPORTED_SEARCH_BUDGET') else 'UNSUPPORTED_CONSTRUCTION',
                'allow_boundary_return_fronts':allow_boundary_return_fronts,
                'require_reflection_symmetry':require_reflection_symmetry,
                'last_context':dict(orbit_context),
                'prefer_minimal_closed_terminals':prefer_minimal_closed_terminals,
                'closed_terminal_preference':preference_stats,
                'legacy_helper_status':'UNKNOWN_FALLBACK',
                'work_units':'source signature/matching/bind; rectangle descriptor and predicate; pocket/footprint cell; recursion entry; remaining branch bound; mirrored original record'}
            if allow_unit_grid_allocation:
                exc.search_diagnostics.update(allow_unit_grid_allocation=True,allocation_stride=stride,cell_area=cell_area,
                    transverse_phase_rule=dict(UNIT_PHASE_RULE))
        if allow_clipped_return_fronts:
            exc.search_diagnostics.update(allow_clipped_return_fronts=True,allocation_context=allocation_context,
                transverse_phase_rule=dict(UNIT_PHASE_RULE))
        if allow_topology_only_reflection:
            exc.search_diagnostics.update(allow_topology_only_reflection=True,
                reflection_pairing=dict(reflection_pairing) if isinstance(reflection_pairing,dict) else None,
                work_units='explicit edge request; exact source/grid weight; original rooted incidence and vertex binding; final involution check; rectangle, cell, phase, recursion and mirror work')
        if leaf_pruning_stats is not None:
            leaf_pruning_stats['charged_total_work']=states
            leaf_pruning_stats['charged_rule_work']=sum(leaf_pruning_stats[key] for key in (
                'scope_queries','scope_branch_work','mixed_guard_calls','mixed_guard_branch_work',
                'mixed_guard_decision_work','label_key_work','label_failure_key_write_work'))
            exc.search_diagnostics['leaf_pruning']=leaf_pruning_stats
        if global_mixed_stats is not None:
            global_mixed_stats['charged_total_work']=states
            exc.search_diagnostics['global_mixed_selection']=global_mixed_stats
        if count_preference_stats is not None:
            count_preference_stats['charged_total_work']=states
            count_preference_stats['charged_rule_work']=sum(count_preference_stats[key] for key in (
                'eligibility_queries','eligibility_branch_work','cap_entry_work','cap_none_work',
                'count_record_work','cap_check_work','selected_record_copy_work'))
            exc.search_diagnostics['closed_terminal_count_preference']=count_preference_stats
        raise
    allocations=[dict(a) for a in allocations]
    interfaces=_interfaces(allocations,n)
    expected={j for j in adjacency if len(adjacency[j])>1}
    if {j for j,_,_ in interfaces}!=expected:raise MetricPackingError('complete original joint identity coverage failed')
    for a in allocations:
        roots=[];free=[]
        for attached,p,q,_ in _sides(a['outer_rect'],n):
            row={'p1':_point(p),'p2':_point(q)}
            if attached:roots.append(dict(row,joint=a['parent_joint']))
            else:free.append(row)
        if a['kind']=='river':
            for attached,p,q,_ in _sides(a['inner_rect'],n):
                if attached:roots.append({'p1':_point(p),'p2':_point(q),'joint':a['child_joint']})
            # Only the portions of the outer free side owned by this collar
            # belong to the river; derive these complete intervals from cells.
            free=[]
            for rect in a['owned_rectangles']:
                for attached,p,q,_ in _sides(rect,n):
                    if not attached:free.append({'p1':_point(p),'p2':_point(q)})
        a.update(root_sides=roots,free_sides=free)
    joints=_maximal_joint_hinges(interfaces)
    segments=_source_segments(allocations,n,joints,require_integral_events=metered_domain)
    for a in allocations:
        if a.get('front_mode')!='PAIRED_ONE_B':continue
        x0,y0,x1,y1=map(Q,a['outer_rect'])
        side=a['selected_boundary_front']['side']
        support=(_segment(((x0+x1)/2,y0),((x0+x1)/2,y1),'support')
                 if side in ('left','right') else
                 _segment((x0,(y0+y1)/2),(x1,(y0+y1)/2),'support'))
        a['midpoint_seam']=_js(support)
        # This is the old paired-chart support declaration, not a new source
        # role. Natural min-front ridges and transverse tau pleats must cover
        # its entire interval; construct_internal_edge_pleats checks the result.
    recovery={'method':UNIT_METHOD if allow_unit_grid_allocation else METHOD,'construction_family':FAMILY,'source_tree':tree,
              'construction_root':root,'source_to_grid_scale':'5',
              'joint_levels':levels,'internal_edge_allocations':allocations,
              'options':{'require_mixed_terminal_roots':require_mixed_terminal_roots,
                         'square_grid_size':n,'max_search_states':max_search_states},
              'search':{'states_visited':states,'domain':'all even-coordinate rectangular tilings within each complete pocket; positive even original edge lengths; original internal root',
                        'ordering':'remaining branches by (grid_length,name); first empty (y,x); rectangles by descending area then height,width; recursive mixed child before unrestricted child',
                        'domain_exhaustion_is_physical_impossibility':False},
              'physical_validity':'UNKNOWN','mv_assignments':0,'layer_searches':0,'simulations':0}
    # Keep the empty-request construction and diagnostics byte-for-byte stable.
    if requested:recovery['options']['square_terminal_branches']=sorted(requested)
    if allow_unit_grid_allocation:
        recovery['options']['allow_unit_grid_allocation']=True
        recovery['transverse_phase_rule']=dict(UNIT_PHASE_RULE)
        recovery['search']['domain']='all integer-coordinate rectangular tilings within each complete pocket; positive integer original edge lengths; original internal root'
        recovery['search']['allocation_stride']=stride
        recovery['search']['cell_area']=cell_area
        recovery['search']['unit_grid_budget_contract']='solve/tile entry; rectangle descriptor/predicate; visited unit cell; residual, phase and mirror work share the original total allowance'
    if prefer_minimal_closed_terminals:
        recovery['options']['prefer_minimal_closed_terminals']=True
        recovery['options']['closed_terminal_preference_policy']=POLICY
        # Includes phase entries, both local walks and selected-record copies.
        preference_stats['charged_total_work']=states
        recovery['search']['closed_terminal_preference']=preference_stats
    if prefer_fewer_closed_terminals:
        recovery['options']['prefer_fewer_closed_terminals']=True
        recovery['options']['closed_terminal_count_policy']=COUNT_POLICY
        count_preference_stats['charged_total_work']=states
        count_preference_stats['charged_rule_work']=sum(count_preference_stats[key] for key in (
            'eligibility_queries','eligibility_branch_work','cap_entry_work','cap_none_work',
            'count_record_work','cap_check_work','selected_record_copy_work'))
        recovery['search']['closed_terminal_count_preference']=count_preference_stats
    if prefer_global_mixed_terminal_roots:
        recovery['options']['prefer_global_mixed_terminal_roots']=True
        global_mixed_stats['charged_total_work']=states
        recovery['search']['global_mixed_selection']=global_mixed_stats
    if allow_boundary_return_fronts:
        recovery['options']['allow_boundary_return_fronts']=True
        recovery['options']['front_selection_policy']='eligible span-2k PAIRED_ONE_B before REAL_ROOT; left,right,bottom,top'
    if allow_clipped_return_fronts:
        recovery['options']['allow_clipped_return_fronts']=True
        recovery['options']['front_selection_policy']='when REAL_ROOT valid: enabled span-2k PAIRED_ONE_B, REAL_ROOT, strict CLIPPED_ONE_B_RETURN; otherwise strict CLIPPED_ONE_B_RETURN before enabled span-2k PAIRED_ONE_B; left,right,bottom,top'
        recovery['transverse_phase_rule']=dict(UNIT_PHASE_RULE)
        recovery['search']['clipped_return_domain']='one actual B opposite a full real root; v=2k-f; strict k<W<2k; tangent real fronts admit depth k'
        recovery['search']['allocation_context']=allocation_context
        recovery['search']['clipped_return_budget_contract']='solve/tile entry; rectangle descriptor/predicate; visited allocation cell; chart generation; phase and mirror work share the original total allowance'
    if reflection is not None:
        recovery['reflection']=reflection
        recovery['options']['require_reflection_symmetry']=True
        recovery['options']['reflection_axis']=reflection_axis
        if reflection_pairing is not None:recovery['options']['reflection_pairing']=dict(reflection_pairing)
        if allow_topology_only_reflection:
            recovery['options']['allow_topology_only_reflection']=True
        recovery['search']['ordering']='coupled reflection branch orbits before child recursion; first empty (y,x); descending rectangle area; representative complete child reflected once'
        recovery['search']['orbit_cache_hits']=orbit_cache_hits
        recovery['search']['work_units']='source signature/matching/bind; rectangle descriptor and predicate; pocket/footprint cell; recursion entry; remaining branch bound; mirrored original record'
        if allow_topology_only_reflection:
            recovery['search']['work_units']='explicit edge request; exact source/grid weight; original rooted incidence and vertex binding; final involution check; rectangle descriptor and predicate; pocket/footprint cell; recursion entry; remaining branch bound; phase and mirrored original record'
    if allow_internal_allocation_pruning and not use_pruning:
        recovery['options']['allow_internal_allocation_pruning']=True
        recovery['search']['pruning']={'enabled':False,'status':'UNKNOWN_FALLBACK',
            'reason':('old REAL_ROOT independent-branch helper not proved for optional chart/orbit/preference domain'
                      if prefer_minimal_closed_terminals else
                      'old REAL_ROOT independent-branch helper not proved for optional chart/orbit domain'),
            'all_additional_orbit_work_charged':True}
        if allow_unit_grid_allocation:
            recovery['search']['pruning']['reason']='old remaining-paper helper not proved for unit-coordinate domain'
        if allow_clipped_return_fronts:
            recovery['search']['pruning']['reason']='old remaining-paper helper not proved for clipped-return front domain'
        if prefer_fewer_closed_terminals:
            recovery['search']['pruning']['reason']='old remaining-paper helper not proved for closed-count preference domain'
    if leaf_pruning_stats is not None:
        leaf_pruning_stats['charged_total_work']=states
        leaf_pruning_stats['charged_rule_work']=sum(leaf_pruning_stats[key] for key in (
            'scope_queries','scope_branch_work','mixed_guard_calls','mixed_guard_branch_work',
            'mixed_guard_decision_work','label_key_work','label_failure_key_write_work'))
        recovery['search']['leaf_pruning']=leaf_pruning_stats
    if diagnostics is not None:
        diagnostics['result']='COMPLETE_ALLOCATION'
        diagnostics['child_cache_hits']=solve.cache_info().hits
        recovery['options']['allow_internal_allocation_pruning']=True
        recovery['search']['pruning']=diagnostics
    result=apply_owner_pair_hinge_policy(
        MetricRectangularPacking(Packing(segments,n,recovery),tuple(allocations),joints),
        preserve_owner_pair_hinges=preserve_owner_pair_hinges)
    if prefer_bounded_repeated_returns:
        from .recursive_return_selection import prefer_bounded_returns
        result=prefer_bounded_returns(result)
    return result


def _allocation_at(allocations,p):
    found=[a for a in allocations if any(r[0]<p[0]<r[2] and r[1]<p[1]<r[3] for r in a['owned_rectangles'])]
    if len(found)!=1:
        # An arbitrary decomposition of a collar can cross the centroid without
        # being a CP support. Resolve membership in the full collar instead.
        found=[a for a in allocations if a['outer_rect'][0]<p[0]<a['outer_rect'][2]
               and a['outer_rect'][1]<p[1]<a['outer_rect'][3]
               and (a['kind']=='flap' or not (a['inner_rect'][0]<p[0]<a['inner_rect'][2]
                    and a['inner_rect'][1]<p[1]<a['inner_rect'][3]))]
    if len(found)!=1:raise RegionalPleatError('map','actual face has ambiguous material owner')
    return found[0]


def _map_face(poly,a,n,levels,allow_unit_grid_allocation=False,allow_clipped_return_fronts=False):
    p=tuple(sum(q[i] for q in poly)/len(poly) for i in (0,1))
    forms=_forms(a,n);minimum=min(_value(f,p) for f in forms)
    selected=[f for f in forms if _value(f,p)==minimum]
    if len(selected)!=1:raise RegionalPleatError('map','actual face centroid lies on unresolved front tie')
    f=selected[0]
    if any(_value(f,q)>_value(g,q) for q in poly for g in forms):
        raise RegionalPleatError('map','ordinary CP face crosses a required minimum-front sector')
    transverse=1 if f[0] else 0
    value=p[transverse];band=value.numerator//value.denominator
    if any(not Q(band)<=q[transverse]<=Q(band+1) for q in poly):
        raise RegionalPleatError('map','ordinary CP face crosses a required transverse tau bend')
    phase=0
    if allow_unit_grid_allocation or allow_clipped_return_fronts:
        # c+J is inherited through each full collar: (c-k)+(J+k)=c+J.
        # It is not a free child/region phase; all old even inputs use phase0.
        inherited=f[2]+Q(levels[a['parent_joint']])
        if inherited.denominator!=1:
            raise RegionalPleatError('map','unit-grid transverse phase is not an original integer level/front sum')
        phase=int(inherited)%2
    slope=1 if (band+phase)%2==0 else -1
    offset=-band if slope==1 else band+1
    matrix=[[int(f[0]),int(f[1])],[0,0]];matrix[1][transverse]=slope
    translation=[Q(levels[a['parent_joint']])+f[2],Q(offset)]
    row={'branch':a['branch'],'matrix':matrix,'translation':_point(translation)}
    if allow_unit_grid_allocation or allow_clipped_return_fronts:
        row.update(transverse_phase_mod2=phase,transverse_phase_source='front_constant_plus_original_joint_level')
    return row


def _mapped(row,p):
    return tuple(sum(Q(row['matrix'][i][j])*p[j] for j in (0,1))+Q(row['translation'][i]) for i in (0,1))



def construct_internal_edge_pleats(packing):
    if packing.recovery.get('construction_family')!=FAMILY:raise RegionalPleatError('input','wrong internal-edge family')
    if packing.recovery.get('chart_version')=='stepped_complete_contour_v1':
        from .stepped_allocation import construct_stepped_pleats
        return construct_stepped_pleats(packing)
    if packing.recovery.get('chart_version')=='bounded_repeated_return_v1':
        from .repeated_returns import _construction, _with_cp
        built,ledger=_construction(packing,packing.recovery['bounded_return_ancestry'])
        built=_with_cp(packing,built)
        built.diagnostics['repeated_return_ledger']=ledger
        return built
    seeds=[]
    for a in packing.recovery['internal_edge_allocations']:
        mode=a.get('front_mode')
        if mode not in ('PAIRED_ONE_B','CLIPPED_ONE_B_RETURN'):continue
        # A clipped return dominates only part of actual B. Near tangent real
        # roots the real front controls the axis; the exterior zero is no seed.
        row=a['active_boundary_axis_seed'] if mode=='CLIPPED_ONE_B_RETURN' else a['selected_boundary_front']
        seeds.append(_segment(row['p1'],row['p2'],'boundary'))
    seeds=tuple(seeds)
    built=construct_regional_pleats(packing,boundary_axis_seeds=seeds)
    if built.diagnostics['no_axis_face_ids'] or built.diagnostics['mixed_hinge_face_ids']:
        raise RegionalPleatError('axes','map family has unresolved or mixed actual regional axes')
    for allocation in packing.recovery['internal_edge_allocations']:
        mode=allocation.get('front_mode')
        if mode not in ('PAIRED_ONE_B','CLIPPED_ONE_B_RETURN'):continue
        row=allocation['return_tie_seam'] if mode=='CLIPPED_ONE_B_RETURN' else allocation['midpoint_seam']
        p,q=tuple(map(Q,row['p1'])),tuple(map(Q,row['p2']))
        axis=0 if p[1]==q[1] else 1;lo,hi=sorted((p[axis],q[axis]));parts=[]
        for source in built.structural_segments+built.pleats:
            if source.p1[1-axis]==source.p2[1-axis]==p[1-axis]:
                a,b=sorted((source.p1[axis],source.p2[axis]))
                if max(a,lo)<min(b,hi):parts.append((max(a,lo),min(b,hi)))
        cursor=lo
        for a,b in sorted(parts):
            if a>cursor:break
            cursor=max(cursor,b)
        if cursor<hi:
            description='clipped f=k support' if mode=='CLIPPED_ONE_B_RETURN' else 'paired midpoint'
            raise RegionalPleatError('map',description+' lacks complete natural ridge/tau support')
    # Geometry-only reuse of the unchanged source atomizer. The independent
    # saved-artifact reader constructs the retained source menus exactly once.
    from .regional_assignment import SourceRecord, _atomize
    from .regional_pleats import _arrangement
    from types import SimpleNamespace
    sources=tuple(SourceRecord(f'S{i:04d}',s) for i,s in enumerate(packing.segments)) + tuple(
        SourceRecord(f'P{i:04d}',s) for i,s in enumerate(built.pleats))
    atoms=_atomize(sources,packing.grid_size)
    vertices=tuple(sorted({p for a in atoms for p in (a.p1,a.p2)}))
    unit_grid=packing.recovery['options'].get('allow_unit_grid_allocation',False)
    clipped=packing.recovery['options'].get('allow_clipped_return_fronts',False)
    if (unit_grid or clipped) and any(c.denominator!=1 for p in vertices for c in p):
        raise RegionalPleatError('geometry','unit-grid atomization produced a nonintegral event')
    indices={p:i for i,p in enumerate(vertices)}
    polygons,half_faces,_=_arrangement(tuple(Segment(a.p1,a.p2,a.role) for a in atoms),packing.grid_size)
    faces=tuple(tuple(indices[p] for p in poly) for poly in polygons)
    edge_faces=tuple(tuple(half_faces[h] for h in ((a.p1,a.p2),(a.p2,a.p1)) if h in half_faces) for a in atoms)
    model=SimpleNamespace(atoms=atoms,vertices=vertices,faces=faces,edge_faces=edge_faces)
    allocations=packing.recovery['internal_edge_allocations'];n=packing.grid_size
    maps=[]
    for face in model.faces:
        poly=[model.vertices[v] for v in face]
        center=tuple(sum(q[i] for q in poly)/len(poly) for i in (0,1))
        a=_allocation_at(allocations,center)
        maps.append(_map_face(poly,a,n,packing.recovery['joint_levels'],allow_unit_grid_allocation=unit_grid,
            allow_clipped_return_fronts=clipped))
    activity=[]
    for atom,incident in zip(model.atoms,model.edge_faces):
        if atom.role=='boundary':activity.append(None);continue
        if len(incident)!=2:raise RegionalPleatError('map','nonboundary edge lacks two complete material sides')
        left,right=(maps[i] for i in incident)
        if any(_mapped(left,p)!=_mapped(right,p) for p in (atom.p1,atom.p2)):
            raise RegionalPleatError('map','unaveraged endpoint occurrences disagree')
        activity.append(left['matrix']!=right['matrix'] or left['translation']!=right['translation'])
    edge_joints=[]
    lookup={a['branch']:{a['start'],a['end']} for a in allocations}
    for faces in model.edge_faces:
        owners={maps[f]['branch'] for f in faces}
        edge_joints.append(sorted(set.intersection(*(lookup[o] for o in owners))) if len(owners)==2 else [])
    cp={'vertices_exact':[_point(p) for p in model.vertices],
        'faces_vertices':[list(f) for f in model.faces],'face_maps':maps,
        'edges_vertices':[[model.vertices.index(a.p1),model.vertices.index(a.p2)] for a in model.atoms],
        'edges_roles':['B' if value is None else 'U' if value else 'F' for value in activity],
        'edges_source_joints':edge_joints,'edges_source_roles':[a.role for a in model.atoms],
        'source_menu_compatibility':{'status':'PENDING_INDEPENDENT_CHECK','assignment_search':False},
        'allow_joint_strip_rule':True,'physical_validity':'UNKNOWN','mv_assignment':None}
    diagnostics=dict(built.diagnostics,map_derived_cp=cp)
    return replace(built,diagnostics=diagnostics)


def internal_edge_artifact(result,construction):
    p=result.packing;r=p.recovery
    if r.get('construction_family')!=FAMILY:raise MetricPackingError('wrong internal edge artifact family')
    artifact={'schema':'p57.internal_edge_allocation.v1','method':r.get('method',METHOD),'grid_size':p.grid_size,
            'source_tree':r['source_tree'],'source_to_grid_scale':r['source_to_grid_scale'],
            'construction_root':r['construction_root'],'options':r['options'],'search':r['search'],
            'allocations':list(result.allocations),
            'joints':[{'joint':j,'level':r['joint_levels'][j],'segments':[_js(s) for s in segs]}
                      for j,segs in sorted(result.joint_hinges.items())],
            'packing_segments':[_js(s) for s in p.segments],
            'construction':construction.to_dict(),
            'cp':construction.diagnostics['map_derived_cp'],
            'assignments':0,'solver_calls':0,'simulations':0,'physical_validity':'UNKNOWN'}
    if r.get('chart_version')=='bounded_repeated_return_v1':
        artifact['chart_version']=r['chart_version']
        artifact['repeated_return_ledger']=construction.diagnostics['repeated_return_ledger']
    if r.get('chart_version')=='stepped_complete_contour_v1':
        artifact['chart_version']=r['chart_version']
        artifact['complete_contour_source_ledger']=deepcopy(r['stepped_source_ledger'])
    if 'reflection' in r:artifact['reflection']=r['reflection']
    for key in ('allocation_arrangement','allocation_arrangement_frames','allocation_arrangement_axis_spans'):
        if key in r:artifact[key]=deepcopy(r[key])
    if 'semantic_target_context' in r:
        artifact['semantic_target_context']=deepcopy(r['semantic_target_context'])
    if r.get('options',{}).get('preserve_owner_pair_hinges'):
        artifact['owner_pair_hinge_sources']=deepcopy(r['owner_pair_hinge_sources'])
    if r.get('chart_version') or r.get('options',{}).get('allow_unit_grid_allocation') or r.get('options',{}).get('allow_clipped_return_fronts'):
        artifact['transverse_phase_rule']=dict(r['transverse_phase_rule'])
    return artifact


def build_internal_edge_allocation(tree, *, square_grid_size, require_mixed_terminal_roots=False,
                                   max_search_states=DEFAULT_SEARCH_STATES, square_terminal_branches=(),
                                   allow_stepped_subtree_allocation=False,
                                   allow_internal_allocation_pruning=False,allow_boundary_return_fronts=False,
                                   allow_unit_grid_allocation=False,
                                   allow_clipped_return_fronts=False,
                                   prefer_minimal_closed_terminals=False,
                                   prefer_fewer_closed_terminals=False,
                                   prefer_global_mixed_terminal_roots=False,
                                   preserve_owner_pair_hinges=False,
                                   prefer_bounded_repeated_returns=False,
                                   require_reflection_symmetry=False,reflection_axis='vertical',reflection_pairing=None,
                                   allow_topology_only_reflection=False,
                                   allocation_arrangement=None,semantic_target_bundle=None):
    result=build_internal_edge_packing(tree,square_grid_size=square_grid_size,
        require_mixed_terminal_roots=require_mixed_terminal_roots,max_search_states=max_search_states,
        square_terminal_branches=square_terminal_branches,
        allow_stepped_subtree_allocation=allow_stepped_subtree_allocation,
        allow_internal_allocation_pruning=allow_internal_allocation_pruning,
        allow_unit_grid_allocation=allow_unit_grid_allocation,
        prefer_minimal_closed_terminals=prefer_minimal_closed_terminals,
        prefer_fewer_closed_terminals=prefer_fewer_closed_terminals,
        prefer_global_mixed_terminal_roots=prefer_global_mixed_terminal_roots,
        preserve_owner_pair_hinges=preserve_owner_pair_hinges,
        prefer_bounded_repeated_returns=prefer_bounded_repeated_returns,
        allow_boundary_return_fronts=allow_boundary_return_fronts,
        allow_clipped_return_fronts=allow_clipped_return_fronts,
        require_reflection_symmetry=require_reflection_symmetry,
        allocation_arrangement=allocation_arrangement,semantic_target_bundle=semantic_target_bundle,
        allow_topology_only_reflection=allow_topology_only_reflection,
        reflection_axis=reflection_axis,reflection_pairing=reflection_pairing)
    return internal_edge_artifact(result,construct_internal_edge_pleats(result.packing))

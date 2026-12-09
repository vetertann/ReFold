"""Optional PROXY coupled rectangle orbits for a verified source reflection.

Paired children are solved once and their complete original-ID subtree is
reflected. Fixed children inherit the same obligation before recursion.
"""
from fractions import Fraction as Q
from functools import lru_cache
import math

from .metric_rectangular_packing import MetricPackingError
from .internal_boundary_fronts import leaf_charts

TOPOLOGY_SOURCE_RULE = 'explicit rooted length-preserving topology involution; paper symmetry only'


def _topology_source_reflection(tree,oriented,*,pairing,spend,context):
    """Validate a declared paper involution without manufacturing directions."""
    raw={edge['name']:edge for edge in tree['children']}
    spend(len(raw))
    if (len(raw)!=len(tree['children']) or not isinstance(pairing,dict)
            or set(pairing)!=set(raw) or any(type(value) is not str for value in pairing.values())
            or set(pairing.values())!=set(raw)
            or any(pairing.get(pairing[name])!=name for name in raw)):
        raise MetricPackingError('UNSUPPORTED_REFLECTION: topology pairing must be a complete edge involution')
    parsed={edge['name']:edge for rows in oriented.values() for edge,_ in rows}
    if set(parsed)!=set(raw):
        raise MetricPackingError('UNSUPPORTED_REFLECTION: topology source edge coverage differs')
    incident={};weights={}
    for name,edge in raw.items():
        context(tree['root'],name,None,'topology_source_weight')
        spend()
        value=edge['length']
        try:
            if isinstance(value,bool) or not isinstance(value,(int,float)):raise ValueError()
            length=Q(str(value));grid=length*5
        except (ValueError,TypeError,ZeroDivisionError):
            raise MetricPackingError('UNSUPPORTED_REFLECTION: topology source length must be exact and positive')
        if length<=0 or grid.denominator!=1 or grid!=parsed[name]['grid_length']:
            raise MetricPackingError('UNSUPPORTED_REFLECTION: topology source length must be an exact positive grid value')
        weights[name]=(length,int(grid))
        for vertex in (edge['start'],edge['end']):incident.setdefault(vertex,[]).append(name)
    root=tree['root']
    if root not in incident:
        raise MetricPackingError('UNSUPPORTED_REFLECTION: topology construction root is absent')
    # Root the original graph itself. Breadth-first order makes every parent
    # image available before deriving its children's images from the request.
    reached={root};pending=[root];directions={};order=[];parent_edge={}
    for parent in pending:
        for name in sorted(incident[parent]):
            context(parent,name,None,'topology_source_rooting');spend()
            if parent_edge.get(parent)==name:continue
            edge=raw[name];child=edge['end'] if edge['start']==parent else edge['start']
            if child in reached:
                raise MetricPackingError('UNSUPPORTED_REFLECTION: topology source is not a rooted tree')
            reached.add(child);pending.append(child);parent_edge[child]=name
            directions[name]=(parent,child);order.append(name)
    if reached!=set(incident) or set(directions)!=set(raw):
        raise MetricPackingError('UNSUPPORTED_REFLECTION: topology rooting omitted original material')
    vertices={root:root}
    for name in order:
        parent,child=directions[name];mate=pairing[name];other_parent,other_child=directions[mate]
        context(parent,name,None,'topology_rooted_incidence');spend()
        if weights[name]!=weights[mate]:
            raise MetricPackingError('UNSUPPORTED_REFLECTION: topology pairing changed exact original or grid length: '+name)
        if vertices.get(parent)!=other_parent:
            raise MetricPackingError('UNSUPPORTED_REFLECTION: topology pairing violates rooted incidence: '+name)
        if child in vertices and vertices[child]!=other_child:
            raise MetricPackingError('UNSUPPORTED_REFLECTION: topology vertex identity is inconsistent: '+name)
        vertices[child]=other_child
    spend(len(incident)+len(raw))
    if (set(vertices)!=set(incident) or set(vertices.values())!=set(incident)
            or any(vertices.get(vertices[v])!=v for v in incident)
            or any((vertices[p],vertices[c])!=directions[pairing[name]] for name,(p,c) in directions.items())):
        raise MetricPackingError('UNSUPPORTED_REFLECTION: topology does not preserve a complete rooted involution')
    return {'axis':'vertical','coordinate_map':'x -> N-x','vertices':vertices,'edges':dict(pairing),
        'source_rule':TOPOLOGY_SOURCE_RULE,
        'matching':'explicit full edge request; validated original rooted incidence and exact weights',
        'direction_reflection':'NOT_ESTABLISHED'}


def source_reflection(tree, oriented, *, pairing=None, spend=lambda count=1: None,
                      context=lambda joint,branch,rect,phase: None,
                      allow_topology_only_reflection=False):
    if type(allow_topology_only_reflection) is not bool:
        raise MetricPackingError('allow_topology_only_reflection must be boolean')
    if allow_topology_only_reflection:
        return _topology_source_reflection(tree,oriented,pairing=pairing,spend=spend,context=context)
    raw={e['name']:e for e in tree['children']}
    root=tree['root']; children={}
    def angle(value):
        if isinstance(value,bool):raise MetricPackingError('reflection angles must be finite numbers')
        try:
            if not math.isfinite(float(value)):raise ValueError()
            return Q(str(value))
        except (ValueError,TypeError,ZeroDivisionError):
            raise MetricPackingError('reflection angles must be finite numbers')
    def prepare(joint):
        records=[]
        for e,child in oriented[joint]:
            context(joint,e['name'],None,'source_prepare')
            spend()
            item=raw[e['name']]
            if 'azimuth_angle' not in item or 'elevation_angle' not in item:
                raise MetricPackingError('reflection requires explicit original azimuth and elevation')
            az,el=angle(item['azimuth_angle']),angle(item['elevation_angle'])
            if item['start']!=joint:az+=180;el=-el
            endpoint=e['end'] if e['start']==joint else e['start']
            if child is not None:prepare(child)
            records.append((e,child,endpoint,az%360,el))
        children[joint]=tuple(records)
    prepare(root)
    @lru_cache(None)
    def signature(joint, reflected, axis):
        context(joint,None,None,'source_signature')
        spend()
        return tuple(sorted((Q(str(e['length'])),e['grid_length'],((2*axis-az) if reflected else az)%360,el,
            signature(child,reflected,axis) if child is not None else ())
            for e,child,_,az,el in children[joint]))
    def branch_signature(row,reflected,axis):
        spend()
        e,child,_,az,el=row
        return (Q(str(e['length'])),e['grid_length'],((2*axis-az) if reflected else az)%360,el,
                signature(child,reflected,axis) if child is not None else ())
    explicit=None
    if pairing is not None:
        if (not isinstance(pairing,dict) or set(pairing)!=set(raw)
                or any(type(value) is not str for value in pairing.values())
                or any(pairing.get(pairing[e])!=e for e in raw)):
            raise MetricPackingError('explicit reflection pairing must be a complete edge involution')
        explicit=pairing
    vertices={root:root};edges={}
    def bind(left,right):
        spend()
        if left in vertices and vertices[left]!=right:
            raise MetricPackingError('reflection vertex identity is inconsistent')
        vertices[left]=right
    def match(left,right,axis):
        bind(left,right); bind(right,left)
        remaining=list(children[right])
        for row in children[left]:
            e,child,endpoint,_,_=row
            if e['name'] in edges:continue
            context(left,e['name'],None,'source_matching')
            wanted=branch_signature(row,True,axis)
            spend(len(remaining))
            candidates=[r for r in remaining if branch_signature(r,False,axis)==wanted
                        and (explicit is None or r[0]['name']==explicit[e['name']])]
            if left==right:
                # Fixed structurally symmetric branches are deterministic;
                # otherwise stable IDs only resolve equal valid matchings.
                candidates.sort(key=lambda r:(r[0]['name']!=e['name'],r[0]['name']))
            else:candidates.sort(key=lambda r:r[0]['name'])
            if not candidates:raise MetricPackingError('UNSUPPORTED_REFLECTION: no validated complete subtree matching')
            partner=candidates[0];pe,pc,pv,_,_=partner
            spend();edges[e['name']]=pe['name'];edges[pe['name']]=e['name']
            bind(endpoint,pv);bind(pv,endpoint)
            remaining=[r for r in remaining if r[0]['name'] not in (e['name'],pe['name'])]
            if child is not None:match(child,pc,axis)
    # Preserve the historical zero-axis result first. Internal trees also
    # admit their original semantic azimuth frame: any root branch either
    # lies on the axis or pairs with another root branch. These exact candidate
    # bisectors are complete for such a rooted azimuth reflection. Terminal
    # stars retain their existing separate, tolerant angle-frame classifier.
    def candidate_axes():
        yield Q(0)
        if any(child is not None for rows in children.values() for _,child,_,_,_ in rows):
            values=[az for _,_,_,az,_ in children[root]]
            candidates=set()
            for a in values:
                for b in values:
                    spend();candidates.add(((a+b)/2)%180)
            yield from sorted(candidates-{Q(0)})
    for axis in candidate_axes():
        if signature(root,False,axis)!=signature(root,True,axis):continue
        vertices={root:root};edges={}
        try:
            match(root,root,axis)
        except MetricPackingError as exc:
            if not str(exc).startswith('UNSUPPORTED_REFLECTION:'):raise
            continue
        if set(edges)!=set(raw) or any(edges[edges[e]]!=e for e in edges) or any(vertices[vertices[v]]!=v for v in vertices):
            raise MetricPackingError('reflection does not cover an original involution')
        if explicit is not None and edges!=explicit:raise MetricPackingError('explicit reflection pairing is not source compatible')
        result={'axis':'vertical','coordinate_map':'x -> N-x','vertices':vertices,'edges':edges,
                'source_rule':'azimuth -> -azimuth modulo 360; elevation preserved',
                'matching':'validated complete numeric subtree signatures; stable ID ties'}
        if axis:
            result.update(source_rule='azimuth -> 2*axis-azimuth modulo 360; elevation preserved',
                semantic_reflection=dict(angle='azimuth',axis_degrees=str(axis),
                    classification_tolerance_degrees='0',maximum_original_angle_residual_degrees='0',
                    original_targets_rewritten=False))
        return result
    raise MetricPackingError('UNSUPPORTED_REFLECTION: original numeric tree has no required reflection')


def reflect_rect(rect,n):
    return (n-rect[2],rect[1],n-rect[0],rect[3])


def reflected_record(record,n,reflection,edge_lookup,spend=lambda count=1:None):
    r=dict(record);name=reflection['edges'][record['branch']];edge=edge_lookup[name]
    r.update(branch=name,start=edge['start'],end=edge['end'],requested_length=edge['length'],
             parent_joint=reflection['vertices'][record['parent_joint']],
             outer_rect=reflect_rect(record['outer_rect'],n),
             owned_rectangles=[reflect_rect(rect,n) for rect in record['owned_rectangles']])
    if 'child_joint' in r:r['child_joint']=reflection['vertices'][record['child_joint']]
    if 'inner_rect' in r:r['inner_rect']=reflect_rect(record['inner_rect'],n)
    if 'selected_boundary_front' in r:
        front=record['selected_boundary_front'];side={'left':'right','right':'left'}.get(front['side'],front['side'])
        points=sorted((str(n-Q(p[0])),str(Q(p[1]))) for p in (front['p1'],front['p2']))
        # Numeric ordering, matching the complete rectangle-side convention.
        points=sorted(points,key=lambda p:tuple(map(Q,p)))
        r['selected_boundary_front']={'side':side,'p1':list(points[0]),'p2':list(points[1])}
        if record.get('front_mode')=='BOUNDED_REPEATED_RETURN':
            from .repeated_returns import chart
            chosen,_=chart(r,n,side)
            r.update(chosen)
        if record.get('front_mode')=='CLIPPED_ONE_B_RETURN':
            # Re-derive the reflected chosen chart, never choose a new mate
            # independently or carry its original affine constant across x.
            choices=[chart for chart in leaf_charts(r['outer_rect'],n,r['grid_length'],False,
                allow_clipped_return_fronts=True,spend=spend)
                if chart.get('front_mode')=='CLIPPED_ONE_B_RETURN'
                and chart['selected_boundary_front']['side']==side]
            if len(choices)!=1:raise MetricPackingError('reflected clipped chart is not uniquely retained')
            r.update(choices[0])
    return r


def _leaf_rule_inc(counters,key,count=1):
    counters[key]=counters.get(key,0)+count


def mixed_leaf_pocket_check(branches,pocket,n,stride,*,spend,context,counters):
    """Necessary mixed-leaf conditions only; UNKNOWN never rejects a pocket.

    context receives (phase, original_branch_or_None). Global sheet B, not the
    pocket contour, determines the closed-interior box. No geometry is emitted.
    """
    context('mixed_leaf_guard_entry',None)
    _leaf_rule_inc(counters,'mixed_guard_calls');spend()
    def finish(status,reason,**measurements):
        report=dict(status=status,reason=reason,**measurements)
        counters['last_mixed_check']=report
        context('mixed_leaf_guard_'+status.lower()+':'+reason,None)
        _leaf_rule_inc(counters,'mixed_guard_decision_work');spend()
        if status=='IMPOSSIBLE':
            reasons=counters.setdefault('mixed_guard_rejections',{})
            reasons[reason]=reasons.get(reason,0)+1
        elif status=='UNKNOWN':_leaf_rule_inc(counters,'mixed_guard_unknown')
        elif status=='NOT_APPLICABLE':_leaf_rule_inc(counters,'mixed_guard_not_applicable')
        return report
    if (type(n) is not int or type(stride) is not int or stride not in (1,2)
            or n<=0 or n%stride or len(pocket)!=4
            or any(type(v) is not int or v%stride for v in pocket)):
        return finish('UNKNOWN','unaligned_or_unsupported_grid')
    x0,y0,x1,y1=pocket
    if not (0<=x0<x1<=n and 0<=y0<y1<=n):
        return finish('UNKNOWN','pocket_outside_original_sheet')
    closed_width=x1-x0-stride*(x0==0)-stride*(x1==n)
    closed_height=y1-y0-stride*(y0==0)-stride*(y1==n)
    lengths=[];original_lengths=[];closed_candidate=False
    for edge,child in branches:
        context('mixed_leaf_guard_branch',edge['name'])
        _leaf_rule_inc(counters,'mixed_guard_branch_work');spend()
        if child is not None:return finish('NOT_APPLICABLE','original_nonterminal_child')
        k=edge['grid_length']
        if type(k) is not int or k<=0 or k%stride:
            return finish('UNKNOWN','original_length_not_aligned')
        lengths.append(k);original_lengths.append(str(edge['length']))
        closed_candidate |= closed_width>=2*k and closed_height>=2*k
    measurements=dict(closed_width=closed_width,closed_height=closed_height,stride=stride,
        grid_lengths=lengths,original_lengths=original_lengths)
    if len(branches)<2:
        return finish('IMPOSSIBLE','fewer_than_two_original_terminals',**measurements)
    if not (x0==0 or x1==n or y0==0 or y1==n):
        return finish('IMPOSSIBLE','no_actual_sheet_B',**measurements)
    if not closed_candidate:
        return finish('IMPOSSIBLE','no_closed_terminal_fits',**measurements)
    return finish('NOT_REJECTED','necessary_conditions_not_refuted',**measurements)


def try_equivalent_leaf_labels(remaining,branches,requested,attempt,*,spend,context,counters):
    """Caller proves fixed=False/all-terminal; preserve first named success.

    attempt(index) must exhaust its complete original rectangle/chart recursion
    before returning None. Any exception propagates before a failure key exists.
    context receives (original_index, phase). Failed keys live in this tile only.
    """
    failed=set()
    for index in remaining:
        edge,child=branches[index]
        context(index,'leaf_label_key')
        _leaf_rule_inc(counters,'label_key_work');spend()
        key=(Q(str(edge['length'])),edge['grid_length'],edge['name'] in requested)
        if key in failed:
            _leaf_rule_inc(counters,'label_duplicates_skipped');continue
        _leaf_rule_inc(counters,'label_representatives_started')
        result=attempt(index)
        if result is not None:
            _leaf_rule_inc(counters,'label_representatives_succeeded')
            return result
        _leaf_rule_inc(counters,'label_representatives_completed_none')
        context(index,'leaf_label_completed_none')
        _leaf_rule_inc(counters,'label_failure_key_write_work');spend()
        failed.add(key)
    return None


def solve_reflection_allocations(*,root,n,oriented,requested,need_mixed,fronts,
                                reflection,spend,inner,collar,connected,mixed,
                                joint_connected,interfaces,local_reason,
                                context=lambda joint,branch,rect,phase: None,
                                prefer_minimal_closed_terminals=False,preference_stats=None,
                                prefer_fewer_closed_terminals=False,count_preference_stats=None,
                                prefer_global_mixed_terminal_roots=False,global_mixed_stats=None,
                                allow_unit_grid_allocation=False,allow_clipped_return_fronts=False,
                                allow_internal_allocation_pruning=False,leaf_pruning_stats=None):
    edge_lookup={e['name']:e for rows in oriented.values() for e,_ in rows}
    sigma=reflection['edges'];vertices=reflection['vertices']
    stride=1 if allow_unit_grid_allocation else 2
    cell_area=stride*stride
    if prefer_minimal_closed_terminals:
        from .closed_terminal_preference import POLICY, choose_leaf_completion, closed_minimum_reason
    if prefer_fewer_closed_terminals:
        from .closed_terminal_preference import (COUNT_POLICY,choose_fewer_closed_completion,
            count_preference_eligible,count_closed_leaf_records,_count_inc)
        if count_preference_stats is None:count_preference_stats={}
    # Domain, requests, source involution, axis and policy are immutable per
    # engine; joint/pocket/need/fixed/phase are the varying recursion context.
    cache_context=(n,fronts,'eligible_span2k_paired_first_then_real',tuple(sorted(requested)),tuple(sorted(sigma.items())),
             tuple(sorted(vertices.items())),reflection['axis'],
             ('compact_closed_leaf_pocket_first_v1',True) if prefer_minimal_closed_terminals else None)
    if allow_unit_grid_allocation:
        cache_context+=('unit_grid_v1',stride,'tau(t+c+J)')
    if allow_clipped_return_fronts:
        cache_context+=('clipped_return_v2_real_preferred_when_valid','strict_k<W<2k;v=2k-f;tau(t+c+J)')
    if reflection.get('source_rule')==TOPOLOGY_SOURCE_RULE:
        cache_context+=('explicit_topology_reflection_v1',TOPOLOGY_SOURCE_RULE)
    if allow_internal_allocation_pruning:
        if leaf_pruning_stats is None:leaf_pruning_stats={}
        cache_context+=('leaf_mixed_and_completed_label_equivalence_v1',)
    if prefer_fewer_closed_terminals:cache_context+=(COUNT_POLICY,)
    if prefer_global_mixed_terminal_roots:
        if global_mixed_stats is None:global_mixed_stats={}
        global_mixed_stats.update(policy='unrestricted_child_first_required_mixed_fallback_v1',
            scope='existing existential whole-pattern predicate; no global count optimum',
            unrestricted_requests=0,required_mixed_requests=0,completed_none=0,
            completed_mixed_rejections=0,root_mixed_rejections=0,unrestricted_successes=0,
            unrestricted_downstream_completed_none=0,deduplication_work=0,diagnostic_work=0,
            work_units='child request/result; downstream completed None; compared original record; completed mixed rejection',
            request_trace=[],request_trace_limit=32,request_trace_truncated=0)
        cache_context+=('unrestricted_child_first_required_mixed_fallback_v1',)
    floors={}
    def floor(joint):
        total=0
        for edge,child in oriented[joint]:
            context(joint,edge['name'],None,'subtree_floor')
            spend();k=edge['grid_length']
            total += (2*k//stride)**2 if child is None and edge['name'] in requested else k//stride
            if child is not None:total+=floor(child)
        floors[joint]=total
        return total
    floor(root)
    def cells(rect):
        count=(rect[2]-rect[0])*(rect[3]-rect[1])//cell_area;spend(count)
        return frozenset((x,y) for x in range(rect[0],rect[2],stride) for y in range(rect[1],rect[3],stride))
    @lru_cache(None)
    def solve(joint,pocket,want_mixed,fixed,key_context,allocation_phase="SELECT",closed_cap=None):
        count_eligible=False
        if prefer_fewer_closed_terminals:
            count_preference_stats['last_context']={'joint':joint,'pocket':pocket,'phase':allocation_phase,
                'closed_cap':closed_cap,'closed_used':None,'fixed_reflection_pocket':fixed}
            count_eligible=count_preference_eligible(joint,root,oriented[joint],spend=spend,
                context=lambda branch,event:context(joint,branch,pocket,event),counters=count_preference_stats)
        leaf_only=False
        if allow_internal_allocation_pruning:
            context(joint,None,pocket,'leaf_rule_scope_entry')
            _leaf_rule_inc(leaf_pruning_stats,'scope_queries');spend()
            leaf_only=True
            for edge,child in oriented[joint]:
                context(joint,edge['name'],pocket,'leaf_rule_scope_branch')
                _leaf_rule_inc(leaf_pruning_stats,'scope_branch_work');spend()
                if child is not None:leaf_only=False;break
            if want_mixed and leaf_only:
                result=mixed_leaf_pocket_check(oriented[joint],pocket,n,stride,spend=spend,
                    context=lambda phase,branch:context(joint,branch,pocket,phase),counters=leaf_pruning_stats)
                if result['status']=='IMPOSSIBLE':return None
        if prefer_minimal_closed_terminals and allocation_phase=="SELECT" and joint!=root and (count_eligible if prefer_fewer_closed_terminals else all(child is None for _,child in oriented[joint])):
            return choose_leaf_completion(
                lambda phase:solve(joint,pocket,want_mixed,fixed,key_context,phase),
                spend=spend,context=lambda phase:context(joint,None,pocket,"closed_phase:"+phase),
                counters=preference_stats)
        if prefer_fewer_closed_terminals and count_eligible and closed_cap is None:
            phase=allocation_phase if prefer_minimal_closed_terminals else 'UNRESTRICTED'
            return choose_fewer_closed_completion(
                lambda cap:solve(joint,pocket,want_mixed,fixed,key_context,phase,cap),
                leaf_count=len(oriented[joint]),want_mixed=want_mixed,phase=phase,n=n,spend=spend,
                context=lambda branch,event:context(joint,branch,pocket,event),counters=count_preference_stats)
        context(joint,None,pocket,'solve_entry')
        spend()
        if fixed and reflect_rect(pocket,n)!=pocket:return None
        available=cells(pocket);branches=oriented[joint]
        by_name={e['name']:i for i,(e,_) in enumerate(branches)}
        def residual(remaining,unfilled):
            # Complete owned-material lower bounds; terminal outer-footprint
            # ceilings are sound in REAL_ROOT, span-2k and strict clipped
            # returns alike: the new normal span is strictly less than 2k.
            # This relaxed bound ignores orbit coupling, so cannot reject a
            # supported coupled placement. There is no partial scan rejection.
            area=len(unfilled);low=0;high=0
            width,height=pocket[2]-pocket[0],pocket[3]-pocket[1]
            for index in remaining:
                context(joint,branches[index][0]['name'],pocket,'remaining_area_bounds')
                spend();edge,child=branches[index];k=edge['grid_length']
                square=child is None and edge['name'] in requested
                low+=(2*k//stride)**2 if square else k//stride+floors.get(child,0)
                cap=(2*k//stride)**2 if square else min(width*height,2*k*max(width,height))//cell_area
                high+=area if child is not None else min(area,cap)
                if square:
                    # A requested exact square must fit as a complete original
                    # footprint somewhere in the remaining pocket. Fixed source
                    # edges additionally require a centered footprint. Scan all
                    # allowed positions, not merely the next row-major anchor.
                    fits=False
                    for xx in range(pocket[0],pocket[2]-2*k+1,stride):
                        if fixed and sigma[edge['name']]==edge['name'] and xx!=n-xx-2*k:continue
                        for yy in range(pocket[1],pocket[3]-2*k+1,stride):
                            context(joint,edge['name'],(xx,yy,xx+2*k,yy+2*k),'remaining_square_fit')
                            spend();rect=(xx,yy,xx+2*k,yy+2*k)
                            if not leaf_charts(rect,n,k,fronts,invariant=fixed and sigma[edge['name']]==edge['name'],
                                allow_clipped_return_fronts=allow_clipped_return_fronts,spend=spend):continue
                            if cells(rect)<=unfilled:fits=True;break
                        if fits:break
                    if not fits:return True
            return low>area or high<area
        def tile(remaining,unfilled,chosen,closed_used=0):
            if closed_cap is not None:
                count_preference_stats['last_context']={'joint':joint,'pocket':pocket,'phase':allocation_phase,
                    'closed_cap':closed_cap,'closed_used':closed_used,'fixed_reflection_pocket':fixed}
            context(joint,None,pocket,'tile_entry')
            spend()
            if closed_cap is not None:
                context(joint,None,pocket,allocation_phase+':closed_cap:'+str(closed_cap)+':used:'+str(closed_used))
                _count_inc(count_preference_stats,'cap_check_work');spend()
                if closed_used>closed_cap:
                    _count_inc(count_preference_stats,'cap_rejections');return None
            if not remaining:
                if unfilled:return None
                if want_mixed and not mixed(chosen,n):
                    if prefer_global_mixed_terminal_roots:
                        context(joint,None,pocket,'completed_whole_mixed_rejection')
                        spend();global_mixed_stats['completed_mixed_rejections']+=1
                        if joint==root:global_mixed_stats['root_mixed_rejections']+=1
                        global_mixed_stats['diagnostic_work']+=1
                    return None
                if not joint_connected(chosen,joint,pocket,n):return None
                if joint==root:
                    try:interfaces(chosen,n)
                    except MetricPackingError:return None
                return tuple(chosen)
            if not unfilled:return None
            # Every outer footprint has at least one allocation cell. This necessary
            # bound includes both orbit members before any child recursion.
            if residual(remaining,unfilled):return None
            x,y=min(unfilled,key=lambda p:(p[1],p[0]));candidates=[]
            for right in range(x+stride,pocket[2]+1,stride):
                for bottom in range(y+stride,pocket[3]+1,stride):
                    rect=(x,y,right,bottom)
                    context(joint,None,rect,'orbit_descriptor')
                    spend()
                    candidates.append((-(right-x)*(bottom-y),bottom-y,right-x,rect))
            candidates.sort()
            def attempt(index):
                e,child=branches[index];k=e['grid_length'];partner=index
                if fixed:
                    partner=by_name.get(sigma[e['name']])
                    if partner is None or partner not in remaining:return None
                    # Either orbit member may occupy the first empty cell;
                    # the source pairing, not its name, determines its mate.
                orbit=(index,) if partner==index else (index,partner)
                for _,_,_,rect in candidates:
                    context(joint,e['name'],rect,'orbit_local_predicate'+(':'+allocation_phase if prefer_minimal_closed_terminals else ''))
                    spend()
                    mirrored=reflect_rect(rect,n)
                    if fixed and partner==index and mirrored!=rect:continue
                    if local_reason(rect,n,k,child is not None,e['name'] in requested) is not None:continue
                    if prefer_minimal_closed_terminals and child is None and closed_minimum_reason(rect,n,k,allocation_phase) is not None:continue
                    if partner!=index:
                        pe,pc=branches[partner];spend()
                        if local_reason(mirrored,n,pe['grid_length'],pc is not None,pe['name'] in requested) is not None:continue
                        if prefer_minimal_closed_terminals and pc is None and closed_minimum_reason(mirrored,n,pe['grid_length'],allocation_phase) is not None:continue
                    occupied=cells(rect)
                    if not occupied<=unfilled:continue
                    if partner!=index:
                        mate_cells=cells(mirrored)
                        if occupied&mate_cells or not mate_cells<=unfilled:continue
                        occupied=occupied|mate_cells
                    next_remaining=tuple(i for i in remaining if i not in orbit)
                    rest=unfilled-occupied
                    if residual(next_remaining,rest):continue
                    record={'branch':e['name'],'start':e['start'],'end':e['end'],
                        'requested_length':e['length'],'grid_length':k,
                        'kind':'flap' if child is None else 'river','parent_joint':joint,'outer_rect':rect}
                    alternatives=[]
                    if child is None:
                        for chart in leaf_charts(rect,n,k,fronts,invariant=fixed and partner==index,
                            allow_clipped_return_fronts=allow_clipped_return_fronts,spend=spend):
                            r=dict(record,owned_rectangles=[rect],**chart)
                            if partner==index:alternatives.append((r,))
                            else:
                                context(joint,e['name'],rect,'mirror_leaf')
                                spend();alternatives.append((r,reflected_record(r,n,reflection,edge_lookup,spend=spend)))
                    else:
                        inset=inner(rect,n,k);owned=collar(rect,inset)
                        if inset[0]>=inset[2] or inset[1]>=inset[3] or not connected(owned):continue
                        record.update(child_joint=child,inner_rect=inset,owned_rectangles=owned)
                        def child_options():
                            seen=[]
                            requests=((False,True) if want_mixed else (False,)) if prefer_global_mixed_terminal_roots else ((True,False) if want_mixed else (False,))
                            for child_mixed in requests:
                                context(joint,e['name'],rect,'child_call')
                                trace=None
                                if prefer_global_mixed_terminal_roots:
                                    spend();global_mixed_stats['diagnostic_work']+=1
                                    key='required_mixed_requests' if child_mixed else 'unrestricted_requests'
                                    global_mixed_stats[key]+=1
                                    # Bounded actual trace only, never a predictive
                                    # witness or replacement for complete checks.
                                    if len(global_mixed_stats['request_trace'])<global_mixed_stats['request_trace_limit']:
                                        trace={'parent_joint':joint,'branch':e['name'],
                                            'child_joint':child,'pocket':inset,'need_mixed':child_mixed}
                                        global_mixed_stats['request_trace'].append(trace)
                                    else:global_mixed_stats['request_trace_truncated']+=1
                                sub=solve(child,inset,child_mixed,fixed and partner==index,key_context)
                                if prefer_global_mixed_terminal_roots:
                                    spend();global_mixed_stats['diagnostic_work']+=1
                                    if trace is not None:trace['result']='NONE' if sub is None else 'COMPLETE'
                                    if sub is not None and not child_mixed:global_mixed_stats['unrestricted_successes']+=1
                                if sub is None:
                                    if prefer_global_mixed_terminal_roots:
                                        spend();global_mixed_stats['diagnostic_work']+=1
                                        global_mixed_stats['completed_none']+=1
                                    continue
                                option=(record,)+sub
                                if partner!=index:
                                    context(joint,e['name'],rect,'mirror_complete_subtree')
                                    spend(len(option))
                                    option=option+tuple(reflected_record(r,n,reflection,edge_lookup,spend=spend) for r in option)
                                duplicate=False
                                for previous in seen:
                                    if prefer_global_mixed_terminal_roots:
                                        spend(len(option));global_mixed_stats['deduplication_work']+=len(option)
                                    if option==previous:duplicate=True;break
                                if not duplicate:
                                    seen.append(option)
                                    yield option
                                    if prefer_global_mixed_terminal_roots and want_mixed and not child_mixed:
                                        # Resumption means tile returned completed None;
                                        # exceptions propagate without entering this seam.
                                        spend();global_mixed_stats['diagnostic_work']+=1
                                        global_mixed_stats['unrestricted_downstream_completed_none']+=1
                                        if trace is not None:trace['downstream_completed_none']=True
                        # False means unrestricted, not nonmixed. Keep True as a
                        # lazy downstream fallback after ANY succeeds: a final
                        # all-nonmixed tiling must resume an earlier obligation.
                        # The off path preserves the old eager True/False calls.
                        alternatives=child_options() if prefer_global_mixed_terminal_roots else list(child_options())
                    for option in alternatives:
                        if closed_cap is not None:
                            # A fixed paired orbit contributes both original
                            # owners; a non-fixed representative counts once.
                            added=count_closed_leaf_records(option,n,spend=spend,
                                context=lambda branch,event:context(joint,branch,pocket,event+':'+allocation_phase+':cap:'+str(closed_cap)),
                                counters=count_preference_stats)
                            result=tile(next_remaining,rest,chosen+list(option),closed_used+added)
                        else:result=tile(next_remaining,rest,chosen+list(option))
                        if result is not None:return result
                return None
            if allow_internal_allocation_pruning and not fixed and leaf_only:
                return try_equivalent_leaf_labels(remaining,branches,requested,attempt,spend=spend,
                    context=lambda index,phase:context(joint,branches[index][0]['name'],pocket,phase),
                    counters=leaf_pruning_stats)
            for index in remaining:
                result=attempt(index)
                if result is not None:return result
            return None
        return tile(tuple(range(len(branches))),available,[])
    result=solve(root,(0,0,n,n),need_mixed,True,cache_context)
    return result,solve.cache_info().hits

"""Serializable depth-first continuation of legal local owner productions.

The stack stores pending local choices and complete original-owner decisions.
Resuming consumes that stack directly; it does not replay earlier root choices.
No signed CP, source packing or external solver enters the construction.
"""
from copy import deepcopy
from hashlib import sha256
from math import comb, factorial
import json
import time

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import MetricPackingError
from .native_owner_regions import owner_record, collar_region, OwnerRegionGrammar, contour_square_bounds
from . import internal_edge_allocation as geometry


def _unrank_combination(values, count, rank):
    result=[];start=0
    for remaining in range(count,0,-1):
        for index in range(start,len(values)-remaining+1):
            size=comb(len(values)-index-1,remaining-1)
            if rank<size:
                result.append(values[index]);start=index+1;break
            rank-=size
    return tuple(result)


def _permutation(values, rank):
    values=list(values);result=[]
    while values:
        unit=factorial(len(values)-1);index,rank=divmod(rank,unit)
        result.append(values.pop(index))
    return tuple(result)


class OwnerAllocationFrontier:
    schema='p57.native_owner_allocation_cursor.v1'
    family_order=('rectangular','orthogonal','occupied','auxiliary','flap_pattern','stack',
                  'star_reflection','star_occupied','axis_filler')

    def __init__(self, tree, n, max_work, progress=None, deadline=None, cursor=None,
                 pocket_cover_cache=None, square_tips=False, edge_first_body=False,
                 terminal_surplus=False, corigami_branch_order=False, corigami_order_source=None):
        if type(max_work) is not int or max_work<=0:
            raise MetricPackingError('native allocation needs a positive work bound')
        self.tree,self.n,self.max_work,self.progress,self.deadline=tree,n,max_work,progress,deadline
        self.pocket_cover_cache=pocket_cover_cache
        self.edges,self.adjacency,self.other=_parse(tree)
        self.by_name={e['name']:e for e in self.edges}
        self.raw_edges={e['name']:e for e in tree['children']}
        frozen = dict(tree=tree,n=n)
        if square_tips:frozen['square_tips'] = True
        if edge_first_body:frozen['edge_first_body'] = True
        if terminal_surplus:frozen['terminal_surplus'] = True
        if corigami_branch_order:
            frozen['corigami_branch_order'] = True
            frozen['corigami_order_source'] = corigami_order_source or tree
        self.binding=sha256(json.dumps(frozen,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        self.square_tips = square_tips
        self.edge_first_body = edge_first_body
        self.terminal_surplus = terminal_surplus
        candidates=[e for e in self.edges if all(len(self.adjacency[v])>1 for v in (e['start'],e['end']))]
        candidates.sort(key=lambda e:(-sum(len(self.adjacency[self.other(a,v)])>1 for v in (e['start'],e['end']) for a in self.adjacency[v] if a!=e),e['grid_length'],e['name']))
        self.spines=candidates
        self.connecting_branch_order = None
        self.branch_priority = {}
        self.corigami_branch_order = corigami_branch_order
        self.body_strip_name = candidates[0]['name'] if candidates else None
        from .native_auxiliary_strips import level_shift_eligible
        self.auxiliary_spines=[dict(e,source_width=self.raw_edges[e['name']].get('width',1))
            for e in candidates if level_shift_eligible(dict(e,source_width=self.raw_edges[e['name']].get('width',1)))]
        self.roots=sorted((v for v in self.adjacency if len(self.adjacency[v])>1),key=lambda v:(v!=tree['root'],v))
        self.critical_terminal_root=(len(self.roots)==1 and all(len(self.adjacency[self.other(e,self.roots[0])])==1 for e in self.edges))
        if cursor is None:
            self.state=dict(schema=self.schema,binding=self.binding,charged_work=0,layout_index=0,seen=[],
                source_identity_policy='native_owner_source_descriptor_v2',
                frontier=[dict(tasks=[dict(rule='root',spine_index=0,width_index=0,joint_index=0)],owners=[],path=[],root=None)])
            if self.roots:
                # A separate finite family retains all original straight-root
                # decisions. Its first proposal follows the first ordinary
                # proposal, then families share bounded slices of local work.
                self.state['frontier'].insert(0, dict(
                    tasks=[dict(rule='river_root',edge_index=0,path_index=0,swap=0)
                        if self.spines else dict(rule='exact_owner_root',joint_index=0)],
                    owners=[],path=[],root=None,family='orthogonal'))
                self.state['frontier'].insert(0, dict(
                    tasks=[dict(rule='exact_owner_root',joint_index=0)],
                    owners=[],path=[],root=None,family='occupied'))
                if self.auxiliary_spines:
                    self.state['frontier'].insert(0,dict(tasks=[dict(rule='auxiliary_root',edge_index=0,width_index=0,bank=0)],
                        owners=[],path=[],root=None,family='auxiliary'))
                if any(row.get('shaping_flap') is True for row in self.raw_edges.values()):
                    self.state['frontier'].insert(0,dict(tasks=[dict(rule='flap_pattern_seed',seed_cursor=None)],
                        owners=[],path=[],root=None,family='flap_pattern'))
                self.state['frontier'].insert(0,dict(tasks=[dict(rule='stack_seed',seed_cursor=None)],
                    owners=[],path=[],root=None,family='stack'))
                if self.critical_terminal_root and all('azimuth_angle' in row for row in self.raw_edges.values()):
                    self.state['frontier'].insert(0,dict(tasks=[dict(rule='star_reflection_seed',seed_cursor=None)],
                        owners=[],path=[],root=None,family='star_reflection'))
                    self.state['frontier'].insert(0,dict(tasks=[dict(rule='star_occupied_seed',seed_cursor=None)],
                        owners=[],path=[],root=None,family='star_occupied'))
                    self.state['frontier'].insert(0,dict(tasks=[dict(rule='axis_filler_seed',seed_cursor=None)],
                        owners=[],path=[],root=None,family='axis_filler'))
                self.state.update(active_family='rectangular',family_slice_start=0,
                                  root_proposals=0,orthogonal_scheduler_unlocked=False)
        else:
            if cursor.get('schema')!=self.schema or cursor.get('binding')!=self.binding:
                raise MetricPackingError('INVALID_REQUEST: allocation cursor differs from original tree or square')
            self.state=deepcopy(cursor)
            if (any(frame.get('family')=='mirrored_bank' or
                    any(task.get('rule')=='mirrored_bank_seed' for task in frame.get('tasks',()))
                    for frame in self.state.get('frontier',())) or
                    self.state.get('pending_emission',{}).get('root',{}).get('mirrored_bank_seed')):
                raise MetricPackingError('INVALID_REQUEST: unreleased mirrored-bank seed cursor is superseded by the general bank operation')
            if self.state.get('source_identity_policy')!='native_owner_source_descriptor_v2':
                # Preserve earlier outputs from old cursors without applying
                # their footprint-only filter to newly available CP sources.
                self.state['legacy_seen_footprints']=self.state.get('seen',[])
                self.state['seen']=[]
                self.state['source_identity_policy']='native_owner_source_descriptor_v2'
        if type(corigami_branch_order) is not bool:
            raise MetricPackingError('corigami_branch_order must be boolean')
        if corigami_order_source is not None and not corigami_branch_order:
            raise MetricPackingError('corigami_order_source requires corigami_branch_order')
        if corigami_branch_order:
            from .native_corigami_order import connecting_strip_order
            if 'corigami_branch_order' not in self.state:
                self.state['corigami_branch_order'] = connecting_strip_order(
                    corigami_order_source or tree, [edge['name'] for edge in candidates],
                    deadline=deadline, spend=self.spend)
            descriptor = self.state['corigami_branch_order']
            self.connecting_branch_order = tuple(descriptor['connecting_strip_order'])
            if (len(self.connecting_branch_order) != len(candidates) or
                    set(self.connecting_branch_order) != {edge['name'] for edge in candidates}):
                raise MetricPackingError('INVALID_REQUEST: cursor branch order differs')
            self.branch_priority = {name:i for i,name in enumerate(self.connecting_branch_order)}
            self.spines = sorted(candidates, key=lambda edge:self.branch_priority[edge['name']])
            self.auxiliary_spines.sort(key=lambda edge:self.branch_priority[edge['name']])
        if cursor is None:
            # Charge the input scan and each exact comparison to the same native
            # allowance. A rejected size never enters row/cut branching.
            for _ in self.edges:self.spend()
            bounds=contour_square_bounds(self.edges,self.adjacency)
            failed=[]
            for bound in bounds:
                self.spend()
                if n<bound['minimum_grid_size']:failed.append(bound)
            self.state['square_size_prefilter']=dict(
                schema='p57.contour_square_necessary_bounds.v1',
                status='REJECTED_SIZE' if failed else 'NOT_EXCLUDED',
                square_grid_size=n,bounds=bounds,failed_bounds=failed,
                minimum_grid_size=max(bound['minimum_grid_size'] for bound in bounds),
                scope=('terminal rectangles with exact REAL, paired or clipped return fronts, '
                       'connected offset collars and full-square root strips' if terminal_surplus else
                       'REAL terminal rectangles, connected offset collars and full-square root strips'),
                sufficiency_claim=False)
            if failed:self.state['frontier']=[]
        expected_policy='terminal_root_critical_v2' if self.critical_terminal_root else 'legacy_fine'
        if cursor is not None and self.critical_terminal_root and cursor.get('ordering_policy')!=expected_policy:
            raise MetricPackingError('INVALID_REQUEST: allocation cursor ordering policy differs')
        self.state['ordering_policy']=expected_policy
        self.feasibility=OwnerRegionGrammar(self.edges,self.adjacency,self.other,n,self.spend,
            check_local_joints=False, square_tips=square_tips, terminal_surplus=terminal_surplus,
            square_tip_names=[name for name,row in self.raw_edges.items()
                if row.get('width', 1) == 1 and not row.get('shaping_flap', False)])
        if edge_first_body and self.spines and 'body_strip_order' not in self.state:
            from .native_body_strip_order import body_strip_requirements, edge_first_widths
            edge=self.by_name[self.body_strip_name];k=edge['grid_length']
            order=body_strip_requirements(tree, edge['name'], spend=self.spend)
            widths=[];sides=order['sides']
            candidates=(edge_first_widths(n,k,edge['start'],edge['end'],order) if order['applicable'] else
                sorted(range(1,n-k),key=lambda w:(abs(2*w-(n-k)),w)))
            for width in candidates:
                self.spend()
                # Only the unchanged rectangular spine and nested REAL collars
                # use this necessary bound. The strip-facing bank side is
                # internal paper: each descendant collar consumes its length
                # before a terminal rectangle needs its complete depth.
                if (not order['applicable'] or width>=sides[edge['start']]['collar_path_depth'] and
                        n-k-width>=sides[edge['end']]['collar_path_depth']):
                    widths.append(width)
            self.state['body_strip_order']=order
            self.state['body_strip_widths']=widths

    def spend(self):
        self.state['charged_work']+=1
        if 'source_family_work' not in self.state:
            self.state['source_family_work']={}
            self.state['source_family_work_base']=self.state['charged_work']-1
        family=self.state.get('active_family','rectangular')
        work=self.state['source_family_work'];work[family]=work.get(family,0)+1
        value=dict(phase='native_owner_region_allocation',charged_work=self.state['charged_work'],work_limit=self.max_work)
        try:
            if self.progress is not None:self.progress(value)
            if self.deadline is not None and time.monotonic()>=self.deadline:
                raise TimeoutError('native owner-region allocation deadline exhausted')
            if self.state['charged_work']>self.max_work:
                error=MetricPackingError('RESOURCE_UNKNOWN: native owner-region work bound')
                error.packing_failure_kind = 'work_limit'
                error.search_diagnostics=dict(result='RESOURCE_UNKNOWN',charged_work=self.state['charged_work'],work_limit=self.max_work)
                raise error
        except Exception as error:
            error.allocation_cursor=deepcopy(self.state)
            raise

    def _choices(self, task, owners, *, allow_occupied=False, root_metadata=None):
        """One legal local option and its unvisited sibling descriptor."""
        rule=task['rule'];n=self.n
        if rule=='root':
            self.state['root_proposals']=self.state.get('root_proposals',0)+1
            i,windex,j=task['spine_index'],task['width_index'],task['joint_index']
            if i<len(self.spines):
                edge=self.spines[i];k=edge['grid_length'];widths=sorted(range(1,n-k),key=lambda w:(abs(2*w-(n-k)),w))
                body_order=self.state.get('body_strip_order') if self.edge_first_body and edge['name']==self.body_strip_name else None
                if body_order is not None:
                    widths=self.state['body_strip_widths']
                if windex>=len(widths):
                    return [],dict(task,spine_index=i+1,width_index=0),[],None
                width=widths[windex];left,right=edge['start'],edge['end']
                row=owner_record(edge,left,(width,0,width+k,n),right,json_rectangles=True)
                row.update(kind='spine',directed_longitudinal_form=[1,0,-width])
                children=[dict(rule='bank',joint=joint,names=sorted(e['name'] for e in self.adjacency[joint] if e['name']!=edge['name']),rect=list(rect),order_index=-1)
                    for joint,rect in ((left,(0,0,width,n)),(right,(width+k,0,n,n)))]
                root=dict(spine_branch=edge['name'],width=width)
                if body_order is not None:
                    root['body_strip_order']=dict(deepcopy(body_order),selected_width=width,
                        bank_widths={left:width,right:n-k-width})
                return children,dict(task,width_index=windex+1),[row],root
            if j<len(self.roots):
                joint=self.roots[j]
                critical=self.critical_terminal_root and not task.get('fine_phase',False)
                domain='critical' if critical else ('fine_priority' if self.critical_terminal_root else 'fine')
                sibling=dict(task,fine_phase=True) if critical else dict(task,joint_index=j+1)
                return [dict(rule='tile',joint=joint,names=sorted(e['name'] for e in self.adjacency[joint]),rect=[0,0,n,n],choice=0,domain=domain)],sibling,[],dict(joint=joint,cut_domain=domain)
            return None
        if rule=='river_root':
            from .native_river_regions import root_path_choice, cells_to_rows
            from .native_orthogonal_river import build_root_band
            i,pindex,swap=task['edge_index'],task['path_index'],task['swap']
            if i>=len(self.spines):return None
            edge=self.spines[i];k=edge['grid_length']
            path=root_path_choice(n,k,pindex)
            if path is None:
                return [],dict(task,edge_index=i+1,path_index=0,swap=0),[],None
            sibling=(dict(task,swap=1) if not swap else dict(task,path_index=pindex+1,swap=0))
            try:band=build_root_band(n,k,path,spend=self.spend)
            except MetricPackingError as error:
                if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
                return [],sibling,[],None
            left,right=edge['start'],edge['end']
            banks=band['banks'][::(-1 if swap else 1)]
            row=owner_record(edge,left,(0,0,n,n),right,json_rectangles=True)
            row.update(kind='spine',owned_rectangles=band['owned_rectangles'],
                river_centerline=path,root_band_contours=band['root_band_contours'],
                contour_tracks=band['contour_tracks'],
                orthogonal_track_sources=band['track_sources'],
                orthogonal_ridges=[geometry._js(s) for s in band['ridges']])
            children=[]
            for joint,mask in zip((left,right),banks):
                names=sorted(e['name'] for e in self.adjacency[joint] if e['name']!=edge['name'])
                # Every terminal requires at least k² cells; descendants have
                # their own footprint checks in the existing branch grammar.
                if sum(self.by_name[name]['grid_length']**2 for name in names)>len(mask):
                    return [],sibling,[],None
                children.append(dict(rule='shape_tile',joint=joint,names=names,
                    cells=cells_to_rows(mask),choice=0))
            return children,sibling,[row],dict(spine_branch=edge['name'],
                orthogonal_root=True,path=path,bank_swap=swap)
        if rule=='exact_owner_root':
            index=task['joint_index']
            if index>=len(self.roots):return None
            joint=self.roots[index]
            names=sorted(e['name'] for e in self.adjacency[joint])
            return [dict(rule='seed_owner',joint=joint,names=names,seed_cursor=None)],dict(task,joint_index=index+1),[],dict(joint=joint,exact_owner_root=True)
        if rule=='auxiliary_root':
            from .native_auxiliary_strips import level_shift_root
            index,windex,bank=task['edge_index'],task['width_index'],task['bank']
            if index>=len(self.auxiliary_spines):return None
            edge=self.auxiliary_spines[index];physical=edge['grid_length']+2
            widths=sorted(range(1,n-physical),key=lambda w:(abs(2*w-(n-physical)),w))
            if windex>=len(widths):
                return [dict(task,edge_index=index+1,width_index=0,bank=0)],None,[],None
            width=widths[windex]
            row=level_shift_root(edge,n,width,bank=('start','end')[bank])
            sibling=dict(task,bank=1) if not bank else dict(task,width_index=windex+1,bank=0)
            children=[dict(rule='bank',joint=joint,names=sorted(e['name'] for e in self.adjacency[joint] if e['name']!=edge['name']),rect=list(rect),order_index=-1)
                for joint,rect in ((edge['start'],(0,0,width,n)),(edge['end'],(width+physical,0,n,n)))]
            return children,sibling,[row],dict(spine_branch=edge['name'],width=width,auxiliary_root=True)
        if rule=='flap_pattern_seed':
            from .native_flap_patterns import next_flap_pattern_seed
            choice=next_flap_pattern_seed(self.tree,n,task.get('seed_cursor'),spend=self.spend)
            if choice is None:return None
            seed,cursor=choice
            return seed['children'],dict(task,seed_cursor=cursor),seed['owners'],seed['root']
        if rule in ('stack_seed','star_reflection_seed','star_occupied_seed'):
            if rule=='stack_seed':
                from .native_stack_placement import next_stack_seed as next_seed
            elif rule=='star_reflection_seed':
                from .native_star_reflection_seed import next_star_reflection_seed as next_seed
            else:
                from .native_star_occupied_seed import next_star_occupied_seed as next_seed
            choice=next_seed(self.tree,n,deepcopy(task.get('seed_cursor')),spend=self.spend)
            if choice is None:return None
            seed,cursor=choice
            return seed['children'],dict(task,seed_cursor=cursor),seed['owners'],seed['root']
        if rule=='mirror_completed_bank':
            from .native_mirrored_bank_seed import reflect_completed_bank
            rows=reflect_completed_bank(self.tree,n,owners,task,spend=self.spend)
            if rows is None:
                self.state['unsupported_mirror_source_classes']=self.state.get('unsupported_mirror_source_classes',0)+1
                return None
            return [],None,rows,None
        if rule=='mirrored_bank_choice':
            from .native_mirrored_bank_seed import next_mirrored_bank_choice
            decision,cursor=next_mirrored_bank_choice(self.tree,n,task,owners,
                deepcopy(task.get('mirror_cursor')),spend=self.spend)
            sibling=dict(task,mirror_cursor=cursor)
            if decision is None:
                return None if cursor.get('exhausted') else ([sibling],None,[],None)
            # The typed reflection stays local to this original orbit. Other
            # siblings may legally choose asymmetric source constructions.
            return decision['children'],sibling,decision['owners'],None
        if rule=='axis_filler_seed':
            from .native_axis_fillers import next_axis_filler_seed
            choice=next_axis_filler_seed(self.tree,n,deepcopy(task.get('seed_cursor')),spend=self.spend)
            if choice is None:return None
            recipe,cursor=choice
            return [],dict(task,seed_cursor=cursor),recipe['allocations'],dict(
                joint=recipe['joint'],reflection=recipe['reflection'],axis_filler_recipe=recipe)
        if rule=='reserve_axis_run':
            from .native_axis_fillers import next_axis_reservation
            from .native_river_regions import cells_to_rows
            choice=next_axis_reservation(map(tuple,task['cells']),n,
                deepcopy(task.get('reservation_cursor')),self.spend)
            if choice is None:return None
            rect,cursor=choice
            remaining=set(map(tuple,task['cells']))-{(x,y)
                for x in range(rect[0],rect[2]) for y in range(rect[1],rect[3])}
            root=deepcopy(root_metadata or {})
            root.setdefault('pending_joint_auxiliary_reservations',[]).append(
                dict(joint_hint=task['joint'],rect=list(rect)))
            child=dict(rule='shape_tile',joint=task['joint'],names=task['names'],
                cells=cells_to_rows(remaining),choice=0)
            return [child],dict(task,reservation_cursor=cursor),[],root
        if rule=='complete_axis_reservations':
            from .native_residual_axis_fillers import next_residual_axis_fillers
            from .native_axis_contact_fields import SourceContactFieldUnknown
            root=deepcopy(root_metadata or {})
            reservations=root.pop('pending_joint_auxiliary_reservations',[])
            try:
                choice=next_residual_axis_fillers(self.tree,n,owners,reservations,
                    deepcopy(task.get('residual_cursor')),self.spend,root_metadata=root)
            except SourceContactFieldUnknown as error:
                # This source-field class lacks an attachment witness. It is
                # unresolved, never a physical-impossibility/cache negative.
                diagnostics=self.state.setdefault('unresolved_source_productions',{})
                reason=str(error);diagnostics[reason]=diagnostics.get(reason,0)+1
                return None
            except MetricPackingError as error:
                if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
                self.state['rejected_axis_reservation_sources']=self.state.get('rejected_axis_reservation_sources',0)+1
                return None
            if choice is None:return None
            recipe,cursor=choice
            root['axis_filler_recipe']=recipe
            return [],dict(task,residual_cursor=cursor),[],root
        if rule=='terminal_pocket_cover':
            from .native_pocket_cover_cache import NativePocketCoverCache
            if self.pocket_cover_cache is None:self.pocket_cover_cache=NativePocketCoverCache()
            branches=tuple((name,self.by_name[name]['grid_length']) for name in task['names'])
            if any(len(self.adjacency[self.other(self.by_name[name],task['joint'])])!=1
                   for name in task['names']):
                raise MetricPackingError('INVALID_REQUEST: terminal pocket cover contains an internal branch')
            result=self.pocket_cover_cache.next_layout(map(tuple,task['cells']),branches,n,self.spend,
                cursor=deepcopy(task.get('pocket_cursor')),
                origin_cursor=deepcopy(task.get('pocket_origin_cursor')),cooperative=True)
            diagnostics=self.state.setdefault('terminal_pocket_cover_results',{})
            label='CACHE_HIT' if result['cache_hit'] else result['status']
            diagnostics[label]=diagnostics.get(label,0)+1
            if result['status']=='EXHAUSTED':return None
            if result['status']=='PENDING':
                return [dict(task,pocket_cursor=result['cursor'])],None,[],None
            # Only cover geometry is reused. Every original chart and its
            # contacts with the actual outside owners are admitted anew.
            children=[dict(rule='terminal_branch',name=name,joint=task['joint'],rect=rect,chart=0)
                for name,rect in result['layout']]
            sibling=dict(task,pocket_cursor=result['cursor'],pocket_origin_cursor=result['cursor'])
            return children,sibling,[],None
        if rule=='seed_owner':
            from .native_bank_frontier import next_seed_rectangle
            from .native_river_regions import cells_to_rows
            choice=next_seed_rectangle(task['names'],self.by_name,n,task.get('seed_cursor'),self.spend,
                branch_priority=self.branch_priority)
            if choice is None:return None
            name,rect,cursor=choice
            sibling=dict(task,seed_cursor=cursor)
            terminal=len(self.adjacency[self.other(self.by_name[name],task['joint'])])==1
            if allow_occupied and terminal:
                from .native_terminal_charts import terminal_chart_choice
                proposal=terminal_chart_choice(self.by_name[name],task['joint'],rect,n,0,self.spend)
            elif allow_occupied:proposal=collar_region(tuple(rect),n,self.by_name[name]['grid_length'])
            else:proposal=self.feasibility.branch(name,task['joint'],tuple(rect))
            if proposal is None:
                return [],sibling,[],None
            footprint={(x,y) for x in range(rect[0],rect[2]) for y in range(rect[1],rect[3])}
            rest=sorted(set(task['names'])-{name})
            available={(x,y) for x in range(n) for y in range(n)}-footprint
            return [dict(rule='terminal_branch' if allow_occupied and terminal else 'branch',name=name,joint=task['joint'],rect=rect,chart=0),
                dict(rule='shape_tile',joint=task['joint'],names=rest,cells=cells_to_rows(available),choice=0)],sibling,[],None
        if rule=='shape_tile':
            from .native_bank_frontier import next_bank_rectangle, terminal_mask_fit
            from .native_river_regions import cells_to_rows
            cells=frozenset(map(tuple,task['cells']));names=tuple(task['names'])
            if not names:return ([],None,[],None) if not cells else None
            if not cells:return None
            index=task['choice']
            nested=(len(names)==1 and len(self.adjacency[self.other(self.by_name[names[0]],task['joint'])])>1)
            def following_rectangle(**updates):
                next_task=dict(task,**updates)
                # A sole leaf must consume this entire mask. Exhaust its
                # direct rectangle choices before considering a bent owner;
                # partial rectangles cannot create useful sibling space here.
                sole_leaf=(len(names)==1 and not nested)
                if allow_occupied and not sole_leaf:
                    if not task.get('seed_done'):next_task['rule']='seed_sibling'
                    elif not task.get('occupied_done',False):next_task['rule']='occupied_branch'
                return next_task
            if nested and index==0:
                return [dict(rule='mask_branch',name=names[0],joint=task['joint'],cells=task['cells'])],following_rectangle(choice=1),[],None
            all_terminal=all(len(self.adjacency[self.other(self.by_name[name],task['joint'])])==1 for name in names)
            fits=allow_occupied or not all_terminal or terminal_mask_fit(cells,names,self.by_name,n,self.spend)
            choice=None
            if fits:
                cursor=task.get('bank_cursor')
                # Old saved cursors predate geometric loop positions. Migrate
                # their one active ordinal once; new siblings retain the
                # returned loop cursor and never replay earlier rectangles.
                legacy=max(0,index-int(nested)) if 'bank_cursor' not in task else 0
                for _ in range(legacy):
                    skipped=next_bank_rectangle(cells,names,self.by_name,n,cursor,self.spend,
                        branch_priority=self.branch_priority)
                    if skipped is None:break
                    _,_,cursor=skipped
                choice=next_bank_rectangle(cells,names,self.by_name,n,cursor,self.spend,
                    branch_priority=self.branch_priority)
            if choice is None:
                if allow_occupied:
                    if not task.get('seed_done'):
                        return [dict(task,rule='seed_sibling',rect_done=True)],None,[],None
                    if not task.get('occupied_done',False):
                        return [dict(task,rule='occupied_branch',rect_done=True)],None,[],None
                return None
            name,rect,cursor=choice
            sibling=following_rectangle(choice=index+1,bank_cursor=cursor)
            terminal=len(self.adjacency[self.other(self.by_name[name],task['joint'])])==1
            if allow_occupied and terminal:
                from .native_terminal_charts import terminal_chart_choice
                proposal=terminal_chart_choice(self.by_name[name],task['joint'],rect,n,0,self.spend)
            elif allow_occupied:proposal=collar_region(tuple(rect),n,self.by_name[name]['grid_length'])
            else:proposal=self.feasibility.branch(name,task['joint'],tuple(rect))
            if proposal is None:
                return [],sibling,[],None
            footprint={(x,y) for x in range(rect[0],rect[2]) for y in range(rect[1],rect[3])}
            rest=tuple(other for other in names if other!=name)
            if not rest and footprint!=cells:return [],sibling,[],None
            following=dict(rule='shape_tile',joint=task['joint'],names=list(rest),cells=cells_to_rows(cells-footprint),choice=0)
            return [dict(rule='terminal_branch' if allow_occupied and terminal else 'branch',name=name,joint=task['joint'],rect=rect,chart=0),following],sibling,[],None
        if rule=='seed_sibling':
            from .native_bank_frontier import next_seed_rectangle
            from .native_river_regions import cells_to_rows,partial_branch_contacts
            names=tuple(task['names']);cells=frozenset(map(tuple,task['cells']))
            if len(names)<2:
                return [dict(task,rule='occupied_branch',seed_done=True)],None,[],None
            choice=next_seed_rectangle(names,self.by_name,n,task.get('extra_seed_cursor'),self.spend,
                branch_priority=self.branch_priority)
            if choice is None:
                if task.get('occupied_done'):
                    return None if task.get('rect_done') else ([dict(task,rule='shape_tile',seed_done=True)],None,[],None)
                return [dict(task,rule='occupied_branch',seed_done=True)],None,[],None
            name,rect,cursor=choice
            resume=dict(task,extra_seed_cursor=cursor)
            footprint={(x,y) for x in range(rect[0],rect[2]) for y in range(rect[1],rect[3])}
            anchor=min(cells,key=lambda p:(p[1],p[0]))
            if not footprint<=cells or anchor in footprint:return [resume],None,[],None
            terminal=len(self.adjacency[self.other(self.by_name[name],task['joint'])])==1
            if terminal:
                from .native_terminal_charts import terminal_chart_choice
                row=terminal_chart_choice(self.by_name[name],task['joint'],rect,n,0,self.spend)
                proposal=None if row is None else (row,)
            else:
                edge=self.by_name[name];endpoint=self.other(edge,task['joint'])
                region=collar_region(tuple(rect),n,edge['grid_length'])
                if region is None:proposal=None
                else:
                    row=owner_record(edge,task['joint'],rect,endpoint,json_rectangles=True)
                    row['owned_rectangles']=[list(r) for r in region[1]]
                    proposal=(row,)
            if proposal is None or not partial_branch_contacts(proposal[0],owners,n,self.spend):
                return [resume],None,[],None
            rest=sorted(set(names)-{name})
            children=[dict(rule='terminal_branch' if terminal else 'branch',name=name,joint=task['joint'],rect=rect,chart=0),
                dict(rule='shape_tile',joint=task['joint'],names=rest,
                    cells=cells_to_rows(cells-footprint),choice=0)]
            next_rule=('seed_sibling' if task.get('rect_done') else 'shape_tile') if task.get('occupied_done') else 'occupied_branch'
            return children,dict(resume,rule=next_rule),[],None
        if rule=='terminal_branch':
            from .native_terminal_charts import terminal_chart_choice
            from .native_river_regions import partial_branch_contacts
            row=terminal_chart_choice(self.by_name[task['name']],task['joint'],
                task['rect'],n,task.get('chart',0),self.spend)
            if row is None:return None
            sibling=dict(task,chart=task.get('chart',0)+1)
            if not partial_branch_contacts(row,owners,n,self.spend):return [],sibling,[],None
            return [],sibling,[row],None
        if rule=='occupied_branch':
            from .native_bank_frontier import prioritize_connecting_names
            from .native_occupied_paths import occupied_bank_band_next
            from .native_river_regions import cells_to_rows, partial_branch_contacts
            names=prioritize_connecting_names(task['names'],self.branch_priority)
            edge_index=task.get('occupied_edge_index',0)
            if edge_index>=len(names):
                if task.get('rect_done'):
                    return None if task.get('seed_done') else ([dict(task,rule='seed_sibling',occupied_done=True)],None,[],None)
                return [dict(task,rule='shape_tile',occupied_done=True)],None,[],None
            name=names[edge_index];edge=self.by_name[name];joint=task['joint']
            endpoint=self.other(edge,joint);terminal=len(self.adjacency[endpoint])==1
            band,cursor=occupied_bank_band_next(n,edge['grid_length'],task['cells'],
                cursor=deepcopy(task.get('occupied_cursor')),terminal=terminal,spend=self.spend,cooperative=True)
            if band is None:
                if not cursor.get('exhausted',False):
                    return [dict(task,occupied_cursor=cursor)],None,[],None
                return [dict(task,occupied_edge_index=edge_index+1,occupied_cursor=None)],None,[],None
            resume=dict(task,occupied_cursor=cursor)
            sibling=(dict(resume,rule='seed_sibling') if not task.get('seed_done') else resume) if task.get('rect_done') else dict(resume,rule='shape_tile')
            child=frozenset(band['child_cells']);remaining=frozenset(band['sibling_cells'])
            rest=tuple(other for other in names if other!=name)
            if bool(rest)!=bool(remaining) or (terminal and child) or (not terminal and not child):
                return [],sibling,[],None
            footprint={(x,y) for x0,y0,x1,y1 in band['owned_rectangles']
                for x in range(x0,x1) for y in range(y0,y1)}
            subtree=footprint|child;xs,ys=zip(*subtree)
            row=owner_record(edge,joint,(min(xs),min(ys),max(xs)+1,max(ys)+1),
                None if terminal else endpoint,json_rectangles=True)
            row.update(owned_rectangles=band['owned_rectangles'],cell_river_paths=band['cell_river_paths'],
                contour_tracks=band['contour_tracks'],occupied_available_cells=task['cells'],
                occupied_child_cells=cells_to_rows(child),occupied_sibling_cells=cells_to_rows(remaining),
                occupied_variant=band['candidate_variant'],occupied_hairpin=band['candidate_hairpin'])
            if 'cell_river_corner_endpoint_ridges' in band:
                row['cell_river_corner_endpoint_ridges']=band['cell_river_corner_endpoint_ridges']
            if not partial_branch_contacts(row,owners,n,self.spend):return [],sibling,[],None
            children=[]
            if not terminal:
                child_names=sorted(e['name'] for e in self.adjacency[endpoint] if e['name']!=name)
                children.append(dict(rule='shape_tile',joint=endpoint,names=child_names,
                    cells=cells_to_rows(child),choice=0))
            if rest:children.append(dict(rule='shape_tile',joint=joint,names=list(rest),
                cells=cells_to_rows(remaining),choice=0))
            return children,sibling,[row],None
        if rule=='mask_branch':
            from .native_hugging_river import build_nested_band
            from .native_river_regions import cells_to_rows
            edge=self.by_name[task['name']];joint=task['joint'];endpoint=self.other(edge,joint)
            cells=frozenset(map(tuple,task['cells']))
            try:band=build_nested_band(n,edge['grid_length'],cells,spend=self.spend)
            except MetricPackingError as error:
                if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
                return None
            xs,ys=zip(*cells)
            row=owner_record(edge,joint,(min(xs),min(ys),max(xs)+1,max(ys)+1),endpoint,json_rectangles=True)
            row.update(owned_rectangles=band['owned_rectangles'],
                river_centerline=band['river_centerline'],root_band_contours=band['root_band_contours'],
                contour_tracks=band['contour_tracks'],orthogonal_parent_contour=band['orthogonal_parent_contour'],
                orthogonal_available_cells=task['cells'],orthogonal_track_sources=band['track_sources'],
                orthogonal_ridges=[geometry._js(s) for s in band['ridges']])
            names=sorted(e['name'] for e in self.adjacency[endpoint] if e['name']!=edge['name'])
            return [dict(rule='shape_tile',joint=endpoint,names=names,
                cells=cells_to_rows(band['residual_cells']),choice=0)],None,[row],None
        if rule=='bank':
            from .native_bank_frontier import prioritize_connecting_names
            names=tuple(task['names']);joint=task['joint']
            if not allow_occupied and not self.feasibility.pocket_fits(names,task['rect'],joint):
                return None
            def signature(name):
                e=self.by_name[name];return (len(self.adjacency[self.other(e,joint)])==1,e['grid_length'],name)
            ordered=sorted(names,key=signature)
            preferred=tuple(ordered[:1]+ordered[2:]+ordered[1:2]) if len(ordered)>2 else tuple(ordered)
            preferred=prioritize_connecting_names(preferred,self.branch_priority)
            index=task['order_index']
            if index==-1:order=preferred;next_index=0
            else:
                while index<factorial(len(names)) and _permutation(names,index)==preferred:index+=1
                if index>=factorial(len(names)):return None
                order=_permutation(names,index);next_index=index+1
            rect=task['rect']
            return [dict(rule='fill',joint=joint,order=list(order),rect=rect,index=0,y=rect[1],top=rect[1]+1)],dict(task,order_index=next_index),[],None
        if rule=='fill':
            index=task['index'];rect=task['rect'];order=task['order'];y=task['y'];remaining=len(order)-index
            if remaining==0:
                return ([],None,[],None) if y==rect[3] else None
            if not allow_occupied and not self.feasibility.pocket_fits(
                    tuple(order[index:]),(rect[0],y,rect[2],rect[3]),task['joint']):
                return None
            top=rect[3] if remaining==1 else task['top']
            if top>rect[3]-(remaining-1):return None
            following=dict(rule='fill',joint=task['joint'],order=order,rect=rect,index=index+1,y=top,top=top+1)
            sibling=None if remaining==1 else dict(task,top=top+1)
            return [dict(rule='branch',name=order[index],joint=task['joint'],rect=[rect[0],y,rect[2],top]),following],sibling,[],None
        if rule=='branch':
            edge=self.by_name[task['name']];joint=task['joint'];rect=task['rect'];endpoint=self.other(edge,joint)
            if not allow_occupied and self.feasibility.branch(task['name'],task['joint'],tuple(rect)) is None:return None
            row=owner_record(edge,joint,rect,json_rectangles=True)
            if len(self.adjacency[endpoint])==1:
                if self.terminal_surplus:
                    from .native_terminal_charts import terminal_chart_choice
                    index=task.get('chart_index',0)
                    row=terminal_chart_choice(edge,joint,rect,n,index,self.spend)
                    if row is None:return None
                    return [],dict(task,chart_index=index+1),[row],None
                return ([],None,[row],None) if geometry._depth(rect,n)==edge['grid_length'] else None
            region=collar_region(rect,n,edge['grid_length'])
            if region is None:return None
            inner,owned=region
            row.update(kind='river',child_joint=endpoint,inner_rect=list(inner),owned_rectangles=[list(r) for r in owned])
            names=sorted(e['name'] for e in self.adjacency[endpoint] if e['name']!=edge['name'])
            if allow_occupied:
                from .native_river_regions import cells_to_rows,partial_branch_contacts
                if not partial_branch_contacts(row,owners,n,self.spend):return None
                available={(x,y) for x in range(inner[0],inner[2]) for y in range(inner[1],inner[3])}
                return [dict(rule='shape_tile',joint=endpoint,names=names,cells=cells_to_rows(available),choice=0)],None,[row],None
            return [dict(rule='tile',joint=endpoint,names=names,rect=list(inner),choice=0),dict(rule='joint_check',joint=endpoint,rect=list(inner),owner_start=len(owners)+1)],None,[row],None
        if rule=='joint_check':
            return ([],None,[],None) if geometry._joint_connected(owners[task['owner_start']:],task['joint'],task['rect'],n) else None
        if rule=='tile':
            domain=task.get('domain','fine')
            if self.feasibility.tile(tuple(task['names']),tuple(task['rect']),task['joint'],domain) is None:return None
            names=tuple(task['names']);rect=task['rect'];joint=task['joint']
            if len(names)==1:return [dict(rule='branch',name=names[0],joint=joint,rect=rect)],None,[],None
            if not names:return None
            all_terminal = all(len(self.adjacency[self.other(self.by_name[name],joint)])==1 for name in names)
            if domain in ('critical','fine_priority') or self.square_tips and all_terminal:
                choice=self.feasibility.critical_root_choice(names,tuple(rect),task['choice'],domain)
                if choice is None:return None
                left,right,axis,cut=choice
                a,b=list(rect),list(rect);a[axis+2]=b[axis]=cut
                return [dict(rule='tile',joint=joint,names=list(left),rect=a,choice=0,domain=domain),dict(rule='tile',joint=joint,names=list(right),rect=b,choice=0,domain=domain)],dict(task,choice=task['choice']+1),[],None
            # The integer choice encodes count, group rank, axis, cut and
            # orientation. Unranking jumps directly to the next local choice.
            # The first name is only a canonical anchor for unordered groups.
            # Rank connecting owner slots here without changing the available
            # partitions, integer cuts or both orientations of every partition.
            from .native_bank_frontier import prioritize_connecting_names
            names=prioritize_connecting_names(names,self.branch_priority)
            index=task['choice'];rest=names[1:];count=0
            cuts=(rect[2]-rect[0]-1)+(rect[3]-rect[1]-1)
            if cuts<=0:return None
            span=2*cuts
            while count<len(rest):
                size=comb(len(rest),count)*span
                if index<size:break
                index-=size;count+=1
            if count>=len(rest):return None
            group_rank,within=divmod(index,span);cut_index,swap=divmod(within,2)
            axis=0 if cut_index<rect[2]-rect[0]-1 else 1
            if axis:cut_index-=rect[2]-rect[0]-1
            cut=rect[axis]+1+cut_index
            low=tuple(sorted((names[0],)+_unrank_combination(rest,count,group_rank)))
            high=tuple(name for name in names if name not in low)
            left,right=(high,low) if swap else (low,high)
            a,b=list(rect),list(rect);a[axis+2]=b[axis]=cut
            return [dict(rule='tile',joint=joint,names=list(left),rect=a,choice=0),dict(rule='tile',joint=joint,names=list(right),rect=b,choice=0)],dict(task,choice=task['choice']+1),[],None
        raise MetricPackingError('INVALID_REQUEST: unknown local allocation cursor rule')

    def next_layout(self):
        while self.state['frontier']:
            # Retain the first existing root proposal. Once it returns a
            # candidate or exhausts its children, give the genuinely different
            # river family a turn before another straight-root variant.
            if self.state.get('active_family') is not None:
                active=self.state['active_family']
                def family(frame):return frame.get('family','rectangular')
                def next_family(current):
                    order=self.family_order
                    present={family(frame) for frame in self.state['frontier']}
                    if current not in order:return sorted(present)[0]
                    start=order.index(current)
                    return next((order[(start+i)%len(order)] for i in range(1,len(order)+1)
                        if order[(start+i)%len(order)] in present),current)
                indices=[i for i,f in enumerate(self.state['frontier']) if family(f)==active]
                if indices:
                    top=self.state['frontier'][indices[-1]]
                    unlocked=self.state.get('orthogonal_scheduler_unlocked',False)
                    if not unlocked and (self.state['layout_index']>0 or
                            (self.state.get('root_proposals',0)>0 and top['tasks'] and top['tasks'][0]['rule']=='root')):
                        self.state['orthogonal_scheduler_unlocked']=True
                        self.state['family_slice_start']=self.state['charged_work']
                        active=next_family(active)
                    elif unlocked and self.state['charged_work']-self.state.get('family_slice_start',0)>=512:
                        active=next_family(active)
                        self.state['family_slice_start']=self.state['charged_work']
                if not indices:active=next_family(active)
                self.state['active_family']=active
                indices=[i for i,f in enumerate(self.state['frontier']) if family(f)==active]
                selected=indices[-1] if indices else len(self.state['frontier'])-1
            else:selected=len(self.state['frontier'])-1
            current=self.state['frontier'][selected]
            if not current['tasks']:
                if (current['root'].get('pending_joint_auxiliary_reservations') and
                        current['root'].get('axis_filler_recipe') is None):
                    self.state['frontier'][selected]=dict(current,
                        tasks=[dict(rule='complete_axis_reservations',residual_cursor=None)])
                    continue
                self.spend()
                try:
                    if current['root'].get('axis_filler_recipe') is not None:
                        from .native_axis_fillers import axis_filler_source_interfaces
                        recipe=current['root']['axis_filler_recipe']
                        if recipe['source_tree']!=self.tree or recipe['allocations']!=current['owners']:
                            raise MetricPackingError('axis filler recipe changed complete original owner decisions')
                        interfaces=axis_filler_source_interfaces(recipe,self.n,spend=self.spend)
                    else:
                        # Signed admission independently requires an exact
                        # mapped-joint witness for disconnected source banks.
                        disconnected_source=(current['root'].get('stack_seed',False) or
                            any(row.get('cell_river_paths') for row in current['owners']))
                        interfaces=geometry._interfaces(current['owners'],self.n,
                            require_joint_connected=not disconnected_source)
                except MetricPackingError as error:
                    if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
                    self.state['frontier'].pop(selected);continue
                from .native_source_choice import source_choice_key,legacy_footprint_key,uses_legacy_source_rules
                key=source_choice_key(current['owners'],current['root'])
                self.state['frontier'].pop(selected)
                if key in self.state['seen']:continue
                if (uses_legacy_source_rules(current['owners'],current['root']) and
                        legacy_footprint_key(current['owners']) in self.state.get('legacy_seen_footprints',())):
                    continue
                self.state['seen'].append(key);self.state['layout_index']+=1
                self.state['last_layout_family']=current.get('family','rectangular')
                return current['owners'],interfaces,current['root'],current['path']
            task=current['tasks'][0];following=current['tasks'][1:]
            alternatives=[]
            if (current.get('family')=='occupied' and
                    task['rule']=='shape_tile' and task.get('names') and
                    not task.get('mirror_scheduled')):
                # Retain the ordinary first choice, followed by a finite
                # paired-bank alternative for exactly this mask and prefix.
                # Both siblings keep their own authoritative continuation.
                task=dict(task,mirror_scheduled=True)
                alternatives.append(dict(current,tasks=[dict(task,
                    rule='mirrored_bank_choice',mirror_cursor=None)]+following))
            if (current.get('family')=='occupied' and task['rule']=='shape_tile' and
                    task.get('names') and not task.get('reservation_scheduled')):
                task=dict(task,reservation_scheduled=True)
                alternatives.append(dict(current,tasks=[dict(task,
                    rule='reserve_axis_run',reservation_cursor=None)]+following))
            if (current.get('family')=='occupied' and task['rule']=='shape_tile' and
                    len(task.get('names',()))>1 and not task.get('pocket_cover_scheduled') and
                    all(len(self.adjacency[self.other(self.by_name[name],task['joint'])])==1
                        for name in task['names'])):
                task=dict(task,pocket_cover_scheduled=True)
                alternatives.append(dict(current,tasks=[dict(task,rule='terminal_pocket_cover',
                    pocket_cursor=None,pocket_origin_cursor=None)]+following))
            # Keep the active task on the persisted stack until all charged
            # local work succeeds. An interruption cannot drop that decision.
            self.spend();choice=self._choices(task,current['owners'],
                allow_occupied=current.get('family')=='occupied',
                root_metadata=current['root'])
            self.state['frontier'].pop(selected)
            if choice is None:
                for alternative in alternatives:self.state['frontier'].insert(selected,alternative)
                continue
            children,sibling,added,root=choice
            if sibling is not None:
                self.state['frontier'].insert(selected,dict(current,tasks=[sibling]+following))
                selected+=1
            for alternative in alternatives:
                self.state['frontier'].insert(selected,alternative)
                selected+=1
            # A root exhaustion transition advances only the root choice.
            if (task['rule'] in ('root','river_root') or
                    (task['rule'] in ('shape_tile','occupied_branch','seed_owner','terminal_branch') and sibling is not None)) and not children and not added and root is None:
                continue
            # The construction trail records accepted material decisions.
            # Cooperative cursor/phase advances remain in the authoritative
            # pending tasks; duplicating each full bank/walk snapshot here can
            # turn a small frontier into tens of megabytes on JSON resume.
            path=current['path']
            cursor_only=not added and root is None and sibling is None and len(children)<=1
            if cursor_only:
                self.state['cursor_only_transitions']=self.state.get('cursor_only_transitions',0)+1
            else:
                step={key:deepcopy(value) for key,value in task.items()
                    if key!='cells' and not key.endswith('_cursor')}
                if added:step['accepted_original_edges']=[row['branch'] for row in added]
                selected_children=[dict(name=child['name'],rect=child.get('rect'))
                    for child in children if child.get('rule') in ('branch','terminal_branch')]
                if selected_children:step['selected_original_children']=selected_children
                path=path+[step]
            self.state['frontier'].insert(selected,dict(tasks=children+following,
                owners=current['owners']+added,path=path,root=root or current['root'],
                **({'family':current['family']} if 'family' in current else {})))
        raise StopIteration

    def source_emitted(self):
        """Share a source-output cap as well as charged work across families.

        Call only after the complete source emitter succeeds. Its validation
        work still belongs to the emitting family; numeric/rejected choices
        cannot consume another family's source turn.
        """
        current=self.state.get('last_layout_family',self.state.get('active_family','rectangular'))
        counts=self.state.setdefault('source_family_yields',{})
        counts[current]=counts.get(current,0)+1
        self.state['last_emitted_family']=current
        present={frame.get('family','rectangular') for frame in self.state['frontier']}
        if present:
            order=self.family_order
            start=order.index(current) if current in order else -1
            following=next((order[(start+i)%len(order)] for i in range(1,len(order)+1)
                if order[(start+i)%len(order)] in present),sorted(present)[0])
            self.state['active_family']=following
        self.state['orthogonal_scheduler_unlocked']=True
        self.state['family_slice_start']=self.state['charged_work']

    def cursor(self):
        return deepcopy(self.state)

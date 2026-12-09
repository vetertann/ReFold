"""Opt-in square-paper bank packing with explicit unit contour tracks.

The finite grammar composes native terminal charts, connected offset collars
and occupied-bank cell paths on actual paper masks. A straight connecting strip
with two row banks remains the preferred first production. Original-subtree
reflection and typed residual paper are retained alternatives on eligible banks.
This construction family is not arbitrary packing.
No reference packing, CP, branch labels or upstream code is used at runtime.
"""
from __future__ import annotations

from copy import deepcopy

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import GRID_CAP, MetricPackingError, MetricRectangularPacking
from .regional_pleats import Packing
from . import internal_edge_allocation as old
from .native_allocation_frontier import OwnerAllocationFrontier

VERSION = 'native_contour_wrap_v1'
METHOD = 'native full-square two-bank contour-track packing v1'


def build_native_contour_packing(tree, *, square_grid_size, max_search_states=200_000,
                                 progress_callback=None, square_tips=False,
                                 edge_first_body=False, terminal_surplus=False, corigami_branch_order=False, corigami_order_source=None,
                                 deadline_monotonic=None):
    search = iter_native_contour_packings(tree, square_grid_size=square_grid_size,
        max_search_states=max_search_states, progress_callback=progress_callback,
        square_tips=square_tips, edge_first_body=edge_first_body, terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order, corigami_order_source=corigami_order_source,
        deadline_monotonic=deadline_monotonic)
    try:
        return next(search)['packing']
    except StopIteration as finished:
        error=MetricPackingError('UNSUPPORTED_DOMAIN: no complete local owner-region packing')
        error.packing_failure_kind = 'no_layout'
        final=finished.value or {}
        error.search_diagnostics=dict(result='UNSUPPORTED_DOMAIN',charged_work=final.get('charged_work',0),work_limit=max_search_states)
        if final.get('square_size_prefilter'):
            error.search_diagnostics['square_size_prefilter']=final['square_size_prefilter']
        raise error
    finally:
        search.close()


def iter_native_contour_packings(tree, *, square_grid_size, max_search_states=200_000,
        progress_callback=None, deadline_monotonic=None, start_after_cursor=None, budget=None,
        square_tips=False, edge_first_body=False, terminal_surplus=False, corigami_branch_order=False, corigami_order_source=None):
    """Continue the same local DFS; every yielded cursor contains pending siblings."""
    n=square_grid_size
    if type(n) is not int or not 1 <= n <= GRID_CAP:
        raise MetricPackingError('native contour packing needs an explicit supported square')
    if progress_callback is not None and not callable(progress_callback):
        raise MetricPackingError('native allocation progress callback must be callable')
    def progress(value):
        if budget is not None:budget.work()
        if progress_callback is not None:progress_callback(value)
    pocket_cache=getattr(budget,'native_pocket_cover_cache',None) if budget is not None else None
    if pocket_cache is None and budget is not None:
        from .native_pocket_cover_cache import NativePocketCoverCache
        pocket_cache=NativePocketCoverCache()
        budget.native_pocket_cover_cache=pocket_cache
    search=OwnerAllocationFrontier(tree,n,max_search_states,progress,
        deadline_monotonic,start_after_cursor,pocket_cover_cache=pocket_cache,
        square_tips=square_tips, edge_first_body=edge_first_body, terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order, corigami_order_source=corigami_order_source)
    try:
        previous=search.state['charged_work']
        while True:
            pending=search.state.get('pending_emission')
            if pending is not None:
                allocations,root,path=(deepcopy(pending[key]) for key in ('owners','root','path'))
                if root.get('axis_filler_recipe') is not None:
                    from .native_axis_fillers import axis_filler_source_interfaces
                    interfaces=axis_filler_source_interfaces(root['axis_filler_recipe'],n,spend=search.spend)
                else:interfaces=old._interfaces(allocations,n,require_joint_connected=not (
                    root.get('stack_seed',False) or any(row.get('cell_river_paths') for row in allocations)))
            else:
                try:allocations,interfaces,root,path=search.next_layout()
                except StopIteration:return search.cursor()
                # A charged source reconstruction may stop halfway. Retain this
                # complete owner decision on the same cursor until emission ends.
                search.state['pending_emission']=dict(owners=deepcopy(allocations),
                    root=deepcopy(root),path=deepcopy(path))
            spine=search.by_name[root['spine_branch']] if 'spine_branch' in root else None
            width=root.get('width');construction_root=root.get('joint',tree['root'])
            try:
                if root.get('axis_filler_recipe') is not None:
                    from .native_axis_filler_emission import emit_axis_filler_layout
                    built=emit_axis_filler_layout(tree,n,root['axis_filler_recipe'],
                        search.state['charged_work'],max_search_states,spend=search.spend)
                    if isinstance(root.get('reflection'),dict):
                        built.packing.recovery['reflection']=deepcopy(root['reflection'])
                else:
                    built=_emit_native_owner_layout(tree,n,deepcopy(allocations),interfaces,spine,width,
                        construction_root,search.state['charged_work'],max_search_states,spend=search.spend,root_metadata=root)
            except MetricPackingError as error:
                if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
                # A source/track failure rejects this actual material alternative;
                # pending local siblings remain available under the same budget.
                search.state.pop('pending_emission',None)
                continue
            search.state.pop('pending_emission',None)
            search.source_emitted()
            cursor=search.cursor()
            built.packing.recovery['search']['charged_work']=cursor['charged_work']
            built.packing.recovery['allocation_cut_policy']=cursor.get('ordering_policy','legacy_fine')
            built.packing.recovery['allocation_cut_domain']=root.get('cut_domain','fine')
            if square_tips:
                built.packing.recovery['options']['square_tips'] = True
            if terminal_surplus:
                built.packing.recovery['options']['terminal_surplus'] = True
            if edge_first_body:
                built.packing.recovery['options']['edge_first_body'] = True
                if root.get('body_strip_order') is not None:
                    built.packing.recovery['body_strip_order'] = deepcopy(root['body_strip_order'])
            if corigami_branch_order:
                built.packing.recovery['options']['corigami_branch_order'] = True
                built.packing.recovery['corigami_branch_order'] = deepcopy(cursor['corigami_branch_order'])
            if cursor.get('square_size_prefilter'):
                built.packing.recovery['square_size_prefilter']=deepcopy(cursor['square_size_prefilter'])
            built.packing.recovery['terminal_group_fit_diagnostics']=dict(
                search.feasibility.terminal_fit_counts,
                scope='current allocator invocation; local cache rebuilt on resume',
                rule=('disjoint terminal rectangles with exact REAL, paired or clipped return fronts: '
                      'every span>=reach and pocket area>=sum(reach²)' if terminal_surplus else
                      'disjoint REAL terminal rectangles: every span>=depth and pocket area>=sum(depth²)'))
            yield dict(packing=built,cursor=cursor,production_path=path,
                charged_work_delta=search.state['charged_work']-previous)
            previous=search.state['charged_work']
    finally:
        # Existing grammar caches may retain the instance; do not retain the
        # experimental per-request lookahead tables with it.
        search.feasibility.square_score_cache.clear()
        search.feasibility.square_choices_cache.clear()


def _emit_native_owner_layout(tree,n,allocations,interfaces,spine,width,construction_root,
                             charged,max_search_states,*,spend=None,root_metadata=None):
    joints=old._maximal_joint_hinges(interfaces)
    for allocation in allocations:
        allocation['root_sides']=[dict(joint=joint,p1=old._point(segment.p1),p2=old._point(segment.p2))
            for joint,owners,segment in interfaces if allocation['branch'] in owners]
        allocation['free_sides']=[dict(p1=old._point(p),p2=old._point(q))
            for rect in allocation['owned_rectangles'] for attached,p,q,_ in old._sides(rect,n) if not attached]
    boundary=[old._segment(p,q,'boundary') for p,q in (((0,0),(n,0)),((n,0),(n,n)),((n,n),(0,n)),((0,n),(0,0)))]
    tracks=[];track_sources=[];internal_sources=[];ridges=set()
    if any(row.get('auxiliary_strips') for row in allocations):
        from .native_auxiliary_strips import validate_level_shift_tree
        validate_level_shift_tree(allocations,tree)
    for row in allocations:
        if row.get('auxiliary_strips'):
            from .native_auxiliary_strips import level_shift_sources
            for source in level_shift_sources(row,n):
                if spend is not None:spend()
                line=old._segment(tuple(map(old.Q,source['p1'])),tuple(map(old.Q,source['p2'])),source['role'])
                if source['role']=='ridge':ridges.add(line)
                else:
                    tracks.append(line);internal_sources.append(dict(source,branch=row['branch']))
                    if source.get('joint') is not None:
                        joints[source['joint']]=tuple(joints.get(source['joint'],()))+(line,)
            if row['kind']=='flap' and all(s.get('construction_kind')=='stacking_unit_flap' for s in row['auxiliary_strips']):
                # This composite source already emitted original main-flap
                # ridges and auxiliary ridges separately from their real paper.
                continue
        if row.get('cell_river_paths') is not None:
            from .native_cell_river import build_cell_river
            band=build_cell_river(n,row['grid_length'],row['cell_river_paths'],spend=spend,
                corner_endpoint_ridges=row.get('cell_river_corner_endpoint_ridges',True))
            main_rectangles=row.get('metric_rectangles',row['owned_rectangles']) if row.get('auxiliary_strips') else row['owned_rectangles']
            if (main_rectangles!=band['owned_rectangles'] or
                    row['contour_tracks']!=band['contour_tracks']):
                raise MetricPackingError('occupied-bank river changed complete source paper')
            owned={(x,y) for x0,y0,x1,y1 in band['owned_rectangles']
                for x in range(x0,x1) for y in range(y0,y1)}
            available=set(map(tuple,row['occupied_available_cells']))
            child=set(map(tuple,row['occupied_child_cells']))
            sibling=set(map(tuple,row['occupied_sibling_cells']))
            auxiliary_child=set(map(tuple,row.get('occupied_auxiliary_child_cells',())))
            if auxiliary_child and not row.get('auxiliary_strips'):
                raise MetricPackingError('extra child-bank paper requires a typed auxiliary strip')
            if (owned&child or owned&sibling or child&sibling or owned|child|sibling!=available or
                    (child and frozenset(child|auxiliary_child) not in band['banks'])):
                raise MetricPackingError('occupied river lost a complete original child or sibling bank')
            ridges.update(band['ridges'])
            for source in band['track_sources']:
                tracks.append(old._segment(tuple(map(old.Q,source['p1'])),tuple(map(old.Q,source['p2'])),'hinge'))
                track_sources.append(dict(source,branch=row['branch']))
            for source in band['hairpin_sources']:
                tracks.append(old._segment(tuple(map(old.Q,source['p1'])),tuple(map(old.Q,source['p2'])),'hinge'))
                internal_sources.append(dict(source,branch=row['branch']))
            continue
        if row.get('river_centerline') is not None:
            # Reconstruct the deterministic ribbon from the retained
            # original-square path; do not trust stored ridge coordinates.
            from .native_orthogonal_river import build_root_band
            if row.get('orthogonal_available_cells') is not None:
                from .native_hugging_river import build_nested_band
                band=build_nested_band(n,row['grid_length'],row['orthogonal_available_cells'],spend=spend)
            else:band=build_root_band(n,row['grid_length'],row['river_centerline'],spend=spend)
            if (row['owned_rectangles']!=band['owned_rectangles'] or
                    row['contour_tracks']!=band['contour_tracks'] or
                    row['root_band_contours']!=band['root_band_contours']):
                raise MetricPackingError('orthogonal root ribbon changed complete source paper')
            ridges.update(band['ridges'])
            for source in band['track_sources']:
                tracks.append(old._segment(tuple(map(old.Q,source['p1'])),
                    tuple(map(old.Q,source['p2'])),'hinge'))
                track_sources.append(dict(source,branch=row['branch']))
            continue
        if row['kind']=='spine':continue
        ridges.update(old._ridge_segments(row,n))
        if row['kind']!='river':continue
        outer=tuple(row['outer_rect']);k=row['grid_length'];layers=[]
        for level in range(k):
            before,after=old._inner(outer,n,level),old._inner(outer,n,level+1)
            cells=set()
            for x0,y0,x1,y1 in old._collar(before,after):
                cells.update((x,y) for x in range(x0,x1) for y in range(y0,y1))
            if not cells:raise MetricPackingError('empty contour track')
            reached={next(iter(cells))};todo=list(reached)
            while todo:
                x,y=todo.pop()
                for p in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                    if p in cells and p not in reached:reached.add(p);todo.append(p)
            if reached!=cells:raise MetricPackingError('disconnected contour track')
            layers.append(cells)
        owned={(x,y) for x0,y0,x1,y1 in row['owned_rectangles'] for x in range(x0,x1) for y in range(y0,y1)}
        if set.union(*layers)!=owned or sum(map(len,layers))!=len(owned):
            raise MetricPackingError('contour tracks do not partition whole river')
        for level,(a,b) in enumerate(zip(layers,layers[1:]),1):
            if not any(q in b for x,y in a for q in ((x-1,y),(x+1,y),(x,y-1),(x,y+1))):
                raise MetricPackingError('adjacent contour tracks do not touch')
            inset=old._inner(outer,n,level)
            for attached,p,q,_ in old._sides(inset,n):
                if attached:
                    source=old._segment(p,q,'hinge');tracks.append(source)
                    track_sources.append(dict(branch=row['branch'],level=level,**old._js(source)))
        row['contour_tracks']=[dict(level=i,rectangles=[list(r) for r in old._collar(old._inner(outer,n,i),old._inner(outer,n,i+1))],unit_cells=len(cells)) for i,cells in enumerate(layers)]
    # Preserve every real original-owner join; merged contours are only the
    # semantic whole-joint description, never the physical source menu.
    original_hinges=[s for _,_,s in interfaces]
    all_hinges=original_hinges+tracks
    # The legacy helper removes a ridge when its midpoint merely touches a
    # hinge. Explicit contour corners deliberately have such intersections.
    # Suppress only ridges lying along a real hinge, not crossing one.
    ridges=old._merge_ridges([s for s in ridges if not any(
        old._on(s.p1,h) and old._on(s.p2,h) for h in all_hinges)],[])
    segments=tuple(sorted(set(boundary+all_hinges+ridges),key=lambda s:(s.p1,s.p2,s.role)))
    levels=({spine['start']:0,spine['end']:spine['grid_length']} if spine else {construction_root:0})
    for row in allocations:
        if row['kind']=='river':
            levels[row['child_joint']]=levels[row['parent_joint']]+row['grid_length']
    recovery=dict(method=METHOD,construction_family=VERSION,chart_version=VERSION,
                  source_tree=deepcopy(tree),source_to_grid_scale=5,construction_root=tree['root'],
                  joint_levels=levels,internal_edge_allocations=list(allocations),
                  native_contour_track_sources=track_sources,
                  **(dict(native_contour_internal_hinge_sources=internal_sources) if internal_sources else {}),
                  owner_pair_hinge_sources=[dict(joint=j,branches=list(pair),**old._js(s)) for j,pair,s in interfaces],
                  native_hinge_activity=[dict(p1=r['p1'],p2=r['p2'],activity='inactive',reason='longitudinal_track_boundary',branch=r['branch'],level=r['level']) for r in track_sources],
                  options=dict(allow_native_contour_wrap=True,square_grid_size=n,max_search_states=max_search_states),
                  search=dict(charged_work=charged,work_limit=max_search_states),
                  **(dict(spine_branch=spine['name'],
                        **(dict(orthogonal_root=True) if width is None else
                           dict(bank_widths=[width,n-next(a for a in allocations if a['branch']==spine['name']).get('physical_depth',spine['grid_length'])-width])))
                     if spine else dict(allocation_root_joint=construction_root)))
    if root_metadata is not None:
        for key in ('stack_seed','stack_attachment_witness_required','star_reflection_seed',
                    'star_occupied_seed','symmetry_line_obstacles','reflection','exact_owner_root',
                    'auxiliary_root','shaping_flap_pattern'):
            if key in root_metadata:
                value=root_metadata[key]
                if key=='reflection' and type(value) is bool:
                    recovery['pattern_reflection']=value
                elif key=='reflection' and not isinstance(value,dict):
                    raise MetricPackingError('source reflection must be a numeric reflection map')
                else:recovery[key]=deepcopy(value)
    return MetricRectangularPacking(Packing(segments,n,recovery),tuple(allocations),joints)

"""Retained alternatives for native straight strips and terminal pockets."""
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
from inspect import signature
import json
from time import monotonic

from .internal_boundary_fronts import leaf_charts
from .metric_rectangular_packing import GRID_CAP, MetricPackingError
from .native_axis_pocket_packing import POLICY, _emit, axis_pocket_domain
from .regional_pleats import RegionalPleatError
from .terminal_pocket_frontier import TerminalPocketFrontier
from . import stepped_allocation as stepped


def iter_axis_pocket_packings(tree, *, square_grid_size, options, max_search_states,
        deadline_monotonic=None, progress_callback=None, start_after_cursor=None, budget=None,
        square_tips=False, edge_first_body=False, corigami_branch_order=False):
    """Retain pending numeric and chart choices without replay on continuation."""
    domain = axis_pocket_domain(tree, options, allow_bilateral=True)
    n = square_grid_size
    if (domain is None or type(n) is not int or not 2 <= n <= GRID_CAP or
            (n % 2 and (not options.get('allow_odd_square') or
                        options.get('require_bilateral_axis_slabs')))):
        raise MetricPackingError('UNSUPPORTED_DOMAIN: axis strip pocket production is ineligible')
    if type(max_search_states) is not int or max_search_states < 1:
        raise MetricPackingError('finite pocket work limit must be a positive integer')
    resources = {'square_grid_size', 'grid_size_candidates', 'grid_search_deadline_monotonic',
        'internal_allocation_progress_callback', 'internal_allocation_max_search_states',
        'corigami_branch_order', 'corigami_order_source', 'corigami_order_deadline'}
    from .metric_rectangular_packing import build_metric_rectangular_packing
    frozen_options = {key: options.get(key, parameter.default)
        for key, parameter in signature(build_metric_rectangular_packing).parameters.items()
        if key not in resources and key != 'tree'}
    if type(corigami_branch_order) is not bool:
        raise MetricPackingError('corigami_branch_order must be boolean')
    if corigami_branch_order:frozen_options['corigami_branch_order'] = True
    if square_tips:frozen_options['square_tips'] = True
    if edge_first_body:frozen_options['edge_first_body'] = True
    binding = sha256(json.dumps([tree, n, frozen_options], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    state = deepcopy(start_after_cursor) if start_after_cursor is not None else dict(
        schema='p57.native_axis_pocket_cursor.v1', binding=binding, charged_work=0,
        width=0, lower_cursor=None, upper_cursor=None, lower_tiling=None,
        chart_stack=[], stats={}, candidate_count=0,
        upper_cache=[], upper_index=0, upper_complete=False)
    if state.get('schema') != 'p57.native_axis_pocket_cursor.v1' or state.get('binding') != binding:
        raise MetricPackingError('INVALID_REQUEST: axis pocket continuation changed input or rules')
    previous = state['charged_work']
    stats = defaultdict(int, state['stats'])
    started = monotonic()
    strip, root, child = (domain[key] for key in ('strip', 'root', 'child'))
    k = strip['grid_length']
    banks = domain['banks']
    original = {row['name']: row for row in tree['children']}
    bank_rows = [tuple((i, edge['grid_length']) for i, edge in enumerate(bank)) for bank in banks]
    levels = {root: 0, child: k}

    def receipt(result):
        return dict(result=result, charged_work=state['charged_work'], work_limit=max_search_states,
                    policy=POLICY, counters=dict(stats), elapsed_seconds=monotonic()-started)

    def cursor():
        state['stats'] = dict(stats)
        return deepcopy(state)

    def spend(count=1):
        requested = state['charged_work']+count
        if requested > max_search_states:
            if budget is not None:
                budget.work_many(max_search_states-state['charged_work'])
            state['charged_work'] = max_search_states
            error = MetricPackingError('UNSUPPORTED_SEARCH_BUDGET: native pocket work budget exhausted')
            error.packing_failure_kind = 'work_limit'
            error.search_diagnostics = receipt('RESOURCE_UNKNOWN')
            raise error
        if deadline_monotonic is not None and monotonic() >= deadline_monotonic:
            error = TimeoutError('native pocket deadline exhausted')
            error.search_diagnostics = receipt('RESOURCE_UNKNOWN')
            raise error
        if budget is not None:
            budget.work_many(count)
        state['charged_work'] = requested
        if progress_callback is not None and requested % 10000 < count:
            progress_callback(receipt('ALLOCATION_SEARCH'))

    def record(edge, joint, rect):
        return dict(branch=edge['name'], start=edge['start'], end=edge['end'],
            requested_length=edge['length'], grid_length=edge['grid_length'], parent_joint=joint,
            kind='flap', outer_rect=tuple(rect), outer_footprint_rectangles=[tuple(rect)],
            owned_rectangles=[tuple(rect)])

    def body_record():
        width = state['width']; upper = (0, width+k, n, n)
        return dict(record(strip, root, (0, width, n, n)), kind='river', child_joint=child,
            inner_rect=upper, inner_footprint_rectangles=[upper], owned_rectangles=[(0, width, n, width+k)])

    def pocket(side):
        width = state['width']
        rect = (0, 0, n, width) if side == 'lower' else (0, width+k, n, n)
        index = 0 if side == 'lower' else 1
        return TerminalPocketFrontier(rect, bank_rows[index], n, spend,
            allow_boundary_return_fronts=options.get('allow_boundary_return_fronts', False),
            allow_clipped_return_fronts=options.get('allow_clipped_return_fronts', False),
            stats=stats, cursor=state[side+'_cursor'], square_tips=square_tips,
            square_tip_branches=[i for i,edge in enumerate(banks[index])
                if original[edge['name']].get('width', 1) == 1 and
                not original[edge['name']].get('shaping_flap', False)])

    def next_pocket(side):
        search = pocket(side)
        try:
            return search.next_layout()
        finally:
            state[side+'_cursor'] = search.cursor()

    if corigami_branch_order:
        from .native_corigami_order import connecting_strip_order
        if 'corigami_branch_order' not in state:
            state['corigami_branch_order'] = connecting_strip_order(tree, [strip['name']],
                deadline=deadline_monotonic, spend=spend)

    reflection = None
    if options.get('require_bilateral_axis_slabs'):
        from .general_metric_rectangular_packing import _parse
        from .internal_reflection_allocation import source_reflection, reflected_record
        from .bilateral_axis_slabs import BilateralAxisSlabs
        edges, adjacency, other = _parse(tree)
        edge_lookup = {edge['name']:edge for edge in edges}
        if 'bilateral_reflection' not in state:
            oriented = {}
            def orient(joint, incoming=None):
                rows = []
                for edge in adjacency[joint]:
                    if edge['name'] == incoming: continue
                    endpoint = other(edge,joint)
                    child_joint = endpoint if len(adjacency[endpoint]) > 1 else None
                    rows.append((edge,child_joint))
                    if child_joint is not None: orient(child_joint,edge['name'])
                oriented[joint] = rows
            orient(tree['root'])
            state['bilateral_reflection'] = source_reflection(tree,oriented,spend=spend)
        reflection = state['bilateral_reflection']

    def bilateral_compatible(candidate, selected):
        if reflection is None: return True
        mate = reflection['edges'][candidate['branch']]
        other = candidate if mate == candidate['branch'] else next(
            (row for row in selected if row['branch'] == mate),None)
        if other is None: return True
        mirrored = reflected_record(other,n,reflection,edge_lookup,spend)
        return BilateralAxisSlabs.chart_key(candidate) == BilateralAxisSlabs.chart_key(mirrored)

    if edge_first_body:
        from .native_body_strip_order import body_strip_requirements, edge_first_widths
        if 'body_strip_order' not in state:
            state['body_strip_order'] = body_strip_requirements(tree, strip['name'], spend=spend)
        body_order = state['body_strip_order']
        widths = edge_first_widths(n, k, root, child, body_order)

    while True:
        if state['chart_stack']:
            task = state['chart_stack'].pop()
            pending, selected = task['pending'], task['selected']
            body = body_record()
            if pending:
                side, index, rect = pending[0]
                edge, joint = banks[side][index], (root, child)[side]
                choices = []
                for chart in leaf_charts(tuple(rect), n, edge['grid_length'],
                        options.get('allow_boundary_return_fronts', False),
                        allow_clipped_return_fronts=options.get('allow_clipped_return_fronts', False), spend=spend):
                    candidate = dict(record(edge, joint, rect), **chart)
                    if bilateral_compatible(candidate, selected) and stepped._admit_partial(candidate, [body]+selected, n, levels, spend):
                        choices.append(candidate)
                    else:
                        stats['chart_attachment_rejections'] += 1
                state['chart_stack'].extend(dict(pending=pending[1:], selected=selected+[candidate])
                    for candidate in reversed(choices))
                continue
            allocations = json.loads(json.dumps([body]+selected))
            incident = {joint: {edge['name'] for edge in tree['children']
                if joint in (edge['start'], edge['end'])} for joint in (root, child)}
            if not all(stepped._complete_joint(joint, allocations, incident[joint], n, spend)
                       for joint in (root, child)):
                stats['joint_rejections'] += 1
                continue
            stats['complete_numeric_layouts'] += 1
            try:
                built = _emit(tree, n, allocations, levels, options, receipt('PACKING_FOUND'), max_search_states, spend)
            except (MetricPackingError, RegionalPleatError) as error:
                if getattr(error, 'search_diagnostics', {}).get('result') == 'RESOURCE_UNKNOWN':
                    raise
                stats['source_map_rejections'] += 1
                continue
            built.packing.recovery['search'].update(receipt('PACKING_FOUND'))
            if corigami_branch_order:
                built.packing.recovery['options']['corigami_branch_order'] = True
                built.packing.recovery['corigami_branch_order'] = deepcopy(state['corigami_branch_order'])
            if square_tips:built.packing.recovery['options']['square_tips'] = True
            if edge_first_body:
                built.packing.recovery['options']['edge_first_body'] = True
                built.packing.recovery['body_strip_order'] = dict(deepcopy(body_order),
                    selected_width=state['width'], bank_widths={root: state['width'], child: n-k-state['width']})
            built.packing.recovery['search']['selected_pocket_boundary_moves'] = dict(
                root_joint=root, root_bank=state['lower_moves'], child_joint=child, child_bank=state['upper_moves'])
            state['candidate_count'] += 1
            yield dict(packing=built, cursor=cursor(), charged_work_delta=state['charged_work']-previous,
                production_path=[dict(rule='axis_strip_pockets', width=state['width'], candidate=state['candidate_count'])])
            previous = state['charged_work']
            continue
        if state['lower_tiling'] is not None:
            index = state['upper_index']
            if index < len(state['upper_cache']):
                upper, moves = state['upper_cache'][index]
            elif state['upper_complete']:
                state['lower_tiling'] = None
                state['upper_index'] = 0
                continue
            else:
                try:
                    upper = next_pocket('upper')
                except StopIteration:
                    state['upper_complete'] = True
                    continue
                moves = deepcopy(stats.get('pocket_last_layout_moves', []))
                state['upper_cache'].append([upper, moves])
            state['upper_index'] += 1
            state['upper_moves'] = deepcopy(moves)
            pending = [[0, index, rect] for index, rect in state['lower_tiling']]
            pending += [[1, index, rect] for index, rect in upper]
            state['chart_stack'] = [dict(pending=pending, selected=[])]
            continue
        if state['lower_cursor'] is not None:
            try:
                state['lower_tiling'] = next_pocket('lower')
                state['lower_moves'] = deepcopy(stats.get('pocket_last_layout_moves', []))
                continue
            except StopIteration:
                state['lower_cursor'] = None
        if edge_first_body:
            width_index = state.get('width_index', -1) + 1
            state['width_index'] = width_index
            if width_index >= len(widths):
                return cursor()
            state['width'] = widths[width_index]
        else:
            state['width'] += 1
        state.update(upper_cursor=None, upper_cache=[], upper_index=0, upper_complete=False)
        if not edge_first_body and state['width'] >= n-k:
            return cursor()
        spend(); stats['strip_offsets'] += 1
        spans = (state['width'], n-k-state['width'])
        fits = True
        for span, rows in zip(spans, bank_rows):
            spend(len(rows))
            if span < max(length for _, length in rows) or n*span < sum(length**2 for _, length in rows):
                fits = False
        if not fits:
            stats['pocket_minimum_rejections'] += 1
            continue
        # Distinguish a new, unvisited lower pocket from an exhausted one.
        state['lower_cursor'] = pocket('lower').cursor()

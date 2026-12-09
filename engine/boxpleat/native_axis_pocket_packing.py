"""Native through-square strip with two exactly tiled terminal pockets.

This is a local construction rule for a tree with two branching joints. It
uses integer pocket descriptors first and invokes native chart admission only
for a complete numeric tiling. The ordinary axial maps and sources are reused.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from inspect import signature
from time import monotonic

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import MetricPackingError, MetricRectangularPacking
from .regional_pleats import Packing
from . import internal_edge_allocation as old
from . import stepped_allocation as stepped

POLICY = 'native_axis_strip_terminal_pocket_tiling_v1'


def axis_pocket_domain(tree, options, *, allow_bilateral=False):
    """Keep exact selectors and the existing bilateral production authoritative."""
    from .metric_rectangular_packing import build_metric_rectangular_packing
    overrides = dict(allow_general_recursive_packing=True, allow_internal_edge_allocation=True,
        allow_stepped_subtree_allocation=True, allow_unit_grid_allocation=True,
        preserve_owner_pair_hinges=True, allow_boundary_return_fronts=True,
        allow_clipped_return_fronts=True, allow_child_requirement_placement=True,
        allow_stepped_side_placement=True, allow_recursive_region_requirements=True,
        allow_child_first_rectangle_tiling=True, chain_group_layout_policy='PREFER',
        prefer_shared_edge_terminal_rows=True)
    if type(options.get('allow_odd_square', False)) is bool:
        overrides['allow_odd_square'] = options.get('allow_odd_square', False)
    resources = {'tree', 'square_grid_size', 'grid_size_candidates',
        'grid_search_deadline_monotonic', 'internal_allocation_progress_callback',
        'internal_allocation_max_search_states'}
    defaults = signature(build_metric_rectangular_packing).parameters
    if set(options)-set(defaults):
        return None
    for key, parameter in defaults.items():
        if key in resources:
            continue
        expected = overrides.get(key, parameter.default)
        if allow_bilateral and key == 'require_bilateral_axis_slabs' and options.get(key) is True:
            expected = True
        actual = options.get(key, parameter.default)
        if type(actual) is not type(expected) or actual != expected:
            return None
    edges, adjacency, other = _parse(tree)
    internal = [joint for joint, rows in adjacency.items() if len(rows) > 1]
    if len(internal) != 2 or tree['root'] not in internal:
        return None
    strips = [edge for edge in edges
              if edge['start'] in internal and edge['end'] in internal]
    if len(strips) != 1:
        return None
    strip = strips[0]
    root = tree['root']
    child = other(strip, root)
    banks = tuple(tuple(edge for edge in adjacency[joint]
                        if edge['name'] != strip['name']) for joint in (root, child))
    if any(any(len(adjacency[other(edge, joint)]) != 1 for edge in bank)
           for joint, bank in zip((root, child), banks)):
        return None
    return dict(strip=strip, root=root, child=child, banks=banks)


def build_axis_pocket_packing(tree, *, square_grid_size, options, max_search_states,
                              deadline_monotonic=None, progress_callback=None,
                              square_tips=False, edge_first_body=False, corigami_branch_order=False):
    """Return the first admitted member, preserving its pending choices."""
    from .native_axis_pocket_frontier import iter_axis_pocket_packings
    started = monotonic()

    def first(use_edge_order, limit, deadline):
        search = iter_axis_pocket_packings(tree, square_grid_size=square_grid_size,
            options=options, max_search_states=limit,
            deadline_monotonic=deadline, progress_callback=progress_callback,
            square_tips=square_tips, edge_first_body=use_edge_order, corigami_branch_order=corigami_branch_order)
        try:
            return next(search)
        except StopIteration as finished:
            final = finished.value or {}
            error = MetricPackingError('UNSUPPORTED_ALLOCATION: native strip and pocket tiling family exhausted')
            error.packing_failure_kind = 'no_layout'
            error.search_diagnostics = dict(result='NO_ALLOCATION_IN_SUPPORTED_GRAMMAR',
                charged_work=final.get('charged_work', 0), work_limit=limit,
                policy=POLICY, counters=final.get('stats', {}))
            raise error
        finally:
            search.close()

    trial_work = 0
    strategy = 'edge_first' if edge_first_body else 'ordinary'
    trial_limit = max(1, max_search_states//2) if edge_first_body else max_search_states
    trial_deadline = (started+(deadline_monotonic-started)/2
        if edge_first_body and deadline_monotonic is not None else deadline_monotonic)
    trial_receipt = None
    try:
        item = first(edge_first_body, trial_limit, trial_deadline)
    except (MetricPackingError, TimeoutError) as error:
        diagnostics = getattr(error, 'search_diagnostics', {})
        # Only local resource exhaustion can recover. An expired shared request
        # or a fully exhausted grammar is still the original unresolved/failure.
        if (not edge_first_body or diagnostics.get('result') != 'RESOURCE_UNKNOWN' or
                (deadline_monotonic is not None and monotonic() >= deadline_monotonic)):
            raise
        trial_work = diagnostics['charged_work']
        remaining = max_search_states-trial_work
        if remaining <= 0:
            raise
        strategy = 'ordinary_fallback'
        trial_receipt = dict(reason='local_time_limit' if isinstance(error, TimeoutError) else 'local_work_limit',
            charged_work=trial_work, work_limit=trial_limit, elapsed_seconds=monotonic()-started)
        try:
            item = first(False, remaining, deadline_monotonic)
        except (MetricPackingError, TimeoutError) as fallback_error:
            receipt = getattr(fallback_error, 'search_diagnostics', None)
            if receipt is not None:
                receipt.update(charged_work=trial_work+receipt['charged_work'],
                    work_limit=max_search_states, edge_first_trial=trial_receipt,
                    winning_strategy=None)
            raise
    built = item['packing']
    # A continuation resumes the actual winning strategy and carries all work
    # already consumed. Its binding therefore stays ordinary on fallback.
    item['cursor']['charged_work'] += trial_work
    recovery = built.packing.recovery
    recovery['search'].update(charged_work=item['cursor']['charged_work'],
        work_limit=max_search_states, elapsed_seconds=monotonic()-started)
    recovery['options']['max_search_states'] = max_search_states
    if edge_first_body:
        body = next(row for row in recovery['internal_edge_allocations'] if row['kind'] == 'river')
        width = item['cursor']['width']
        recovery['body_strip_attempt'] = dict(requested=True, winning_strategy=strategy,
            edge_first_trial=trial_receipt,
            winning_strategy_work=item['cursor']['charged_work']-trial_work,
            total_charged_work=item['cursor']['charged_work'],
            strip=body['branch'], selected_width=width,
            bank_widths={body['parent_joint']:width,
                body['child_joint']:square_grid_size-body['grid_length']-width},
            continuation_edge_first_body=strategy=='edge_first')
    built.packing.recovery['axis_pocket_cursor'] = item['cursor']
    return built


def _emit(tree, n, allocations, levels, options, search, limit, spend):
    """Reuse the standard whole-contour atlas and natural crease emitter."""
    allocations = deepcopy(allocations)
    interfaces = old._interfaces(allocations, n)
    joints = defaultdict(list)
    for joint, _, segment in interfaces:
        joints[joint].append(segment)
    for row in allocations:
        row['root_sides'] = [dict(**old._js(segment), joint=joint)
            for joint, owners, segment in interfaces if row['branch'] in owners]
        row['free_sides'] = [dict(p1=old._point(p), p2=old._point(q))
            for rect in row['owned_rectangles'] for attached, p, q, _ in old._sides(rect, n)
            if not attached]
    stored = dict(allow_stepped_subtree_allocation=True, allow_unit_grid_allocation=True,
        allow_boundary_return_fronts=options.get('allow_boundary_return_fronts', False),
        allow_clipped_return_fronts=options.get('allow_clipped_return_fronts', False),
        preserve_owner_pair_hinges=True, hinge_source_policy=old.OWNER_PAIR_HINGE_POLICY,
        square_grid_size=n, max_search_states=limit)
    if options.get('allow_odd_square'):
        stored['allow_odd_square'] = True
    for key in ('allow_stepped_side_placement', 'allow_child_requirement_placement',
                'allow_recursive_region_requirements', 'allow_child_first_rectangle_tiling',
                'prefer_shared_edge_terminal_rows', 'require_bilateral_axis_slabs'):
        if options.get(key):
            stored[key] = True
    if options.get('chain_group_layout_policy') is not None:
        stored['chain_group_layout_policy'] = options['chain_group_layout_policy']
    recovery = dict(method='native exact strip and terminal pocket tiling',
        construction_family=old.FAMILY, chart_version=stepped.VERSION,
        construction_root=tree['root'], source_tree=deepcopy(tree), source_to_grid_scale='5',
        joint_levels=levels, internal_edge_allocations=allocations,
        transverse_phase_rule=dict(old.UNIT_PHASE_RULE), options=stored, search=search,
        physical_validity='UNKNOWN', mv_assignments=0, layer_searches=0, simulations=0)
    result = MetricRectangularPacking(Packing((), n, recovery), tuple(allocations),
                                    {joint: tuple(rows) for joint, rows in joints.items()})
    finished = stepped._finish_packing(result, progress=lambda **context: spend())
    return finished

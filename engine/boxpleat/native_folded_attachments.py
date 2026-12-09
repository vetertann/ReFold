"""Opt-in through-square strips with terminal rows at layered joints.

Only a tree which reduces to one connecting strip and two terminal banks is
supported. Rows can hold one terminal or two equal-depth terminals. Their
integer heights, pair widths and strip positions are searched on the requested
square. Existing terminal charts construct the paper; no signs, reference
packing or folded coordinates enter this search. A disconnected source joint
is only a proposal, requiring the signed-face attachment proof before admission.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from itertools import product
from time import monotonic

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import GRID_CAP, MetricPackingError
from .native_linear_chains import build_linear_chain_bundle
from .native_terminal_charts import terminal_chart_choice
from .native_owner_regions import owner_record
from .semantic_target_mapping import validate_semantic_target_bundle


POLICY = 'native_axis_strip_folded_attachment_rows_v1'


def _domain(tree):
    bundle = build_linear_chain_bundle(tree)
    context = validate_semantic_target_bundle(tree, bundle) if bundle is not None else None
    metric = context['reduced_metric_tree'] if context is not None else tree
    edges, adjacency, other = _parse(metric)
    raw = {edge['name']: edge for edge in metric['children']}
    # The common metric parser intentionally strips source-pattern metadata.
    # Restore it before deciding whether two terminal charts may share a row.
    for edge in edges:
        for key in ('width', 'shaping_flap'):
            if key in raw[edge['name']]:
                edge[key] = raw[edge['name']][key]
    internal = [joint for joint, rows in adjacency.items() if len(rows) > 1]
    if len(internal) != 2 or metric['root'] not in internal:
        return None
    strips = [edge for edge in edges if edge['start'] in internal and edge['end'] in internal]
    if len(strips) != 1:
        return None
    strip = strips[0]
    root = metric['root']
    child = other(strip, root)
    banks = tuple(tuple(edge for edge in adjacency[joint] if edge != strip)
                  for joint in (root, child))
    if any(not bank or any(len(adjacency[other(edge, joint)]) != 1 for edge in bank)
           for joint, bank in zip((root, child), banks)):
        return None
    return metric, context, strip, root, child, banks


def folded_attachment_domain(tree):
    """Eligibility only; failed construction never authorizes a fallback."""
    return _domain(tree) is not None


def _row_orders(bank, spend, reflection, allow_arbitrary_pairs):
    """All ordered singleton/equal-depth-pair partitions, with no owner loss."""
    ordered = tuple(sorted(bank, key=lambda e: (e['grid_length'], e['name'])))

    def visit(remaining, groups):
        spend()
        if not remaining:
            yield groups
            return
        choices = [(1, (first,)) for first in remaining]
        spend(len(remaining))
        for i, first in enumerate(remaining):
            for second in remaining[i+1:]:
                spend()
                if (first['grid_length'] != second['grid_length'] or
                        first.get('width', 1) != second.get('width', 1) or
                        first.get('shaping_flap', False) != second.get('shaping_flap', False)):
                    continue
                mirrored = reflection.get(first['name']) == second['name']
                if mirrored or allow_arbitrary_pairs:
                    choices.append((0 if mirrored else 2, (first, second)))
        choices.sort(key=lambda row: (row[0], row[1][0]['grid_length'],
                                     tuple(edge['name'] for edge in row[1])))
        for _, group in choices:
            spend()
            tail = tuple(edge for edge in remaining if edge not in group)
            yield from visit(tail, groups + (group,))

    yield from visit(ordered, ())


def _bank_layouts(bank, joint, lo, hi, n, outward, spend, counters,
                  reflection, allow_arbitrary_pairs):
    """Tile every cell of one bank; reject each unsupported terminal at once."""
    for groups in _row_orders(bank, spend, reflection, allow_arbitrary_pairs):
        spend()
        # Every non-edge row has two horizontal roots. An edge row has one.
        floor = sum(2*group[0]['grid_length'] for group in groups[:-1]) + groups[-1][0]['grid_length']
        if floor > hi-lo:
            counters['bank_height_rejections'] += 1
            continue

        def rows(index, offset, chosen):
            spend()
            if index == len(groups):
                if offset == hi-lo:
                    yield chosen
                return
            group = groups[index]
            left = hi-lo-offset
            remaining = groups[index+1:]
            reserve = (sum(2*g[0]['grid_length'] for g in remaining[:-1]) +
                       remaining[-1][0]['grid_length']) if remaining else 0
            heights = [left] if not remaining else range(1, left-reserve+1)
            for height in heights:
                spend()
                if height <= 0:
                    continue
                a, b = ((lo+offset, lo+offset+height) if outward > 0
                        else (hi-offset-height, hi-offset))
                if len(group) == 1:
                    splits = (n,)
                else:
                    # The centered pair comes first, retaining all integer
                    # unequal widths as genuine alternatives on the same paper.
                    splits = sorted(range(1, n), key=lambda x: (abs(2*x-n), x))
                    spend(n-1)
                for split in splits:
                    spend()
                    rects = ((0, a, n, b),) if len(group) == 1 else ((0, a, split, b), (split, a, n, b))
                    selected = []
                    for edge, rect in zip(group, rects):
                        spend()
                        row = terminal_chart_choice(edge, joint, rect, n, spend=spend)
                        if row is None:
                            counters['terminal_chart_rejections'] += 1
                            break
                        selected.append(row)
                    else:
                        yield from rows(index+1, offset+height, chosen+selected)

        yield from rows(0, 0, [])


def iter_folded_attachment_packings(tree, *, square_grid_size, max_search_states,
        deadline_monotonic=None, progress_callback=None):
    """Yield complete unsigned members under one allocation work/time budget.

    Every proposal is an exact partition of the original requested square.
    This method makes no local-foldability, layer or motion claim. The caller
    must verify the actual signed folded interfaces and normal material/layers.
    """
    from .internal_edge_allocation import _interfaces
    from .native_contour_packing import _emit_native_owner_layout

    n = square_grid_size
    if type(n) is not int or not 2 <= n <= GRID_CAP:
        raise MetricPackingError('folded attachment packing requires an explicit supported square')
    if type(max_search_states) is not int or max_search_states < 1:
        raise MetricPackingError('folded attachment work limit must be a positive integer')
    domain = _domain(tree)
    if domain is None:
        raise MetricPackingError('UNSUPPORTED_DOMAIN: layered strip banks require two terminal-bank joints')
    metric, context, strip, root, child, banks = domain
    started = monotonic()
    work = 0
    counters = dict(strip_positions=0, bank_height_rejections=0,
                    terminal_chart_rejections=0, material_rejections=0, complete_layouts=0)

    def receipt(result):
        return dict(result=result, policy=POLICY, charged_work=work,
                    work_limit=max_search_states, counters=dict(counters),
                    elapsed_seconds=monotonic()-started)

    def spend(count=1):
        nonlocal work
        if work+count > max_search_states:
            work = max_search_states
            error = MetricPackingError('RESOURCE_UNKNOWN: native layered strip work limit')
            error.packing_failure_kind = 'work_limit'
            error.search_diagnostics = receipt('RESOURCE_UNKNOWN')
            raise error
        if deadline_monotonic is not None and monotonic() >= deadline_monotonic:
            error = TimeoutError('RESOURCE_UNKNOWN: native layered strip shared deadline')
            error.search_diagnostics = receipt('RESOURCE_UNKNOWN')
            raise error
        work += count
        if progress_callback is not None and work % 10000 < count:
            progress_callback(receipt('ALLOCATION_SEARCH'))

    spend(len(metric['children']))
    # Existing semantic reflection supplies a validated pair priority. It does
    # not constrain the remaining search or create a folded coordinate.
    from .internal_reflection_allocation import source_reflection
    from .shared_strip_joints import reduced_chain_tree
    semantic_metric = reduced_chain_tree(tree, context) if context is not None else tree
    edges, adjacency, other = _parse(metric)
    oriented = {}
    def orient(joint, previous=None):
        spend()
        rows = []
        for edge in adjacency[joint]:
            spend()
            if previous == edge['name']:
                continue
            end = other(edge, joint)
            descendant = end if len(adjacency[end]) > 1 else None
            rows.append((edge, descendant))
            if descendant is not None:
                orient(descendant, edge['name'])
        oriented[joint] = rows
    orient(root)
    try:
        reflection = source_reflection(semantic_metric, oriented, spend=spend)['edges']
    except MetricPackingError as error:
        if getattr(error, 'search_diagnostics', {}).get('result') == 'RESOURCE_UNKNOWN':
            raise
        reflection = {}
    k = strip['grid_length']
    # Give spare paper first to the bank with the larger requested reach. All
    # other legal positions remain in this same bounded search.
    positions = range(n-k-1, 0, -1) if max(e['grid_length'] for e in banks[0]) >= max(
        e['grid_length'] for e in banks[1]) else range(1, n-k)
    seen = set()
    for arbitrary, width in product((False, True), positions):
        spend(); counters['strip_positions'] += 1
        if (width < max(e['grid_length'] for e in banks[0]) or
                n-k-width < max(e['grid_length'] for e in banks[1])):
            counters['bank_height_rejections'] += 1
            continue
        body = owner_record(strip, root, (0, width, n, width+k), child, json_rectangles=True)
        body.update(kind='spine', directed_longitudinal_form=[0, 1, -width])
        for lower in _bank_layouts(banks[0], root, 0, width, n, -1, spend, counters,
                                   reflection, arbitrary):
            for upper in _bank_layouts(banks[1], child, width+k, n, n, 1, spend, counters,
                                       reflection, arbitrary):
                allocations = deepcopy([body]+lower+upper)
                key = tuple((row['branch'], tuple(map(tuple, row['owned_rectangles'])),
                             row.get('front_mode')) for row in allocations)
                spend(len(allocations))
                if key in seen:
                    continue
                seen.add(key)
                spend(n*n+len(allocations))
                try:
                    interfaces = _interfaces(allocations, n, require_joint_connected=False)
                    incident = {joint: {e['name'] for e in metric['children']
                                       if joint in (e['start'], e['end'])} for joint in (root, child)}
                    if any({name for j, pair, _ in interfaces if j == joint for name in pair} != names
                           for joint, names in incident.items()):
                        raise MetricPackingError('incomplete original joint incidence')
                    counters['complete_layouts'] += 1
                    built = _emit_native_owner_layout(metric, n, allocations, interfaces,
                        strip, width, root, work, max_search_states, spend=spend)
                except MetricPackingError as error:
                    if getattr(error, 'search_diagnostics', {}).get('result') == 'RESOURCE_UNKNOWN':
                        raise
                    counters['material_rejections'] += 1
                    continue
                recovery = built.packing.recovery
                recovery.update(method='native full-square strip with layered terminal attachment rows',
                    source_to_grid_scale=5, folded_attachment_witness_required=True)
                recovery['options'].update(folded_attachments=True)
                recovery['search'].update(receipt('PACKING_FOUND'))
                recovery['search']['signed_attachment_proof_pending'] = True
                recovery['search']['pair_ordering'] = ('all_equal_depth_pairs' if arbitrary
                                                       else 'validated_semantic_reflection_pairs')
                if context is not None:
                    recovery['semantic_target_context'] = deepcopy(context)
                    recovery['options']['shared_strip_joints'] = True
                spend()
                recovery['search'].update(receipt('PACKING_FOUND'))
                yield replace(built, packing=replace(built.packing, recovery=recovery))
    return receipt('NO_ALLOCATION_IN_SUPPORTED_GRAMMAR')


def build_folded_attachment_packing(tree, *, square_grid_size, max_search_states,
        deadline_monotonic=None, progress_callback=None):
    """First proposal only; signing callers can retain the real iterator."""
    search = iter_folded_attachment_packings(tree, square_grid_size=square_grid_size,
        max_search_states=max_search_states, deadline_monotonic=deadline_monotonic,
        progress_callback=progress_callback)
    try:
        return next(search)
    except StopIteration as finished:
        error = MetricPackingError('UNSUPPORTED_ALLOCATION: layered strip bank family exhausted')
        error.packing_failure_kind = 'no_layout'
        error.search_diagnostics = finished.value
        raise error
    finally:
        search.close()


def verify_folded_attachments(fold, native_packing, *, physical_check=None):
    """Use the independent signed-paper reader, never the constructor charts."""
    from .folded_attachment_proof import verify_folded_attachments as verify
    return verify(fold, native_packing, physical_check=physical_check)

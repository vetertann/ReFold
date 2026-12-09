"""Fresh native P57 owner packing, independent of the signing backend.

The restored packing grammar uses five grid units per semantic length unit.
Its output is a material allocation and unsigned structural lines, not a
foldability certificate. No saved layout or external checkout is consulted.
"""
from __future__ import annotations

from copy import deepcopy
import math
import time

from .native_defaults import DEFAULT_PACKING_WORK_LIMIT
from .metric_rectangular_packing import GRID_CAP, MetricPackingError
from .native_allocation import build_native_allocation, prepare_native_allocation_options
from .native_axis_pocket_packing import axis_pocket_domain, build_axis_pocket_packing


def build_packing(tree, square, *, deadline=None, max_search_states=DEFAULT_PACKING_WORK_LIMIT,
                  square_tips=False, edge_first_body=False, terminal_surplus=False, corigami_branch_order=False,
                  shared_strip_joints=True, folded_attachments=False):
    """Build a new native allocation on exactly ``square`` grid units.

    ``tree`` is the original flat semantic tree with its joint root. The
    explicit shared monotonic deadline also bounds the native allocator.
    Straight strips with terminal banks use the preserved numeric pocket
    production; compound trees use the preserved owner-region production.
    Failure never invokes the COrigami packer or a stored candidate.
    """
    if type(square) is not int or not 1 <= square <= GRID_CAP:
        raise MetricPackingError('native packing requires an explicit supported square')
    if type(max_search_states) is not int or max_search_states < 1:
        raise MetricPackingError('native packing work limit must be a positive integer')
    if type(square_tips) is not bool:
        raise MetricPackingError('square_tips must be boolean')
    if type(edge_first_body) is not bool:
        raise MetricPackingError('edge_first_body must be boolean')
    if type(corigami_branch_order) is not bool:
        raise MetricPackingError('corigami_branch_order must be boolean')
    if type(terminal_surplus) is not bool:
        raise MetricPackingError('terminal_surplus must be boolean')
    if type(folded_attachments) is not bool:
        raise MetricPackingError('folded_attachments must be boolean')
    if folded_attachments and not shared_strip_joints:
        raise MetricPackingError('folded_attachments requires shared_strip_joints')
    if folded_attachments and any((square_tips, edge_first_body, terminal_surplus, corigami_branch_order)):
        raise MetricPackingError('folded_attachments does not support other experimental packing options')
    if type(shared_strip_joints) is not bool:
        raise MetricPackingError('shared_strip_joints must be boolean')
    if deadline is None:
        deadline = time.monotonic() + 60
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise MetricPackingError('native packing deadline must be finite monotonic time')

    def progress(_):
        if time.monotonic() >= deadline:
            raise TimeoutError('shared request deadline expired during native packing')

    progress(None)
    source = deepcopy(tree)
    options = dict(allow_general_recursive_packing=True,
        allow_internal_edge_allocation=True, allow_stepped_subtree_allocation=True,
        allow_unit_grid_allocation=True, preserve_owner_pair_hinges=True)
    options.update(prepare_native_allocation_options(source))
    # This is a topology-selected production, including at one fixed square;
    # it does not rely on running a square-size search first.
    use_folded_attachments = False
    if folded_attachments:
        from .native_folded_attachments import folded_attachment_domain
        use_folded_attachments = folded_attachment_domain(source)
    if use_folded_attachments:
        from .native_folded_attachments import build_folded_attachment_packing
        built = build_folded_attachment_packing(source, square_grid_size=square,
            max_search_states=max_search_states, deadline_monotonic=deadline,
            progress_callback=progress)
        built.packing.recovery['options']['folded_attachments'] = True
    elif axis_pocket_domain(source, options, allow_bilateral=True) is not None:
        built = build_axis_pocket_packing(source, square_grid_size=square,
            options=options, max_search_states=max_search_states,
            deadline_monotonic=deadline, progress_callback=progress,
            square_tips=square_tips, edge_first_body=edge_first_body, corigami_branch_order=corigami_branch_order)
    elif ((square_tips or edge_first_body or corigami_branch_order) and options.get('allow_native_contour_wrap') and
            'semantic_target_bundle' not in options):
        from .native_contour_packing import build_native_contour_packing
        built = build_native_contour_packing(source, square_grid_size=square,
            max_search_states=max_search_states, progress_callback=progress,
            square_tips=square_tips, edge_first_body=edge_first_body, terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order,
            deadline_monotonic=deadline)
    else:
        built = build_native_allocation(source, square_grid_size=square,
            terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order,
            corigami_order_deadline=deadline if corigami_branch_order else None,
            internal_allocation_max_search_states=max_search_states,
            internal_allocation_progress_callback=progress)
    progress(None)
    if terminal_surplus:
        built.packing.recovery['options']['terminal_surplus'] = True
    expected_source = source
    if shared_strip_joints and 'semantic_target_bundle' in options:
        from .semantic_target_mapping import admitted_metric_tree
        expected_source, _ = admitted_metric_tree(built.packing.recovery, source,
                                                   options['semantic_target_bundle'])
        built.packing.recovery['options']['shared_strip_joints'] = True
    if built.packing.grid_size != square or built.packing.recovery['source_tree'] != expected_source:
        raise MetricPackingError('native packing changed the requested tree or square')
    return built

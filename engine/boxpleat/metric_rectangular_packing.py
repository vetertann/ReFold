"""PROXY: restricted metric tree packing by hinge-contour rectangular stacking.

This is a new source-informed construction, not COrigami's packing solver.
It supports two degree-four junctions joined by one river, three leaves each.
The paper's stacking alternative (main.tex 416) motivates the restriction;
BP Studio's contour/axis rules motivate excluding the paper edge from roots.
No source packing, solved geometry, branch semantics or pose angles are used.

For a pocket of width W, a corner flap's distance to its two internal root
hinges is min(W-x,h-y); its maximum is min(W,h). A middle flap bounded by
three root hinges has maximum min(W,h/2). Choosing W=max(lengths), the
shortest middle band of height 2L, and a maximal corner as the gap absorber
therefore preserves all requested depths. Unsupported dimensions are rejected.
An opt-in extension enlarges the square and one pocket when the minimum band
heights exceed that initial square. Its enlarged pocket has top height exactly
the requested maximal leaf length, so extra width cannot extend that leaf.
Ridges are the meeting loci of these fronts, clipped to the original square.
The river joins *different* root contours: its coordinate runs across its
width, so it receives no false midpoint ridge from unsigned nearest distance.
Neither a physical folded endpoint nor useful appearance is claimed here.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any

from .regional_pleats import Packing, Segment
from .grid_limits import NATIVE_GRID_CAP

QUANTUM = Fraction(1, 5)
GRID_CAP = NATIVE_GRID_CAP
METHOD = "PROXY restricted hinge-distance rectangular stacking v1"
EXTRA_WIDTH_METHOD = "PROXY restricted hinge-distance rectangular stacking v2 extra-pocket-width"


class MetricPackingError(ValueError):
    """Input lies outside this bounded construction's supported domain."""


def _json_segment(s: Segment) -> dict[str, Any]:
    return {"p1": [str(v) for v in s.p1], "p2": [str(v) for v in s.p2], "role": s.role}


@dataclass(frozen=True)
class MetricRectangularPacking:
    packing: Packing
    allocations: tuple[dict[str, Any], ...]
    joint_hinges: dict[str, tuple[Segment, ...]]
    quantization_grid_cap: int = GRID_CAP

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.packing.recovery.get("method", METHOD),
            "quantization": {"semantic_units_per_grid": str(QUANTUM),
                             "policy": "nearest integer only within 1e-9 grid units",
                             "grid_cap": self.quantization_grid_cap},
            "packing": {"grid_size": self.packing.grid_size,
                        "segments": [_json_segment(s) for s in self.packing.segments],
                        "recovery": self.packing.recovery},
            "allocations": list(self.allocations),
            "joint_hinges": {j: [_json_segment(s) for s in segments]
                             for j, segments in self.joint_hinges.items()},
        }


def _grid_length(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricPackingError("length must be a finite positive number")
    if not math.isfinite(value) or value <= 0:
        raise MetricPackingError("length must be a finite positive number")
    scaled = float(value / float(QUANTUM))
    nearest = round(scaled)
    if nearest <= 0 or abs(scaled - nearest) > 1e-9:
        raise MetricPackingError("unsupported lattice: length is not a multiple of 1/5")
    return nearest


def build_metric_rectangular_packing(tree: dict[str, Any], *,
                                    allow_extra_pocket_width: bool = False,
                                    allow_nested_terminal_branches: bool = False,
                                    allow_general_recursive_packing: bool = False,
                                    allow_native_contour_wrap: bool = False,
                                    terminal_surplus: bool = False,
                                    corigami_branch_order: bool = False,
                                    corigami_order_source: dict | None = None,
                                    corigami_order_deadline: float | None = None,
                                    allow_paired_terminal_fronts: bool = False,
                                    allow_corner_allocation_profiles: bool = False,
                                    allow_open_boundary_fronts: bool = False,
                                    square_terminal_branches: tuple[str, ...] = (),
                                    square_grid_size: int | None = None,
                                    grid_size_candidates: tuple[int, ...] | None = None,
                                    grid_search_deadline_monotonic: float | None = None,
                                    allow_internal_edge_allocation: bool = False,
                                    allow_stepped_subtree_allocation: bool = False,
                                    prefer_stepped_residual_neighbours: bool = False,
                                    allow_stepped_side_placement: bool = False,
                                    allow_child_requirement_placement: bool = False,
                                    allow_terminal_rectangle_frontier_pruning: bool = False,
                                    allow_reverse_profile_requirements: bool = False,
                                    allow_zero_bend_profile_requirements: bool = False,
                                    allow_zero_bend_terminal_endpoint_roles: bool = False,
                                    allow_star_partition_requirements: bool = False,
                                    allow_bilateral_chain_requirements: bool = False,
                                    allow_path_slab_requirements: bool = False,
                                    require_bilateral_axis_slabs: bool = False,
                                    allow_recursive_region_requirements: bool = False,
                                    allow_child_first_rectangle_tiling: bool = False,
                                    prefer_structural_construction_families: bool = False,
                                    prefer_shared_edge_terminal_rows: bool = False,
                                    chain_group_layout_policy: str | None = None,
                                    internal_allocation_progress_callback=None,
                                    allow_internal_allocation_pruning: bool = False,
                                    allow_unit_grid_allocation: bool = False,
                                    allow_odd_square: bool = False,
                                    prefer_minimal_closed_terminals: bool = False,
                                    prefer_fewer_closed_terminals: bool = False,
                                    prefer_global_mixed_terminal_roots: bool = False,
                                    preserve_owner_pair_hinges: bool = False,
                                    prefer_bounded_repeated_returns: bool = False,
                                    allow_boundary_return_fronts: bool = False,
                                    allow_clipped_return_fronts: bool = False,
                                    require_reflection_symmetry: bool = False,
                                    allow_topology_only_reflection: bool = False,
                                    reflection_axis: str = 'vertical',
                                    reflection_pairing: dict | None = None,
                                    require_mixed_terminal_roots: bool = False,
                                    internal_allocation_max_search_states: int = 200_000,
                                    semantic_target_bundle: dict | None = None,
                                    allocation_arrangement: dict | None = None) -> MetricRectangularPacking:
    """Build one complete-square packing; optional internal rectangles search a finite domain.

    Stable node and edge identifiers break ties; they do not select geometry
    rules. Leaf lengths determine every band, pocket and river dimension.
    Numeric reflection validates original directions before coupling material.
    Explicit topology-only reflection instead requests paper symmetry from a
    complete rooted weighted edge involution; it makes no 3D direction claim.
    An explicit semantic target bundle supplies reduced metrics to this same
    dispatcher while retaining the complete segmented target for future shaping.
    It supplies no collapsed directions, so numeric reflection is incompatible.
    With extra pocket width enabled, for sorted lengths a<=b<=c each pocket
    needs height H=b+2a+c. Set N=max(c_left+k+c_right,H_left,H_right). If N
    exceeds the original width sum, give that entire excess to the stable
    first joint whose H=N. Its top height is c, while the other pocket's width
    remains c. Thus every terminal depth and the river width remain unchanged.

    This restored construction boundary supports one explicit square. Historical
    square searches, nested-terminal adapters and corner-profile adapters are
    not included; requests for those modes fail explicitly.
    """
    if grid_size_candidates is not None:
        raise MetricPackingError('UNSUPPORTED_CONTRACT: restored packing requires one explicit square')
    if grid_search_deadline_monotonic is not None:
        raise MetricPackingError('INVALID_REQUEST: grid search deadline requires explicit grid candidates')
    if type(allow_native_contour_wrap) is not bool:
        raise MetricPackingError('allow_native_contour_wrap must be boolean')
    if type(corigami_branch_order) is not bool:
        raise MetricPackingError('corigami_branch_order must be boolean')
    if corigami_order_source is not None and not corigami_branch_order:
        raise MetricPackingError('corigami_order_source requires corigami_branch_order')
    if type(terminal_surplus) is not bool:
        raise MetricPackingError('terminal_surplus must be boolean')
    arranged=allocation_arrangement is not None and not (isinstance(allocation_arrangement,dict) and
                                                         allocation_arrangement.get('mode')=='FREE')
    if semantic_target_bundle is not None and not arranged:
        from dataclasses import replace
        from .semantic_target_mapping import validate_semantic_target_bundle
        context = validate_semantic_target_bundle(tree, semantic_target_bundle)
        if require_reflection_symmetry and not allow_topology_only_reflection:
            raise MetricPackingError('semantic target mapping: metric-only reduction requires explicit topology-only reflection')
        result = build_metric_rectangular_packing(context['reduced_metric_tree'],
            allow_extra_pocket_width=allow_extra_pocket_width,
            allow_nested_terminal_branches=allow_nested_terminal_branches,
            allow_general_recursive_packing=allow_general_recursive_packing,
            allow_native_contour_wrap=allow_native_contour_wrap,
            terminal_surplus=terminal_surplus,
            corigami_branch_order=corigami_branch_order,
            corigami_order_source=(corigami_order_source or tree) if corigami_branch_order else None,
            corigami_order_deadline=corigami_order_deadline,
            allow_paired_terminal_fronts=allow_paired_terminal_fronts,
            allow_corner_allocation_profiles=allow_corner_allocation_profiles,
            allow_open_boundary_fronts=allow_open_boundary_fronts,
            square_terminal_branches=square_terminal_branches, square_grid_size=square_grid_size,
            allow_internal_edge_allocation=allow_internal_edge_allocation,
            allow_stepped_subtree_allocation=allow_stepped_subtree_allocation,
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
            internal_allocation_progress_callback=internal_allocation_progress_callback,
            allow_internal_allocation_pruning=allow_internal_allocation_pruning,
            allow_unit_grid_allocation=allow_unit_grid_allocation,
            allow_odd_square=allow_odd_square,
            prefer_minimal_closed_terminals=prefer_minimal_closed_terminals,
            prefer_fewer_closed_terminals=prefer_fewer_closed_terminals,
            prefer_global_mixed_terminal_roots=prefer_global_mixed_terminal_roots,
            preserve_owner_pair_hinges=preserve_owner_pair_hinges,
            prefer_bounded_repeated_returns=prefer_bounded_repeated_returns,
            allow_boundary_return_fronts=allow_boundary_return_fronts,
            allow_clipped_return_fronts=allow_clipped_return_fronts,
            require_reflection_symmetry=require_reflection_symmetry,
            allow_topology_only_reflection=allow_topology_only_reflection,
            reflection_axis=reflection_axis, reflection_pairing=reflection_pairing,
            require_mixed_terminal_roots=require_mixed_terminal_roots,
            internal_allocation_max_search_states=internal_allocation_max_search_states)
        return replace(result, packing=replace(result.packing, recovery={
            **result.packing.recovery, 'semantic_target_context': context}))
    if allow_native_contour_wrap:
        # A separate deterministic contour grammar must never silently consume
        # selectors for the historical rectangular search. Defaults stay on
        # their existing path; the native profile's structural flags are
        # accepted because the new grammar preserves those same requirements.
        import inspect
        arguments = locals().copy()
        compatible = {'allow_native_contour_wrap', 'terminal_surplus', 'corigami_branch_order', 'corigami_order_source', 'corigami_order_deadline', 'square_grid_size',
            'allow_general_recursive_packing', 'allow_internal_edge_allocation',
            'allow_stepped_subtree_allocation', 'allow_unit_grid_allocation',
            'preserve_owner_pair_hinges', 'internal_allocation_max_search_states',
            'internal_allocation_progress_callback'}
        for name, parameter in inspect.signature(build_metric_rectangular_packing).parameters.items():
            if name != 'tree' and name not in compatible and arguments[name] != parameter.default:
                raise MetricPackingError('native contour wrapping does not support selector: '+name)
        if not all(type(arguments[name]) is bool for name in compatible if name.startswith(('allow_', 'preserve_'))):
            raise MetricPackingError('native contour structural options must be boolean')
        from .native_contour_packing import build_native_contour_packing
        return build_native_contour_packing(tree, square_grid_size=square_grid_size,
            max_search_states=internal_allocation_max_search_states,
            terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order,
            corigami_order_source=corigami_order_source, deadline_monotonic=corigami_order_deadline,
            progress_callback=internal_allocation_progress_callback)
    if corigami_branch_order:
        from .general_metric_rectangular_packing import _parse
        from .native_corigami_order import connecting_strip_order
        from inspect import signature
        edges, adjacency, _ = _parse(tree)
        connecting = [edge['name'] for edge in edges
            if all(len(adjacency[joint]) > 1 for joint in (edge['start'], edge['end']))]
        if len(connecting) > 1 or arranged:
            raise MetricPackingError('UNSUPPORTED_BRANCH_ORDER: this metric production has no native connecting-branch selection schedule')
        # No alternative connecting branch can be selected in this production.
        # Keep the existing metric path, including chain subdivision and all
        # terminal-only choices. Source directions remain those of the original.
        descriptor = connecting_strip_order(corigami_order_source or tree, connecting, deadline=corigami_order_deadline)
        arguments = locals().copy()
        forwarded = {name:arguments[name] for name in signature(build_metric_rectangular_packing).parameters if name != 'tree'}
        forwarded.update(corigami_branch_order=False, corigami_order_source=None, corigami_order_deadline=None)
        result = build_metric_rectangular_packing(tree, **forwarded)
        result.packing.recovery['options']['corigami_branch_order'] = True
        result.packing.recovery['corigami_branch_order'] = descriptor
        return result
    arranged=allocation_arrangement is not None and not (isinstance(allocation_arrangement,dict) and
                                                         allocation_arrangement.get('mode')=='FREE')
    if type(require_bilateral_axis_slabs) is not bool:
        raise MetricPackingError('bilateral axis slab requirement must be boolean')
    if require_bilateral_axis_slabs and not (allow_stepped_subtree_allocation and allow_child_requirement_placement):
        raise MetricPackingError('bilateral axis slabs require stepped child requirement allocation')
    if require_bilateral_axis_slabs and (allocation_arrangement is not None or require_reflection_symmetry or reflection_pairing is not None):
        raise MetricPackingError('bilateral axis slabs cannot combine with other reflection or arrangement selectors')
    if chain_group_layout_policy not in (None, 'PREFER', 'ONLY'):
        raise MetricPackingError('chain group layout policy must be None, PREFER or ONLY')
    if chain_group_layout_policy is not None and not (allow_general_recursive_packing and allow_internal_edge_allocation and allow_stepped_subtree_allocation and allow_recursive_region_requirements):
        raise MetricPackingError('chain group layout policy requires recursive stepped allocation')
    if chain_group_layout_policy is not None and arranged:
        raise MetricPackingError('chain group layout policy does not support arrangements')
    if type(prefer_shared_edge_terminal_rows) is not bool:
        raise MetricPackingError('shared-edge row preference must be boolean')
    if prefer_shared_edge_terminal_rows and not (allow_general_recursive_packing and allow_internal_edge_allocation and allow_stepped_subtree_allocation and allow_recursive_region_requirements):
        raise MetricPackingError('shared-edge row preference requires recursive stepped allocation')
    if prefer_shared_edge_terminal_rows and arranged:
        raise MetricPackingError('shared-edge row preference does not support arrangements')
    if type(prefer_structural_construction_families) is not bool:
        raise MetricPackingError('prefer_structural_construction_families must be boolean')
    if prefer_structural_construction_families:
        if not (allow_general_recursive_packing and allow_internal_edge_allocation and allow_stepped_subtree_allocation):
            raise MetricPackingError('structural construction preference requires general internal-edge stepped allocation')
        if arranged:
            raise MetricPackingError('UNSUPPORTED_CONTRACT: structural construction preference does not support arrangements')
    if arranged and not (allow_internal_edge_allocation and allow_general_recursive_packing and allow_stepped_subtree_allocation):
        raise MetricPackingError('UNSUPPORTED_CONTRACT: arrangement requires general recursive internal-edge stepped allocation')
    if type(allow_internal_edge_allocation) is not bool or type(require_mixed_terminal_roots) is not bool:
        raise MetricPackingError("internal edge allocation options must be boolean")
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
    if allow_stepped_subtree_allocation and not (allow_internal_edge_allocation and allow_general_recursive_packing):
        raise MetricPackingError('stepped allocation requires internal-edge and general-recursive options')
    if type(allow_internal_allocation_pruning) is not bool:
        raise MetricPackingError("allow_internal_allocation_pruning must be boolean")
    if type(allow_odd_square) is not bool:
        raise MetricPackingError("allow_odd_square must be boolean")
    if allow_odd_square and not (allow_stepped_subtree_allocation and allow_unit_grid_allocation):
        raise MetricPackingError("odd squares require stepped unit-grid allocation")
    if type(allow_unit_grid_allocation) is not bool:
        raise MetricPackingError("allow_unit_grid_allocation must be boolean")
    if allow_unit_grid_allocation and not allow_internal_edge_allocation:
        raise MetricPackingError("unit grid allocation requires internal edge allocation")
    if type(prefer_minimal_closed_terminals) is not bool:
        raise MetricPackingError("prefer_minimal_closed_terminals must be boolean")
    if type(prefer_fewer_closed_terminals) is not bool:
        raise MetricPackingError("prefer_fewer_closed_terminals must be boolean")
    if type(prefer_bounded_repeated_returns) is not bool:
        raise MetricPackingError('prefer_bounded_repeated_returns must be boolean')
    if prefer_bounded_repeated_returns and not allow_internal_edge_allocation:
        raise MetricPackingError('bounded return preference requires internal edge allocation')
    if type(prefer_global_mixed_terminal_roots) is not bool:
        raise MetricPackingError("prefer_global_mixed_terminal_roots must be boolean")
    if prefer_global_mixed_terminal_roots and (not allow_internal_edge_allocation or not require_reflection_symmetry):
        raise MetricPackingError("global mixed-root preference requires internal reflection allocation")
    if type(preserve_owner_pair_hinges) is not bool:
        raise MetricPackingError("preserve_owner_pair_hinges must be boolean")
    if preserve_owner_pair_hinges and not allow_internal_edge_allocation:
        raise MetricPackingError("owner-pair hinge policy requires internal edge allocation")
    if prefer_fewer_closed_terminals and not allow_internal_edge_allocation:
        raise MetricPackingError("closed terminal count preference requires internal edge allocation")
    if prefer_minimal_closed_terminals and not allow_internal_edge_allocation:
        raise MetricPackingError("closed terminal preference requires internal edge allocation")
    if type(allow_boundary_return_fronts) is not bool or type(require_reflection_symmetry) is not bool:
        raise MetricPackingError("front and reflection options must be boolean")
    if type(allow_clipped_return_fronts) is not bool:
        raise MetricPackingError("allow_clipped_return_fronts must be boolean")
    if type(allow_topology_only_reflection) is not bool:
        raise MetricPackingError("allow_topology_only_reflection must be boolean")
    if allow_topology_only_reflection and (not require_reflection_symmetry or reflection_pairing is None):
        raise MetricPackingError("topology-only reflection requires reflection symmetry and explicit full pairing")
    if allow_clipped_return_fronts and not allow_internal_edge_allocation:
        raise MetricPackingError("clipped return fronts require internal edge allocation")
    if (allow_boundary_return_fronts or require_reflection_symmetry) and not allow_internal_edge_allocation:
        raise MetricPackingError("new fronts and reflection require internal edge allocation")
    if reflection_axis!='vertical':raise MetricPackingError("only the vertical square reflection is supported")
    if reflection_pairing is not None and not require_reflection_symmetry:
        raise MetricPackingError("reflection pairing requires reflection symmetry")
    if require_mixed_terminal_roots and not allow_internal_edge_allocation:
        raise MetricPackingError("mixed terminal roots require internal edge allocation")
    if type(allow_general_recursive_packing) is not bool or type(allow_paired_terminal_fronts) is not bool:
        raise MetricPackingError("general and paired options must be boolean")
    if type(allow_open_boundary_fronts) is not bool:
        raise MetricPackingError("allow_open_boundary_fronts must be boolean")
    if allow_open_boundary_fronts and not allow_corner_allocation_profiles:
        raise MetricPackingError("open boundary fronts require corner profiles")
    if type(allow_corner_allocation_profiles) is not bool:
        raise MetricPackingError("allow_corner_allocation_profiles must be boolean")
    if not isinstance(square_terminal_branches, (tuple, list)) or any(type(name) is not str or not name for name in square_terminal_branches) or len(set(square_terminal_branches)) != len(square_terminal_branches):
        raise MetricPackingError("square terminal requests must be distinct nonempty branch identifiers")
    if square_terminal_branches and not allow_corner_allocation_profiles and not allow_internal_edge_allocation:
        raise MetricPackingError("square terminal requests require corner profiles or internal edge allocation")
    if square_grid_size is not None and not allow_corner_allocation_profiles and not allow_internal_edge_allocation:
        raise MetricPackingError("fixed square requires the corner profile family")
    if allow_internal_edge_allocation:
        from .general_metric_rectangular_packing import _parse, _restricted_compatibility
        parsed, adjacency, _ = _parse(tree)
        if allow_stepped_subtree_allocation or not _restricted_compatibility(parsed, adjacency):
            if not allow_general_recursive_packing:
                raise MetricPackingError("internal edge allocation requires general recursive packing")
            if allow_extra_pocket_width or allow_nested_terminal_branches:
                raise MetricPackingError("internal edge allocation cannot replace enabled legacy options")
            from .internal_edge_allocation import build_internal_edge_packing
            return build_internal_edge_packing(tree, square_grid_size=square_grid_size,
                allow_stepped_subtree_allocation=allow_stepped_subtree_allocation,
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
                internal_allocation_progress_callback=internal_allocation_progress_callback,
                square_terminal_branches=square_terminal_branches,
                require_mixed_terminal_roots=require_mixed_terminal_roots,
                allow_internal_allocation_pruning=allow_internal_allocation_pruning,
                allow_unit_grid_allocation=allow_unit_grid_allocation,
                allow_odd_square=allow_odd_square,
                prefer_minimal_closed_terminals=prefer_minimal_closed_terminals,
                prefer_fewer_closed_terminals=prefer_fewer_closed_terminals,
                prefer_global_mixed_terminal_roots=prefer_global_mixed_terminal_roots,
                preserve_owner_pair_hinges=preserve_owner_pair_hinges,
                prefer_bounded_repeated_returns=prefer_bounded_repeated_returns,
                allow_boundary_return_fronts=allow_boundary_return_fronts,
                allow_clipped_return_fronts=allow_clipped_return_fronts,
                require_reflection_symmetry=require_reflection_symmetry,
                allocation_arrangement=allocation_arrangement,
                semantic_target_bundle=semantic_target_bundle if arranged else None,
                allow_topology_only_reflection=allow_topology_only_reflection,
                reflection_axis=reflection_axis,reflection_pairing=reflection_pairing,
                max_search_states=internal_allocation_max_search_states)
        # Preserve the actual working restricted backend, options and output.
        # A new selector cannot silently be ignored by that preserved backend.
        if prefer_bounded_repeated_returns:
            raise MetricPackingError('preserved legacy backend does not support bounded return preference')
        if prefer_global_mixed_terminal_roots:
            raise MetricPackingError("preserved legacy backend does not support global mixed-root preference")
        if require_mixed_terminal_roots:
            raise MetricPackingError("preserved legacy backend cannot satisfy new mixed-root selector")
        if square_terminal_branches:
            raise MetricPackingError("preserved legacy backend does not accept square terminal requests")
    if allow_corner_allocation_profiles:
        from .general_metric_rectangular_packing import _parse, _restricted_compatibility
        parsed, adjacency, _ = _parse(tree)
        if not _restricted_compatibility(parsed, adjacency):
            if not allow_general_recursive_packing or not allow_paired_terminal_fronts:
                raise MetricPackingError("corner profiles require general packing and paired terminal fronts")
            if allow_extra_pocket_width or allow_nested_terminal_branches:
                raise MetricPackingError("corner profiles cannot replace an enabled legacy backend")
            raise MetricPackingError('UNSUPPORTED_CONTRACT: historical corner-profile adapter is not restored')
        if square_terminal_branches:
            raise MetricPackingError("preserved legacy backend does not accept square terminal requests")
        if square_grid_size is not None:
            raise MetricPackingError("preserved legacy backend does not accept a new square override")
    if type(allow_paired_terminal_fronts) is not bool:
        raise MetricPackingError("allow_paired_terminal_fronts must be boolean")
    if allow_paired_terminal_fronts and not allow_general_recursive_packing:
        from .general_metric_rectangular_packing import _parse, _restricted_compatibility
        parsed, adjacency, _ = _parse(tree)
        if not _restricted_compatibility(parsed, adjacency) or allow_nested_terminal_branches:
            raise MetricPackingError("paired fronts require general packing outside the preserved restricted domain")
    if not isinstance(allow_general_recursive_packing, bool):
        raise MetricPackingError("allow_general_recursive_packing must be boolean")
    if allow_general_recursive_packing:
        if allow_extra_pocket_width or allow_nested_terminal_branches:
            raise MetricPackingError("general recursive packing is a separate opt-in option")
        from .general_metric_rectangular_packing import build_general_metric_rectangular_packing
        return build_general_metric_rectangular_packing(tree, allow_paired_terminal_fronts=allow_paired_terminal_fronts)
    if not isinstance(allow_extra_pocket_width, bool):
        raise MetricPackingError("allow_extra_pocket_width must be boolean")
    if not isinstance(allow_nested_terminal_branches, bool):
        raise MetricPackingError("allow_nested_terminal_branches must be boolean")
    if allow_nested_terminal_branches:
        raise MetricPackingError('UNSUPPORTED_CONTRACT: historical nested-terminal adapter is not restored')
    if not isinstance(tree, dict) or not isinstance(tree.get("children"), list):
        raise MetricPackingError("tree must contain a children edge list")
    adjacency: dict[str, list[dict[str, Any]]] = {}
    edges: list[dict[str, Any]] = []
    names: set[str] = set()
    for original in tree["children"]:
        if not isinstance(original, dict):
            raise MetricPackingError("edge must be an object")
        name, start, end = (original.get(k) for k in ("name", "start", "end"))
        if any(not isinstance(v, str) or not v for v in (name, start, end)):
            raise MetricPackingError("edge name/start/end must be nonempty strings")
        if name in names or start == end:
            raise MetricPackingError("duplicate edge name or self edge")
        names.add(name)
        edge = {"name": name, "start": start, "end": end,
                "length": original.get("length"), "grid_length": _grid_length(original.get("length"))}
        edges.append(edge)
        adjacency.setdefault(start, []).append(edge)
        adjacency.setdefault(end, []).append(edge)
    if len(edges) != 7 or len(adjacency) != 8 or tree.get("root") not in adjacency:
        raise MetricPackingError("requires a rooted eight-node, seven-edge tree")
    visited, pending = set(), [tree["root"]]
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        pending.extend(e["end"] if e["start"] == node else e["start"]
                       for e in adjacency[node])
    joints = sorted(n for n, incident in adjacency.items() if len(incident) == 4)
    if len(visited) != 8 or len(joints) != 2 or any(len(es) not in (1, 4) for es in adjacency.values()):
        raise MetricPackingError("requires two degree-four junctions and six connected leaves")
    rivers = [e for e in edges if {e["start"], e["end"]} == set(joints)]
    if len(rivers) != 1:
        raise MetricPackingError("junctions must share exactly one river")
    river = rivers[0]
    leaves = {j: [e for e in adjacency[j] if e is not river] for j in joints}
    if any(len(es) != 3 or any(len(adjacency[e["end"] if e["start"] == j else e["start"]]) != 1
                              for e in es) for j, es in leaves.items()):
        raise MetricPackingError("each junction must own three terminal branches")
    widths = {j: max(e["grid_length"] for e in leaves[j]) for j in joints}
    n = sum(widths.values()) + river["grid_length"]
    width_allocation = None
    if allow_extra_pocket_width:
        base_n = n
        minimum_heights = {}
        for joint in joints:
            a, b, c = sorted(e["grid_length"] for e in leaves[joint])
            minimum_heights[joint] = b + 2 * a + c
        n = max(base_n, *minimum_heights.values())
        excess = n - base_n
        expanded_joint = None
        if excess:
            expanded_joint = next(j for j in joints if minimum_heights[j] == n)
            widths[expanded_joint] += excess
        width_allocation = {"enabled": True, "base_grid_size": base_n, "grid_size": n,
                            "minimum_pocket_heights": minimum_heights, "extra_width": excess,
                            "expanded_joint": expanded_joint, "pocket_widths": dict(widths),
                            "rule": "entire excess goes to first stable joint with minimum height equal to square side"}
    if n > GRID_CAP:
        raise MetricPackingError(f"grid {n} exceeds frozen cap {GRID_CAP}")

    segments: set[Segment] = set()
    allocation: list[dict[str, Any]] = []
    joint_hinges: dict[str, tuple[Segment, ...]] = {}

    def record(p: tuple[int, int], q: tuple[int, int], role: str) -> Segment:
        a, b = sorted((tuple(map(Fraction, p)), tuple(map(Fraction, q))))
        return Segment(a, b, role)

    def segment(p: tuple[int, int], q: tuple[int, int], role: str) -> Segment | None:
        if p == q:
            return None
        s = record(p, q, role)
        segments.add(s)
        return s

    def polygon(x0: int, y0: int, x1: int, y1: int) -> list[list[str]]:
        return [[str(x), str(y)] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]

    for p, q in (((0, 0), (n, 0)), ((n, 0), (n, n)), ((n, n), (0, n)), ((0, n), (0, 0))):
        segment(p, q, "boundary")

    for side, joint in enumerate(joints):
        width = widths[joint]
        ordered = sorted(leaves[joint], key=lambda e: (e["grid_length"], e["name"]))
        middle, bottom, top = ordered[0], ordered[1], ordered[2]
        heights = (bottom["grid_length"], 2 * middle["grid_length"],
                   n - bottom["grid_length"] - 2 * middle["grid_length"])
        if heights[2] < top["grid_length"]:
            raise MetricPackingError(f"unsupported pocket dimensions at joint {joint!r}")
        # Local x increases from the paper border toward the river, on either side.
        def point(x: int, y: int) -> tuple[int, int]:
            return (x if side == 0 else n - x, y)

        hinge_list: list[Segment] = []
        hinge_list.append(segment(point(width, 0), point(width, n), "hinge"))
        y0 = 0
        for index, (edge, height) in enumerate(zip((bottom, middle, top), heights)):
            y1 = y0 + height
            if index < 2:
                hinge_list.append(segment(point(0, y1), point(width, y1), "hinge"))
            roots = [record(point(width, y0), point(width, y1), "hinge")]
            for y in ([y1] if index == 0 else [y0] if index == 2 else [y0, y1]):
                roots.append(record(point(0, y), point(width, y), "hinge"))
            if index == 0:
                extent = min(width, height)
                segment(point(width, y1), point(width - extent, y1 - extent), "ridge")
            elif index == 2:
                extent = min(width, height)
                segment(point(width, y0), point(width - extent, y0 + extent), "ridge")
            else:
                extent = edge["grid_length"]
                center = (width - extent, y0 + extent)
                segment(point(width, y0), point(*center), "ridge")
                segment(point(width, y1), point(*center), "ridge")
                segment(point(0, center[1]), point(*center), "ridge")
            x0, x1 = (0, width) if side == 0 else (n - width, n)
            allocation.append({"branch": edge["name"], "kind": "flap", "joint": joint,
                               "start": edge["start"], "end": edge["end"],
                               "polygon": polygon(x0, y0, x1, y1),
                               "requested_length": edge["length"], "grid_length": edge["grid_length"],
                               "root_hinges": [_json_segment(s) for s in roots]})
            y0 = y1
        joint_hinges[joint] = tuple(sorted(hinge_list, key=lambda s: (s.p1, s.p2)))
    river_roots = [next(s for s in joint_hinges[j] if s.p1[0] == s.p2[0]) for j in joints]
    allocation.append({"branch": river["name"], "kind": "river", "joint": None,
                       "start": river["start"], "end": river["end"], "endpoint_joints": joints,
                       "polygon": polygon(widths[joints[0]], 0, n - widths[joints[1]], n),
                       "requested_length": river["length"], "grid_length": river["grid_length"],
                       "root_hinges": [_json_segment(s) for s in river_roots]})
    packing = Packing(tuple(sorted(segments, key=lambda s: (s.p1, s.p2, s.role))), n,
                      {"method": METHOD, "input": "own semantic tree only",
                       "semantic_units_per_grid": str(QUANTUM), "original_material_square": [0, 0, n, n],
                       "river_coordinate": "oriented between distinct joint contours; no midpoint ridge",
                       "tip_spines": "source-layout axial ridge role retained; assignment unverified",
                       "physical_acceptance_claim": False})
    if width_allocation is not None:
        packing.recovery.update({"method": EXTRA_WIDTH_METHOD, "extra_pocket_width": width_allocation})
    return MetricRectangularPacking(packing, tuple(sorted(allocation, key=lambda a: a["branch"])), joint_hinges)

"""Native allocation entry and legal root-production preferences.

A two-ended root strip retains the existing rectangular production, including
numeric reflected terminal rows where legal. Compound pockets use the recursive
owner-region terminal/collar productions. Selection happens from legal input
incidence before search; failure never invokes another engine or stored paper.
Both paths preserve original owner records through the existing native gates.
"""
from __future__ import annotations

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import GRID_CAP, MetricPackingError


_RECTANGULAR_ROOT_OPTIONS = dict(
    allow_boundary_return_fronts=True,
    allow_clipped_return_fronts=True,
    allow_child_requirement_placement=True,
    allow_stepped_side_placement=True,
    allow_recursive_region_requirements=True,
    allow_child_first_rectangle_tiling=True,
    chain_group_layout_policy='PREFER',
    prefer_shared_edge_terminal_rows=True,
)


def _two_ended_root(edges, adjacency):
    """Local straight-strip production: two endpoint joints, terminal banks."""
    for edge in edges:
        endpoints = (edge['start'], edge['end'])
        if not all(len(adjacency[joint]) > 1 for joint in endpoints):
            continue
        if all(len(adjacency[e['end'] if e['start'] == joint else e['start']]) == 1
               for joint in endpoints for e in adjacency[joint] if e['name'] != edge['name']):
            return edge
    return None


def _numeric_bilateral_root(tree, edges, adjacency, other, root_strip):
    """Check numeric reflected rows, retaining compatible width intent.

    Width is source metadata here, not a certificate of emitted flap width.
    Equal reflected widths let the existing metric production preserve the
    requested pairing; asymmetric material still needs the contour policy.
    """
    from .internal_reflection_allocation import source_reflection
    if tree['root'] not in (root_strip['start'], root_strip['end']):
        return False
    oriented = {}
    def visit(joint, incoming=None):
        rows = []
        for edge in adjacency[joint]:
            if edge['name'] == incoming:
                continue
            endpoint = other(edge, joint)
            child = endpoint if len(adjacency[endpoint]) > 1 else None
            rows.append((edge, child))
            if child is not None:
                visit(child, edge['name'])
        oriented[joint] = rows
    visit(tree['root'])
    try:
        reflection = source_reflection(tree, oriented)
    except (MetricPackingError, KeyError, TypeError, ValueError, OverflowError):
        return False
    sigma = reflection['edges']
    source = {row['name']: row for row in tree['children']}
    if any(source[name].get('width', 1) != source[mate].get('width', 1)
           for name, mate in sigma.items()):
        return False
    if (any(type(row.get('width', 1)) in (int, float) and row.get('width', 1) > 1
            for row in source.values())
            and not any(name != mate for name, mate in sigma.items())):
        # No reflected pair needs this marked-material routing exception.
        return False
    for joint in (root_strip['start'], root_strip['end']):
        if reflection['vertices'][joint] != joint or sigma[root_strip['name']] != root_strip['name']:
            return False
        terminals = [edge['name'] for edge in adjacency[joint] if edge['name'] != root_strip['name']]
        if sum(sigma[name] == name for name in terminals) > 1:
            return False
        if any(sigma[name] not in terminals for name in terminals):
            return False
    return True


def prepare_native_allocation_options(tree, options=None):
    """Freeze legal production preferences before allocation and saved audits.

    Explicit existing selectors remain exact requests. The ordinary native
    request enables legal root productions automatically; names never choose a
    rule, and no physical acceptance requirement is changed here.
    """
    options = dict(options or {})
    bundle = options.get('semantic_target_bundle')
    # A complete original-path mapping is an input contract, not a request to
    # select a historical production. Validate it before inspecting incidence.
    supplied_selectors = set(options) - {'semantic_target_bundle', 'terminal_surplus', 'corigami_branch_order', 'corigami_order_source', 'corigami_order_deadline'}
    if supplied_selectors:
        return options
    if bundle is None:
        from .native_linear_chains import build_linear_chain_bundle
        bundle = build_linear_chain_bundle(tree)
        if bundle is not None:
            options['semantic_target_bundle'] = bundle
    metric_tree = tree
    if bundle is not None:
        from .semantic_target_mapping import validate_semantic_target_bundle
        metric_tree = validate_semantic_target_bundle(tree, bundle)['reduced_metric_tree']
    edges, adjacency, other = _parse(metric_tree)
    strip = _two_ended_root(edges, adjacency)
    explicit_flaps = any(row.get('shaping_flap') is True for row in metric_tree['children'])
    marked_width = any(type(row.get('width', 1)) in (int, float) and row.get('width', 1) > 1
                       for row in metric_tree['children'])
    bilateral = (strip is not None and bundle is None and not explicit_flaps
        and _numeric_bilateral_root(metric_tree, edges, adjacency, other, strip))
    if strip is not None and not explicit_flaps and (not marked_width or bilateral):
        result = dict(_RECTANGULAR_ROOT_OPTIONS)
        # A metric-only reduction does not invent semantic directions.
        if bilateral:
            result['require_bilateral_axis_slabs'] = True
    else:
        # A terminal star and every compound pocket use the same local grammar;
        # recursive branch incidence no longer disqualifies a child region.
        result = dict(allow_native_contour_wrap=True)
    return {**result, **options}


def build_native_allocation(tree, **kwargs):
    """Build one fresh allocation; resource arguments do not select productions."""
    from .metric_rectangular_packing import build_metric_rectangular_packing
    resources = {'square_grid_size', 'grid_size_candidates',
        'grid_search_deadline_monotonic', 'internal_allocation_progress_callback',
        'internal_allocation_max_search_states'}
    options = prepare_native_allocation_options(tree,
        {name:value for name,value in kwargs.items() if name not in resources})
    mandatory = dict(allow_general_recursive_packing=True,
        allow_internal_edge_allocation=True, allow_stepped_subtree_allocation=True,
        allow_unit_grid_allocation=True, preserve_owner_pair_hinges=True)
    return build_metric_rectangular_packing(tree, **{**mandatory, **options,
        **{name:value for name,value in kwargs.items() if name in resources}})

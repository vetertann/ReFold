"""First straight-strip ordering from tree requirements, never reference paper.

COrigami's first-river area estimate counts non-river flap length squared, not
internal rivers (engine.utils_tree._calculate_area_for_river_side). A river has
degree at least three at both ends; degree-two chain edges are counted as flaps.
Its symmetric
half solve counts axis flaps once and one member of each reflected pair. This
estimate only orders attempts; native material and chart gates remain required.
"""
from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import MetricPackingError


POLICY = 'native_edge_first_body_v1'


def body_strip_requirements(tree, strip_name, *, spend=lambda: None):
    edges, adjacency, other = _parse(tree)
    by_name = {edge['name']: edge for edge in edges}
    strip = by_name[strip_name]
    oriented = {}

    def orient(joint, incoming=None):
        rows = []
        for edge in adjacency[joint]:
            if edge['name'] == incoming:
                continue
            endpoint = other(edge, joint)
            child = endpoint if len(adjacency[endpoint]) > 1 else None
            rows.append((edge, child))
            if child is not None:
                orient(child, edge['name'])
        oriented[joint] = rows

    orient(tree['root'])
    def spend_many(count=1):
        for _ in range(count):
            spend()
    from .internal_reflection_allocation import source_reflection
    try:
        reflection = source_reflection(tree, oriented, spend=spend_many)
        sigma = reflection['edges']
        # Half solving applies only to a strip on the original reflection axis.
        if (sigma[strip_name] != strip_name or any(
                reflection['vertices'][joint] != joint
                for joint in (strip['start'], strip['end']))):
            sigma = None
    except MetricPackingError as error:
        if getattr(error, 'search_diagnostics', {}).get('result') == 'RESOURCE_UNKNOWN':
            raise
        sigma = None

    def walk(joint, incoming):
        flaps, depth = [], 0
        for edge in adjacency[joint]:
            if edge['name'] == incoming:
                continue
            spend()
            endpoint = other(edge, joint)
            if not all(len(adjacency[v]) >= 3 for v in (edge['start'], edge['end'])):
                flaps.append(edge['name'])
            if len(adjacency[endpoint]) == 1:
                path_depth = edge['grid_length']
            else:
                descendants, child_depth = walk(endpoint, edge['name'])
                flaps.extend(descendants)
                path_depth = edge['grid_length'] + child_depth
            depth = max(depth, path_depth)
        return flaps, depth

    requirements = {}
    for joint in (strip['start'], strip['end']):
        terminals, depth = walk(joint, strip_name)
        included = [name for name in terminals if sigma is None or name <= sigma[name]]
        requirements[joint] = dict(
            terminal_area=sum(by_name[name]['grid_length']**2 for name in included),
            collar_path_depth=depth)
    return dict(policy=POLICY, strip=strip_name, demand_units='grid_cells_squared',
        applicable=all(len(adjacency[joint]) >= 3 for joint in (strip['start'], strip['end'])),
        demand_scope='reflection_half' if sigma is not None else 'whole_tree',
        reflection_rule='native original numeric azimuth/elevation reflection; not upstream symmetry detection',
        sides=requirements)


def edge_first_widths(n, k, start, end, requirements):
    """Increasing distance from the edge, smaller demand on the smaller bank.

    Mirroring the offset, rather than semantic joints, preserves the existing
    owner orientation. Every original offset remains available exactly once.
    """
    sides = requirements['sides']
    if not requirements.get('applicable', True):
        return list(range(1, n-k))
    reverse = sides[start]['terminal_area'] > sides[end]['terminal_area']
    return [n-k-offset if reverse else offset for offset in range(1, n-k)]

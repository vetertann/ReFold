"""Explicit semantic main-path/material-reflection contracts.

This reader validates original incidence and every original segment before
deriving a packing quotient.  It supplies no placements, charts or fold signs.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction as Q

from .general_metric_rectangular_packing import _parse
from .internal_reflection_allocation import source_reflection
from .metric_rectangular_packing import MetricPackingError
from .semantic_target_mapping import validate_semantic_target_bundle


SCHEMA = 'allocation_arrangement.v1'


def _require(ok, reason, status='INVALID_REQUEST'):
    if not ok:
        exc = MetricPackingError(status + ': allocation arrangement: ' + reason)
        exc.search_diagnostics = {'result': status, 'reason': reason}
        raise exc


def _rooted(tree, adjacency, other):
    oriented = {}

    def visit(joint, incoming=None):
        rows = []
        for edge in sorted(adjacency[joint], key=lambda e: (e['grid_length'], e['name'])):
            if edge is incoming:
                continue
            endpoint = other(edge, joint)
            child = endpoint if len(adjacency[endpoint]) > 1 else None
            rows.append((edge, child))
            if child is not None:
                visit(child, edge)
        oriented[joint] = tuple(rows)

    visit(tree['root'])
    return oriented


def _path(path, edges, adjacency):
    _require(isinstance(path, dict) and set(path) == {'vertices', 'segments'}, 'invalid main_path keys')
    vertices, segments = path['vertices'], path['segments']
    _require(isinstance(vertices, list) and isinstance(segments, list) and
             len(vertices) == len(segments) + 1 and len(segments) >= 2,
             'main path must list a terminal-to-terminal vertex/segment sequence')
    _require(all(isinstance(v, str) and v in adjacency for v in vertices) and
             len(set(vertices)) == len(vertices), 'main path vertices must be known and simple')
    _require(all(isinstance(e, str) and e in edges for e in segments) and
             len(set(segments)) == len(segments), 'main path segments must be known and simple')
    _require(len(adjacency[vertices[0]]) == len(adjacency[vertices[-1]]) == 1,
             'main path endpoints must be original terminals')
    for index, name in enumerate(segments):
        edge = edges[name]
        _require({edge['start'], edge['end']} == set(vertices[index:index + 2]),
                 'main path segment incidence differs: ' + name)
    return vertices, segments


def _reflection(tree, adjacency, other, pairing):
    try:
        return source_reflection(tree, _rooted(tree, adjacency, other), pairing=pairing,
                                 allow_topology_only_reflection=True)
    except MetricPackingError as exc:
        _require(False, 'original correspondence rejected: ' + str(exc))


def validate_allocation_arrangement(tree, request, semantic_target_bundle=None):
    """Validate one required exact contract and retain its original-ID binding.

    ``tree`` is the complete detailed input.  A supplied semantic bundle is
    validated by the existing reader and explicitly chooses its reduced tree
    for packing.  An absent/FREE request is bypassed by the public dispatcher;
    this function deliberately does not infer a path or a pairing.
    """
    _require(isinstance(request, dict) and set(request) == {
        'schema', 'mode', 'requirement', 'main_path', 'off_path_groups', 'correspondence'},
        'invalid request keys')
    _require(request['schema'] == SCHEMA, 'unsupported schema', 'UNSUPPORTED_CONTRACT')
    _require(request['mode'] in ('EXACT_REFLECTION', 'OPPOSITE_SIDES', 'FREE'), 'unknown mode')
    _require(request['requirement'] in ('REQUIRED', 'PREFERRED'), 'unknown requirement')
    _require(request['mode'] == 'EXACT_REFLECTION' and request['requirement'] == 'REQUIRED',
             'only EXACT_REFLECTION + REQUIRED has a construction rule', 'UNSUPPORTED_CONTRACT')
    try:
        detailed_edges, detailed_adjacency, detailed_other = _parse(tree)
    except (MetricPackingError, KeyError, TypeError, ValueError) as exc:
        _require(False, 'invalid detailed tree: ' + str(exc))
    detailed_by_name = {e['name']: e for e in detailed_edges}
    path_vertices, path_segments = _path(request['main_path'], detailed_by_name, detailed_adjacency)
    _require(tree['root'] in path_vertices[1:-1], 'declared root must be interior to main path',
             'UNSUPPORTED_ROOT_FRAME')
    detailed_reflection = _reflection(tree, detailed_adjacency, detailed_other, request['correspondence'])
    sigma = detailed_reflection['edges']
    path_set = set(path_segments)
    _require({name for name, mate in sigma.items() if name == mate} == path_set,
             'correspondence must fix exactly the original main-path segments')

    # Each role is attached to an entire component, including its private
    # degree-two segments; an incident label is never just a shallow mirror.
    components, component_roles, groups = {}, {}, {}
    for joint in path_vertices:
        for edge in detailed_adjacency[joint]:
            if edge['name'] in path_set:
                continue
            names, pending = set(), [(joint, edge)]
            while pending:
                parent, current = pending.pop()
                name = current['name']
                _require(name not in names and name not in path_set, 'off-path component crosses main path')
                names.add(name)
                child = detailed_other(current, parent)
                pending.extend((child, e) for e in detailed_adjacency[child] if e is not current)
            components[joint, edge['name']] = frozenset(names)
    raw_groups = request['off_path_groups']
    _require(isinstance(raw_groups, list), 'off_path_groups must be an ordered list')
    covered = set()
    for group in raw_groups:
        _require(isinstance(group, dict) and set(group) == {'joint', 'pairs'}, 'invalid off-path group keys')
        joint, pairs = group['joint'], group['pairs']
        _require(isinstance(joint, str) and joint in path_vertices and joint not in groups,
                 'unknown or repeated path joint')
        _require(isinstance(pairs, list), 'pairs must be an ordered list')
        groups[joint] = []
        for order, pair in enumerate(pairs):
            _require(isinstance(pair, list) and len(pair) == 2 and
                     all(isinstance(name, str) and (joint, name) in components for name in pair) and
                     pair[0] != pair[1], 'pair must name two whole incident off-path components')
            left, right = pair
            _require(not ({(joint, left), (joint, right)} & covered), 'off-path component repeated')
            _require(sigma[left] == right and
                     {sigma[name] for name in components[joint, left]} == set(components[joint, right]),
                     'pair does not exchange its complete original components')
            covered.update(((joint, left), (joint, right)))
            groups[joint].append([left, right])
            for side, incident in enumerate(pair):
                for name in components[joint, incident]:
                    component_roles[name] = (joint, order, side, incident)
    _require(covered == set(components), 'off-path groups must cover every original off-path component')

    mapping = None
    if semantic_target_bundle is not None:
        try:
            mapping = validate_semantic_target_bundle(tree, semantic_target_bundle)
        except (MetricPackingError, KeyError, TypeError, ValueError) as exc:
            _require(False, 'semantic reduction rejected: ' + str(exc))
        packing_tree = mapping['reduced_metric_tree']
        chain_rows = mapping['chain_mapping']
    else:
        packing_tree = tree
        chain_rows = []
        for edge in tree['children']:
            chain_rows.append({'old_metric': {k: edge[k] for k in ('name', 'start', 'end', 'length')},
                               'ordered_segments': [{'segment': edge['name'], 'start': edge['start'],
                                  'end': edge['end'], 'length': edge['length'],
                                  'path_interval': [0, edge['length']]}], 'internal_nodes': [],
                               'length_sum': edge['length'], 'adjacent_bends': []})
    reduced_edges, reduced_adjacency, reduced_other = _parse(packing_tree)
    reduced_by_name = {e['name']: e for e in reduced_edges}
    reduced_to_detailed = {row['old_metric']['name']: [p['segment'] for p in row['ordered_segments']]
                           for row in chain_rows}
    detailed_to_reduced = {name: reduced for reduced, names in reduced_to_detailed.items() for name in names}
    rows_by_name = {row['old_metric']['name']: row for row in chain_rows}
    reduced_sigma, quotient = {}, {}
    for name, chain in reduced_to_detailed.items():
        roles = {('MAIN',) if segment in path_set else component_roles[segment] for segment in chain}
        _require(len(roles) == 1, 'a reduced edge crosses a main/component boundary: ' + name,
                 'UNSUPPORTED_CONTRACT')
        mates = [sigma[segment] for segment in chain]
        mate_names = {detailed_to_reduced[segment] for segment in mates}
        _require(len(mate_names) == 1, 'original correspondence crosses reduced chains: ' + name)
        mate = next(iter(mate_names)); reduced_sigma[name] = mate
        edge, mate_edge = reduced_by_name[name], reduced_by_name[mate]
        vertices = detailed_reflection['vertices']
        endpoints = (vertices[edge['start']], vertices[edge['end']])
        if endpoints == (mate_edge['start'], mate_edge['end']):
            direction = 1
            _require(mates == reduced_to_detailed[mate], 'ordered original chains do not commute: ' + name)
        else:
            _require(endpoints == (mate_edge['end'], mate_edge['start']), 'quotient endpoint correspondence differs: ' + name)
            direction = -1
            _require(mates == list(reversed(reduced_to_detailed[mate])),
                     'reversed original chains do not commute: ' + name)
        source_parts = rows_by_name[name]['ordered_segments']
        mate_parts = rows_by_name[mate]['ordered_segments']
        if direction < 0:
            mate_parts = list(reversed(mate_parts))
        total = Q(str(edge['length']))
        for part, other_part in zip(source_parts, mate_parts):
            interval = [Q(str(x)) for x in part['path_interval']]
            other_interval = [Q(str(x)) for x in other_part['path_interval']]
            if direction < 0:
                other_interval = [total - other_interval[1], total - other_interval[0]]
            _require(Q(str(part['length'])) == Q(str(other_part['length'])) and interval == other_interval,
                     'original sublength/interval correspondence differs: ' + part['segment'])
        quotient[name] = {'mate': mate, 'ordered_direction': direction,
                          'ordered_segments': list(chain), 'mate_segments': mates}
    reflection = _reflection(packing_tree, reduced_adjacency, reduced_other, reduced_sigma)

    reduced_path_segments, reduced_path_vertices = [], [path_vertices[0]]
    index = 0
    while index < len(path_segments):
        name = detailed_to_reduced[path_segments[index]]
        chain = reduced_to_detailed[name]
        count = len(chain)
        actual = path_segments[index:index + count]
        _require(actual == chain or actual == list(reversed(chain)),
                 'main path is not a complete ordered reduced chain: ' + name, 'UNSUPPORTED_CONTRACT')
        _require(name not in reduced_path_segments, 'reduced main path repeats an owner')
        reduced_path_segments.append(name); index += count
        reduced_path_vertices.append(path_vertices[index])
    _path({'vertices': reduced_path_vertices, 'segments': reduced_path_segments}, reduced_by_name, reduced_adjacency)
    _require(packing_tree['root'] in reduced_path_vertices[1:-1], 'reduction removed the original root frame',
             'UNSUPPORTED_ROOT_FRAME')
    reduced_groups = {}
    for joint, pairs in groups.items():
        _require(not pairs or joint in reduced_adjacency, 'reduction removed a paired path joint',
                 'UNSUPPORTED_CONTRACT')
        if joint in reduced_adjacency:
            reduced_groups[joint] = [[detailed_to_reduced[left], detailed_to_reduced[right]] for left, right in pairs]
    root_index = reduced_path_vertices.index(packing_tree['root'])
    edge_roles = {}
    for index, name in enumerate(reduced_path_segments):
        edge_roles[name] = ('MAIN', 'BACKWARD' if index < root_index else 'FORWARD', index, name)
    for name, chain in reduced_to_detailed.items():
        if name not in edge_roles:
            joint, order, side, incident = component_roles[chain[0]]
            edge_roles[name] = ('SIDE', joint, order, side, detailed_to_reduced[incident], name)
    reduced_request = {'schema': SCHEMA, 'mode': 'EXACT_REFLECTION', 'requirement': 'REQUIRED',
                       'main_path': {'vertices': reduced_path_vertices, 'segments': reduced_path_segments},
                       'off_path_groups': [{'joint': joint, 'pairs': pairs} for joint, pairs in reduced_groups.items()],
                       'correspondence': reduced_sigma}
    return deepcopy({'schema': SCHEMA, 'request': request, 'reduced_request': reduced_request,
                     'packing_tree': packing_tree, 'semantic_target_mapping': mapping,
                     'reflection': reflection, 'detailed_reflection': detailed_reflection,
                     'main_path': reduced_request['main_path'], 'detailed_main_path': request['main_path'],
                     'groups': reduced_groups, 'edge_roles': edge_roles,
                     'detailed_to_reduced': detailed_to_reduced, 'reduced_to_detailed': reduced_to_detailed,
                     'quotient_correspondence': quotient, 'mode': 'EXACT_REFLECTION', 'requirement': 'REQUIRED'})

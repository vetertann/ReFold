"""Explicit segmented semantic targets for metric packing, without paper bends.

The complete target and ordered path intervals remain available for a future
shaping consumer. An interval is a semantic distance, not a crease or material
hinge certificate. No collapsed direction is inferred from a path length.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from fractions import Fraction

from .metric_rectangular_packing import MetricPackingError


def admitted_metric_tree(artifact, original_tree, expected_bundle=None):
    """Resolve only an independently supplied original-segment contract.

    Never infer the expected detailed input from the artifact under review.
    Existing reduced-tree readers can still be called without a bundle; that
    legacy use makes no new claim about independently requested private nodes.
    """
    if expected_bundle is None:
        return original_tree, None
    context = validate_semantic_target_bundle(original_tree, expected_bundle)
    _require(artifact.get('source_tree') == context['reduced_metric_tree'],
             'artifact changes the independently reduced original tree')
    _require(artifact.get('semantic_target_context') == context,
             'artifact changes independently requested original segments or intervals')
    return context['reduced_metric_tree'], context


def _require(condition, reason):
    if not condition:
        raise MetricPackingError('semantic target mapping: ' + reason)


def _exact(value):
    _require(type(value) in (int, float, str), 'invalid exact length or interval')
    try:
        return Fraction(str(value))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise MetricPackingError('semantic target mapping: invalid exact length or interval') from exc


def validate_semantic_target_bundle(tree, bundle):
    """Read back every supplied path against actual target incidence and metrics.

    Bundle keys match the saved target/map/reduction artifacts. The mapping is
    explicit, rather than an automatic degree-two contraction policy. Generic
    straight chains are legal too; direction quality is not a packing gate.
    """
    from .general_metric_rectangular_packing import _parse
    from .llm_semantics import validate_semantic_tree

    _require(isinstance(bundle, dict) and set(bundle) == {
        'detailed_target', 'chain_mapping', 'reduced_metric_tree'}, 'invalid bundle keys')
    detailed = bundle['detailed_target']
    _require(isinstance(detailed, dict) and detailed == tree, 'detailed target differs from input tree')
    _require(validate_semantic_tree(detailed) == detailed, 'semantic boundary or normalization rejected')
    _require(all(not e.get('children') for e in detailed['children']), 'flat detailed target required')
    # The same parser used at the actual packing boundary checks connected trees.
    _, graph, _ = _parse(detailed)
    reduced = bundle['reduced_metric_tree']
    edges, reduced_graph, _ = _parse(reduced)
    _require({k: v for k, v in detailed.items() if k != 'children'} ==
             {k: v for k, v in reduced.items() if k != 'children'}, 'root or target metadata changed')
    metric_keys = {'name', 'start', 'end', 'length'}
    _require(all(metric_keys <= set(e) <= metric_keys|{'width','shaping_flap'}
                 for e in reduced['children']), 'reduced edges must retain only metric and source-pattern metadata')
    mapping = bundle['chain_mapping']
    _require(isinstance(mapping, list) and len(mapping) == len(edges), 'mapping must cover every reduced edge')
    by_name = {e['name']: e for e in detailed['children']}
    used, private = [], []
    for edge, row in zip(reduced['children'], mapping):
        _require(isinstance(row, dict) and set(row) == {
            'old_metric', 'ordered_segments', 'internal_nodes', 'length_sum', 'adjacent_bends'}, 'invalid path record')
        _require(row['old_metric'] == edge, 'path metric differs from reduced edge')
        chain = row['ordered_segments']
        _require(isinstance(chain, list) and bool(chain), 'empty ordered path')
        node, total, internal = edge['start'], Fraction(0), []
        for index, part in enumerate(chain):
            _require(isinstance(part, dict) and set(part) == {
                'segment', 'start', 'end', 'length', 'path_interval'}, 'invalid ordered segment')
            name = part['segment']
            _require(isinstance(name, str) and name in by_name, 'unknown detailed segment')
            actual = by_name[name]
            _require(part['start'] == node == actual['start'] and part['end'] == actual['end'],
                     'ordered path disagrees with actual directed endpoints')
            length = _exact(actual['length'])
            _require(length > 0 and (length * 5).denominator == 1, 'nonpositive or non-grid sublength')
            _require(_exact(part['length']) == length, 'mapped sublength differs from target')
            interval = part['path_interval']
            _require(isinstance(interval, list) and len(interval) == 2 and
                     [_exact(x) for x in interval] == [total, total + length], 'incorrect cumulative interval')
            total += length
            node = actual['end']
            used.append(name)
            if index < len(chain) - 1:
                _require(node not in reduced_graph and len(graph[node]) == 2, 'internal node is not private degree two')
                internal.append(node)
        _require(node == edge['end'], 'ordered path ends at wrong reduced endpoint')
        _require(total == _exact(edge['length']) == _exact(row['length_sum']), 'chain sum changed: ' + edge['name'])
        _require(row['internal_nodes'] == internal, 'internal node list differs from actual path')
        originals=[by_name[part['segment']] for part in chain]
        for key,default in (('width',1),('shaping_flap',False)):
            explicit=any(key in original for original in originals)
            values=[original.get(key,default) for original in originals]
            _require(all(value==values[0] and (key=='width' or type(value) is type(values[0])) for value in values),
                     'path mixes original source-pattern metadata: '+key)
            _require((key in edge)==explicit and (not explicit or
                     (edge[key]==values[0] and (key=='width' or type(edge[key]) is type(values[0])))),
                     'reduced path changes original source-pattern metadata: '+key)
        private.extend(internal)
    _require(Counter(used) == Counter(by_name.keys()), 'detailed segments not covered exactly once')
    _require(len(private) == len(set(private)) and set(private) == set(graph) - set(reduced_graph),
             'private intermediate nodes shared or uncovered')
    return deepcopy({
        'schema': 'semantic_target_mapping.v1',
        **bundle,
        'packing_input': 'reduced_metric_tree',
        'shaping_status': 'NOT_IMPLEMENTED',
        'material_bend_binding': 'UNPROVED: path intervals are semantic distances, not paper hinges',
    })

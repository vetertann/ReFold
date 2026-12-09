"""Validated packing paths; original joints still require material readback."""
from copy import deepcopy

from .semantic_target_mapping import validate_semantic_target_bundle


def validated_chain_context(tree, context):
    keys = ('detailed_target', 'chain_mapping', 'reduced_metric_tree')
    validated = validate_semantic_target_bundle(tree, {key: context[key] for key in keys})
    if context != validated:
        raise ValueError('Shared-strip mapping differs from independently requested originals.')
    return validated


def reduced_chain_tree(tree, context):
    """Retain first-edge metadata for signing; infer no combined pose target."""
    context = validated_chain_context(tree, context)
    by_name = {row['name']: row for row in tree['children']}
    reduced = deepcopy(context['reduced_metric_tree'])
    reduced['children'] = [{**deepcopy(by_name[row['ordered_segments'][0]['segment']]),
                            **deepcopy(row['old_metric'])}
                           for row in context['chain_mapping']]
    return reduced

"""Pure prompt compaction; execution always validates the complete catalog schema."""
from __future__ import annotations

import copy
import json


# Shared tools can change placement or form; structural applicability is separate.
POSING_TOOLS = frozenset({
    'rotation_3d', 'bend_at_joint', 'bend_along_branch', 'bend_to_direction', 'radial_fan', 'tree_edit',
    'simple_fold', 'crimp_fold', 'reverse_fold', 'geometric_simple_fold',
    'thin_limbs_3d', 'level_shifter', 'apply_symmetric',
})
SHAPING_TOOLS = frozenset({
    'narrow_branch',
    'clip_pattern_fold', 'narrow_central_flap', 'fan_out_fold', 'squash_fold',
    'inscribed_flap', 'open_flap', 'fold_spine', 'curve_flap', 'spread_fork',
    'shape_flap_template', 'simple_fold', 'crimp_fold', 'reverse_fold',
    'geometric_simple_fold', 'thin_limbs_3d', 'level_shifter', 'apply_symmetric',
})
PHASE_TOOLS = {'posing': POSING_TOOLS, 'shaping': SHAPING_TOOLS}


def photo_catalog(catalog: list[dict]) -> list[dict]:
    """Describe photo-selected headings without implicit tree-angle defaults.

    This is a copy for the photo decision interface; the execution catalog and
    the no-photo interface retain their existing schemas.
    """
    result = copy.deepcopy(catalog)

    def aiming(schema):
        props = schema.get('properties', {})
        props.pop('target', None)
        required = schema.setdefault('required', [])
        for key in ('az', 'el'):
            if key in props and key not in required:
                required.append(key)

    for row in result:
        name = row['name']
        parameters = row.get('parameters', {})
        props = parameters.get('properties', {})
        if name == 'rotation_3d':
            item = props.get('rotations', {}).get('items', {})
            row['description'] = ('Aim branches at explicit azimuths and elevations selected '
                                  'from the reference photo.')
            if 'narrow' in item.get('properties', {}):
                row['description'] += ' Optionally narrow them.'
            aiming(item)
        elif name == 'bend_to_direction':
            row['description'] = ('Try legal local bends toward an explicit azimuth and '
                                  'elevation selected from the reference photo.')
            aiming(parameters)
        elif name == 'radial_fan':
            row['description'] = ('Spread branches around a photo-selected arc, optionally raising '
                                  'the middle. Choose its horizontal center and vertical base elevation.')
            if 'arc' in props:
                props['arc']['enum'] = [v for v in props['arc']['enum'] if v != 'original']
            for key in ('arc', 'center_az', 'base_el'):
                if key in props and key not in parameters.setdefault('required', []):
                    parameters['required'].append(key)
        elif name == 'tree_edit':
            row['description'] = ('Fold the same length of paper into sections with different '
                                  'directions or widths. Use for joints in the photo-selected pose.')
        elif name == 'pose_finished':
            row['description'] = ('Finish posing and hand accepted paper to shaping. No geometry '
                                  'change or score threshold. Name outstanding photo pose and form defects.')
        elif name == 'apply_symmetric':
            row['description'] = ('Apply a shaping tool to matching left and right branches with '
                                  'mirrored settings. For rotation_3d or bend_to_direction, supply both '
                                  'az and el in each shared or side-specific argument object; tree '
                                  'target aliases are unavailable.')
            for variant in parameters.get('oneOf', []):
                inner = variant.get('properties', {})
                if inner.get('tool', {}).get('const') in ('rotation_3d', 'bend_to_direction'):
                    for key in ('arguments', 'left_arguments', 'right_arguments'):
                        if key in inner:
                            aiming(inner[key])
    return result


def validate_photo_arguments(name: str, arguments: dict) -> None:
    """Reject implicit tree directions inside the worker's recoverable tool step.

    The ordinary executor still validates full schemas and constructs geometry.
    Only angle fallbacks specific to photo authority are checked here.
    """
    if type(arguments) is not dict:
        raise ValueError('Photo tool arguments must be an object.')

    def explicit(item):
        if not isinstance(item, dict) or not {'az', 'el'} <= item.keys() or 'target' in item:
            raise ValueError('Photo aiming requires both az and el chosen from the reference '
                             'photo and forbids tree target aliases.')

    if name == 'rotation_3d':
        rotations = arguments.get('rotations', [])
        if type(rotations) is not list:
            raise ValueError('Photo rotations must be a list.')
        for item in rotations:
            explicit(item)
    elif name == 'bend_to_direction':
        explicit(arguments)
    elif name == 'radial_fan':
        if (not {'arc', 'center_az', 'base_el'} <= arguments.keys()
                or arguments['arc'] == 'original'):
            raise ValueError('Photo spreading requires a spreading arc, center_az and base_el chosen from the reference photo.')
    elif name == 'apply_symmetric' and arguments.get('tool') in ('rotation_3d', 'bend_to_direction'):
        if 'left_arguments' in arguments or 'right_arguments' in arguments:
            explicit(arguments.get('left_arguments'))
            explicit(arguments.get('right_arguments'))
        else:
            explicit(arguments.get('arguments'))


def phase_catalog(catalog: list[dict], phase: str, remaining_steps: int) -> list[dict]:
    """Actual legal tools, with symmetric inner choices restricted to the phase.

    Idempotent: both the worker and transport can enforce this. pose_finished is
    a model-chosen handoff, never a geometry edit, so remains legal at zero budget.
    """
    allowed = PHASE_TOOLS[phase]
    result = []
    if remaining_steps > 0:
        for source in catalog:
            if source['name'] not in allowed:
                continue
            row = copy.deepcopy(source)
            if row['name'] == 'apply_symmetric':
                parameters = row.get('parameters', {})
                if 'oneOf' in parameters:
                    parameters['oneOf'] = [v for v in parameters['oneOf']
                        if v.get('properties', {}).get('tool', {}).get('const')
                        in allowed - {'apply_symmetric'}]
                    if not parameters['oneOf']:
                        continue
            result.append(row)
    if phase == 'posing':
        result.append({
            'name': 'pose_finished',
            'description': 'Finish posing and hand accepted paper to shaping. No geometry change or score threshold. Name outstanding original directions and form defects.',
            'parameters': {'type': 'object', 'properties': {},
                           'required': [], 'additionalProperties': False},
        })
    return result


def compact_catalog(catalog: list[dict]) -> dict:
    """Factor repeated semantic domains and element lists, preserving all tools.

    ``?`` marks optional argument names. Symmetric inner arguments refer to the
    already-described actuator instead of repeating its schema fourteen times.
    This representation is prompt guidance, never an execution validator.
    """
    domains = {}
    signatures = {}
    groups = {}
    group_signatures = {}

    def domain(schema, hint):
        signature = json.dumps(schema, sort_keys=True, separators=(',', ':'))
        if signature not in signatures:
            key = hint or 'choice'
            suffix = 2
            while key in domains:
                key = f'{hint}_{suffix}'
                suffix += 1
            signatures[signature] = key
            domains[key] = copy.deepcopy(schema)
        return '$' + signatures[signature]

    def compact(schema, hint=''):
        if 'oneOf' in schema:
            # apply_symmetric is the only oneOf in the reviewed facade.
            variants = schema['oneOf']
            if variants and all('tool' in v.get('properties', {}) for v in variants):
                properties = variants[0]['properties']
                return {
                    'tool': [v['properties']['tool']['const'] for v in variants],
                    'element_name': compact(properties['element_name'], 'element'),
                    'partner_name?': compact(properties['partner_name'], 'element'),
                    'arguments?': 'Arguments of chosen tool, omitting element_name; rotation_3d uses one rotation item; thin_limbs_3d uses optional distal.',
                    'left_arguments?': 'Same schema as arguments; supply both side argument objects or neither. thin_limbs_3d uses shared arguments only.',
                    'right_arguments?': 'Same schema as left_arguments.',
                    'min_symmetry?': compact(properties['min_symmetry'], 'min_symmetry'),
                }
            return {'oneOf': [compact(s) for s in variants]}
        if 'anyOf' in schema:
            return {'anyOf': [compact(s, hint) for s in schema['anyOf']]}
        if 'enum' in schema:
            return domain({'values': schema['enum'], **({'meaning': schema['description']} if schema.get('description') else {})}, hint or 'choice')
        if schema.get('type') == 'object':
            if 'properties' in schema:
                required = schema.get('required', ())
                return {key + ('' if key in required else '?'): compact(value, key)
                        for key, value in schema['properties'].items()}
            return {'named_map': compact(schema['additionalProperties'], hint),
                    'entries': [schema.get('minProperties', 0), schema.get('maxProperties')]}
        if schema.get('type') == 'array':
            result = {'list': compact(schema['items'], hint),
                      'count': [schema.get('minItems', 0), schema.get('maxItems')]}
            if schema.get('uniqueItems'):
                result['distinct'] = True
            return result
        if schema.get('type') == 'boolean':
            return 'boolean'
        result = {key: value for key, value in schema.items()
                  if key not in ('description', 'additionalProperties')}
        if schema.get('description'):
            result['meaning'] = schema['description']
        return result

    tools = []
    for source in catalog:
        tool = {'name': source['name']}
        if source.get('description'):
            tool['description'] = source['description']
        if source.get('parameters'):
            tool['arguments'] = compact(source['parameters'])
        if source.get('eligibility'):
            eligibility = copy.deepcopy(source['eligibility'])
            elements = eligibility.pop('elements', [])
            # This text is common and appears once in the legend.
            eligibility.pop('evidence', None)
            signature = tuple(elements)
            if signature not in group_signatures:
                key = f'g{len(groups) + 1}'
                group_signatures[signature] = key
                groups[key] = elements
            eligibility['element_group'] = group_signatures[signature]
            tool['eligibility'] = eligibility
        tools.append(tool)
    return {
        'legend': '? marks optional arguments; unknown arguments are rejected. $domain refers to domains. Element groups are structural prerequisites only, not successful folds or layer proof. Geometry, polarity and fold amounts are constructed by code.',
        'domains': domains,
        'element_groups': groups,
        'tools': tools,
    }

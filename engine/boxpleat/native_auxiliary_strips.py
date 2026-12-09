"""Construction-owned unit level shifters at a straight river's real bank.

The extra strip is actual paper: one unit out and one unit back before the
original length begins. It has no semantic edge or requested length of its own.
The main source rectangle and its original material arc retain the requested
length. This is the active stacking unit-flap rule, not arbitrary-width shaping.
"""
from fractions import Fraction as Q
import math

from .metric_rectangular_packing import MetricPackingError
from .native_owner_regions import owner_record


SCHEMA = 'p57.native_auxiliary_root_strip.v1'


def level_shift_eligible(edge):
    value = edge.get('source_width', 1)
    return (type(value) in (int, float) and math.isfinite(value) and value > 1)


def level_shift_root(edge, n, width, *, half_depth=1, bank='start'):
    """Allocate both true banks, main length, and an attached unit-flap strip.

    ``width`` is the left pocket's depth; it is not the original semantic width.
    The ordinary allocator must tile the two remaining pockets. No existing
    owner's material is relabelled or removed by this production.
    """
    k = edge['grid_length']
    if (not level_shift_eligible(edge) or type(k) is not int or k < 1
            or type(n) is not int or type(width) is not int
            or type(half_depth) is not int or half_depth != 1
            or bank not in ('start', 'end') or not 0 < width < width+k+2 < n):
        raise MetricPackingError('unsupported native unit level-shifter root')
    lo, hi = width, width+k+2
    if bank == 'start':
        auxiliary = [lo, 0, lo+2, n]
        main = [lo+2, 0, hi, n]
        root, midpoint, returned = lo, lo+1, lo+2
        joint = edge['start']
    else:
        main = [lo, 0, hi-2, n]
        auxiliary = [hi-2, 0, hi, n]
        root, midpoint, returned = hi, hi-1, hi-2
        joint = edge['end']
    strip = dict(schema=SCHEMA, id=edge['name']+':'+bank+':unit-level-shifter',
        owner=edge['name'], parent_joint=joint, bank=bank, half_depth=1,
        orientation='vertical', rectangle=auxiliary, main_rectangle=main,
        root_bank=[[root, 0], [root, n]],
        return_bank=[[returned, 0], [returned, n]],
        ridge=[[midpoint, 0], [midpoint, n]],
        semantic_edge=False, semantic_length=0,
        source_selection_width=edge['source_width'])
    row = owner_record(edge, edge['start'], [lo, 0, hi, n], edge['end'],
                       json_rectangles=True)
    row.update(kind='spine', owned_rectangles=[auxiliary, main],
        metric_rectangles=[main], auxiliary_strips=[strip],
        physical_depth=k+2, directed_longitudinal_form=[1, 0, -main[0]])
    return row


def level_shift_sources(row, n):
    """Reconstruct real source geometry rather than trusting source-line flags."""
    strips = row.get('auxiliary_strips', ())
    if not strips:
        return []
    if any(strip.get('construction_kind') == 'stacking_unit_flap' for strip in strips):
        from .native_stack_auxiliary import stack_level_shift_sources
        return stack_level_shift_sources(row, n)
    if len(strips) != 1:
        raise MetricPackingError('one construction-backed root strip required')
    strip = strips[0]
    edge = dict(name=row['branch'], start=row['start'], end=row['end'],
        length=row['requested_length'], grid_length=row['grid_length'],
        source_width=strip['source_selection_width'])
    expected = level_shift_root(edge, n, row['outer_rect'][0], bank=strip['bank'])
    for key in ('outer_rect', 'owned_rectangles', 'metric_rectangles',
                'auxiliary_strips', 'physical_depth', 'kind'):
        if row.get(key) != expected[key]:
            raise MetricPackingError('level-shifter source material differs from its construction')
    def source(line, role, **extra):
        return dict(branch=row['branch'], p1=list(map(str, line[0])),
                    p2=list(map(str, line[1])), role=role,
                    auxiliary_id=strip['id'], **extra)
    return [source(strip['ridge'], 'ridge', reason='unit_level_shifter_ridge'),
            source(strip['return_bank'], 'hinge', joint=strip['parent_joint'],
                   reason='unit_level_shifter_original_root_return')]


def validate_level_shift_tree(allocations, tree):
    """Bind the construction trigger to independently supplied original widths."""
    original = {e['name']: e for e in tree['children']}
    for row in allocations:
        for strip in row.get('auxiliary_strips', ()):
            if (strip.get('owner') != row['branch'] or row['branch'] not in original
                    or strip.get('source_selection_width') != original[row['branch']].get('width', 1)):
                raise MetricPackingError('level-shifter source differs from original requested width')

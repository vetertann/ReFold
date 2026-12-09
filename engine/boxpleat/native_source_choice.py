"""Identity of a native source decision, before signs or folded admission.

Ownership alone is insufficient: different fronts, unit paths and auxiliary
creases can use the same paper while producing different crease patterns.
Pending search state and diagnostic observations never define a source.
"""
from hashlib import sha256
import json


_DIAGNOSTIC_KEYS={
    'search','diagnostics','counters','charged_work','work_limit','elapsed_seconds',
    'front_provenance','root_sides','free_sides','occupied_variant','occupied_hairpin',
    'orthogonal_track_sources','orthogonal_ridges',
}
_ROOT_HINTS={'exact_owner_root','orthogonal_root','auxiliary_root',
             'star_reflection_seed','star_occupied_seed','shaping_flap_pattern',
             'rotation','pattern_reflection','symmetry_line_obstacles'}


def _clean(value):
    if isinstance(value,dict):
        return {key:_clean(child) for key,child in value.items()
            if key not in _DIAGNOSTIC_KEYS and not key.endswith('_cursor')}
    if isinstance(value,(list,tuple)):return [_clean(child) for child in value]
    return value


def source_choice_key(owners,root):
    rows=[]
    for original in sorted(owners,key=lambda row:row['branch']):
        row=_clean(original)
        row['owned_rectangles']=sorted(row['owned_rectangles'])
        if row.get('cell_river_paths'):row.setdefault('cell_river_corner_endpoint_ridges',True)
        if row.get('kind')=='flap' and not row.get('cell_river_paths'):
            row.setdefault('front_mode','REAL_ROOT')
        rows.append(row)
    root={key:_clean(value) for key,value in (root or {}).items()
          if key not in _ROOT_HINTS and key not in _DIAGNOSTIC_KEYS and not key.endswith('_cursor')
          and not (key=='reflection' and type(value) is bool)}
    recipe=root.get('axis_filler_recipe')
    if isinstance(recipe,dict) and recipe.get('schema')=='p57.native_axis_residual_source.v1':
        # Admission has reconstructed the exact typed material registry. A
        # different reservation order/partition of that same missing run does
        # not change its original charts, auxiliary sources or constraints.
        recipe.pop('reservation_records',None)
        root.pop('pending_joint_auxiliary_reservations',None)
    raw=dict(schema='p57.native_owner_source_descriptor.v2',owners=rows,root=root)
    return sha256(json.dumps(raw,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def legacy_footprint_key(owners):
    """Only for migration of already saved pre-v2 continuation cursors."""
    return sha256(json.dumps(sorted((row['branch'],row['owned_rectangles'])
        for row in owners),sort_keys=True).encode()).hexdigest()


def uses_legacy_source_rules(owners,root):
    """Old footprint suppression is sound only for its old source grammar."""
    if any((root or {}).get(key) for key in ('stack_seed','axis_filler_recipe','joint_auxiliary_material')):
        return False
    return all(not row.get('cell_river_paths') and not row.get('auxiliary_strips')
        and row.get('front_mode','REAL_ROOT')=='REAL_ROOT' for row in owners)

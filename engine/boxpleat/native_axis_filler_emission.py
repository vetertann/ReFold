"""Emit a native source patch while retaining its real joint-owned paper."""
from copy import deepcopy
from dataclasses import replace

from .native_axis_fillers import axis_filler_interfaces, validate_axis_filler_recipe
from .native_auxiliary_material import joint_auxiliary_registry
from . import internal_edge_allocation as geometry


def emit_axis_filler_layout(tree,n,recipe,charged,max_search_states,*,spend=lambda:None):
    """Use the ordinary contour source/menu emitter, with a typed centre patch."""
    from .native_contour_packing import _emit_native_owner_layout
    validate_axis_filler_recipe(recipe,n,tree,spend)
    allocations=deepcopy(recipe['allocations'])
    records=deepcopy(recipe['joint_auxiliary_material'])
    residual=recipe.get('schema')=='p57.native_axis_residual_source.v1'
    if residual:
        interfaces,physical=axis_filler_interfaces(tree,allocations,records,n,spend,include_owner_side=True)
        context=recipe.get('root_metadata',{});spine_name=context.get('spine_branch')
        from .general_metric_rectangular_packing import _parse
        spine=next((e for e in _parse(tree)[0] if e['name']==spine_name),None)
        built=_emit_native_owner_layout(tree,n,allocations,interfaces,spine,context.get('width'),
            context.get('joint',tree['root']),charged,max_search_states,spend=spend,root_metadata=context)
    else:
        physical=[]
        interfaces=axis_filler_interfaces(tree,allocations,records,n,spend)
        built=_emit_native_owner_layout(tree,n,allocations,interfaces,None,None,
            recipe['joint'],charged,max_search_states,spend=spend)
    ridges=[]
    for record in records:
        for ridge in record['construction'].get('ridges',[record['construction'].get('ridge')]):
            spend()
            ridges.append(geometry._segment(tuple(map(geometry.Q,ridge['p1'])),tuple(map(geometry.Q,ridge['p2'])),'ridge'))
    physical_lines=[line for _,line in physical]
    kept=[line for line in built.packing.segments if line.role!='ridge' or not any(
        geometry._on(line.p1,hinge) and geometry._on(line.p2,hinge) for hinge in physical_lines)]
    segments=tuple(sorted(set(kept+physical_lines+ridges),key=lambda s:(s.p1,s.p2,s.role)))
    recovery={**built.packing.recovery,'joint_auxiliary_material':records,
        'axis_filler_root':True,'axis_filler_source_policy':recipe['source_policy']}
    if physical:
        sources=list(recovery.get('native_contour_internal_hinge_sources',()))
        original_names={edge['name'] for edge in tree['children']}
        sources.extend(dict(geometry._js(line),branch=next(name for name in names if name in original_names),
            reason='axis_filler_owner_side') for names,line in physical)
        recovery['native_contour_internal_hinge_sources']=sources
    result=replace(built,packing=replace(built.packing,segments=segments,recovery=recovery))
    joint_auxiliary_registry(result,tree)
    return result

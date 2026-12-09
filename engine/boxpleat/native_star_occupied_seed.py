"""Mirrored occupied-bank terminal paths beside a fixed original owner row.

One fixed numeric orbit and one paired numeric orbit share the original star
joint. The right half may guide the representative walk but is always retained
as real paper, owned by the reflected original branch. Broader allocator
families remain independent alternatives.
"""
from copy import deepcopy
from hashlib import sha256
import json

from .general_metric_rectangular_packing import _parse
from .internal_boundary_fronts import leaf_charts
from .native_star_symmetry import star_source_reflection
from .metric_rectangular_packing import MetricPackingError
from .native_owner_regions import owner_record
from .native_packing_pruning import effective_river_occupancy
from .native_occupied_paths import occupied_bank_band_next
from .native_cell_river import build_cell_river


def next_star_occupied_seed(tree,n,cursor=None,*,spend=None):
    """Return a complete half-generated/mirrored original-star seed or None."""
    spend=spend or (lambda:None)
    def debit(count=1):
        for _ in range(count):spend()
    if type(n) is not int or n<=0:
        raise MetricPackingError('off-axis star needs an exact positive square')
    edges,adjacency,other=_parse(tree);root=tree['root']
    for _ in edges:spend()
    if (n%2 or root not in adjacency or len(edges)!=len(adjacency[root]) or
            any(len(adjacency[other(edge,root)])!=1 for edge in edges)):
        return None
    binding=sha256(json.dumps([tree,n],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    lookup={edge['name']:edge for edge in edges}
    if cursor is None:
        try:
            reflection=star_source_reflection(tree,{root:[(edge,None) for edge in adjacency[root]]},spend=debit)
        except MetricPackingError as exc:
            if not str(exc).startswith(('UNSUPPORTED_REFLECTION:','reflection requires explicit',
                                        'reflection angles must be finite numbers')):raise
            return None
        fixed=[name for name in lookup if reflection['edges'][name]==name]
        paired=sorted(name for name in lookup if reflection['edges'][name]!=name)
        if len(fixed)!=1 or len(paired)!=2:return None
        parents=[];edge=lookup[fixed[0]]
        for height in range(1,n):
            for y in (0,n-height):
                spend();rect=(0,y,n,y+height)
                for chart in leaf_charts(rect,n,edge['grid_length'],True,invariant=True,
                        allow_clipped_return_fronts=True,spend=debit):
                    parents.append(dict(owner_record(edge,root,rect,json_rectangles=True),**chart))
        state=dict(schema='p57.star_occupied_seed_cursor.v1',binding=binding,
            reflection=reflection,fixed=fixed[0],paired=paired,parents=parents,
            parent_index=0,walk_cursor=None,published=0)
    else:
        if cursor.get('schema')!='p57.star_occupied_seed_cursor.v1' or cursor.get('binding')!=binding:
            raise MetricPackingError('INVALID_REQUEST: off-axis star cursor changed original source')
        state=deepcopy(cursor);reflection=state['reflection']
    sheet=frozenset((x,y) for x in range(n) for y in range(n))
    name=state['paired'][0];mate=reflection['edges'][name];edge=lookup[name]
    while state['parent_index']<len(state['parents']):
        parent=state['parents'][state['parent_index']]
        occupied=frozenset((x,y) for x0,y0,x1,y1 in parent['owned_rectangles']
            for x in range(x0,x1) for y in range(y0,y1))
        available=sheet-occupied
        target=frozenset((x,y) for x,y in available if x<n//2)
        search=effective_river_occupancy(n,occupied,is_symmetric=True,
            symmetry_line_obstacles=True,spend=debit)
        band,state['walk_cursor']=occupied_bank_band_next(n,edge['grid_length'],available,
            cursor=state['walk_cursor'],terminal=True,spend=spend,search_occupied=search)
        if band is None:
            state.update(parent_index=state['parent_index']+1,walk_cursor=None)
            continue
        owned=frozenset(tuple(p) for path in band['cell_river_paths'] for p in path)
        if owned!=target:continue
        mirrored_paths=[[[n-1-x,y] for x,y in path] for path in band['cell_river_paths']]
        try:
            mirrored=build_cell_river(n,edge['grid_length'],mirrored_paths,spend=spend)
        except MetricPackingError as error:
            if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
            # Only this actual paired source was rejected. Pending walks,
            # fixed rows and all broader original families remain available.
            continue
        mirrored_owned=frozenset(tuple(p) for path in mirrored['cell_river_paths'] for p in path)
        if owned&mirrored_owned or owned|mirrored_owned!=available:
            raise MetricPackingError('mirrored occupied star lost original complete sibling paper')
        def record(branch,source,cells):
            xs,ys=zip(*cells)
            row=owner_record(lookup[branch],root,(min(xs),min(ys),max(xs)+1,max(ys)+1),json_rectangles=True)
            row.update(owned_rectangles=source['owned_rectangles'],
                cell_river_paths=source['cell_river_paths'],contour_tracks=source['contour_tracks'],
                occupied_available_cells=[list(p) for p in sorted(available)],
                occupied_child_cells=[],occupied_sibling_cells=[list(p) for p in sorted(available-cells)])
            return row
        state['published']+=1
        seed=dict(root=dict(joint=root,star_occupied_seed=True,reflection=reflection,
            symmetry_line_obstacles=True),children=[],
            owners=[parent,record(name,band,owned),record(mate,mirrored,mirrored_owned)],
            path=[dict(rule='star_occupied_seed',half_source_owner=name,
                mirrored_original_owner=mate,variant=band['candidate_variant'],
                candidate_start_cell=band['candidate_start_cell'],hug_side=band['hug_side'])])
        return json.loads(json.dumps(seed)),json.loads(json.dumps(state))
    return None

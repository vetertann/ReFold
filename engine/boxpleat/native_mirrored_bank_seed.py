"""Ordinary child-bank tiling followed by exact original-subtree reflection.

The artificial half-square wall guides a river walk. Actual parent, carrier,
child and sibling paper remain separate, and child choices use the ordinary
shape tiler. This is a retained local choice, not a restriction on other layouts.
"""
from copy import deepcopy
from hashlib import sha256
import json

from .general_metric_rectangular_packing import _parse
from .internal_reflection_allocation import source_reflection, reflected_record
from .metric_rectangular_packing import MetricPackingError
from .native_cell_river import build_cell_river
from .native_occupied_paths import occupied_bank_band_next
from .native_owner_regions import owner_record
from .native_packing_pruning import effective_river_occupancy


def _cells(row):
    return frozenset((x,y) for x0,y0,x1,y1 in row['owned_rectangles']
                     for x in range(x0,x1) for y in range(y0,y1))


def _numeric_context(tree,spend):
    edges,adjacency,other=_parse(tree);oriented={}
    def visit(joint,parent=None):
        rows=[]
        for edge in adjacency[joint]:
            spend()
            if edge['name']==parent:continue
            endpoint=other(edge,joint);child=endpoint if len(adjacency[endpoint])>1 else None
            if child is not None:visit(child,edge['name'])
            rows.append((edge,child))
        oriented[joint]=rows
    visit(tree['root'])
    def debit(count=1):
        for _ in range(count):spend()
    reflection=source_reflection(tree,oriented,spend=debit)
    return edges,adjacency,other,reflection


def _source_descriptor(row,n,spend):
    """Exact source geometry/context, independent of path traversal direction."""
    from fractions import Fraction as Q
    value=deepcopy(row)
    for key in ('front_provenance','occupied_variant','occupied_hairpin'):
        value.pop(key,None)
    for key in ('occupied_available_cells','occupied_child_cells','occupied_sibling_cells',
                'orthogonal_available_cells'):
        if key in value:value[key]=sorted(map(tuple,value[key]))
    value['owned_rectangles']=sorted(_cells(row))
    if 'cell_river_paths' in row:
        band=build_cell_river(n,row['grid_length'],row['cell_river_paths'],spend=spend,
            corner_endpoint_ridges=row.get('cell_river_corner_endpoint_ridges',True))
        for key in ('cell_river_paths','contour_tracks'):value.pop(key,None)
    elif 'orthogonal_available_cells' in row:
        from .native_hugging_river import build_nested_band
        band=build_nested_band(n,row['grid_length'],row['orthogonal_available_cells'],spend=spend)
        for key in ('river_centerline','root_band_contours','contour_tracks','orthogonal_parent_contour',
                    'orthogonal_track_sources','orthogonal_ridges'):value.pop(key,None)
    else:
        band=None
        if value.get('kind')=='flap':value.setdefault('front_mode','REAL_ROOT')
    if band is not None:
        segments=[(s.p1,s.p2,s.role) for s in band['ridges']]
        for key in ('track_sources','hairpin_sources'):
            segments.extend((tuple(map(Q,r['p1'])),tuple(map(Q,r['p2'])),r['role']) for r in band.get(key,()))
        value['compiled_source_segments']=sorted((tuple(map(str,a)),tuple(map(str,b)),role)
            for p,q,role in segments for a,b in [sorted((p,q))])
    return json.dumps(value,sort_keys=True,separators=(',',':'))


def _prefix_invariant(owners,n,reflection,lookup,spend):
    rows={row['branch']:row for row in owners}
    if len(rows)!=len(owners):return False
    for row in owners:
        spend();mate=rows.get(reflection['edges'][row['branch']])
        if mate is None:return False
        mirrored=mirror_source_record(row,n,reflection,lookup,spend=spend)
        if mirrored is None or _source_descriptor(mirrored,n,spend)!=_source_descriptor(mate,n,spend):
            return False
    return True


def next_mirrored_bank_choice(tree,n,task,owners,cursor=None,*,spend=None):
    """A paired-original operation on ANY certified fixed-joint actual bank.

    A caller retains the original unpaired task as a complementary choice.
    Other orbits/fixed branches remain ordinary following tasks. The local
    involution does not assert global symmetry of those later completions.
    """
    spend=spend or (lambda:None)
    available=frozenset(map(tuple,task['cells']));joint=task['joint'];names=tuple(task['names'])
    binding=sha256(json.dumps([tree,n,joint,names,sorted(available),owners],
        sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if cursor is not None:
        if cursor.get('schema')!='p57.mirrored_bank_choice_cursor.v1' or cursor.get('binding')!=binding:
            raise MetricPackingError('INVALID_REQUEST: mirrored bank continuation changed original source context')
        state=deepcopy(cursor)
        if state['exhausted']:return None,state
        edges,adjacency,other=_parse(tree);reflection=state['reflection']
    else:
        state=dict(schema='p57.mirrored_bank_choice_cursor.v1',binding=binding,
            exhausted=False,pair_index=0,walk_cursor=None)
        def decline(reason):return None,dict(state,exhausted=True,unsupported=reason)
        if type(n) is not int or n<=0 or n%2:return decline('no exact even half-square')
        if len(names)<2:return decline('no remaining paired original orbit')
        if {(n-1-x,y) for x,y in available}!=available:
            return decline('actual available bank is not invariant')
        try:edges,adjacency,other,reflection=_numeric_context(tree,spend)
        except MetricPackingError as exc:
            if str(exc).startswith(('UNSUPPORTED_REFLECTION:','reflection requires explicit')):
                return decline(str(exc))
            raise
        lookup={edge['name']:edge for edge in edges};mapping=reflection['edges']
        if (reflection['vertices'].get(joint)!=joint or len(set(names))!=len(names)
                or not set(names)<={edge['name'] for edge in adjacency.get(joint,())}
                or {mapping[name] for name in names}!=set(names)):
            return decline('remaining original bank names are not a fixed-joint orbit closure')
        if any(_cells(row)&available for row in owners):
            return decline('existing original ownership overlaps available bank')
        if not _prefix_invariant(owners,n,reflection,lookup,spend):
            return decline('existing original sources are not invariant')
        pairs=sorted(name for name in names if name<mapping[name])
        if not pairs:return decline('no remaining paired original orbit')
        state.update(reflection=reflection,pairs=pairs)
    lookup={edge['name']:edge for edge in edges};mapping=reflection['edges']
    if state['pair_index']>=len(state['pairs']):return None,dict(state,exhausted=True)
    name=state['pairs'][state['pair_index']];mate=mapping[name];edge=lookup[name]
    endpoint=other(edge,joint);terminal=len(adjacency[endpoint])==1
    occupied={(x,y) for x in range(n) for y in range(n)}-available
    def debit(count=1):
        for _ in range(count):spend()
    search=effective_river_occupancy(n,occupied,is_symmetric=True,
        symmetry_line_obstacles=True,spend=debit)
    band,state['walk_cursor']=occupied_bank_band_next(n,edge['grid_length'],available,
        cursor=state['walk_cursor'],terminal=terminal,spend=spend,search_occupied=search,cooperative=True)
    if band is None:
        if state['walk_cursor']['exhausted']:
            state.update(pair_index=state['pair_index']+1,walk_cursor=None)
        return None,state
    owned=frozenset(tuple(p) for path in band['cell_river_paths'] for p in path)
    child=frozenset(band['child_cells']);subtree=owned|child
    reflected=frozenset((n-1-x,y) for x,y in subtree)
    remaining=available-subtree-reflected;rest=sorted(set(names)-{name,mate})
    if (not subtree or any(x>=n//2 for x,y in subtree) or owned&child
            or bool(child)==terminal or bool(rest)!=bool(remaining)):
        return None,state
    xs,ys=zip(*subtree)
    row=owner_record(edge,joint,(min(xs),min(ys),max(xs)+1,max(ys)+1),
        None if terminal else endpoint,json_rectangles=True)
    row.update(owned_rectangles=band['owned_rectangles'],cell_river_paths=band['cell_river_paths'],
        contour_tracks=band['contour_tracks'],occupied_available_cells=[list(p) for p in sorted(available)],
        occupied_child_cells=[list(p) for p in sorted(child)],
        occupied_sibling_cells=[list(p) for p in sorted(available-owned-child)],
        occupied_variant=band['candidate_variant'],occupied_hairpin=band['candidate_hairpin'])
    descendants=[]
    def collect(parent,branch):
        spend();descendants.append(branch['name']);node=other(branch,parent)
        for next_edge in adjacency[node]:
            if next_edge['name']!=branch['name']:collect(node,next_edge)
    collect(joint,edge)
    children=[]
    if not terminal:
        children.append(dict(rule='shape_tile',joint=endpoint,
            names=sorted(e['name'] for e in adjacency[endpoint] if e['name']!=name),
            cells=[list(p) for p in sorted(child)],choice=0))
    children.append(dict(rule='mirror_completed_bank',owner_start=len(owners),names=descendants,
        reflection=reflection,expected_left_cells=[list(p) for p in sorted(subtree)]))
    if rest:children.append(dict(rule='shape_tile',joint=joint,names=rest,
        cells=[list(p) for p in sorted(remaining)],choice=0))
    decision=dict(owners=[row],children=children,reflection=reflection,
        paired_original_orbit=[name,mate],remaining_original_names=rest)
    return json.loads(json.dumps(decision)),json.loads(json.dumps(state))


def _validate_source_record(row,n,spend):
    """Corrupt original source/context is an error, never an unavailable mate."""
    if 'orthogonal_available_cells' in row:
        from .native_hugging_river import build_nested_band
        band=build_nested_band(n,row['grid_length'],row['orthogonal_available_cells'],spend=spend)
        if any(row[key]!=band[key] for key in ('owned_rectangles','contour_tracks',
                'river_centerline','root_band_contours','orthogonal_parent_contour')):
            raise MetricPackingError('INVALID_SOURCE: original orthogonal bank source changed')
    elif 'cell_river_paths' in row:
        band=build_cell_river(n,row['grid_length'],row['cell_river_paths'],spend=spend,
            corner_endpoint_ridges=row.get('cell_river_corner_endpoint_ridges',True))
        if any(row[key]!=band[key] for key in ('owned_rectangles','contour_tracks')):
            raise MetricPackingError('INVALID_SOURCE: original cell bank source changed')
        available=frozenset(map(tuple,row['occupied_available_cells']))
        child=frozenset(map(tuple,row['occupied_child_cells']))
        sibling=frozenset(map(tuple,row['occupied_sibling_cells']));owned=_cells(row)
        if (any(type(x) is not int or type(y) is not int or not (0<=x<n and 0<=y<n)
                for x,y in available) or owned&child or owned&sibling or child&sibling
                or owned|child|sibling!=available or (child and child not in band['banks'])):
            raise MetricPackingError('INVALID_SOURCE: original cell bank context changed')
    elif row['kind']=='flap':
        from .internal_boundary_fronts import leaf_charts
        def debit(count=1):
            for _ in range(count):spend()
        charts=leaf_charts(tuple(row['outer_rect']),n,row['grid_length'],True,
            allow_clipped_return_fronts=True,spend=debit)
        fields={'front_mode','selected_boundary_front','virtual_return_front',
                'return_tie_seam','active_boundary_axis_seed'}
        actual={key:row[key] for key in fields if key in row}
        actual.setdefault('front_mode','REAL_ROOT')
        if actual not in [{key:chart[key] for key in fields if key in chart} for chart in charts]:
            raise MetricPackingError('INVALID_SOURCE: original rectangle chart changed')
        if _cells(row)!=_cells(dict(owned_rectangles=[row['outer_rect']])):
            raise MetricPackingError('INVALID_SOURCE: original rectangle ownership changed')
    elif row['kind']=='river':
        from .native_owner_regions import collar_region
        region=collar_region(tuple(row['outer_rect']),n,row['grid_length'])
        if (region is None or tuple(row['inner_rect'])!=region[0]
                or _cells(row)!=_cells(dict(owned_rectangles=region[1]))):
            raise MetricPackingError('INVALID_SOURCE: original collar source changed')


def mirror_source_record(row,n,reflection,lookup,*,spend=None):
    """Re-emit understood source geometry; decline unknown private/aux data."""
    spend=spend or (lambda:None)
    def debit(count=1):
        for _ in range(count):spend()
    base={'branch','start','end','requested_length','grid_length','parent_joint','kind',
          'outer_rect','owned_rectangles','child_joint','inner_rect','front_mode',
          'selected_boundary_front','front_provenance','virtual_return_front',
          'return_tie_seam','active_boundary_axis_seed'}
    cell={'cell_river_paths','contour_tracks','occupied_available_cells',
          'occupied_child_cells','occupied_sibling_cells','occupied_variant','occupied_hairpin',
          'cell_river_corner_endpoint_ridges'}
    orthogonal={'river_centerline','root_band_contours','contour_tracks',
        'orthogonal_parent_contour','orthogonal_available_cells',
        'orthogonal_track_sources','orthogonal_ridges'}
    spend()
    if set(row)-base-cell-orthogonal:return None
    if row.get('front_mode') not in (None,'REAL_ROOT','PAIRED_ONE_B','CLIPPED_ONE_B_RETURN'):
        return None
    # Original validation is deliberately outside the reflected-constructor
    # incompatibility handler. Missing fields/corrupt material must propagate.
    _validate_source_record(row,n,spend)
    try:
        return _reemit_mirrored_source(row,n,reflection,lookup,debit,spend,cell,orthogonal)
    except MetricPackingError as exc:
        if getattr(exc,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
        if str(exc).startswith(('cell river:','orthogonal root river:','nested hugging river:',
                'reflected clipped chart is not uniquely retained')):
            return None
        raise


def _reemit_mirrored_source(row,n,reflection,lookup,debit,spend,cell,orthogonal):
    mirrored=reflected_record(deepcopy(row),n,reflection,lookup,spend=debit)
    if 'orthogonal_available_cells' in row:
        from .native_hugging_river import build_nested_band
        available=[(n-1-x,y) for x,y in row['orthogonal_available_cells']]
        band=build_nested_band(n,row['grid_length'],available,spend=spend)
        mirrored.update(owned_rectangles=band['owned_rectangles'],
            river_centerline=band['river_centerline'],root_band_contours=band['root_band_contours'],
            contour_tracks=band['contour_tracks'],orthogonal_parent_contour=band['orthogonal_parent_contour'],
            orthogonal_available_cells=[list(p) for p in sorted(available)],
            orthogonal_track_sources=band['track_sources'],
            orthogonal_ridges=[dict(p1=list(map(str,s.p1)),p2=list(map(str,s.p2)),role=s.role)
                               for s in band['ridges']])
    elif 'cell_river_paths' in row:
        if set(row)&(orthogonal-{'contour_tracks'}):return None
        paths=[[[n-1-x,y] for x,y in path] for path in row['cell_river_paths']]
        band=build_cell_river(n,row['grid_length'],paths,spend=spend,
            corner_endpoint_ridges=row.get('cell_river_corner_endpoint_ridges',True))
        mirrored.update(cell_river_paths=band['cell_river_paths'],
            owned_rectangles=band['owned_rectangles'],contour_tracks=band['contour_tracks'])
        for key in ('occupied_available_cells','occupied_child_cells','occupied_sibling_cells'):
            mirrored[key]=[list(p) for p in sorted((n-1-x,y) for x,y in row[key])]
    elif set(row)&(cell|orthogonal):
        return None
    if _cells(mirrored)!=frozenset((n-1-x,y) for x,y in _cells(row)):
        raise MetricPackingError('mirrored bank source changed original paper')
    return mirrored


def reflect_completed_bank(tree,n,owners,task,*,spend=None):
    """Reflect precisely the chosen original subtree, retaining all contexts."""
    spend=spend or (lambda:None)
    reflection=task['reflection'];lookup={edge['name']:edge for edge in _parse(tree)[0]}
    selected=owners[task['owner_start']:]
    if sorted(row['branch'] for row in selected)!=sorted(task['names']):
        raise MetricPackingError('mirrored bank completion lost original child identities')
    result=[]
    for row in selected:
        mirrored=mirror_source_record(row,n,reflection,lookup,spend=spend)
        if mirrored is None:return None
        result.append(mirrored)
    all_cells=[_cells(row) for row in owners+result]
    union=set()
    for cells in all_cells:
        spend()
        if union&cells:raise MetricPackingError('mirrored bank completion overlaps original paper')
        union.update(cells)
    if 'expected_left_cells' in task:
        expected=frozenset(map(tuple,task['expected_left_cells']))
        if frozenset().union(*(_cells(row) for row in selected))!=expected:
            raise MetricPackingError('mirrored subtree changed its complete original child bank')
    elif union!={(x,y) for x in range(n) for y in range(n)}:
        raise MetricPackingError('mirrored bank completion does not retain the full square')
    return json.loads(json.dumps(result))

"""Joint-associated axis paper from a native reflected terminal-bank source.

The two centre columns remain actual paper and have no semantic edge/length.
This producer covers one paired terminal joint; the typed registry can retain
separate joint relations for broader sources without identifying them together.
"""
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json

from .general_metric_rectangular_packing import _parse
from .internal_reflection_allocation import source_reflection, reflected_record
from .metric_rectangular_packing import MetricPackingError
from .native_terminal_charts import terminal_chart_choice
from .terminal_pocket_frontier import TerminalPocketFrontier


POLICY='symmetric_two_axis_columns_v1'


def axis_filler_domain(tree,n,spend=lambda:None):
    """Find a numerically reflected all-terminal root, not a named fixture."""
    if type(n) is not int or n<4 or n%2:return None
    edges,adjacency,other=_parse(tree);joint=tree['root']
    if (len(adjacency[joint])!=len(edges) or len(edges)<2 or
            any(len(adjacency[other(edge,joint)])!=1 for edge in edges)):
        return None
    for _ in edges:spend()
    def debit(count=1):
        for _ in range(count):spend()
    try:
        reflection=source_reflection(tree,{joint:tuple((edge,None) for edge in edges)},spend=debit)
    except (MetricPackingError,KeyError,TypeError,ValueError):return None
    seen=set();left=[]
    raw={row['name']:row for row in tree['children']}
    for edge in edges:
        name=edge['name']
        if name in seen:continue
        mate=reflection['edges'][name]
        if mate==name:return None  # a fixed axis owner occupies a different source class
        seen.update((name,mate))
        angle=Q(str(raw[name]['azimuth_angle']))
        if edge['start']!=joint:angle+=180
        left.append(name if 180<angle%360<360 else mate)
    return dict(joint=joint,edges={edge['name']:edge for edge in edges},
        left_names=tuple(sorted(left)),reflection=reflection)


def axis_filler_record(allocations,n,joint,*,axis='vertical',spend=lambda:None):
    """Derive a real source strip and all its actual original-bank contacts."""
    from .native_auxiliary_material import POLICY as registry_policy
    if axis not in ('vertical','horizontal'):
        raise MetricPackingError('unsupported axis filler orientation')
    normal=0 if axis=='vertical' else 1;varying=1-normal
    lo,hi=n//2-1,n//2+1
    rect=[0,0,n,n];rect[normal]=lo;rect[normal+2]=hi
    if axis=='vertical' and missing_axis_runs(allocations,n,spend)!=[rect]:
        raise MetricPackingError('paired axis source does not leave its actual complete centre patch')
    root_banks=[];incident=set()
    for row in allocations:
        for box in row['owned_rectangles']:
            spend()
            for coordinate,side,bank in ((lo,normal+2,'negative'),(hi,normal,'positive')):
                if box[side]!=coordinate:continue
                low,high=max(0,box[varying]),min(n,box[varying+2])
                if low>=high:continue
                a,b=[0,0],[0,0];a[normal]=b[normal]=coordinate
                a[varying],b[varying]=low,high
                root_banks.append(dict(owner=row['branch'],p1=a,p2=b,bank=bank))
                incident.add(row['branch'])
    a,b=[0,0],[n,n];a[normal]=b[normal]=n//2
    a[varying],b[varying]=0,n
    return dict(id='axis:'+str(joint)+':'+axis,kind='axis_filler',original_joint=joint,
        owned_rectangles=[rect],incident_owners=sorted(incident),semantic_edge=False,
        construction=dict(policy=registry_policy,axis=axis,ridge=dict(p1=a,p2=b),
            root_banks=sorted(root_banks,key=lambda bank:(bank['bank'],bank['p1'],bank['owner']))))


def next_axis_filler_seed(tree,n,cursor=None,spend=lambda:None):
    """One complete original-bank source and its retained local continuation."""
    binding=sha256(json.dumps([tree,n],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if cursor is not None and (cursor.get('schema')!='p57.native_axis_filler_cursor.v1' or cursor.get('binding')!=binding):
        raise MetricPackingError('INVALID_REQUEST: axis filler cursor changed original tree or square')
    domain=axis_filler_domain(tree,n,spend)
    if domain is None:return None
    state=deepcopy(cursor) if cursor is not None else dict(
        schema='p57.native_axis_filler_cursor.v1',binding=binding,pocket_cursor=None,
        pending=[],stats={},yielded=0)
    if state.get('schema')!='p57.native_axis_filler_cursor.v1' or state.get('binding')!=binding:
        raise MetricPackingError('INVALID_REQUEST: axis filler cursor changed original tree or square')
    edges=domain['edges'];names=domain['left_names'];joint=domain['joint']
    def debit(count=1):
        for _ in range(count):spend()
    while True:
        if state['pending']:
            task=state['pending'].pop();records=task['records'];index=task['index']
            if index==len(records):
                left=task['selected']
                right=[reflected_record(row,n,domain['reflection'],edges,debit) for row in left]
                allocations=left+right
                filler=axis_filler_record(allocations,n,joint,spend=spend)
                state['yielded']+=1
                recipe=dict(schema='p57.native_axis_filler_source.v1',source_tree=deepcopy(tree),
                    allocations=allocations,joint_auxiliary_material=[filler],
                    joint=joint,reflection=deepcopy(domain['reflection']),source_policy=POLICY)
                return recipe,deepcopy(state)
            original,rect=records[index];edge=edges[names[original]]
            choices=[];chart_index=0
            while True:
                row=terminal_chart_choice(edge,joint,rect,n,chart_index,spend)
                if row is None:break
                choices.append(row);chart_index+=1
            state['pending'].extend(dict(records=records,index=index+1,selected=task['selected']+[row])
                for row in reversed(choices))
            continue
        search=TerminalPocketFrontier((0,0,n//2-1,n),
            tuple((i,edges[name]['grid_length']) for i,name in enumerate(names)),n,debit,
            allow_boundary_return_fronts=True,allow_clipped_return_fronts=True,
            cursor=state['pocket_cursor'],stats=state['stats'])
        try:tiling=search.next_layout()
        except StopIteration:return None
        state['pocket_cursor']=search.cursor()
        state['pending']=[dict(records=tiling,index=0,selected=[])]


def axis_filler_interfaces(tree,allocations,records,n,spend=lambda:None,*,include_owner_side=False):
    """Actual original/auxiliary boundaries, without a synthetic tree branch."""
    from .native_auxiliary_material import joint_auxiliary_registry, auxiliary_interface_joint, auxiliary_interface_relation
    from . import internal_edge_allocation as geometry
    ridges=[dict(p1=list(map(str,line['p1'])),p2=list(map(str,line['p2'])),role='ridge')
        for row in records for line in row['construction'].get('ridges',[row['construction'].get('ridge')])
        if line is not None]
    raw=dict(grid_size=n,source_tree=tree,allocations=allocations,packing_segments=ridges,
        construction=dict(diagnostics=dict(recovery=dict(source_tree=tree,
            internal_edge_allocations=allocations,joint_auxiliary_material=records))))
    registry=joint_auxiliary_registry(raw,tree)
    source={edge['name']:edge for edge in tree['children']}
    joints={joint for edge in tree['children'] for joint in (edge['start'],edge['end'])
            if sum(joint in (other['start'],other['end']) for other in tree['children'])>1}
    cells={}
    for owner,rectangles in [(row['branch'],row['owned_rectangles']) for row in allocations]+[
            (owner,row['owned_rectangles']) for owner,row in registry.items()]:
        for x0,y0,x1,y1 in rectangles:
            for x in range(x0,x1):
                for y in range(y0,y1):spend();cells[x,y]=owner
    intervals={};joint_points={};physical=[]
    def add(first,second,p,q):
        owners=tuple(sorted((first,second)))
        if set(owners)&set(registry):
            if include_owner_side:
                relation=auxiliary_interface_relation(owners,source,joints,registry,p1=p,p2=q)
                if relation['kind']=='owner_side':
                    physical.append((owners,geometry._segment(p,q,'hinge')));return
                joint=relation['joint']
            else:joint=auxiliary_interface_joint(owners,source,joints,registry,p1=p,p2=q)
        else:
            common=({source[first]['start'],source[first]['end']}&
                    {source[second]['start'],source[second]['end']})&joints
            if len(common)!=1:raise MetricPackingError('nonincident original owners share source material')
            joint=next(iter(common))
        for point in (p,q):joint_points.setdefault(point,set()).add(joint)
        axis=0 if p[1]==q[1] else 1;line=p[1-axis]
        intervals.setdefault((joint,owners,axis,line),[]).append((p[axis],q[axis]))
    for x in range(n):
        for y in range(n):
            spend();owner=cells[x,y]
            if x+1<n and cells[x+1,y]!=owner:add(owner,cells[x+1,y],(x+1,y),(x+1,y+1))
            if y+1<n and cells[x,y+1]!=owner:add(owner,cells[x,y+1],(x,y+1),(x+1,y+1))
    if any(len(values)>1 for values in joint_points.values()):
        raise MetricPackingError('different original joint contours touch at one actual source point')
    result=[]
    for (joint,owners,axis,line),parts in sorted(intervals.items()):
        low,high=sorted(parts)[0]
        merged=[]
        for a,b in sorted(parts)[1:]:
            if a==high:high=b
            else:merged.append((low,high));low,high=a,b
        for a,b in merged+[(low,high)]:
            p=(a,line) if axis==0 else (line,a);q=(b,line) if axis==0 else (line,b)
            result.append((joint,owners,geometry._segment(p,q,'hinge')))
    return (result,physical) if include_owner_side else result


def validate_axis_filler_recipe(recipe,n,tree=None,spend=lambda:None):
    """Reconstruct the declared source class from its independently bound tree."""
    if recipe.get('schema')=='p57.native_axis_residual_source.v1':
        from .native_residual_axis_fillers import validate_residual_axis_recipe
        return validate_residual_axis_recipe(recipe,n,tree,spend)
    original=recipe.get('source_tree')
    if tree is not None and original!=tree:
        raise MetricPackingError('axis filler changed the independently requested original tree')
    if recipe.get('schema')!='p57.native_axis_filler_source.v1' or original is None:
        raise MetricPackingError('unsupported axis filler source recipe')
    domain=axis_filler_domain(original,n,spend)
    if (domain is None or recipe.get('joint')!=domain['joint'] or
            recipe.get('reflection')!=domain['reflection'] or recipe.get('source_policy')!=POLICY):
        raise MetricPackingError('axis filler recipe changed its native source class')
    rows=recipe.get('allocations',[]);by_name={row['branch']:row for row in rows}
    if len(rows)!=len(by_name) or set(by_name)!=set(domain['edges']):
        raise MetricPackingError('axis filler changed original source owners')
    def normalized(value):return json.dumps(value,sort_keys=True)
    def debit(count=1):
        for _ in range(count):spend()
    for name in domain['left_names']:
        row=by_name[name];rect=row['outer_rect'];edge=domain['edges'][name]
        if not (0<=rect[0]<rect[2]<=n//2-1 and 0<=rect[1]<rect[3]<=n):
            raise MetricPackingError('axis filler terminal leaves its actual half-bank')
        candidates=[];index=0
        while True:
            candidate=terminal_chart_choice(edge,domain['joint'],rect,n,index,spend)
            if candidate is None:break
            candidates.append(candidate);index+=1
        if normalized(row) not in {normalized(candidate) for candidate in candidates}:
            raise MetricPackingError('axis filler terminal chart differs from its actual original-length source')
        mate=reflected_record(row,n,domain['reflection'],domain['edges'],debit)
        if normalized(by_name[mate['branch']])!=normalized(mate):
            raise MetricPackingError('axis filler changed its original reflected terminal bank')
    expected=axis_filler_record(rows,n,domain['joint'],spend=spend)
    if recipe.get('joint_auxiliary_material')!=[expected]:
        raise MetricPackingError('axis filler registry differs from actual source banks')
    return original


def axis_filler_source_interfaces(recipe,n,spend=lambda:None):
    """Source-frontier gate for the actual typed complete square partition."""
    original=validate_axis_filler_recipe(recipe,n,spend=spend)
    result=axis_filler_interfaces(original,recipe['allocations'],
        recipe['joint_auxiliary_material'],n,spend,
        include_owner_side=recipe.get('schema')=='p57.native_axis_residual_source.v1')
    return result[0] if recipe.get('schema')=='p57.native_axis_residual_source.v1' else result


def missing_axis_runs(allocations,n,spend=lambda:None):
    """Actual empty central-column runs, or None for other incomplete paper.

    This is a geometric completion domain, never a proof that its interfaces
    have one joint. Semantic relation assignment is a separate actual-bank
    reconstruction and signed-material check.
    """
    if type(n) is not int or n<4 or n%2:return None
    occupied=set()
    for row in allocations:
        for rect in row['owned_rectangles']:
            if (len(rect)!=4 or any(type(v) is not int for v in rect) or
                    not 0<=rect[0]<rect[2]<=n or not 0<=rect[1]<rect[3]<=n):
                raise MetricPackingError('axis completion original material leaves its square')
            for x in range(rect[0],rect[2]):
                for y in range(rect[1],rect[3]):
                    spend()
                    if (x,y) in occupied:raise MetricPackingError('axis completion original owners overlap')
                    occupied.add((x,y))
    missing=set()
    for x in range(n):
        for y in range(n):
            spend()
            if (x,y) not in occupied:missing.add((x,y))
    if not missing:return []
    lo,hi=n//2-1,n//2+1
    if any(x not in (lo,hi-1) for x,y in missing):return None
    rows=sorted({y for x,y in missing})
    if any((lo,y) not in missing or (hi-1,y) not in missing for y in rows):return None
    result=[];start=previous=rows[0]
    for y in rows[1:]:
        spend()
        if y!=previous+1:result.append([lo,start,hi,previous+1]);start=y
        previous=y
    result.append([lo,start,hi,previous+1])
    return result


def next_axis_reservation(cells,n,cursor=None,spend=lambda:None):
    """One still-unowned central run for the existing region frontier.

    A returned run is retained as typed pending paper while original owners
    continue to consume the remaining mask. Complete output still has to
    reconstruct every actual bank relation; reserving is not admission.
    """
    cells=frozenset(cells)
    for _ in cells:spend()
    binding=sha256(json.dumps([n,sorted(cells)],separators=(',',':')).encode()).hexdigest()
    if cursor is not None and (cursor.get('schema')!='p57.native_axis_reservation_cursor.v1' or cursor.get('binding')!=binding):
        raise MetricPackingError('INVALID_REQUEST: axis reservation changed actual source mask')
    if type(n) is not int or n<4 or n%2:return None
    lo,hi=n//2-1,n//2+1
    if cursor is None:
        rows=[]
        for y in range(n):
            spend()
            if (lo,y) in cells and (hi-1,y) in cells:rows.append(y)
        runs=[]
        if rows:
            start=previous=rows[0]
            for y in rows[1:]:
                if y!=previous+1:runs.append([start,previous+1]);start=y
                previous=y
            runs.append([start,previous+1])
        state=dict(schema='p57.native_axis_reservation_cursor.v1',binding=binding,
            runs=runs,run_index=0,length=0,start=None)
    else:state=deepcopy(cursor)
    while state['run_index']<len(state['runs']):
        low,high=state['runs'][state['run_index']]
        if state['start'] is None:state.update(length=high-low,start=low)
        if state['length']<1:
            state.update(run_index=state['run_index']+1,length=0,start=None);continue
        start=state['start'];length=state['length']
        if start+length>high:
            state.update(length=length-1,start=low);continue
        spend();state['start']+=1
        return [lo,start,hi,start+length],deepcopy(state)
    return None

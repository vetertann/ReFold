"""Original endpoint provenance on actual ordered-cell river boundaries."""
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import MetricPackingError
from .native_axis_contact_fields import SourceContactFieldUnknown
from .native_cell_river import build_cell_river


def _rect_cells(rect,n,spend):
    if (len(rect)!=4 or any(type(v) is not int for v in rect)
            or not 0<=rect[0]<rect[2]<=n or not 0<=rect[1]<rect[3]<=n):
        raise MetricPackingError('endpoint bank contains invalid actual source paper')
    for x in range(rect[0],rect[2]):
        for y in range(rect[1],rect[3]):spend();yield x,y


def prepare_axis_endpoint_context(tree,n,allocations,reserved_rectangles,spend=lambda:None):
    """One immutable actual source partition, shared only within this readback."""
    edges,adjacency,other=_parse(tree);source={edge['name']:edge for edge in edges}
    rows={row['branch']:deepcopy(row) for row in allocations}
    if len(rows)!=len(allocations) or set(rows)!=set(source):
        raise MetricPackingError('endpoint bank changed independently requested original owners')
    cells={};owned={}
    def insert(name,rectangles):
        material=set()
        for rect in rectangles:
            for cell in _rect_cells(rect,n,spend):
                if cell in cells:raise MetricPackingError('endpoint bank source owners overlap')
                cells[cell]=name;material.add(cell)
        return frozenset(material)
    for name,row in rows.items():owned[name]=insert(name,row['owned_rectangles'])
    reserved=insert(None,reserved_rectangles)
    if len(cells)!=n*n:raise MetricPackingError('endpoint bank source context omits actual square paper')
    return dict(n=n,source=source,adjacency=adjacency,other=other,rows=rows,cells=cells,
        owned=owned,reserved=reserved,cache={})


def axis_ordered_bank_contact(row,n,p1,p2,context,spend=lambda:None):
    """A whole unit contact on a proven root/distal bank, not a global field.

    Actual complement components and the independent original tree determine
    endpoint incidence. Row-supplied child/sibling masks never assign a node.
    Varying/cross-bank/unsupported contacts remain unresolved. Signed whole
    joint, original ray and layer checks remain mandatory after this source
    witness; no folded coordinates are constructed here.
    """
    name=row['branch']
    if context['n']!=n or json.dumps(row,sort_keys=True)!=json.dumps(context['rows'].get(name),sort_keys=True):
        raise MetricPackingError('endpoint bank changed its independently bound original source row')
    if row.get('cell_river_paths') is None or row.get('auxiliary_strips'):
        raise SourceContactFieldUnknown('endpoint bank witness requires a plain ordered-cell ribbon')
    p,q=tuple(map(Q,p1)),tuple(map(Q,p2))
    if (len(p)!=2 or len(q)!=2 or any(v.denominator!=1 for v in (*p,*q))
            or sum(abs(p[i]-q[i]) for i in (0,1))!=1):
        raise SourceContactFieldUnknown('endpoint bank requires one whole unit source contact')
    p,q=tuple(map(int,p)),tuple(map(int,q))
    if p[0]==q[0]:adjacent=((p[0]-1,min(p[1],q[1])),(p[0],min(p[1],q[1])))
    else:adjacent=((min(p[0],q[0]),p[1]-1),(min(p[0],q[0]),p[1]))
    if name not in context['cache']:
        k=row['grid_length']
        band=build_cell_river(n,k,row['cell_river_paths'],spend=spend,
            corner_endpoint_ridges=row.get('cell_river_corner_endpoint_ridges',True))
        actual=set().union(*(set(_rect_cells(r,n,spend)) for r in band['owned_rectangles']))
        if actual!=context['owned'][name] or band['contour_tracks']!=row['contour_tracks']:
            raise MetricPackingError('endpoint bank differs from reconstructed ordered source paper')
        parent=row['parent_joint'];edge=context['source'][name]
        if parent not in (edge['start'],edge['end']) or k!=edge['grid_length']:
            raise MetricPackingError('endpoint bank changed original incidence or requested width')
        tip=context['other'](edge,parent)
        reached={tip};todo=[tip]
        for joint in todo:
            for e in context['adjacency'][joint]:
                spend()
                if e['name']==name:continue
                other=context['other'](e,joint)
                if other not in reached:reached.add(other);todo.append(other)
        children={e['name'] for e in context['source'].values()
                  if e['name']!=name and e['start'] in reached and e['end'] in reached}
        child_cells=set().union(*(context['owned'][owner] for owner in children)) if children else set()
        parent_cells=set().union(*(cells for owner,cells in context['owned'].items()
                                  if owner!=name and owner not in children))
        layers={tuple(cell):i for i,path in enumerate(row['cell_river_paths']) for cell in path}
        context['cache'][name]=dict(band=band,tip=tip,child_cells=child_cells,parent_cells=parent_cells,layers=layers)
    data=context['cache'][name]
    inside=[cell for cell in adjacent if cell in context['owned'][name]]
    if len(inside)!=1:raise SourceContactFieldUnknown('contact is not on the actual original ribbon boundary')
    outside=next(cell for cell in adjacent if cell not in inside)
    if outside not in context['cells']:
        raise SourceContactFieldUnknown('true square boundary is not an auxiliary source attachment')
    banks=[bank for bank in data['band']['banks'] if outside in bank]
    if len(banks)!=1:raise SourceContactFieldUnknown('contact has no single actual source-bank component')
    bank=banks[0];i=data['layers'][inside[0]];k=row['grid_length']
    child=data['child_cells'];parent=data['parent_cells']
    if bank&parent and not bank&child and i==0:
        joint=row['parent_joint'];level=0;endpoint='root'
    elif child and child<=bank and not bank&parent and i==k-1:
        joint=data['tip'];level=k;endpoint='distal'
    else:raise SourceContactFieldUnknown('ordered source contact has ambiguous bank or wrong endpoint layer')
    if len(context['adjacency'][joint])<2:
        raise SourceContactFieldUnknown('terminal endpoint bank needs an explicit original endpoint witness')
    return dict(kind='ordered_track_boundary',original_owner=name,origin_joint=row['parent_joint'],
        tip_joint=data['tip'],grid_length=str(k),endpoint=endpoint,endpoint_joint=joint,
        layer_index=i,outside_cell=list(outside),
        bank_component_sha256=sha256(json.dumps(sorted(bank),separators=(',',':')).encode()).hexdigest(),
        source_events=[dict(parameter=str(t),point=list(map(str,v)),value=str(level))
                       for t,v in ((0,p),(1,q))])

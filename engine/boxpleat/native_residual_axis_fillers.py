"""Complete actual central residual runs with typed physical source paper."""
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
import json

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import MetricPackingError
from .native_axis_fillers import missing_axis_runs
from .native_axis_contact_fields import axis_contact_longitudinal_source,SourceContactFieldUnknown
from .native_axis_filler_ridges import axis_filler_ridge_choices

POLICY='central_axis_residual_v1'
SCHEMA='p57.native_axis_residual_source.v1'


def _validate_root_context(tree,n,allocations,context,spend):
    """Recheck structural/numeric source obligations against the original tree."""
    edges,adjacency,other=_parse(tree);by_name={e['name']:e for e in edges}
    rows={row['branch']:row for row in allocations}
    if context.get('joint',tree['root']) not in adjacency:
        raise MetricPackingError('residual source changed its original construction joint')
    spine=context.get('spine_branch')
    if spine is not None:
        row=rows.get(spine)
        if spine not in by_name or row is None or row.get('kind')!='spine':
            raise MetricPackingError('residual source changed its original spine identity')
        if row.get('directed_longitudinal_form') is not None:
            width=context.get('width')
            if (row['outer_rect'][0]!=width or row['outer_rect'][2]-width!=by_name[spine]['grid_length']
                    or row['directed_longitudinal_form']!=[1,0,-width]):
                raise MetricPackingError('residual source changed its actual original spine frame')
    reflection=context.get('reflection')
    if isinstance(reflection,dict):
        from .internal_reflection_allocation import source_reflection
        oriented={}
        def visit(joint,parent=None):
            children=[]
            for edge in adjacency[joint]:
                spend()
                if edge['name']==parent:continue
                tip=other(edge,joint);child=tip if len(adjacency[tip])>1 else None
                children.append((edge,child))
                if child is not None:visit(child,edge['name'])
            oriented[joint]=children
        visit(tree['root'])
        def debit(count=1):
            for _ in range(count):spend()
        if len(adjacency[tree['root']])==len(edges):
            from .native_star_symmetry import star_source_reflection
            expected=star_source_reflection(tree,oriented,spend=debit)
        else:expected=source_reflection(tree,oriented,pairing=reflection.get('edges'),spend=debit)
        if reflection!=expected:raise MetricPackingError('residual source changed its original numeric reflection')
        from .internal_reflection_allocation import reflected_record
        for name,row in rows.items():
            mirrored=reflected_record(row,n,reflection,by_name,debit)
            if json.dumps(mirrored,sort_keys=True)!=json.dumps(rows[reflection['edges'][name]],sort_keys=True):
                raise MetricPackingError('residual source owner charts violate the original numeric reflection')


def _cells(rect,spend):
    for x in range(rect[0],rect[2]):
        for y in range(rect[1],rect[3]):spend();yield x,y


def residual_axis_records(tree,n,allocations,reservations,spend=lambda:None):
    """Reconstruct every actual original interface; hints never assign joints."""
    edges,adjacency,_=_parse(tree);by_name={e['name']:e for e in edges}
    rows={row['branch']:row for row in allocations}
    if len(rows)!=len(allocations) or set(rows)!=set(by_name):
        raise MetricPackingError('residual axis source changed original owner bijection')
    for name,row in rows.items():
        spend();edge=by_name[name]
        if (row.get('start')!=edge['start'] or row.get('end')!=edge['end'] or
                Q(str(row.get('requested_length')))!=Q(str(edge['length'])) or
                Q(str(row.get('grid_length')))!=edge['grid_length'] or
                row.get('parent_joint') not in (edge['start'],edge['end'])):
            raise MetricPackingError('residual axis source changed an original branch or length')
    runs=missing_axis_runs(allocations,n,spend)
    if not runs:return None
    reserved=set()
    for record in reservations:
        rect=record.get('rect')
        if (not isinstance(rect,(list,tuple)) or len(rect)!=4 or any(type(v) is not int for v in rect)
                or not 0<=rect[0]<rect[2]<=n or not 0<=rect[1]<rect[3]<=n):
            raise MetricPackingError('invalid retained auxiliary paper reservation')
        cells=set(_cells(rect,spend))
        if cells&reserved:raise MetricPackingError('auxiliary paper reservations overlap')
        reserved.update(cells)
    if reserved!={cell for rect in runs for cell in _cells(rect,spend)}:
        raise MetricPackingError('actual missing axis paper differs from retained reservations')
    occupied={cell:row['branch'] for row in allocations for rect in row['owned_rectangles']
              for cell in _cells(rect,spend)}
    endpoint_context=None
    if any(row.get('cell_river_paths') is not None for row in allocations):
        from .native_axis_endpoint_banks import prepare_axis_endpoint_context
        endpoint_context=prepare_axis_endpoint_context(tree,n,allocations,runs,spend)
    records=[]
    for rect in runs:
        x0,y0,x1,y1=rect;relations=defaultdict(list);owner_sides=[];incident=set()
        contacts=[]
        for y in range(y0,y1):
            contacts.extend(((occupied.get((x0-1,y)),(x0,y),(x0,y+1),'negative'),
                             (occupied.get((x1,y)),(x1,y),(x1,y+1),'positive')))
        for x in range(x0,x1):
            if y0>0:contacts.append((occupied.get((x,y0-1)),(x,y0),(x+1,y0),'lower_cap'))
            if y1<n:contacts.append((occupied.get((x,y1)),(x,y1),(x+1,y1),'upper_cap'))
        for owner,p,q,bank in contacts:
            spend()
            if owner is None:raise MetricPackingError('axis residual touches undeclared missing paper')
            incident.add(owner)
            if rows[owner].get('cell_river_paths') is not None:
                from .native_axis_endpoint_banks import axis_ordered_bank_contact
                field=axis_ordered_bank_contact(rows[owner],n,p,q,endpoint_context,spend)
            else:field=axis_contact_longitudinal_source(rows[owner],n,p,q,spend)
            values={Q(event['value']) for event in field['source_events']}
            if len(values)==1:
                value=next(iter(values));k=Q(field['grid_length'])
                if value==0:joint=field['origin_joint']
                elif value==k:joint=field['tip_joint']
                else:raise SourceContactFieldUnknown('constant interior auxiliary contact has no proven joint relation')
                if joint not in adjacency or len(adjacency[joint])<2:
                    raise SourceContactFieldUnknown('auxiliary terminal-end contact needs an explicit original endpoint witness')
                contact=dict(owner=owner,p1=list(p),p2=list(q),bank=bank)
                if field['kind']=='ordered_track_boundary':contact['endpoint_source']=field
                relations[joint].append(contact)
            else:
                owner_sides.append(dict(owner=owner,p1=list(p),p2=list(q),side=bank,
                    longitudinal_source=field))
        records.append(dict(id='axis:vertical:'+str(y0)+':'+str(y1),kind='axis_filler',
            owned_rectangles=[list(rect)],incident_owners=sorted(incident),semantic_edge=False,
            construction=dict(policy=POLICY,axis='vertical'),
            joint_relations=[dict(original_joint=joint,root_banks=banks)
                for joint,banks in sorted(relations.items())],owner_side_contacts=owner_sides))
    return records


def next_residual_axis_fillers(tree,n,allocations,reservations,cursor=None,spend=lambda:None,*,root_metadata=None):
    """Retain the working ridge-style alternatives on the same original map."""
    binding=sha256(json.dumps([tree,n,allocations,reservations,root_metadata],
        sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if cursor is not None and (cursor.get('schema')!='p57.native_residual_axis_cursor.v1' or cursor.get('binding')!=binding):
        raise MetricPackingError('INVALID_REQUEST: residual axis cursor changed actual source context')
    state=deepcopy(cursor) if cursor is not None else dict(schema='p57.native_residual_axis_cursor.v1',binding=binding,indices=None,done=False)
    if state['done']:return None
    _validate_root_context(tree,n,allocations,root_metadata or {},spend)
    records=residual_axis_records(tree,n,allocations,reservations,spend)
    if records is None:return None
    choices=[axis_filler_ridge_choices(row['owned_rectangles'][0],n,spend) for row in records]
    indices=state['indices'] if state['indices'] is not None else [0]*len(records)
    if (len(indices)!=len(records) or any(type(index) is not int or not 0<=index<len(options)
            for options,index in zip(choices,indices))):
        raise MetricPackingError('INVALID_REQUEST: residual axis cursor changed retained ridge choices')
    for row,options,index in zip(records,choices,indices):
        flag,ridges=options[index]
        row['construction'].update(y_ridge_at_border=flag,
            ridges=[dict(p1=list(map(str,s.p1)),p2=list(map(str,s.p2))) for s in ridges])
    following=indices[:]
    for i in range(len(following)-1,-1,-1):
        following[i]+=1
        if following[i]<len(choices[i]):break
        following[i]=0
    else:state['done']=True
    state['indices']=following
    recipe=dict(schema=SCHEMA,source_policy=POLICY,source_tree=deepcopy(tree),
        allocations=deepcopy(allocations),reservation_records=deepcopy(reservations),
        joint_auxiliary_material=records,root_metadata=deepcopy(root_metadata or {}))
    return recipe,state


def validate_residual_axis_recipe(recipe,n,tree=None,spend=lambda:None):
    """Independently reconstruct fields, actual paper and ridge styles."""
    original=recipe.get('source_tree')
    if recipe.get('schema')!=SCHEMA or recipe.get('source_policy')!=POLICY or original is None or (tree is not None and tree!=original):
        raise MetricPackingError('residual axis recipe changed original source class or tree')
    _validate_root_context(original,n,recipe.get('allocations',()),recipe.get('root_metadata',{}),spend)
    expected=residual_axis_records(original,n,recipe.get('allocations',()),recipe.get('reservation_records',()),spend)
    actual=recipe.get('joint_auxiliary_material')
    if expected is None or not isinstance(actual,list) or len(actual)!=len(expected):
        raise MetricPackingError('residual axis registry changed actual paper')
    for base,row in zip(expected,actual):
        options=axis_filler_ridge_choices(base['owned_rectangles'][0],n,spend)
        candidates=[]
        for flag,ridges in options:
            candidate=deepcopy(base)
            candidate['construction'].update(y_ridge_at_border=flag,
                ridges=[dict(p1=list(map(str,s.p1)),p2=list(map(str,s.p2))) for s in ridges])
            candidates.append(candidate)
        if row not in candidates:raise MetricPackingError('residual axis registry differs from reconstructed source')
    return original

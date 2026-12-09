"""Lossless degree-two packing reduction and original material subdivisions.

Only metric packing sees contracted paths. Shaping receives every original
owner, requested angle and attachment. Private joints subdivide actual source
facets; they are not inferred to be existing creases or layer certificates.
"""
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction as Q

import numpy as np

from .internal_edge_allocation_audit import _area, _clip
from .semantic_target_mapping import validate_semantic_target_bundle
from .signed_terminal_audit import mapped


def build_linear_chain_bundle(tree):
    """Return an explicit directed-path contract, or None without contraction.

    The semantic root and every branching hub survive. Original edge order
    determines stable path names; neither names nor animal identities select a
    construction. The existing bundle validator checks topology and lengths.
    """
    from .general_metric_rectangular_packing import _parse
    _parse(tree)
    edges = tree['children']
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for edge in edges:
        incoming[edge['end']].append(edge)
        outgoing[edge['start']].append(edge)
    private = {node for node in set(incoming) | set(outgoing)
               if node != tree['root'] and len(incoming[node]) == len(outgoing[node]) == 1
               and incoming[node][0].get('shaping_flap',False)==outgoing[node][0].get('shaping_flap',False)
               and incoming[node][0].get('width',1)==outgoing[node][0].get('width',1)}
    if not private:
        return None
    # Legacy metric-only entry calls need not supply semantic metadata. Keep
    # their admitted path; automatic semantic reduction requires its full
    # independent detailed-input contract.
    from .llm_semantics import validate_semantic_tree
    if validate_semantic_tree(tree) != tree:
        return None
    paths = []
    used = set()
    for first in edges:
        if first['start'] in private:
            continue
        chain, current = [], first
        while True:
            if current['name'] in used:
                raise ValueError('linear chain repeats an original edge')
            chain.append(current)
            used.add(current['name'])
            if current['end'] not in private:
                break
            current = outgoing[current['end']][0]
        paths.append(chain)
    if len(used) != len(edges):
        raise ValueError('linear chains omit an original edge')
    reduced, mapping = [], []
    for chain in paths:
        total = Q(0)
        intervals = []
        for edge in chain:
            length = Q(str(edge['length']))
            intervals.append(dict(segment=edge['name'], start=edge['start'], end=edge['end'],
                                  length=edge['length'], path_interval=[str(total), str(total+length)]))
            total += length
        metric = dict(name=chain[0]['name'], start=chain[0]['start'], end=chain[-1]['end'],
                      length=int(total) if total.denominator == 1 else float(total))
        for key,default in (('width',1),('shaping_flap',False)):
            if any(key in edge for edge in chain):
                values=[edge.get(key,default) for edge in chain]
                if any(value!=values[0] for value in values):
                    raise ValueError('linear chain changes original source-pattern metadata')
                metric[key]=values[0]
        reduced.append(metric)
        mapping.append(dict(old_metric=metric, ordered_segments=intervals,
                            internal_nodes=[edge['end'] for edge in chain[:-1]],
                            length_sum=str(total), adjacent_bends=[]))
    # A single reduced segment has no finite packing joint. Retain the
    # already admitted segmented path instead of narrowing its source domain.
    if len(reduced) < 2:
        return None
    bundle = dict(detailed_target=deepcopy(tree), chain_mapping=mapping,
                  reduced_metric_tree={**deepcopy(tree), 'children':reduced})
    validate_semantic_target_bundle(tree, bundle)
    return bundle


def _exact_frame(bound):
    if bound.get('sense') in (-1, 1):
        s = Q(bound['sense'])
        return ((s, Q(0)), (Q(0), s))
    frame = tuple(tuple(Q(str(v)) for v in row)
                  for row in bound['material_frame']['planar_gauge_rows'])
    # No approximate coordinates enter source clipping. Nonrational gauges
    # remain unsupported rather than being rounded into material creases.
    if (sum(v*v for v in frame[0]) != 1 or sum(v*v for v in frame[1]) != 1 or
            sum(a*b for a,b in zip(*frame)) != 0):
        raise ValueError('linear-chain source frame is not exact rational orthonormal')
    return frame


def _chart(piece, frame, q):
    xy = mapped(piece['map'], q)
    return tuple(sum(row[i]*xy[i] for i in (0,1)) for row in frame)


def _source_path(pieces, frame, lo, hi, deadline):
    """Find and measure an actual source-polyline crossing the entire interval.

    The graph joins identical source points, not merely coincident folded
    points. Each edge lies inside one actual source facet. Exact isometry
    makes its length equal to its folded longitudinal increment.
    """
    from .native_pose import _deadline
    levels = sorted({_chart(p,frame,q)[1] for p in pieces for q in p['source']})
    probes = levels + [(a+b)/2 for a,b in zip(levels,levels[1:]) if a < b]
    for y in probes:
        _deadline(deadline)
        graph = defaultdict(list)
        starts = set()
        for p in pieces:
            _deadline(deadline)
            hits = set()
            poly = p['source']
            for a,b in zip(poly,poly[1:]+poly[:1]):
                ca,cb = _chart(p,frame,a),_chart(p,frame,b)
                if ca[1] == y:
                    hits.add(a)
                if (ca[1] < y < cb[1]) or (cb[1] < y < ca[1]):
                    t = (y-ca[1])/(cb[1]-ca[1])
                    hits.add(tuple(a[k]+t*(b[k]-a[k]) for k in (0,1)))
            if len(hits) < 2:
                continue
            ordered = sorted(hits,key=lambda q:_chart(p,frame,q)[0])
            a,b=ordered[0],ordered[-1]
            xa,xb=_chart(p,frame,a)[0],_chart(p,frame,b)[0]
            if xa == xb:
                continue
            if xa == lo:
                starts.add(a)
            graph[a].append((b,xb-xa,p['source_face']))
        todo=[(q,Q(0),[]) for q in starts]
        seen=set()
        while todo:
            q,length,path=todo.pop()
            if (q,length) in seen:
                continue
            seen.add((q,length))
            if length == hi-lo:
                return dict(material_length_grid=str(length), source_segments=path,
                            folded_transverse_level_grid=str(y))
            for end,delta,face in graph[q]:
                if length+delta <= hi-lo:
                    todo.append((end,length+delta,path+[dict(source_face=face,
                        p1=list(map(str,q)),p2=list(map(str,end)),length_grid=str(delta))]))
    raise ValueError('no continuous original source-material path spans a chain subdivision')



def _restore_auxiliary_incidence(bound, pieces, edges, tree, specs):
    """Preserve source records and bind detailed edges from real interfaces."""
    from .native_auxiliary_material import rooted_material_tree, auxiliary_interface_relation
    from .native_pose import PoseStop
    registry = deepcopy(bound.get('joint_auxiliary_registry', {}))
    if not registry:
        return registry
    source = {edge['name']:edge for edge in bound['semantic_tree']['children']}
    incident = defaultdict(set)
    for edge in source.values():
        for node in (edge['start'],edge['end']):incident[node].add(edge['name'])
    joints = {node for node,names in incident.items() if len(names)>1}
    _, tips, _ = rooted_material_tree(tree)
    carriers = {tree['root']:None, **{node:name for name,node in tips.items()}}
    for owner,row in registry.items():
        row['source_joint_carriers'] = deepcopy(row.get('joint_carriers',{}))
        try:
            row['joint_carriers'] = {joint:carriers[joint] for joint in row.get('joint_carriers',{})}
        except KeyError as exc:
            raise PoseStop('semantic_chain_binding','original auxiliary joint disappeared during chain restoration',unknown=True) from exc
        if 'original_joint' in row:row['carrier'] = row['joint_carriers'][row['original_joint']]
        row['restored_source_contacts'] = []
    for line, ids in edges.items():
        names = {pieces[i]['owner'] for i in ids}
        auxiliary = names & set(registry)
        if not auxiliary or len(names)==1:continue
        if len(ids)!=2 or len(auxiliary)!=1 or len(names)!=2:
            raise PoseStop('semantic_chain_binding','ambiguous restored auxiliary source incidence',unknown=True)
        aux = next(iter(auxiliary));name = next(iter(names-auxiliary))
        if name not in specs:
            raise PoseStop('semantic_chain_binding','restored auxiliary touches an unknown original segment',unknown=True)
        piece = next(pieces[i] for i in ids if pieces[i]['owner']==name)
        packed_owner = piece.get('packed_owner',name)
        relation = auxiliary_interface_relation({aux,packed_owner},source,joints,
            bound['joint_auxiliary_registry'],p1=line[0],p2=line[1])
        contact = dict(kind=relation['kind'],owner=name,packed_owner=packed_owner,
            p1=list(map(str,line[0])),p2=list(map(str,line[1])))
        if relation['kind']=='original_joint':
            joint = relation['joint']
            if joint not in (specs[name]['start'],specs[name]['end']):
                raise PoseStop('semantic_chain_binding','actual auxiliary interface does not meet its restored original endpoint',unknown=True)
            contact['joint']=joint
        elif relation['kind']!='owner_side':
            raise PoseStop('semantic_chain_binding','unknown restored auxiliary interface class',unknown=True)
        registry[aux]['restored_source_contacts'].append(contact)
    for owner,row in registry.items():
        if not row['restored_source_contacts']:
            raise PoseStop('semantic_chain_binding','restored auxiliary lost its actual original source interfaces',unknown=True)
        row['incident_original_segments'] = sorted({c['owner'] for c in row['restored_source_contacts']})
    return registry


def expand_bound_chains(bound, tree, context, *, deadline=None):
    """Split admitted original facets and restore all original owner semantics."""
    from .native_pose import _material_topology, _deadline, PoseStop
    def need(ok, message):
        if not ok:
            raise PoseStop('semantic_chain_binding',message,unknown=True)
    original={e['name']:e for e in tree['children']}
    try:
        frame=_exact_frame(bound)
    except (ValueError,KeyError) as exc:
        raise PoseStop('semantic_chain_binding',str(exc),unknown=True) from exc
    scale=Q(str(bound['scale']))
    specs, pieces, records = {}, [], []
    for row in context['chain_mapping']:
        _deadline(deadline)
        owner=row['old_metric']['name']
        base=bound['branches'][owner]
        chain=row['ordered_segments']
        semantic_sign=base.get('semantic_direction_sign',1)
        start=Q(str(base['root_level_grid']))
        end=Q(str(base['tip_level_grid']))
        need(abs(end-start)==Q(str(row['length_sum']))*scale,
             'actual packed chain reach differs from original length sum')
        semantic_start,semantic_end=(start,end) if semantic_sign>0 else (end,start)
        direction=1 if semantic_end>semantic_start else -1
        cloud=[p for p in bound['pieces'] if p['owner']==owner]
        need(cloud,'packed chain has no owned source facets')
        for part in chain:
            name=part['segment']
            first,last=(semantic_start+direction*Q(v)*scale for v in part['path_interval'])
            low,high=(first,last) if semantic_sign>0 else (last,first)
            lo,hi=sorted((low,high))
            own=[]
            for p in cloud:
                _deadline(deadline)
                m=p['map']; axis=frame[0]
                ax=axis[0]*m[0]+axis[1]*m[2]
                ay=axis[0]*m[1]+axis[1]*m[3]
                intercept=axis[0]*m[4]+axis[1]*m[5]
                poly=_clip(p['source'],(-ax,-ay,lo-intercept))
                poly=_clip(poly,(ax,ay,intercept-hi)) if poly else []
                if len(poly)<3 or _area(poly)<=0:
                    continue
                piece=dict(p,id=len(pieces),owner=name,source=poly,
                           packed_owner=owner,original_chain_interval=part['path_interval'])
                pieces.append(piece);own.append(piece)
            need(own,'original segment owns no positive-area material: '+name)
            xs=[_chart(p,frame,q)[0] for p in own for q in p['source']]
            need(min(xs)==lo and max(xs)==hi,'actual original segment support differs: '+name)
            try:
                measured=_source_path(own,frame,lo,hi,deadline)
            except PoseStop:
                raise
            except ValueError as exc:
                raise PoseStop('semantic_chain_binding',str(exc)+': '+name,unknown=True) from exc
            need(Q(measured['material_length_grid'])==Q(str(original[name]['length']))*scale,
                 'source material path changes original requested length: '+name)
            specs[name]=dict(base,**original[name],root_level_grid=float(low),tip_level_grid=float(high),
                             length_grid=float(hi-lo),packed_owner=owner,
                             material_root_joint=original[name]['start' if semantic_sign>0 else 'end'],
                             material_tip_semantic_node=original[name]['end' if semantic_sign>0 else 'start'],
                             semantic_direction_sign=semantic_sign)
            if len(chain)==1:
                specs[name].update({key:base[key] for key in ('semantic_direction_sign','material_root_joint',
                    'material_tip_semantic_node') if key in base})
            records.append(dict(branch=name,packed_owner=owner,
                                requested_length_grid=str(Q(str(original[name]['length']))*scale),**measured))
    auxiliary_owners = set(bound.get('joint_auxiliary_registry',{}))
    for piece in bound['pieces']:
        if piece['owner'] in auxiliary_owners:
            pieces.append(dict(piece,id=len(pieces),source=list(piece['source'])))
    need(sum((_area(p['source']) for p in pieces),Q(0))==bound['n']**2,
         'original chain subdivision omitted or duplicated paper')
    edges,incidence=_material_topology(pieces,bound['n'],deadline)
    for p in pieces:
        p['flat']=np.asarray([[float(v) for v in _chart(p,frame,q)]+[0.] for q in p['source']])
    incoming=defaultdict(list)
    # Carry material away from its physical root. Semantic arrows may point
    # back toward that root; they control vector signs, never packet ancestry.
    for b in specs.values(): incoming[b['material_tip_semantic_node']].append(b['name'])
    for name,b in specs.items():
        parents=incoming[b['material_root_joint']]
        need(len(parents)<=1,'original chain hierarchy has multiple parents')
        b['parent']=parents[0] if parents else None
    descendants={}
    for name in specs:
        seen,todo=set(),[name]
        while todo:
            current=todo.pop()
            need(current not in seen,'original chain hierarchy cycles')
            seen.add(current)
            todo.extend(k for k,b in specs.items() if b['parent']==current)
        descendants[name]=seen
    anchor_row=next(r for r in context['chain_mapping'] if r['old_metric']['name']==bound['anchor'])
    anchor_sign=bound['branches'][bound['anchor']].get('semantic_direction_sign',1)
    anchor=anchor_row['ordered_segments'][0 if anchor_sign>0 else -1]['segment']
    result=dict(bound,pieces=pieces,branches=specs,descendants=descendants,edges=edges,incidence=incidence,
                semantic_tree=deepcopy(tree),
                anchor=anchor,anchor_azimuth=float(original[anchor].get('azimuth_angle',0)),
                chain_material_binding=dict(schema='native_chain_material_binding_v1',status='CONSUMED',
                    original_segment_count=len(specs),source_material_paths=records,
                    private_joints_are_new_material_subdivisions=True,shaped_layers_checked=False))
    if auxiliary_owners:
        result['joint_auxiliary_source_registry'] = deepcopy(bound['joint_auxiliary_registry'])
        result['joint_auxiliary_registry'] = _restore_auxiliary_incidence(bound,pieces,edges,tree,specs)
        result['chain_material_binding']['auxiliary_material_preserved'] = True
        result['chain_material_binding']['auxiliary_original_incidence'] = 'actual refined source interfaces'
    result.pop('exact_overlap_cache',None)
    # Reduced-owner reflection is not an involution over original segments.
    # Original symmetry needs its own complete length-preserving validation.
    result.pop('shaping_symmetry_partners',None)
    return result


def bind_linear_chain_material(tree,packing,fold,provenance,checked,deadline,*,binder):
    """Validate independently requested originals before consuming a reduction."""
    from .native_pose import PoseStop
    context=packing['packing']['recovery']['semantic_target_context']
    keys=('detailed_target','chain_mapping','reduced_metric_tree')
    try:
        validated=validate_semantic_target_bundle(tree,{key:context[key] for key in keys})
    except (ValueError,KeyError,TypeError) as exc:
        raise PoseStop('semantic_chain_binding',str(exc),unknown=True) from exc
    if context != validated:
        raise PoseStop('semantic_chain_binding','saved chain context differs from requested originals',unknown=True)
    bound=binder(context['reduced_metric_tree'],packing,fold,provenance,checked,deadline)
    return expand_bound_chains(bound,tree,context,deadline=deadline)

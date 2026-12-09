"""Independent reader for serialized PROXY regional assignment artifacts.

Source coverage, the material complex, group decisions and face occurrences are
rebuilt from the saved FOLD and immutable source records. Constructor geometry
is never used as the proof; the shared resource exception is imported on demand.
"""
from __future__ import annotations
from . import _unsupported_native_extension

from collections import defaultdict, deque
from fractions import Fraction as Q
from functools import cmp_to_key
from hashlib import sha256
from itertools import combinations
import json
import math
import time
from pathlib import Path

from boxpleat.flatfold import local_flat_foldable, global_flat_foldable
from boxpleat.layer_certificate import check_layer_order_certificate

GLOBAL_ARGUMENTS = dict(max_face_count=1024, tol=1e-6,
    max_layer_component_variables=64, max_layer_overlap_pairs=None,
    face_transform_trace_max_states=20000, use_rank_layer_solver=False,
    realized_state=True, include_certificate_inputs=True)


class ArtifactError(ValueError):
    def __init__(self, stage, detail):
        self.stage = stage
        super().__init__(detail)


def require(condition, detail, stage='representation'):
    if not condition:
        raise ArtifactError(stage, detail)


def point(raw):
    require(isinstance(raw, (list, tuple)) and len(raw) == 2, 'invalid exact point')
    return tuple(Q(v) for v in raw)


def cross(a, b):
    return a[0]*b[1]-a[1]*b[0]


def sub(a, b):
    return a[0]-b[0], a[1]-b[1]


def on(p, a, b):
    return cross(sub(p, a), sub(b, a)) == 0 and all(min(x,y)<=z<=max(x,y) for z,x,y in zip(p,a,b))


def segment_hits(a, b, c, d):
    r,s,t = sub(b,a),sub(d,c),sub(c,a)
    den = cross(r,s)
    if den:
        u,v = cross(t,s)/den,cross(t,r)/den
        return {(a[0]+u*r[0],a[1]+u*r[1])} if 0<=u<=1 and 0<=v<=1 else set()
    return {p for p in (a,b,c,d) if on(p,a,b) and on(p,c,d)}


def source_records(construction, packing_segments):
    """IDs retain the original packing order; never infer roles from M/V."""
    records = []
    for i, s in enumerate(packing_segments):
        if isinstance(s, dict):
            row = dict(s)
            row['id'] = f'S{i:04d}'
        else:
            row = dict(id=f'S{i:04d}', p1=list(map(str,s.p1)), p2=list(map(str,s.p2)),role=s.role)
        records.append(row)
    for i,s in enumerate(construction['pleats']):
        records.append(dict(id=f'P{i:04d}',p1=s['p1'],p2=s['p2'],role='pleat'))
    factor = construction['diagnostics'].get('source_resolution_factor', 1)
    require(type(factor) is int and factor in (1, 2), 'unsupported source resolution factor', 'provenance')
    if factor != 1:
        for row in records:
            row['source_resolution_factor'] = factor
    return records


def _source_work(budget, deadline):
    if deadline is not None and time.monotonic() >= deadline:
        from .regional_assignment import BudgetExceeded
        raise BudgetExceeded('deadline', 'source readback shared deadline')
    if budget is not None:
        budget.work()


def independent_atoms(records, n, *, budget=None, deadline_monotonic=None):
    endpoints = [(point(r['p1']),point(r['p2'])) for r in records]
    cuts = [{a,b} for a,b in endpoints]
    for i,((a,b),r) in enumerate(zip(endpoints,records)):
        _source_work(budget, deadline_monotonic)
        factor = r.get('source_resolution_factor', 1)
        require(type(factor) is int and factor in (1, 2), 'unsupported source resolution factor', 'provenance')
        require(a != b and all(0<=c<=n for p in (a,b) for c in p), 'source leaves square or is degenerate','material')
        dx,dy = sub(b,a)
        if r['role'] in ('hinge','pleat'):
            require(not (dx and dy), 'nonaxial hinge/pleat','material')
        if r['role'] == 'hinge':
            require(all((c*factor).denominator==1 for p in (a,b) for c in p),'non-grid hinge endpoint','material')
            lo,hi=sorted((a,b)); length=max(abs(dx),abs(dy))*factor
            for k in range(1,int(length)):
                _source_work(budget, deadline_monotonic)
                cuts[i].add((lo[0]+Q(k,length)*(hi[0]-lo[0]),lo[1]+Q(k,length)*(hi[1]-lo[1])))
        if r['role'] == 'ridge':
            require(not(dx and dy) or abs(dx)==abs(dy),'unsupported ridge direction','material')
        require(r['role'] in ('hinge','pleat','ridge','boundary'),'unknown source role','material')
        if r['role']=='boundary':
            require(any(a[k]==b[k] and a[k] in (0,n) for k in (0,1)), 'boundary away from square side','material')
    for i,j in combinations(range(len(records)),2):
        _source_work(budget, deadline_monotonic)
        hits=segment_hits(*endpoints[i],*endpoints[j]); cuts[i].update(hits);cuts[j].update(hits)
    atoms={}
    for r,(a,b),hits in zip(records,endpoints,cuts):
        lo=min(a,b)
        for p,q in zip(sorted(hits),sorted(hits)[1:]):
            _source_work(budget, deadline_monotonic)
            key=p,q
            require(key not in atoms,'overlapping records or ambiguous ownership','material')
            unit=int(max(abs(p[0]-lo[0]),abs(p[1]-lo[1]))*r.get('source_resolution_factor', 1)) if r['role']=='hinge' else None
            atoms[key]=dict(source_id=r['id'],role=r['role'],unit_interval=unit)
    return atoms


def angle_cmp(a,b):
    ha=int(a[1]<0 or (a[1]==0 and a[0]<0));hb=int(b[1]<0 or (b[1]==0 and b[0]<0))
    return ha-hb if ha!=hb else (-1 if cross(a,b)>0 else 1 if cross(a,b)<0 else 0)


def canonical_face(face):
    return min(tuple(face[i:]+face[:i]) for i in range(len(face)))


def material_faces(vertices, edges, roles, n):
    neighbors=defaultdict(list)
    for a,b in edges:
        neighbors[a].append(b);neighbors[b].append(a)
    for a,items in neighbors.items():
        items.sort(key=cmp_to_key(lambda b,c:angle_cmp(sub(vertices[b],vertices[a]),sub(vertices[c],vertices[a]))))
        rays=[sub(vertices[b],vertices[a]) for b in items]
        require(all(cross(x,y)!=0 or sum(u*v for u,v in zip(x,y))<0 for x,y in combinations(rays,2)), 'duplicate same-direction ray','material')
    seen=set();faces=[];outside=0;area=Q(0); incidence=defaultdict(list)
    lookup={tuple(sorted(e)):i for i,e in enumerate(edges)}
    for start in sorted((a,b) for a in neighbors for b in neighbors[a]):
        if start in seen: continue
        ring=[];h=start
        while h not in seen:
            seen.add(h);ring.append(h[0]);a,b=h;around=neighbors[b];h=b,around[(around.index(a)-1)%len(around)]
        require(h==start and len(set(ring))==len(ring),'nonsimple material face','material')
        pts=[vertices[v] for v in ring];a2=sum(cross(a,b) for a,b in zip(pts,pts[1:]+pts[:1]))
        require(a2!=0,'zero-area face','material')
        if a2<0:
            outside+=1
            require(all(roles[lookup[tuple(sorted((a,b)))]]=='boundary' for a,b in zip(ring,ring[1:]+ring[:1])), 'nonboundary exterior','material')
            continue
        require(all(cross(sub(b,a),sub(c,b))>=0 for a,b,c in zip(pts,pts[1:]+pts[:1],pts[2:]+pts[:2])), 'nonconvex face unsupported','material')
        area+=a2;fid=len(faces);faces.append(ring)
        for a,b in zip(ring,ring[1:]+ring[:1]):incidence[tuple(sorted((a,b)))].append(fid)
    require(outside==1 and area==2*n*n,'square coverage/hole failure','material')
    require(len(vertices)-len(edges)+len(faces)==1,'Euler disk failure','material')
    for e,r in zip(edges,roles):require(len(incidence[tuple(sorted(e))])==(1 if r=='boundary' else 2),'face incidence failure','material')
    return faces


def verify_groups(records, atoms, vertices, edges, provenance, assignments, *,
                  allow_joint_strip_rule=False, allow_pleat_activity=False, allow_effective_hinge_segments=False,
                  expected_release_owner_context=None, expected_seed_source_context=None,
                  expected_central_source_context=None,
                  source_deadline_monotonic=None, source_budget=None):
    require(type(allow_pleat_activity) is bool, 'invalid trusted pleat-activity option', 'provenance')
    certified_flat = frozenset()
    seed_flat = frozenset()
    seed_effective = {}
    computational_flat, central_effective = frozenset(), {}
    if ('central_source_activity' in provenance or
            (expected_central_source_context or {}).get('flat_subdivisions')):
        verify_central_flat_activity = _unsupported_native_extension
        computational_flat, central_effective = verify_central_flat_activity(
            records, atoms, vertices, edges, provenance, assignments, expected_central_source_context,
            budget=source_budget, deadline_monotonic=source_deadline_monotonic)
    if expected_seed_source_context is not None or 'seed_source_activity' in provenance:
        verify_seed_flat_activity = _unsupported_native_extension
        seed_flat, seed_effective = verify_seed_flat_activity(records, atoms, vertices, edges, provenance,
            assignments, expected_seed_source_context, deadline_monotonic=source_deadline_monotonic,
            other_certified_flat=computational_flat, budget=source_budget)
    if allow_pleat_activity or 'pleat_activity' in provenance:
        verify_pleat_activity = _unsupported_native_extension
        certified_flat = verify_pleat_activity(
            atoms, vertices, edges, provenance, assignments, allow_pleat_activity=allow_pleat_activity)
    require(type(allow_effective_hinge_segments) is bool and (not allow_effective_hinge_segments or allow_pleat_activity),
            'effective hinges require the trusted pleat-activity option', 'provenance')
    certified_effective = dict(central_effective)
    require(all(i not in certified_effective or certified_effective[i] == label
                for i, label in seed_effective.items()), 'incompatible central/seed hinge certificates', 'provenance')
    certified_effective.update(seed_effective)
    if (allow_effective_hinge_segments or 'effective_hinge_segments' in provenance
            or any(mode.startswith('effective_') for mode in provenance['hinge_choices'].values())):
        verify_effective_hinge_segments = _unsupported_native_extension
        legacy_effective = verify_effective_hinge_segments(
            records, atoms, vertices, edges, provenance, assignments, certified_flat,
            allow_effective_hinge_segments=allow_effective_hinge_segments)
        require(all(i not in certified_effective or certified_effective[i] == label
                    for i, label in legacy_effective.items()), 'incompatible source hinge certificates', 'provenance')
        certified_effective.update(legacy_effective)
    owner_readback = None
    if expected_release_owner_context is not None or 'release_owner_binding' in provenance:
        require(expected_release_owner_context is None or (allow_pleat_activity and allow_effective_hinge_segments),
                'owner release requires trusted activity and effective hinge options', 'provenance')
        verify_release_owner_binding = _unsupported_native_extension
        owner_readback = verify_release_owner_binding(
            atoms, vertices, edges, provenance, assignments, certified_flat, certified_effective,
            expected_context=expected_release_owner_context)
    modes=provenance['hinge_choices'];sources={r['id']:r for r in records}
    hinge_ids={r['id'] for r in records if r['role']=='hinge'}
    require(set(modes)==hinge_ids,'missing/extra whole hinge decisions','provenance')
    by_vertex=defaultdict(list)
    for i,e in enumerate(edges):
        for v in e:by_vertex[v].append(i)
    for i,(edge,assignment) in enumerate(zip(edges,assignments)):
        key=tuple(sorted(vertices[v] for v in edge));atom=atoms[key];role=atom['role']
        if role=='boundary': require(assignment=='B','boundary relabelled','provenance');continue
        if role!='hinge':
            require(assignment in ('M','V') or (i in seed_flat | computational_flat and assignment=='F')
                    or (role=='pleat' and i in certified_flat and assignment=='F'),
                    'required pleat/ridge inactive', 'provenance')
            continue
        if i in certified_effective:
            require(assignment==certified_effective[i], 'effective whole-hinge emission mismatch', 'provenance')
            continue
        mode=modes[atom['source_id']];r=sources[atom['source_id']];a,b=sorted((point(r['p1']),point(r['p2'])));length=int(max(abs(b[0]-a[0]),abs(b[1]-a[1]))*r.get('source_resolution_factor', 1))
        require(mode in ('inactive','interleaved_M','interleaved_V','symmetric_M','symmetric_V'),'unknown hinge mode','provenance')
        if mode=='inactive':expect='F'
        else:
            k=atom['unit_interval']
            if mode.startswith('symmetric'):
                require(length%2==0,'odd symmetric hinge','provenance');mid=tuple((x+y)/2 for x,y in zip(a,b))
                require(mid in vertices and all(0<x<provenance['grid_size'] for x in mid),'symmetric midpoint not interior','provenance')
                rays=[i for i in by_vertex[vertices.index(mid)] if i not in computational_flat]
                rows=[atoms[tuple(sorted(vertices[v] for v in edges[j]))] for j in rays]
                require(sum(x['source_id']==r['id'] for x in rows)==2 and sum(x['role']=='pleat' for x in rows)==2,'symmetric eligibility roles','provenance')
                extra=[(eid,row) for eid,row in zip(rays,rows) if row['source_id']!=r['id'] and row['role']!='pleat']
                require(len(extra)%2==0 and all(row['role']=='ridge' and
                    abs(vertices[edges[eid][0]][0]-vertices[edges[eid][1]][0])==
                    abs(vertices[edges[eid][0]][1]-vertices[edges[eid][1]][1])>0
                    for eid,row in extra),'unsupported symmetric midpoint extra rays','provenance')
                pleat_vectors=[sub(vertices[next(v for v in edges[j] if vertices[v]!=mid)],mid) for j,row in zip(rays,rows) if row['role']=='pleat']
                require(cross(*pleat_vectors)==0 and sum(x*y for x,y in zip(*pleat_vectors))<0 and sum(x*y for x,y in zip(pleat_vectors[0],sub(b,a)))==0,'symmetric perpendicular opposite pleats','provenance')
                k=min(k,length-1-k)
            phase=mode.rsplit('_',1)[1];expect=phase if k%2==0 else ('V' if phase=='M' else 'M')
        require(assignment==expect,'whole-hinge emission mismatch','provenance')
    # Rebuild the complete role/direction context independently of constructor IDs.
    split=set(); rebuilt_events=[]
    for v,incident in sorted(by_vertex.items()):
        incident=[i for i in incident if i not in computational_flat]
        p=vertices[v]
        if any(c in (0,provenance['grid_size']) for c in p) or len(incident)!=8:continue
        rays={}
        for eid in incident:
            q=vertices[next(x for x in edges[eid] if x!=v)];dx,dy=sub(q,p)
            direction={(1,0):0,(1,1):1,(0,1):2,(-1,1):3,(-1,0):4,(-1,-1):5,(0,-1):6,(1,-1):7}.get(((dx>0)-(dx<0),(dy>0)-(dy<0)))
            rays[direction]=eid
        if set(rays)!=set(range(8)):continue
        ordered=[rays[d] for d in range(8)]
        roles=[atoms[tuple(sorted(vertices[x] for x in edges[e]))]['role'] for e in ordered]
        if roles!=['pleat','ridge']*4:continue
        if seed_flat.intersection(incident):
            if allow_joint_strip_rule or expected_seed_source_context.get('reduced_joint_strip_relations'):
                split.add(v)  # Original source sections remain subdivided.
            continue  # Actual reduced rays use the unchanged physical vertex gate.
        if not allow_joint_strip_rule:continue
        labels=[assignments[e] for e in ordered];a=labels[::2];r=labels[1::2]
        common=len(set(r))==1 and sum(x==r[0] for x in a)==1
        legacy=a[0]==a[2] and a[1]==a[3]
        require(common or legacy,'complete joint-strip X tuple outside finite L/C family','provenance')
        split.add(v);rebuilt_events.append({'vertex':v,'atoms':ordered,'labels':labels,'family':'C' if common else 'L'})
    declared=provenance.get('joint_strip_rule')
    if rebuilt_events:
        require(declared=={'method':'PROXY complete eight-ray L/C union v1','events':rebuilt_events},
                'joint-strip event source identity/provenance mismatch','provenance')
    else:require(declared is None,'unsupported or unrequested joint-strip provenance','provenance')
    # Rebuild eligible axial-ridge midpoint splits from actual source extents
    # and emitted subdivisions, never a constructor-provided split flag.
    computational_sources={atoms[tuple(sorted(vertices[v] for v in edges[i]))]['source_id']
                           for i in computational_flat}
    inference_atoms=independent_atoms([r for r in records if r['id'] not in computational_sources],
        provenance['grid_size'], budget=source_budget,
        deadline_monotonic=source_deadline_monotonic) if computational_flat else atoms
    for r in records:
        if r['id'] in computational_sources or r['role']!='ridge':continue
        a,b=sorted((point(r['p1']),point(r['p2'])))
        if a[0]!=b[0] and a[1]!=b[1]:continue
        ends=[any(c in (0,provenance['grid_size']) for c in p) for p in (a,b)]
        if ends[0]!=ends[1] or (ends[0] and a[0]==b[0]):continue
        pieces=sorted(key for key,row in inference_atoms.items() if row['source_id']==r['id'])
        if not pieces or len(pieces)%2:continue
        mid=tuple((x+y)/2 for x,y in zip(a,b))
        if (mid in vertices and not any(c in (0,provenance['grid_size']) for c in mid)
                and pieces[len(pieces)//2-1][1]==mid and pieces[len(pieces)//2][0]==mid):
            split.add(vertices.index(mid))
    # Hinge incidence and eligible axial-ridge centers end a pleat section.
    parent={i:i for i,a in enumerate(edges) if atoms[tuple(sorted(vertices[v] for v in a))]['role']=='pleat'}
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    def join(i,j):parent[root(j)]=root(i)
    for v,incident in by_vertex.items():
        incident=[i for i in incident if i not in computational_flat]
        if v in split:continue
        if any(atoms[tuple(sorted(vertices[x] for x in edges[i]))]['role']=='hinge' for i in incident):continue
        remaining={i for i in incident if i in parent}
        for i,j in combinations(sorted(remaining),2):
            a=sub(vertices[next(x for x in edges[i] if x!=v)],vertices[v]);b=sub(vertices[next(x for x in edges[j] if x!=v)],vertices[v])
            if i in remaining and j in remaining and cross(a,b)==0 and sum(x*y for x,y in zip(a,b))<0:join(i,j);remaining-={i,j}
        if len(remaining)==2:join(*sorted(remaining))
    groups=defaultdict(set)
    for i in parent:groups[root(i)].add(i)
    actual={frozenset(v) for v in groups.values()};declared={frozenset(v) for v in provenance['pleat_sections'].values()}
    require(actual==declared,'pleat section provenance mismatch','provenance')
    for group in actual:require(len({assignments[i] for i in group})==1,'pleat section assignment disagreement','provenance')
    return owner_readback


def compose(t,u):
    a,b,c,d,e,f=t;g,h,i,j,k,l=u
    return a*g+b*j,a*h+b*k,a*i+b*l+c,d*g+e*j,d*h+e*k,d*i+e*l+f


def verify_low_degree(vertices, edges, assignments, n):
    incident=defaultdict(list)
    for edge,assignment in zip(edges,assignments):
        if assignment in ('M','V'):
            for a,b in (edge,edge[::-1]):incident[a].append((sub(vertices[b],vertices[a]),assignment))
    for v,p in enumerate(vertices):
        if any(c in (0,n) for c in p):continue
        rays=incident[v]
        require(len(rays)%2==0,'odd active degree','local')
        if len(rays)==2:
            (a,sa),(b,sb)=rays
            require(cross(a,b)==0 and sum(x*y for x,y in zip(a,b))<0 and sa==sb,
                    'degree-two rays are not opposite collinear with same direction','local')


def apply(t,p):
    a,b,c,d,e,f=t;x,y=p
    return a*x+b*y+c,d*x+e*y+f


def occurrences(fold,vertices):
    faces=fold['faces_vertices'];edges=fold['edges_vertices'];identity=(Q(1),Q(0),Q(0),Q(0),Q(1),Q(0));inc=defaultdict(list)
    for fid,face in enumerate(faces):
        for a,b in zip(face,face[1:]+face[:1]):inc[tuple(sorted((a,b)))].append(fid)
    graph=defaultdict(list)
    for edge,assignment in zip(edges,fold['edges_assignment']):
        fs=inc[tuple(sorted(edge))]
        if len(fs)!=2:continue
        p,q=[vertices[v] for v in edge];dx,dy=sub(q,p);norm=dx*dx+dy*dy
        a,b,d,e=(dx*dx-dy*dy)/norm,2*dx*dy/norm,2*dx*dy/norm,(dy*dy-dx*dx)/norm
        relation=identity if assignment=='F' else (a,b,p[0]-a*p[0]-b*p[1],d,e,p[1]-d*p[0]-e*p[1])
        for x,y in (fs,fs[::-1]):graph[x].append((y,relation))
    maps={0:identity};queue=deque([0])
    while queue:
        f=queue.popleft()
        for other,relation in graph[f]:
            value=compose(maps[f],relation)
            if other in maps:require(value==maps[other],'exact face-map closure failure','closure')
            else:maps[other]=value;queue.append(other)
    require(len(maps)==len(faces),'disconnected material face graph','closure')
    measured=[[[float(c) for c in apply(maps[f],vertices[v])]+[0.] for v in face] for f,face in enumerate(faces)]
    shared=defaultdict(list);worst_rigidity=0.
    for f,face in enumerate(faces):
        for k,v in enumerate(face):shared[v].append(measured[f][k])
        for a,b in combinations(range(len(face)),2):
            source=sum(float(x-y)**2 for x,y in zip(vertices[face[a]],vertices[face[b]]));actual=sum((x-y)**2 for x,y in zip(measured[f][a],measured[f][b]));worst_rigidity=max(worst_rigidity,abs(actual-source))
    gap=max((math.dist(a,b) for values in shared.values() for a,b in combinations(values,2)),default=0.)
    require(gap<=1e-8 and worst_rigidity<=1e-8,'unaveraged occurrence/rigidity failure','closure')
    return measured,dict(max_shared_vertex_gap=gap,max_squared_distance_error=worst_rigidity,face_map_count=len(maps),averaged=False)


def check_artifacts(fold_path, provenance_path, expected_records, *, progress=None,
                    local_only=False, allow_joint_strip_rule=False, allow_pleat_activity=False,
                    allow_effective_hinge_segments=False, expected_release_owner_context=None,
                    expected_seed_source_context=None, expected_central_source_context=None):
    """Read files afresh; invoke the existing global checker at most once."""
    result={'valid':False,'global_calls':0,'checker_arguments':dict(GLOBAL_ARGUMENTS)}
    try:
        fold_bytes=Path(fold_path).read_bytes();provenance_bytes=Path(provenance_path).read_bytes()
        result['saved_inputs_sha256']={'candidate':sha256(fold_bytes).hexdigest(),
                                      'provenance':sha256(provenance_bytes).hexdigest()}
        fold=json.loads(fold_bytes);p=json.loads(provenance_bytes);n=p['grid_size']
        require(isinstance(n,int) and n>0,'invalid grid size','material')
        require(len(p['sources'])==len(expected_records) and all(
            all(row.get(k)==v for k,v in source.items())
            for row,source in zip(p['sources'],expected_records)),
            'source records or roles changed','provenance')
        vertices=[point(v) for v in p['vertices_exact']]
        require(len(set(vertices))==len(vertices),'duplicate exact vertices','material')
        normalized=[(x/n,y/n) for x,y in vertices]
        require(len(fold['vertices_coords'])==len(vertices),'vertex count mismatch')
        require(all(len(a)==2 and all(math.isfinite(float(x)) and abs(float(x)-float(y))<=1e-12 for x,y in zip(a,b)) for a,b in zip(fold['vertices_coords'],normalized)),'normalization mismatch')
        edges=fold['edges_vertices'];assignments=fold['edges_assignment'];angles=fold['edges_foldAngle']
        require(len(edges)==len(assignments)==len(angles)==len(p['atoms']),'edge metadata length mismatch')
        require(all(len(e)==2 and all(type(v)is int and 0<=v<len(vertices) for v in e) and e[0]!=e[1] for e in edges),'invalid edge indices')
        require(all(a in ('M','V','F','B') for a in assignments),'unknown assignment')
        require(all(type(angle)in(int,float) and math.isfinite(angle) and angle==({'M':-180.,'V':180.,'F':0.,'B':0.}[a]) for a,angle in zip(assignments,angles)),'assignment/angle disagreement')
        atoms=independent_atoms(expected_records,n);actual=[tuple(sorted(vertices[v] for v in e)) for e in edges]
        require(len(set(actual))==len(actual) and set(actual)==set(atoms),'missing/extra/crossed source atoms','material')
        for key,row in zip(actual,p['atoms']):
            require(all(row[k]==v for k,v in atoms[key].items()),'atom ancestry mismatch','provenance')
        require(all(row['id']==i and point(row['p1'])==vertices[edges[i][0]] and point(row['p2'])==vertices[edges[i][1]]
                    for i,row in enumerate(p['atoms'])),'atom endpoint/ID mismatch','provenance')
        for source in p['sources']:
            require(source['atoms']==[i for i,key in enumerate(actual) if atoms[key]['source_id']==source['id']],
                    'source atom coverage mismatch','provenance')
        roles=[atoms[key]['role'] for key in actual];rebuilt=material_faces(vertices,edges,roles,n)
        faces=fold['faces_vertices']
        require(all(isinstance(f,list) and all(type(v)is int and 0<=v<len(vertices) for v in f) for f in faces),'invalid face indices','material')
        require(len(faces)==len(rebuilt) and {canonical_face(f) for f in faces}=={canonical_face(f) for f in rebuilt},'serialized face complex mismatch','material')
        incidence=defaultdict(list)
        for fid,face in enumerate(faces):
            for a,b in zip(face,face[1:]+face[:1]):incidence[tuple(sorted((a,b)))].append(fid)
        for edge,row in zip(edges,p['atoms']):require(sorted(row['faces'])==sorted(incidence[tuple(sorted(edge))]),'atom face provenance mismatch','provenance')
        material=p['material']
        require(material==dict(vertex_count=len(vertices),atom_count=len(edges),face_count=len(faces),area_exact=str(n*n),faces_vertices=faces),
                'material provenance mismatch','provenance')
        variables=p['variables'];by_var={v['id']:v for v in variables}
        require(len(by_var)==len(variables),'duplicate variable IDs','provenance')
        covered=[]
        for variable in variables:
            ids=variable['atoms'];covered.extend(ids)
            require(ids==[i for i,row in enumerate(p['atoms']) if row['variable_id']==variable['id']], 'variable atom provenance mismatch','provenance')
            require(variable['value'] in variable['domain_values'],'variable decision outside declared domain','provenance')
            if variable['kind']=='hinge':
                require(len({atoms[actual[i]]['source_id'] for i in ids})==1 and all(atoms[actual[i]]['role']=='hinge' for i in ids),'hinge variable regrouping','provenance')
                require(p['hinge_choices'][atoms[actual[ids[0]]]['source_id']]==variable['value'],'hinge choice provenance mismatch','provenance')
            elif variable['kind']=='pleat':
                require(ids==p['pleat_sections'][variable['id']] and all(assignments[i]==variable['value'] for i in ids),'pleat variable provenance mismatch','provenance')
            else:
                require(variable['kind']=='ridge' and len(ids)==1 and atoms[actual[ids[0]]]['role']=='ridge' and assignments[ids[0]]==variable['value'],'ridge variable provenance mismatch','provenance')
        require(sorted(covered)==[i for i,a in enumerate(assignments) if a!='B'] and all(row['variable_id'] is None for row,a in zip(p['atoms'],assignments) if a=='B'),
                'uncovered/duplicate assignment variables','provenance')
        result['material']=dict(vertex_count=len(vertices),atom_count=len(edges),face_count=len(faces),complete_square=True)
        owner_readback = verify_groups(expected_records,atoms,vertices,edges,p,assignments,
                      allow_joint_strip_rule=allow_joint_strip_rule,
                      allow_pleat_activity=allow_pleat_activity,
                      allow_effective_hinge_segments=allow_effective_hinge_segments,
                      expected_release_owner_context=expected_release_owner_context,
                      expected_seed_source_context=expected_seed_source_context,
                      expected_central_source_context=expected_central_source_context)
        if owner_readback is not None:
            result['release_owner_readback'] = owner_readback
        verify_low_degree(vertices,edges,assignments,n)
        measured,metrics=occurrences(fold,normalized);result['occurrences']=metrics
        # Retain the actual unaveraged measurements used by both existing checks.
        result['face_occurrences']=measured
        local=local_flat_foldable(fold,realized_state=True,folded_positions=measured).to_dict();result['local']=local
        require(local['valid'],'existing realized local check rejected','local')
        if local_only:
            # A new diagnostic seam, never an overall physical-validity pass.
            # Defaults retain the complete original checker path below.
            result.update(stage='local_only', local_accepted=True,
                          global_status='UNKNOWN', global_check_skipped=True,
                          physical_validity='UNKNOWN')
            return result
        result['global_calls']=1;result['stage']='global'
        if progress:progress(result)
        glob=global_flat_foldable(fold,folded_positions=measured,**GLOBAL_ARGUMENTS).to_dict();result['global']=glob
        require(glob['valid'] and glob['status']=='feasible','existing global check rejected or unknown','global')
        cert=glob['metrics']
        require(cert.get('certificate_inputs_included') is True and all(k in cert and isinstance(cert[k],list) for k in ('certificate_pair_orders','certificate_constraints')),'missing exact certificate inputs','certificate')
        # Round-trip the emitted lists before independent replay; never infer omissions.
        saved=json.loads(json.dumps(cert))
        replay=check_layer_order_certificate(fold,glob['layer_order'],pair_orders=saved['certificate_pair_orders'],constraints=saved['certificate_constraints']);result['certificate_replay']=replay
        require(replay['valid'] and replay['checked_pair_order_count']==len(saved['certificate_pair_orders']) and sum(replay['constraint_counts'].values())==len(saved['certificate_constraints']),'certificate replay/count failure','certificate')
        result.update(valid=True,stage='accepted')
    except ArtifactError as exc:result.update(stage=exc.stage,reason=str(exc))
    return result

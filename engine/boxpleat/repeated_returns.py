"""Explicit default-off PROXY bounded repeated-return terminal charts.

Geometry helpers used by native material construction. These helpers perform
no assignment search or physical simulation. Chart-derived
axes remain an explicit extension, not an inferred paper-boundary root.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from fractions import Fraction as Q

from . import internal_edge_allocation as old
from .internal_boundary_fronts import SIDE_NAMES, side_rows, leaf_charts
from .regional_pleats import (
    Packing, Construction, Region, Segment, RegionalPleatError,
    _planarize, _arrangement, _intersections, _inside,
)

SCHEMA = 'p57.repeated_return_cp.v1'
VERSION = 'bounded_repeated_return_v1'
MODE = 'BOUNDED_REPEATED_RETURN'


def require(ok, message):
    if not ok:
        raise RegionalPleatError('repeated_return', message)


def chart(allocation, n, side):
    """Derive bounded domains only from original integer length/rectangle."""
    rect = tuple(map(Q, allocation['outer_rect']))
    k = Q(allocation['grid_length'])
    require(allocation['kind'] == 'flap' and allocation['owned_rectangles'] == [allocation['outer_rect']],
            'only a complete terminal rectangle is supported')
    require(side in SIDE_NAMES and n % 2 == 0 and k > 0 and k.denominator == 1,
            'unsupported selected side, square or original length')
    rows = side_rows(rect, n); index = SIDE_NAMES.index(side); axis = index // 2
    require(not rows[index][0] and rows[index ^ 1][0], 'selected side must be actual B opposite a full real root')
    require(all(c.denominator == 1 for c in rect), 'noninteger owner event')
    depth = rect[axis+2]-rect[axis]; count, residual = divmod(depth, 2*k)
    require(count >= 1 and residual.denominator == 1 and int(residual) % 2 == 0,
            'unsupported depth or odd residual')
    tangent_sides = (2,3) if axis == 0 else (0,1)
    tangent_roots = [tuple(map(Q, rows[i][3])) for i in tangent_sides if rows[i][0]]
    require(rect[3-axis]-rect[1-axis] >= len(tangent_roots)*k, 'original reach exceeds exact tangent ceiling')
    # Existing m1/r0 chart/serialization remains authoritative.
    if count == 1 and residual == 0:
        matches = [c for c in leaf_charts(rect,n,k,True) if c['front_mode']=='PAIRED_ONE_B'
                   and c['selected_boundary_front']['side']==side]
        require(len(matches)==1, 'legacy one-return chart is not eligible')
        return matches[0], None
    direction = 1 if index % 2 == 0 else -1
    origin = rect[axis] if direction == 1 else rect[axis+2]
    intervals = [(2*j*k,2*(j+1)*k) for j in range(int(count))]
    if residual:
        intervals.append((2*count*k, depth))
    slabs=[]
    for sid,(low,high) in enumerate(intervals):
        left=[Q(0),Q(0),-direction*origin-low];left[axis]=Q(direction)
        right=[Q(0),Q(0),direction*origin+high];right[axis]=Q(-direction)
        forms=list(dict.fromkeys([tuple(left),tuple(right)]+tangent_roots))
        low_c,high_c=sorted((origin+direction*low,origin+direction*high))
        box=list(rect);box[axis]=low_c;box[axis+2]=high_c
        slabs.append(dict(index=sid,low=str(low),high=str(high),peak=str((low+high)/2),
                          rectangle=list(map(str,box)),forms=[list(map(str,f)) for f in forms]))
    chosen=dict(front_mode=MODE,chart_version=VERSION,
        selected_boundary_front=dict(side=side,p1=old._point(rows[index][1]),p2=old._point(rows[index][2])),
        front_provenance='PROXY bounded original-length returns with inherited original phase',
        repeated_return_chart=dict(version=VERSION,normal_axis=axis,inward_sign=direction,
            origin=str(origin),depth=str(depth),tangent_width=str(rect[3-axis]-rect[1-axis]),
            full_returns=int(count),residual=str(residual),slabs=slabs))
    return chosen, slabs


def _box(rect):
    x0,y0,x1,y1=map(Q,rect)
    return [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]


def _sectors(allocation,n):
    if allocation.get('front_mode') == MODE:
        for slab in allocation['repeated_return_chart']['slabs']:
            forms=[tuple(map(Q,f)) for f in slab['forms']]
            for f in forms:
                poly=_box(slab['rectangle'])
                for g in forms:
                    poly=old._clip(poly,f[0]-g[0],f[1]-g[1],g[2]-f[2]) if poly else []
                if old._area(poly):
                    yield slab['index'],f,forms,poly
    else:
        forms=old._forms(allocation,n)
        for rect in allocation['owned_rectangles']:
            for f in forms:
                poly=_box(rect)
                for g in forms:
                    poly=old._clip(poly,f[0]-g[0],f[1]-g[1],g[2]-f[2]) if poly else []
                if old._area(poly):
                    yield None,f,forms,poly


def _structural(allocations,n,joints):
    boundary=[old._segment(p,q,'boundary') for p,q in
        (((0,0),(n,0)),((n,0),(n,n)),((n,n),(0,n)),((0,n),(0,0)))]
    hinges=[s for rows in joints.values() for s in rows]
    ridges=set(); ancestry=[]
    for a in allocations:
        for slab,f,forms,poly in _sectors(a,n):
            for p,q in zip(poly,poly[1:]+poly[:1]):
                if p==q:continue
                mid=tuple((p[i]+q[i])/2 for i in (0,1))
                ties=[g for g in forms if g!=f and old._value(g,mid)==old._value(f,mid)]
                if ties:
                    s=old._segment(p,q,'ridge');ridges.add(s)
                    ancestry.append(dict(**old._js(s),owner=a['branch'],slab=slab,
                        causes=[dict(kind='minimum_front_switch',fronts=[list(map(str,f)),list(map(str,g))]) for g in ties]))
        if a.get('front_mode')==MODE:
            c=a['repeated_return_chart'];axis=c['normal_axis'];rect=list(map(Q,a['outer_rect']))
            for slab in c['slabs'][:-1]:
                value=Q(c['origin'])+c['inward_sign']*Q(slab['high'])
                p=[rect[0],rect[1]];q=[rect[2],rect[3]];p[axis]=q[axis]=value
                s=old._segment(p,q,'ridge');ridges.add(s)
                ancestry.append(dict(**old._js(s),owner=a['branch'],slab=slab['index'],
                                     causes=[dict(kind='internal_zero',u=slab['high'])]))
    merged=old._merge_ridges(ridges,hinges)
    require(all(c.denominator==1 for s in merged for p in (s.p1,s.p2) for c in p),
            'nonintegral bounded minimum-front event')
    return tuple(sorted(boundary+hinges+merged,key=lambda s:(s.p1,s.p2,s.role))),ancestry


def _controlling(poly,allocation,n):
    center=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
    if allocation.get('front_mode')!=MODE:
        forms=old._forms(allocation,n);slab=None
    else:
        c=allocation['repeated_return_chart'];u=c['inward_sign']*(center[c['normal_axis']]-Q(c['origin']))
        candidates=[s for s in c['slabs'] if Q(s['low'])<u<Q(s['high'])]
        require(len(candidates)==1,'positive-area region crosses or lies on a bounded-domain seam')
        domain=candidates[0];slab=domain['index'];forms=[tuple(map(Q,f)) for f in domain['forms']]
        axis=c['normal_axis']
        require(all(Q(domain['rectangle'][axis])<=p[axis]<=Q(domain['rectangle'][axis+2]) for p in poly),
                'positive-area region crosses a bounded-domain seam')
    minimum=min(old._value(f,center) for f in forms)
    selected=[f for f in forms if old._value(f,center)==minimum]
    require(len(selected)==1,'positive-area region has ambiguous controlling map')
    f=selected[0]
    require(all(old._value(f,p)<=old._value(g,p) for p in poly for g in forms),
            'region crosses an active controlling-front switch')
    return f,slab


def _map(poly,allocation,n,levels):
    if allocation.get('front_mode')!=MODE:
        return old._map_face(poly,allocation,n,levels,allow_unit_grid_allocation=True,allow_clipped_return_fronts=True)
    f,slab=_controlling(poly,allocation,n);transverse=1 if f[0] else 0
    middle=sum(p[transverse] for p in poly)/len(poly);band=middle.numerator//middle.denominator
    require(all(Q(band)<=p[transverse]<=Q(band+1) for p in poly),'face crosses an inherited tau bend')
    level=Q(levels[allocation['parent_joint']]);phase=int(f[2]+level)%2
    slope=1 if (band+phase)%2==0 else -1
    matrix=[[int(f[0]),int(f[1])],[0,0]];matrix[1][transverse]=slope
    return dict(branch=allocation['branch'],matrix=matrix,
        translation=[str(level+f[2]),str(-band if slope==1 else band+1)],
        transverse_phase_mod2=phase,transverse_phase_source='front_constant_plus_original_joint_level',
        chart_version=VERSION,slab=slab)


def _construction(packing,ancestry):
    """Derive each sector axis from its real controlling global front."""
    n=packing.grid_size;allocations=packing.recovery['internal_edge_allocations']
    structural=_planarize(packing.segments);polygons,half_faces,_=_arrangement(structural,n)
    regions=[];axes=[];owners=[];pleats=[];pleat_ancestry=[]
    for fid,poly in enumerate(polygons):
        center=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
        allocation=old._allocation_at(allocations,center);f,slab=_controlling(poly,allocation,n)
        axis='horizontal' if f[0] else 'vertical';axes.append(axis);owners.append(allocation['branch'])
        regions.append(Region(fid,poly,axis,'PROXY_chart_derived_controlling_front_axis'))
        transverse=1 if f[0] else 0
        for k in range(1,n):
            line=Segment((Q(0),Q(k)),(Q(n),Q(k)),'pleat') if transverse==1 else Segment((Q(k),Q(0)),(Q(k),Q(n)),'pleat')
            hits=set()
            for p,q in zip(poly,poly[1:]+poly[:1]):
                hits.update(_intersections(line,Segment(p,q,'ridge')))
            if len(hits)<2:continue
            p,q=min(hits),max(hits);middle=tuple((p[i]+q[i])/2 for i in (0,1))
            if any(old._on(middle,Segment(a,b,'ridge')) for a,b in zip(poly,poly[1:]+poly[:1])):
                continue
            if not _inside(middle,poly):continue
            s=old._segment(p,q,'pleat');pleats.append(s)
            pleat_ancestry.append(dict(**old._js(s),owner=allocation['branch'],slab=slab,
                causes=[dict(kind='tau_bend',tangent_coordinate=str(k),front=list(map(str,f)))]))
    for s in structural:
        fids=[half_faces[h] for h in ((s.p1,s.p2),(s.p2,s.p1)) if h in half_faces]
        if s.role=='ridge' and len(fids)==2:
            dx=s.p2[0]-s.p1[0];dy=s.p2[1]-s.p1[1]
            require((axes[fids[0]]!=axes[fids[1]]) if dx and dy else (axes[fids[0]]==axes[fids[1]]),
                    'bounded-sector ridge axis transport disagrees')
        if s.role in ('hinge','boundary'):
            for fid in fids:
                # True roots always control in a positive-area neighboring sector.
                # B may be tangent-controlled; only an actual controlling B front seeds.
                if s.role=='hinge':
                    require(axes[fid]==('vertical' if s.p1[1]==s.p2[1] else 'horizontal'),
                            'controlling-front axis disagrees with original real root')
    require(len(pleats)==len(set(pleats)),'duplicate positive-length tau interval')
    require(all(c.denominator==1 for s in structural+tuple(pleats) for p in (s.p1,s.p2) for c in p),
            'nonintegral chart or tau event')
    # Regional faces use planar atoms above, but source serialization keeps the
    # complete canonical intervals. In particular a zero crossing may not split
    # a true original hinge into independent construction sources/menus.
    built=Construction(packing.segments,tuple(pleats),tuple(regions),dict(
        interpretation='PROXY bounded chart-derived controlling-front axes; explicit extension',
        grid_size=n,recovery=packing.recovery,region_count=len(regions),
        axis_counts=dict(Counter(axes)),no_axis_face_ids=[],mixed_hinge_face_ids=[],
        assignment_or_motion_claim=False,chart_version=VERSION))
    old_seeds=[]
    for allocation in allocations:
        mode=allocation.get('front_mode')
        if mode in ('PAIRED_ONE_B','CLIPPED_ONE_B_RETURN'):
            row=allocation['active_boundary_axis_seed'] if mode=='CLIPPED_ONE_B_RETURN' else allocation['selected_boundary_front']
            old_seeds.append(dict(p1=row['p1'],p2=row['p2'],
                provenance='explicit_actual_B_construction_front; not a real joint'))
    if old_seeds:built.diagnostics['boundary_axis_seeds']=old_seeds
    # Preserve every canonical source interval and all overlapping derivations.
    ledger=[]
    for prefix,segments in (('S',packing.segments),('P',built.pleats)):
        for sid,s in enumerate(segments):
            causes=[]
            for row in ancestry+pleat_ancestry:
                part=Segment(tuple(map(Q,row['p1'])),tuple(map(Q,row['p2'])),row['role'])
                if row['role']==s.role and len(_intersections(s,part))>=2:
                    causes.append(row)
            ledger.append(dict(source_id=f'{prefix}{sid:04d}',**old._js(s),origins=causes,
                               original_joint_only=s.role=='hinge'))
    return built,ledger


def _with_cp(packing,built):
    from .regional_assignment import SourceRecord,_atomize
    sources=tuple(SourceRecord(f'S{i:04d}',s) for i,s in enumerate(packing.segments))+tuple(
        SourceRecord(f'P{i:04d}',s) for i,s in enumerate(built.pleats))
    atoms=_atomize(sources,packing.grid_size);vertices=tuple(sorted({p for a in atoms for p in (a.p1,a.p2)}))
    indices={p:i for i,p in enumerate(vertices)}
    polys,half_faces,_=_arrangement(tuple(Segment(a.p1,a.p2,a.role) for a in atoms),packing.grid_size)
    faces=[list(indices[p] for p in poly) for poly in polys]
    allocations=packing.recovery['internal_edge_allocations'];levels=packing.recovery['joint_levels']
    maps=[]
    for poly in polys:
        center=tuple(sum(p[i] for p in poly)/len(poly) for i in (0,1))
        maps.append(_map(poly,old._allocation_at(allocations,center),packing.grid_size,levels))
    roles=[];joints=[];lookup={a['branch']:{a['start'],a['end']} for a in allocations}
    for atom in atoms:
        incident=[half_faces[h] for h in ((atom.p1,atom.p2),(atom.p2,atom.p1)) if h in half_faces]
        if atom.role=='boundary':roles.append('B')
        else:
            require(len(incident)==2,'nonboundary atom lacks two material faces')
            left,right=(maps[i] for i in incident)
            require(all(old._mapped(left,p)==old._mapped(right,p) for p in (atom.p1,atom.p2)),
                    'complete endpoint occurrences disagree')
            active=left['matrix']!=right['matrix'] or left['translation']!=right['translation']
            require(active or atom.role=='hinge','mandatory ridge/pleat is inactive')
            roles.append('U' if active else 'F')
        owners={maps[i]['branch'] for i in incident}
        joints.append(sorted(set.intersection(*(lookup[o] for o in owners))) if len(owners)==2 else [])
    cp=dict(vertices_exact=[old._point(p) for p in vertices],faces_vertices=faces,face_maps=maps,
        edges_vertices=[[indices[a.p1],indices[a.p2]] for a in atoms],edges_roles=roles,
        edges_source_roles=[a.role for a in atoms],edges_source_joints=joints,
        edges_source_ids=[[a.source_id] for a in atoms],chart_version=VERSION,
        source_menu_compatibility=dict(status='PENDING_INDEPENDENT_CHECK',assignment_search=False),
        allow_joint_strip_rule=True,physical_validity='UNKNOWN',mv_assignment=None)
    return replace(built,diagnostics=dict(built.diagnostics,map_derived_cp=cp))

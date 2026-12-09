"""Opt-in PROXY recursive contour-collar packing of any finite metric tree.

Source-inspired allocation, not the COrigami or TreeMaker algorithm. Arbitrary
arity, unary vertices and original-edge cuts share one rectangle recurrence.
No pose, target labels, source CP, fold assignments or physical claim are used.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cached_property
import math
from typing import Any

from .metric_rectangular_packing import GRID_CAP, MetricPackingError, MetricRectangularPacking, _grid_length
from .regional_pleats import Construction, Packing, Region, Segment, RegionalPleatError, construct_regional_pleats

METHOD = 'PROXY general recursive contour-collar stacking v1'
FAMILY = 'general_recursive_contour_collar_v1'
PAIRED_FAMILY = 'general_recursive_paired_fronts_v1'


@dataclass(frozen=True)
class Branch:
    edge: dict[str, Any]
    length: int
    child: Node | None

    @cached_property
    def width(self):
        return self.length + (self.child.width if self.child else 0)

    @cached_property
    def signature(self):
        return (self.length, self.child.signature if self.child else ())

    @property
    def canonical(self):
        return (self.signature, self.edge['name'])


@dataclass(frozen=True)
class Node:
    joint: str
    children: tuple[Branch, ...]

    @cached_property
    def width(self):
        return max(b.width for b in self.children)

    @cached_property
    def signature(self):
        return tuple(sorted(b.signature for b in self.children))

    def bands(self, bottom, top):
        ordered = sorted(self.children, key=lambda b: b.canonical)
        if len(ordered) > 1:
            widest = sorted(ordered, key=lambda b: (-b.width, b.child is None, b.signature, b.edge['name']))
            lower = widest[0] if not bottom else None
            upper = next((b for b in widest if b is not lower), None) if not top else None
            ordered = ([lower] if lower else []) + [b for b in ordered if b is not lower and b is not upper] + ([upper] if upper else [])
        result = []
        for i, branch in enumerate(ordered):
            b, t = bottom if i == 0 else True, top if i == len(ordered)-1 else True
            height = (int(b)+int(t))*branch.length + (branch.child.height(b,t) if branch.child else 0)
            result.append((branch,b,t,height))
        return result

    def height(self, bottom, top):
        return sum(row[3] for row in self.bands(bottom,top))


def _parse(tree):
    if not isinstance(tree,dict) or not isinstance(tree.get('children'),list) or not tree['children']:
        raise MetricPackingError('tree must contain a nonempty flat edge list')
    edges, adjacency, names = [], {}, set()
    for raw in tree['children']:
        if not isinstance(raw,dict) or raw.get('children'):
            raise MetricPackingError('requires flat semantic edges')
        if any(not isinstance(raw.get(k),str) or not raw[k] for k in ('name','start','end')):
            raise MetricPackingError('edge identifiers must be nonempty strings')
        if raw['name'] in names or raw['start']==raw['end']:
            raise MetricPackingError('duplicate edge identifier or self edge')
        if 'shaping_flap' in raw and type(raw['shaping_flap']) is not bool:
            raise MetricPackingError('shaping_flap must be boolean')
        if 'width' in raw:
            width = raw['width']
            if (type(width) not in (int, float) or width <= 0 or
                    (type(width) is float and not math.isfinite(width))):
                raise MetricPackingError('width must be a finite positive scalar')
        names.add(raw['name'])
        edge={k:raw[k] for k in ('name','start','end','length')}
        edge['grid_length']=_grid_length(edge['length']); edges.append(edge)
        for v in (edge['start'],edge['end']): adjacency.setdefault(v,[]).append(edge)
    if len(adjacency)!=len(edges)+1 or tree.get('root') not in adjacency:
        raise MetricPackingError('input must preserve its root and be an acyclic connected tree')
    def other(edge,node): return edge['end'] if edge['start']==node else edge['start']
    seen,todo=set(),[tree['root']]
    while todo:
        v=todo.pop()
        if v not in seen:
            seen.add(v); todo.extend(other(e,v) for e in adjacency[v])
    if seen!=set(adjacency): raise MetricPackingError('tree is disconnected')
    if any(raw.get('shaping_flap') is True and
           all(len(adjacency[raw[endpoint]]) != 1 for endpoint in ('start','end'))
           for raw in tree['children']):
        raise MetricPackingError('shaping_flap requires a terminal edge')
    return edges,adjacency,other


def _restricted_compatibility(edges, adjacency):
    """The actual legacy domain, independent of target names or root depth."""
    joints = {v for v, es in adjacency.items() if len(es) == 4}
    return (len(edges) == 7 and len(adjacency) == 8 and len(joints) == 2
            and all(len(es) in (1, 4) for es in adjacency.values())
            and sum({e['start'], e['end']} == joints for e in edges) == 1)


def _minimum_tie_segments(width, height, bottom, top, *, include_free_front=True):
    """Exact finite affine-front ties, clipped by every minimum inequality."""
    forms = ([(F(1),F(0),F(0))] if include_free_front else []) + [(F(-1),F(0),F(width))]
    if bottom: forms.append((F(0),F(1),F(0)))
    if top: forms.append((F(0),F(-1),F(height)))
    constraints = [(F(-1),F(0),F(0)), (F(1),F(0),F(width)),
                   (F(0),F(-1),F(0)), (F(0),F(1),F(height))]
    output = set()
    for i, left in enumerate(forms):
        for right in forms[i+1:]:
            a,b,c = left[0]-right[0],left[1]-right[1],right[2]-left[2]
            origin = (c/a,F(0)) if a else (F(0),c/b)
            direction = (-b,a)
            low = high = None
            inequalities = constraints + [(left[0]-f[0],left[1]-f[1],f[2]-left[2]) for f in forms]
            possible = True
            for u,v,rhs in inequalities:
                coefficient = u*direction[0]+v*direction[1]
                remainder = rhs-u*origin[0]-v*origin[1]
                if not coefficient:
                    if remainder < 0: possible=False; break
                elif coefficient > 0:
                    value=remainder/coefficient; high=value if high is None else min(high,value)
                else:
                    value=remainder/coefficient; low=value if low is None else max(low,value)
            if possible and low is not None and high is not None and low < high:
                ends=tuple(sorted((tuple(origin[k]+t*direction[k] for k in (0,1)) for t in (low,high))))
                if any(z.denominator != 1 for point in ends for z in point):
                    raise MetricPackingError('paired minimum-tie event is off the integer grid')
                midpoint=tuple((u+v)/2 for u,v in zip(*ends))
                depths=[f[0]*midpoint[0]+f[1]*midpoint[1]+f[2] for f in forms]
                provenance=tuple(j for j,d in enumerate(depths) if d==min(depths))
                output.add((ends,provenance))
    return tuple(sorted(output))


def build_general_metric_rectangular_packing(tree: dict[str,Any], *,
                                             allow_paired_terminal_fronts=False) -> MetricRectangularPacking:
    if type(allow_paired_terminal_fronts) is not bool:
        raise MetricPackingError('allow_paired_terminal_fronts must be boolean')
    edges,adjacency,other=_parse(tree)
    paired = allow_paired_terminal_fronts and not _restricted_compatibility(edges, adjacency)
    def prepare(v,incoming):
        children=[]
        for edge in adjacency[v]:
            if edge is incoming: continue
            endpoint=other(edge,v)
            child=prepare(endpoint,edge) if len(adjacency[endpoint])>1 else None
            children.append(Branch(edge,edge['grid_length'],child))
        return Node(v,tuple(children)) if children else None
    choices=[]
    for edge in edges:
        roots=[prepare(v,edge) for v in (edge['start'],edge['end'])]
        # Canonical side orientation uses structure first, stable node IDs last.
        sides=sorted(zip((edge['start'],edge['end']),roots),key=lambda r:(r[1].signature if r[1] else (),r[0]))
        widths=[node.width if node else 0 for _,node in sides]
        heights=[node.height(False,False) if node else 0 for _,node in sides]
        base=sum(widths)+edge['grid_length']; n=max(1,base,*heights)
        choices.append(((n,tuple(node.signature if node else () for _,node in sides),edge['name']),edge,sides,widths,heights,base))
    _,cut,sides,widths,heights,base=min(choices,key=lambda c:c[0])
    # These Node objects retain OLD width costs and Node.bands ordering.
    frozen_cut = cut['name']
    width_cache = {}
    def branch_width(branch):
        return branch.length + node_width(branch.child) if branch.child else (2 if paired else 1)*branch.length
    def node_width(node):
        if id(node) not in width_cache:
            width_cache[id(node)] = max(branch_width(b) for b in node.children)
        return width_cache[id(node)]
    if paired:
        if any(node is None for _,node in sides):
            raise MetricPackingError('paired family requires the unchanged selected cut to have two internal roots')
        widths=[node_width(node) for _,node in sides]
        base=sum(widths)+cut['grid_length']
    n=max(1,base,*heights)
    if n>GRID_CAP: raise MetricPackingError(f'grid {n} exceeds frozen cap {GRID_CAP}')
    expanded=None
    if n>base:
        expanded=heights.index(n); widths[expanded]+=n-base
    segments=set(); components={}; allocations=[]
    def record(p,q,role):
        a,b=sorted((tuple(map(F,p)),tuple(map(F,q)))); return Segment(a,b,role)
    def add(p,q,role):
        if p!=q: segments.add(record(p,q,role))
    def js(s): return {'p1':[str(z) for z in s.p1],'p2':[str(z) for z in s.p2],'role':s.role}
    def point(side,x,y): return (x if side==0 else n-x,y)
    def polygon(side,points): return [[str(z) for z in point(side,x,y)] for x,y in points]
    def rectangle(side,x0,y0,x1,y1):
        lo,hi=sorted((point(side,x0,y0)[0],point(side,x1,y1)[0]))
        return [[str(x),str(y)] for x,y in ((lo,y0),(hi,y0),(hi,y1),(lo,y1))]
    def contour(side,width,y0,y1,bottom,top):
        lines=[record(point(side,width,y0),point(side,width,y1),'hinge')]
        for flag,y in ((bottom,y0),(top,y1)):
            if flag: lines.append(record(point(side,0,y),point(side,width,y),'hinge'))
        return lines
    def ridge(side,p,q): add(point(side,*p),point(side,*q),'ridge')
    def terminal_ridges(side,width,y0,y1,bottom,top):
        height=y1-y0
        if paired:
            records=[]
            for (p,q),fronts in _minimum_tie_segments(width,height,bottom,top):
                ridge(side,(p[0],p[1]+y0),(q[0],q[1]+y0))
                records.append({'p1':list(map(str,point(side,p[0],p[1]+y0))),
                                'p2':list(map(str,point(side,q[0],q[1]+y0))),
                                'minimum_front_ids':list(fronts)})
            return records
        if bottom and top:
            if height<=2*width:
                depth=F(height,2); center=(width-depth,y0+depth)
                ridge(side,(width,y0),center); ridge(side,(width,y1),center); ridge(side,(0,center[1]),center)
            else:
                ridge(side,(width,y0),(0,y0+width)); ridge(side,(width,y1),(0,y1-width))
        elif bottom:
            extent=min(width,height); ridge(side,(width,y0),(width-extent,y0+extent))
        elif top:
            extent=min(width,height); ridge(side,(width,y1),(width-extent,y1-extent))
        # Zero horizontal joint sides: width fixes the reach; no diagonal.
    def emit(node,side,width,y0,y1,bottom,top):
        bands=node.bands(bottom,top); surplus=y1-y0-sum(row[3] for row in bands)
        if width<node_width(node) or surplus<0 or (surplus and width!=node_width(node)):
            raise MetricPackingError('recursive rectangle cannot preserve requested extents')
        sink=next((b for b,_,_,_ in bands if branch_width(b)==node_width(node)),None) if surplus else None
        own=set(contour(side,width,y0,y1,bottom,top)); cursor=y0
        for index,(branch,b,t,minimum) in enumerate(bands):
            upper=cursor+minimum+(surplus if branch is sink else 0)
            if upper<=cursor: raise MetricPackingError('nonpositive allocated material band')
            if index<len(bands)-1: own.add(record(point(side,0,upper),point(side,width,upper),'hinge'))
            roots=contour(side,width,cursor,upper,b,t); edge=branch.edge
            allocation={'branch':edge['name'],'kind':'flap' if branch.child is None else 'river',
                'start':edge['start'],'end':edge['end'],'requested_length':edge['length'],'grid_length':branch.length,
                'joint':node.joint if branch.child is None else None}
            if branch.child is None:
                poly=rectangle(side,0,cursor,width,upper)
                allocation.update(polygon=poly,owned_rectangles=[poly],root_hinges=[js(s) for s in roots])
                if paired:
                    m=int(b)+int(t); k=branch.length; h=upper-cursor
                    if width%2 or width<2*k or (m and (h<m*k or (width!=2*k and h!=m*k))) or (not m and width!=2*k):
                        raise MetricPackingError('paired terminal violates even-width or exact depth domain')
                    allocation.update(front_mode='paired_lateral', horizontal_fronts={'bottom':b,'top':t},
                        midpoint_seam=js(record(point(side,F(width,2),cursor),point(side,F(width,2),upper),'support')))
                ridge_records=terminal_ridges(side,width,cursor,upper,b,t)
                if paired:
                    allocation['minimum_tie_ridges']=ridge_records
                    events={}
                    for row in ridge_records:
                        for keyname in ('p1','p2'):
                            p=tuple(map(F,row[keyname])); local_x=p[0] if side==0 else n-p[0]
                            ds=[local_x,width-local_x]
                            if b: ds.append(p[1]-cursor)
                            if t: ds.append(upper-p[1])
                            events[p]=[i for i,d in enumerate(ds) if d==min(ds)]
                    allocation['minimum_front_events']=[{'point':list(map(str,p)),'minimum_front_ids':ids} for p,ids in sorted(events.items())]
            else:
                k=branch.length; inner_width=width-k
                lower_inner,upper_inner=cursor+int(b)*k,upper-int(t)*k
                child_roots=contour(side,inner_width,lower_inner,upper_inner,b,t)
                rects=[rectangle(side,inner_width,cursor,width,upper)]
                if b:
                    rects.append(rectangle(side,0,cursor,inner_width,lower_inner)); ridge(side,(width,cursor),(inner_width,lower_inner))
                if t:
                    rects.append(rectangle(side,0,upper_inner,inner_width,upper)); ridge(side,(width,upper),(inner_width,upper_inner))
                if b and t:
                    outline=[(0,cursor),(width,cursor),(width,upper),(0,upper),(0,upper_inner),(inner_width,upper_inner),(inner_width,lower_inner),(0,lower_inner)]
                elif b:
                    outline=[(0,cursor),(width,cursor),(width,upper),(inner_width,upper),(inner_width,lower_inner),(0,lower_inner)]
                elif t:
                    outline=[(inner_width,cursor),(width,cursor),(width,upper),(0,upper),(0,upper_inner),(inner_width,upper_inner)]
                else: outline=[(inner_width,cursor),(width,cursor),(width,upper),(inner_width,upper)]
                allocation.update(polygon=polygon(side,outline),owned_rectangles=rects,
                    endpoint_joints=[node.joint,branch.child.joint],root_hinges=[js(s) for s in roots+child_roots],
                    endpoint_hinges={node.joint:[js(s) for s in roots],branch.child.joint:[js(s) for s in child_roots]})
                emit(branch.child,side,inner_width,lower_inner,upper_inner,b,t)
            allocations.append(allocation); cursor=upper
        components[node.joint]=own; segments.update(own)
    for p,q in (((0,0),(n,0)),((n,0),(n,n)),((n,n),(0,n)),((0,n),(0,0))): add(p,q,'boundary')
    for side,(_,node) in enumerate(sides):
        if node: emit(node,side,widths[side],0,n,False,False)
    poly=rectangle(0,widths[0],0,n-widths[1],n)
    roots={v:contour(side,widths[side],0,n,False,False) for side,(v,node) in enumerate(sides) if node}
    kind='river' if len(roots)==2 else 'flap' if roots else 'single_edge'
    allocation={'branch':cut['name'],'kind':kind,'start':cut['start'],'end':cut['end'],
        'requested_length':cut['length'],'grid_length':cut['grid_length'],'polygon':poly,'owned_rectangles':[poly],
        'joint':next(iter(roots)) if kind=='flap' else None,'root_hinges':[js(s) for group in roots.values() for s in group]}
    if kind=='river': allocation.update(endpoint_joints=list(roots),endpoint_hinges={j:[js(s) for s in group] for j,group in roots.items()})
    if kind=='single_edge': allocation['axial_endpoint_boundaries']=[{'p1':['0','0'],'p2':['0',str(n)],'role':'boundary'},{'p1':[str(n),'0'],'p2':[str(n),str(n)],'role':'boundary'}]
    allocations.append(allocation)
    key=lambda s:(s.p1,s.p2,s.role)
    recovery={'method':METHOD,'construction_family':PAIRED_FAMILY if paired else FAMILY,'input':'own semantic tree only','semantic_units_per_grid':'1/5',
        'original_material_square':[0,0,n,n],'physical_acceptance_claim':False,'construction_cut':cut['name'],
        'cut_candidates_measured':len(edges),'base_grid_size':base,'minimum_side_heights':heights,
        'allocated_side_widths':widths,'expanded_side':expanded,'single_edge_base_case':kind=='single_edge',
        'ordering':'widest free corner(s), equal width internal first; remaining canonical recursive signature then stable ID',
        'surplus_rule':'first ordered branch attaining intrinsic width; width surplus to first maximum-height side',
        'river_rule':'offset collars; no midpoint ridge'}
    if paired:
        recovery.update(method='PROXY paired-lateral-front recursive contour collars v1',
            original_cut_frozen=frozen_cut, original_order_costs_retained=True,
            terminal_front_rule='min(x,W-x,y when bottom,H-y when top)',
            source_midpoint_seams=[a['midpoint_seam'] for a in allocations if a['kind']=='flap'],
            terminal_front_regions=[a for a in allocations if a['kind']=='flap'])
    packing=Packing(tuple(sorted(segments,key=key)),n,recovery)
    return MetricRectangularPacking(packing,tuple(sorted(allocations,key=lambda a:a['branch'])),{j:tuple(sorted(v,key=key)) for j,v in sorted(components.items())})


def construct_general_regional_pleats(packing: Packing) -> Construction:
    """Ordinary axis inference except for the explicitly disclosed one-edge base."""
    if packing.recovery.get('construction_family') in (PAIRED_FAMILY,'general_recursive_corner_profiles_v1','general_recursive_mixed_boundary_fronts_v1'):
        raise RegionalPleatError('input', 'historical paired-front CP admission is not restored')
    if packing.recovery.get('construction_family') == 'general_recursive_internal_edge_rectangles_v1':
        from .internal_edge_allocation import construct_internal_edge_pleats
        return construct_internal_edge_pleats(packing)
    if not packing.recovery.get('single_edge_base_case'):
        built=construct_regional_pleats(packing)
        if built.diagnostics['no_axis_face_ids'] or built.diagnostics['mixed_hinge_face_ids']:
            raise RegionalPleatError('axes','general packing has unresolved or mixed region axes')
        return built
    if packing.recovery.get('construction_family')!=FAMILY or any(s.role!='boundary' for s in packing.segments):
        raise RegionalPleatError('base_case','invalid single-edge explicit axis input')
    n=F(packing.grid_size)
    pleats=tuple(Segment((F(0),F(k)),(n,F(k)),'pleat') for k in range(1,packing.grid_size))
    region=Region(0,((F(0),F(0)),(n,F(0)),(n,n),(F(0),n)),'horizontal','explicit_single_edge_base_case')
    return Construction(packing.segments,pleats,(region,),{'interpretation':'explicit deterministic single-edge horizontal accordion base case; no inferred hinge seed',
        'grid_size':packing.grid_size,'recovery':packing.recovery,'region_count':1,'axis_counts':{'horizontal':1},
        'pleat_segment_count':len(pleats),'no_axis_face_ids':[],'mixed_hinge_face_ids':[],
        'structural_counts':{'boundary':len(packing.segments)},'assignment_or_motion_claim':False})

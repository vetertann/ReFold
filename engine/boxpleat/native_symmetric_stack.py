"""Compact mirrored stack proposals for a nonbranched fixed metric axis.

Rooted side subtrees are paired by exact lengths/incidence, then constructed
and mirrored together. Axis edges occur once; paired branches use one half of
the square each. This is geometric packing symmetry, independent of a target
pose. It neither rewrites that pose nor discards the mirrored original owners.
"""
from .general_metric_rectangular_packing import _parse
from .native_stack_placement import _cells
from .native_owner_regions import owner_record
from .native_cell_river import build_cell_river
from .native_terminal_charts import terminal_chart_choice
from . import internal_edge_allocation as geometry
from .metric_rectangular_packing import MetricPackingError


def _axis_choices(edges,adjacency,other,spend,cursor,widths=None):
    signatures={}
    from .native_auxiliary_strips import level_shift_eligible
    def signature(e,j):
        spend();key=e['name'],j
        if key not in signatures:
            v=other(e,j)
            signatures[key]=(e['grid_length'],
                bool(widths and level_shift_eligible(dict(source_width=widths.get(e['name'],1)))),
                tuple(sorted(signature(c,v) for c in adjacency[v] if c!=e)))
        return signatures[key]
    def path(a,b,previous=None):
        spend()
        if a==b:return [],[a]
        for e in adjacency[a]:
            if e['name']==previous:continue
            tail=path(other(e,a),b,e['name'])
            if tail is not None:return [e]+tail[0],[a]+tail[1]
        return None
    vertices=sorted(adjacency)
    start_i=cursor.get('axis_start',0);start_j=cursor.get('axis_end',start_i+1)
    for i in range(start_i,len(vertices)):
        a=vertices[i]
        for j in range(start_j if i==start_i else i+1,len(vertices)):
            b=vertices[j]
            next_cursor=(dict(axis_start=i,axis_end=j+1) if j+1<len(vertices) else dict(axis_start=i+1,axis_end=i+2))
            spend();axis,joints=path(a,b);names={e['name'] for e in axis};pairs=[]
            for joint in joints:
                groups={}
                for e in adjacency[joint]:
                    if e['name'] not in names:groups.setdefault(signature(e,joint),[]).append(e)
                if any(len(group)%2 for group in groups.values()):break
                local=[]
                for sig,group in sorted(groups.items()):
                    ordered=sorted(group,key=lambda e:e['name'])
                    local += list(zip(ordered[::2],ordered[1::2]))
                pairs.append(local)
            else:
                if any(pairs) or len(axis)==len(edges):yield axis,joints,pairs,signature,next_cursor


def _build(tree,n,axis,joints,pairs,signature,adjacency,other,spend,*,level_shifters=False):
    events=[]
    def side(left,right,joint,mirror_joint):
        child=other(left,joint);mirror_child=other(right,mirror_joint)
        terminal=len(adjacency[child])==1
        events.append((left,right,joint,mirror_joint,'terminal' if terminal else 'open'))
        if not terminal:
            aa=sorted((e for e in adjacency[child] if e!=left),key=lambda e:(signature(e,child),e['name']))
            bb=sorted((e for e in adjacency[mirror_child] if e!=right),key=lambda e:(signature(e,mirror_child),e['name']))
            for a,b in zip(aa,bb):side(a,b,child,mirror_child)
            events.append((left,right,joint,mirror_joint,'close'))
    for i,joint in enumerate(joints):
        for a,b in pairs[i]:side(a,b,joint,joint)
        if i<len(axis):
            e=axis[i]
            terminal=any(len(adjacency[v])==1 for v in (e['start'],e['end']))
            parent=other(e,joint) if len(adjacency[joint])==1 else joint
            events.append((e,None,parent,None,'axis_terminal' if terminal else 'axis_river'))
    if not events:return None
    widths={e['name']:e.get('width',1) for e in tree['children']}
    from .native_auxiliary_strips import level_shift_eligible
    def eligible(e):return level_shifters and level_shift_eligible(dict(source_width=widths.get(e['name'],1)))
    def top_at(i,kind,e):return eligible(e) and i>0 and kind in ('open','axis_river','terminal','axis_terminal')
    def bottom_at(i,kind,e):return eligible(e) and i<len(events)-1 and kind in ('close','axis_river','terminal','axis_terminal')
    y=-events[0][0]['grid_length'] if events[0][-1].endswith('terminal') else 0
    starts=y
    for i,(e,_,_,_,kind) in enumerate(events):
        y+=e['grid_length']*(2 if kind.endswith('terminal') else 1)
        y+=2*(int(top_at(i,kind,e))+int(bottom_at(i,kind,e)))
    raw_height=y-events[-1][0]['grid_length'];required=raw_height+(raw_height%2)
    # Retain the extra even-rounding row. Existing original-square return
    # charts fold excess terminal paper back; native signed metrics remain
    # authoritative for its actual requested reach.
    if n!=required:return None
    y=starts;margin=n//2;opened={};owners=[];log=[];sheet=_cells((0,0,n,n))
    def reflected(rect):a,b,c,d=rect;return n-c,b,n-a,d
    def add_band(edge,parent,paths,child,style,sides=()):
        band=build_cell_river(n,edge['grid_length'],paths,spend=spend)
        owned=set().union(*(_cells(r) for r in band['owned_rectangles']))
        actual_child=set(child)
        if style=='axis' and 'bottom' in sides:
            actual_child=child-_cells((0,paths[0][0][1]+edge['grid_length'],n,paths[0][0][1]+edge['grid_length']+2))
        if child and frozenset(child) not in band['banks']:
            raise MetricPackingError('symmetric stack lost original complete child bank')
        xs,ys=zip(*owned)
        row=owner_record(edge,parent,(min(xs),min(ys),max(xs)+1,max(ys)+1),other(edge,parent),json_rectangles=True)
        row.update(owned_rectangles=band['owned_rectangles'],cell_river_paths=band['cell_river_paths'],
            stack_river_geometry=style,
            contour_tracks=band['contour_tracks'],occupied_available_cells=[list(p) for p in sorted(sheet)],
            occupied_child_cells=[list(p) for p in sorted(actual_child)],
            occupied_sibling_cells=[list(p) for p in sorted(sheet-child-owned)])
        if sides:
            from .native_stack_auxiliary import attach_stack_auxiliary
            attach_stack_auxiliary(row,n,list(sides),widths[edge['name']])
            auxiliary=set().union(*(_cells(s['rectangle']) for s in row['auxiliary_strips']))
            row['occupied_available_cells']=[list(p) for p in sorted(sheet-auxiliary)]
            row['occupied_sibling_cells']=[list(p) for p in sorted(sheet-actual_child-owned-auxiliary)]
        owners.append(row)
    for index,(e,mirror,parent,mp,kind) in enumerate(events):
        spend();k=e['grid_length'];log.append(dict(branch=e['name'],mirror=mirror['name'] if mirror else None,event=kind,y=y))
        if kind.endswith('terminal'):
            top=bool(top_at(index,kind,e));bottom=bool(bottom_at(index,kind,e))
            if top:y+=2
            rect=(0 if mirror is None else margin,max(0,y),n,min(n,y+2*k))
            row=terminal_chart_choice(e,parent,rect,n,0,spend)
            if row is None:raise MetricPackingError('symmetric stack original terminal does not fit requested half')
            row['stack_flap_geometry']='axis' if mirror is None else 'right'
            sides=(['top'] if top else [])+(['bottom'] if bottom else [])
            if sides:
                from .native_stack_auxiliary import attach_stack_auxiliary
                attach_stack_auxiliary(row,n,sides,widths[e['name']])
            owners.append(row)
            if mirror is not None:
                row=terminal_chart_choice(mirror,mp,reflected(rect),n,0,spend)
                if row is None:raise MetricPackingError('symmetric stack mirrored terminal does not fit requested half')
                row['stack_flap_geometry']='left'
                if sides:attach_stack_auxiliary(row,n,sides,widths[mirror['name']])
                owners.append(row)
            y+=2*k+(2 if bottom else 0)
        elif kind=='axis_river':
            top=bool(top_at(index,kind,e));bottom=bool(bottom_at(index,kind,e))
            if top:y+=2
            paths=[[[x,y+level] for x in range(n)] for level in range(k)]
            add_band(e,parent,paths,_cells((0,y+k,n,n)),'axis',(['top'] if top else [])+(['bottom'] if bottom else []))
            y+=k+(2 if bottom else 0)
        elif kind=='open':
            top=bool(top_at(index,kind,e))
            if top:y+=2
            opened[e['name']]=(y,margin,top);margin+=k;y+=k
        else:
            a,x,has_top=opened.pop(e['name']);margin-=k;paths=[]
            for level in range(k):
                xx=x+level;top=a+level;bottom=y+k-1-level
                path=[(q,top) for q in range(n-1,xx-1,-1)]
                path += [(xx,q) for q in range(top+1,min(n-1,bottom)+1)]
                if bottom<n:path += [(q,bottom) for q in range(xx+1,n)]
                paths.append([list(p) for p in path])
            child=_cells((x+k,a+k,n,min(n,y)))
            bottom=bool(bottom_at(index,kind,e));sides=(['top'] if has_top else [])+(['bottom'] if bottom else [])
            add_band(e,parent,paths,child,'right',sides)
            add_band(mirror,mp,[[[n-1-xx,yy] for xx,yy in path] for path in paths],
                {(n-1-xx,yy) for xx,yy in child},'left',sides)
            y+=k+(2 if bottom else 0)
    order={}
    for i,(e,m,*_) in enumerate(events):
        order.setdefault(e['name'],i)
        if m is not None:order.setdefault(m['name'],i)
    owners.sort(key=lambda row:order[row['branch']])
    geometry._interfaces(owners,n,require_joint_connected=False)
    root=events[0][2]
    return dict(owners=owners,children=[],root=dict(joint=root,stack_seed=True,stack_attachment_witness_required=True),
        path=[dict(rule='deterministic_stack',mode='symmetric',axis=[e['name'] for e in axis],required_square=n,level_shifters=bool(level_shifters),events=log)])


def next_symmetric_stack_seed(tree,n,cursor=None,*,spend=None,level_shifters=False):
    spend=spend if spend is not None else lambda:None
    edges,adjacency,other=_parse(tree)
    cursor={} if cursor is None else cursor
    if any(type(cursor.get(key,0)) is not int or cursor.get(key,0)<0 for key in ('axis_start','axis_end')):
        raise MetricPackingError('invalid symmetric stack cursor')
    widths={e['name']:e.get('width',1) for e in tree['children']} if level_shifters else None
    for axis,joints,pairs,signature,following in _axis_choices(edges,adjacency,other,spend,cursor,widths):
        try:seed=_build(tree,n,axis,joints,pairs,signature,adjacency,other,spend,level_shifters=level_shifters)
        except MetricPackingError as error:
            if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
            continue
        if seed is not None:return seed,following
    return None

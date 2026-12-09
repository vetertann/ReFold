"""Deterministic string-of-beads proposals in the native owner frontier.

This independently constructed asymmetric domain follows a whole-tree depth
first traversal. Terminal strips occur once and internal branches open/close
nested U ribbons. Its compact height is twice the sum of original grid lengths
minus the first and last traversal-stick lengths. It never changes a requested square.
No upstream module, solved example, fold sign or semantic label is consulted.
"""
from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import MetricPackingError
from .native_owner_regions import owner_record
from .native_cell_river import build_cell_river
from .native_terminal_charts import terminal_chart_choice
from . import internal_edge_allocation as geometry


def _cells(rect):
    a,b,c,d=rect
    return {(x,y) for x in range(a,c) for y in range(b,d)}


def _traversal(edges, adjacency, other, first, last, root, spend):
    """Start at an original branch; visit the chosen final root branch last."""
    events=[]
    def walk(v,previous):
        choices=sorted((e for e in adjacency[v] if e['name']!=previous),
            key=lambda e:(previous==first['name'] and e['name']==last['name'],e['name']))
        for e in choices:
            spend();w=other(e,v)
            terminal=len(adjacency[w])==1
            events.append((e,v,'terminal' if terminal else 'open'))
            if not terminal:
                walk(w,e['name']);events.append((e,v,'close'))
    # The first edge starts from one of its actual incident joints. The
    # original edge and its endpoints are retained; no replacement tree is made.
    endpoint=other(first,root)
    terminal=len(adjacency[endpoint])==1
    events.append((first,root,'terminal' if terminal else 'open'))
    if not terminal:
        walk(endpoint,first['name']);events.append((first,root,'close'))
    walk(root,first['name'])
    return root,events


def _build_seed(edges, adjacency, other, n, first, last, root, spend, *, level_shifters=False, widths=None):
    root,events=_traversal(edges,adjacency,other,first,last,root,spend)
    initial_clip=first['grid_length'] if events[0][-1]=='terminal' else 0
    widths=widths or {}
    from .native_auxiliary_strips import level_shift_eligible
    def eligible(edge):return level_shifters and level_shift_eligible(dict(source_width=widths.get(edge['name'],1)))
    extra=sum(2*(int(kind in ('open','terminal') and i>0)+
        int(kind in ('close','terminal') and i<len(events)-1))
        for i,(e,_,kind) in enumerate(events) if eligible(e))
    required=2*sum(e['grid_length'] for e in edges)-initial_clip-last['grid_length']+extra
    if n!=required:return None
    y=-initial_clip;margin=0;opened={};owners=[];event_log=[]
    all_cells=_cells((0,0,n,n))
    for index,(edge,joint,kind) in enumerate(events):
        spend();k=edge['grid_length']
        event_log.append(dict(branch=edge['name'],event=kind,offset=y,margin=margin))
        if kind=='terminal':
            has_top=bool(eligible(edge) and index>0)
            has_bottom=bool(eligible(edge) and index<len(events)-1)
            if has_top:y+=2
            rect=(margin,max(0,y),n,min(n,y+2*k))
            row=terminal_chart_choice(edge,joint,rect,n,0,spend)
            if row is None:
                raise MetricPackingError('native stacking terminal exceeds the requested square')
            row['stack_flap_geometry']='right'
            sides=(['top'] if has_top else [])+(['bottom'] if has_bottom else [])
            if sides:
                from .native_stack_auxiliary import attach_stack_auxiliary
                attach_stack_auxiliary(row,n,sides,widths[edge['name']])
            owners.append(row);y+=2*k+(2 if has_bottom else 0)
        elif kind=='open':
            top=bool(eligible(edge) and index>0)
            if top:y+=2
            opened[edge['name']]=(y,margin,joint,top);margin+=k;y+=k
        else:
            a,x,parent,has_top=opened.pop(edge['name']);margin-=k
            child_rect=(x+k,a+k,n,min(n,y))
            if x!=margin or child_rect[0]>=n or child_rect[1]>=child_rect[3]:
                raise MetricPackingError('native stacking nested river has no complete child pocket')
            paths=[]
            for level in range(k):
                xx=x+level;top=a+level;bottom=y+k-1-level
                path=[(q,top) for q in range(n-1,xx-1,-1)]
                path += [(xx,q) for q in range(top+1,min(n-1,bottom)+1)]
                if bottom<n:path += [(q,bottom) for q in range(xx+1,n)]
                paths.append([list(p) for p in path])
            band=build_cell_river(n,k,paths,spend=spend)
            child=_cells(child_rect);owned=set().union(*(_cells(r) for r in band['owned_rectangles']))
            if frozenset(child) not in band['banks']:
                raise MetricPackingError('native stacking river lost the complete nested child bank')
            row=owner_record(edge,parent,(x,a,n,min(n,y+k)),other(edge,parent),json_rectangles=True)
            row.update(owned_rectangles=band['owned_rectangles'],cell_river_paths=band['cell_river_paths'],
                contour_tracks=band['contour_tracks'],occupied_available_cells=[list(p) for p in sorted(all_cells)],
                occupied_child_cells=[list(p) for p in sorted(child)],
                occupied_sibling_cells=[list(p) for p in sorted(all_cells-child-owned)],
                stack_child_rect=list(child_rect),stack_river_geometry='right')
            sides=(['top'] if has_top else [])+(['bottom'] if eligible(edge) and index<len(events)-1 else [])
            if sides:
                from .native_stack_auxiliary import attach_stack_auxiliary
                attach_stack_auxiliary(row,n,sides,widths[edge['name']])
                auxiliary=set().union(*(_cells(s['rectangle']) for s in row['auxiliary_strips']))
                row['occupied_available_cells']=[list(p) for p in sorted(all_cells-auxiliary)]
                row['occupied_sibling_cells']=[list(p) for p in sorted(all_cells-child-owned-auxiliary)]
            owners.append(row);y+=k+(2 if 'bottom' in sides else 0)
    if opened or margin or y-last['grid_length']!=n:
        raise MetricPackingError('native stacking did not close the complete original traversal')
    # Check actual whole paper and original-owner incidence before this
    # candidate joins the frontier. Source-disconnected original joints remain
    # pending the mandatory actual folded attachment witness.
    order={e[0]['name']:i for i,e in reversed(list(enumerate(events)))}
    owners.sort(key=lambda row:order[row['branch']])
    geometry._interfaces(owners,n,require_joint_connected=False)
    return dict(owners=owners,children=[],root=dict(joint=root,stack_seed=True,stack_attachment_witness_required=True),
        path=[dict(rule='deterministic_stack',mode='asymmetric',required_square=n,
            first=first['name'],last=last['name'],level_shifters=bool(level_shifters),events=event_log)])


def next_stack_seed(tree,n,cursor=None,*,spend=None):
    """Return one exact-square stack proposal and its endpoint-pair cursor.

    Every incident start and final root branch is considered. The compact
    height follows the source stack formula; child order is deterministic.
    Mirrored linear-axis stacks are proposed first. Retained auxiliary
    variants follow the base choices, on the same originally requested square.
    """
    spend=spend if spend is not None else lambda:None
    cursor={} if cursor is None else cursor
    phase=cursor.get('phase','symmetric')
    if phase not in ('symmetric','asymmetric','symmetric_auxiliary','asymmetric_auxiliary'):
        raise MetricPackingError('invalid native stack cursor phase')
    if phase in ('symmetric','symmetric_auxiliary'):
        from .native_symmetric_stack import next_symmetric_stack_seed
        auxiliary=phase.endswith('_auxiliary')
        symmetric=next_symmetric_stack_seed(tree,n,cursor.get('symmetric_cursor'),spend=spend,level_shifters=auxiliary)
        if symmetric is not None:
            seed,following=symmetric
            return seed,dict(phase=phase,symmetric_cursor=following)
        phase='asymmetric_auxiliary' if auxiliary else 'asymmetric'
        cursor=dict(phase=phase,endpoint_pair=0)
    edges,adjacency,other=_parse(tree)
    index=cursor.get('endpoint_pair',0)
    if type(index) is not int or index<0:raise MetricPackingError('invalid native stack cursor')
    if len(edges)<2:return None
    # Terminal starts retain the first prior deterministic proposal. Internal
    # starts then cover the public stack traversal's initial-river heights.
    starts=sorted(((edge,joint) for edge in edges for joint in (edge['start'],edge['end'])
        if len(adjacency[joint])>1),key=lambda row:(len(adjacency[other(row[0],row[1])])>1,row[0]['name'],row[1]))
    pairs=[(first,last,joint) for first,joint in starts
        for last in sorted(adjacency[joint],key=lambda e:e['name']) if last['name']!=first['name']]
    from .native_auxiliary_strips import level_shift_eligible
    widths={e['name']:e.get('width',1) for e in tree['children']}
    auxiliary=phase.endswith('_auxiliary')
    while index<len(pairs):
        first,last,joint=pairs[index];index+=1;spend()
        try:seed=_build_seed(edges,adjacency,other,n,first,last,joint,spend,level_shifters=auxiliary,widths=widths)
        except MetricPackingError as error:
            if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
            continue
        if seed is not None:return seed,dict(phase=phase,endpoint_pair=index)
    if phase=='asymmetric' and any(level_shift_eligible(dict(source_width=w)) for w in widths.values()):
        return next_stack_seed(tree,n,dict(phase='symmetric_auxiliary'),spend=spend)
    return None

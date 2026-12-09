"""Source-conditioned terminal caps for explicit shaping-flap trees.

Only supplied semantic markers select these alternatives. Every original edge
remains an owner. The root ribbon and residual pocket use the ordinary native
source emitter and admission; this module supplies no folded maps or signs.
"""
from fractions import Fraction as Q
import math

from .general_metric_rectangular_packing import _parse
from .metric_rectangular_packing import MetricPackingError, _grid_length
from .native_owner_regions import owner_record
from .native_orthogonal_river import build_root_band
from .native_river_regions import cells_to_rows


def source_flap_patterns(tree,*,spend=None):
    """Read exact local incidence and supplied markers, without rewriting input."""
    spend=spend if spend is not None else lambda:None
    edges, adjacency, other = _parse(tree)
    raw = {e['name']:e for e in tree['children']}
    for e in raw.values():
        spend()
        if 'shaping_flap' in e and type(e['shaping_flap']) is not bool:
            raise MetricPackingError('shaping_flap must be an explicit boolean')
        if 'width' in e and (type(e['width']) not in (int,float) or
                (type(e['width']) is float and not math.isfinite(e['width'])) or e['width']<=0):
            raise MetricPackingError('source width must be a positive finite design-grid scalar')
        if e.get('shaping_flap') and not any(len(adjacency[j]) == 1 for j in (e['start'],e['end'])):
            raise MetricPackingError('shaping_flap must name original terminal material')
    marked = lambda e: raw[e['name']].get('shaping_flap') is True
    terminal = lambda e:any(len(adjacency[j]) == 1 for j in (e['start'],e['end']))
    river = lambda e:all(len(adjacency[j]) >= 3 for j in (e['start'],e['end']))
    caps = []
    for joint, incident in adjacency.items():
        spend()
        if len(incident) != 3:
            continue
        shapes = [e for e in incident if marked(e)]
        normals = [e for e in incident if not marked(e) and terminal(e)]
        rivers = [e for e in incident if not marked(e) and river(e)]
        if len(shapes) == len(normals) == len(rivers) == 1:
            caps.append(dict(kind='knee',joint=joint,shaping=shapes[0],normal=normals[0],river=rivers[0]))
    tails = []
    used = set()
    for leaf in edges:
        spend()
        if not marked(leaf) or leaf['name'] in used:
            continue
        leaf_joint = next((j for j in (leaf['start'],leaf['end']) if len(adjacency[j]) == 1),None)
        joint = other(leaf,leaf_joint)
        if len(adjacency[joint]) != 2:
            continue
        connector = next(e for e in adjacency[joint] if e['name'] != leaf['name'])
        if marked(connector) or terminal(connector) or river(connector):
            continue
        shapes, rivers, joints = [leaf],[connector],[joint]
        current, joint = connector, other(connector,joint)
        while len(adjacency[joint]) == 3:
            spend()
            rest = [e for e in adjacency[joint] if e['name'] != current['name']]
            ss, rr = [e for e in rest if marked(e)], [e for e in rest if river(e)]
            if len(ss) != 1 or len(rr) != 1 or ss[0]['name'] in used or rr[0]['name'] in used:
                break
            if (ss[0]['grid_length'] != leaf['grid_length'] or
                    Q(str(raw[ss[0]['name']].get('width',1))) != Q(str(raw[leaf['name']].get('width',1)))):
                break
            shapes.append(ss[0]);rivers.append(rr[0]);joints.append(joint)
            current, joint = rr[0],other(rr[0],joint)
        if len(shapes) < 2:
            continue
        # The upstream placement uses one river width throughout. Do not
        # silently apply its later-river width to a different first connector.
        if len({e['grid_length'] for e in rivers}) != 1:
            continue
        requested_width=Q(str(raw[leaf['name']].get('width',1)))
        if requested_width.denominator!=1:
            continue
        width=int(requested_width)
        tails.append(dict(kind='tail',shaping=shapes,rivers=rivers,joints=joints,
                          outer_joint=joint,width=width))
        used.update(e['name'] for e in shapes+rivers)
    return tails, caps


def _transform(p,n,rotation,reflect):
    x,y = p
    if reflect:x=n-x
    for _ in range(rotation):x,y=n-y,x
    return x,y


def _rect_transform(rect,n,rotation,reflect):
    x0,y0,x1,y1=rect
    points=[_transform(p,n,rotation,reflect) for p in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))]
    return [min(p[0] for p in points),min(p[1] for p in points),max(p[0] for p in points),max(p[1] for p in points)]


def _root_row(edge,joint,n,band):
    endpoint=edge['end'] if edge['start']==joint else edge['start']
    row=owner_record(edge,joint,(0,0,n,n),endpoint,json_rectangles=True)
    row.update(kind='spine',owned_rectangles=band['owned_rectangles'],
        river_centerline=band['river_centerline'],root_band_contours=band['root_band_contours'],
        contour_tracks=band['contour_tracks'],orthogonal_track_sources=band['track_sources'],
        orthogonal_ridges=[dict(p1=list(map(str,s.p1)),p2=list(map(str,s.p2)),role=s.role) for s in band['ridges']])
    return row


def _tail_seed(pattern,tree,n,rotation,reflect,spend):
    from .native_cell_river import build_cell_river
    shapes,rivers,joints=pattern['shaping'],pattern['rivers'],pattern['joints']
    length=shapes[0]['grid_length'];k=rivers[0]['grid_length'];width=pattern['width']
    # Source-protected first rectangle has one free side and three real roots.
    # Its exact ordinary chart needs width=2*requested longitudinal reach.
    if width!=2*length or width%2:
        return None
    count=len(shapes);last_width=width+2*(count-1)*k
    x=n//2-last_width//2;height=count*2*length+(count-1)*k
    if x<k or x+last_width+k>n or height+k>=n:
        return None
    paths=[]
    for layer in range(k):
        left,right,top=x-layer-1,x+last_width+layer,height+layer
        path=([(left,y) for y in range(top+1)]+
              [(xx,top) for xx in range(left+1,right+1)]+
              [(right,y) for y in range(top-1,-1,-1)])
        paths.append([_transform(p,n,rotation,reflect) for p in path])
    band=build_cell_river(n,k,paths,spend=spend)
    inner_rect=_rect_transform([x,0,x+last_width,height],n,rotation,reflect)
    x0,y0,x1,y1=inner_rect
    child=frozenset((xx,yy) for xx in range(x0,x1) for yy in range(y0,y1))
    if child not in band['banks'] or len(band['banks'])!=2:
        return None
    residual=next(b for b in band['banks'] if b!=child)
    edge=rivers[-1];outer=pattern['outer_joint']
    root=owner_record(edge,outer,(0,0,n,n),joints[-1],json_rectangles=True)
    root.update(kind='spine',owned_rectangles=band['owned_rectangles'],
        cell_river_paths=band['cell_river_paths'],contour_tracks=band['contour_tracks'],
        occupied_available_cells=cells_to_rows(frozenset((xx,yy) for xx in range(n) for yy in range(n))),
        occupied_child_cells=cells_to_rows(child),occupied_sibling_cells=cells_to_rows(residual))
    owners=[root]
    for index in range(count-1,-1,-1):
        w=width+2*index*k;xx=n//2-w//2;yy=index*(2*length+k)
        rect=_rect_transform([xx,yy,xx+w,yy+2*length],n,rotation,reflect)
        owners.append(owner_record(shapes[index],joints[index],rect,json_rectangles=True))
        if index:
            w=width+2*(index-1)*k;xx=n//2-w//2;h=index*2*length+(index-1)*k
            outer_rect=_rect_transform([xx-k,0,xx+w+k,h+k],n,rotation,reflect)
            inner=_rect_transform([xx,0,xx+w,h],n,rotation,reflect)
            from .native_owner_regions import collar_region
            region=collar_region(tuple(outer_rect),n,k)
            if region is None or list(region[0])!=inner:
                return None
            row=owner_record(rivers[index-1],joints[index],outer_rect,joints[index-1],json_rectangles=True)
            row.update(inner_rect=inner,owned_rectangles=[list(r) for r in region[1]])
            owners.append(row)
    _,adjacency,_=_parse(tree)
    return dict(owners=owners,children=[dict(rule='shape_tile',joint=outer,
        names=sorted(e['name'] for e in adjacency[outer] if e['name']!=edge['name']),
        cells=cells_to_rows(residual),choice=0)],
        root=dict(spine_branch=edge['name'],orthogonal_root=True,
                  shaping_flap_pattern='tail',rotation=rotation,reflection=reflect),
        path=[dict(rule='source_shaping_flap_cap',kind='tail',
                   original_owners=[e['name'] for e in shapes+rivers])])


def next_flap_pattern_seed(tree,n,cursor=None,*,spend=None):
    """Read the next finite descriptor directly, retaining no replayed prefix.

    Eight square isometries cover the corner/orientation configurations. A
    failed source chart is rejected locally and leaves ordinary alternatives.
    Requested dimensions and square size are never adjusted to make one fit.
    """
    spend=spend if spend is not None else lambda:None
    tails,caps=source_flap_patterns(tree,spend=spend)
    _,adjacency,other=_parse(tree)
    index=0 if cursor is None else cursor
    if type(index) is not int or index<0:
        raise MetricPackingError('invalid shaping-flap seed cursor')
    while index<(len(tails)+len(caps))*8:
        group=index//8
        rotation,reflect=divmod(index%8,2)
        index+=1;reflect=bool(reflect);spend()
        if group<len(tails):
            try:seed=_tail_seed(tails[group],tree,n,rotation,reflect,spend)
            except MetricPackingError as error:
                if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
                continue
            if seed is not None:return seed,index
            continue
        pattern=caps[group-len(tails)]
        normal,shape,edge=pattern['normal'],pattern['shaping'],pattern['river']
        a,s,k=normal['grid_length'],shape['grid_length'],edge['grid_length']
        if s>a or a+2*s+k>=n or a+k>=n:
            continue
        width=a+2*s
        path=[(Q(2*width+k,2),0),(Q(2*width+k,2),Q(2*a+k,2)),(0,Q(2*a+k,2))]
        try:band=build_root_band(n,k,[_transform(p,n,rotation,reflect) for p in path],spend=spend)
        except MetricPackingError as error:
            if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':raise
            continue
        base=[(normal,[0,0,a,a]),(shape,[a,0,width,a])]
        rects=[(e,_rect_transform(r,n,rotation,reflect)) for e,r in base]
        footprint=frozenset((x,y) for _,(x0,y0,x1,y1) in rects for x in range(x0,x1) for y in range(y0,y1))
        if footprint not in band['banks']:
            continue
        remaining=next(b for b in band['banks'] if b!=footprint)
        joint=pattern['joint'];outer=other(edge,joint)
        owners=[_root_row(edge,outer,n,band)]+[
            owner_record(e,joint,r,json_rectangles=True) for e,r in rects]
        seed=dict(owners=owners,children=[dict(rule='shape_tile',joint=outer,
            names=sorted(e['name'] for e in adjacency[outer] if e['name']!=edge['name']),
            cells=cells_to_rows(remaining),choice=0)],
            root=dict(spine_branch=edge['name'],orthogonal_root=True,
                      shaping_flap_pattern='knee',rotation=rotation,reflection=reflect),
            path=[dict(rule='source_shaping_flap_cap',kind='knee',joint=joint,
                       original_owners=[e['name'] for e in (normal,shape,edge)])])
        return seed,index
    return None


def iter_source_flap_pattern_seeds(tree,n,*,spend=None):
    cursor=None
    while (result:=next_flap_pattern_seed(tree,n,cursor,spend=spend)) is not None:
        seed,cursor=result
        yield seed

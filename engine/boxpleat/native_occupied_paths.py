"""Native wall-adjacent river walks and finite boundary-ray alternatives.

All coordinates are integer unit cells in the original square. A walk follows
the locally occupied side; at each prefix a free straight ray or a ray turning
away is a separate search choice. Wider candidates repeat the same local rule
beside the preceding layer and reject collisions with all retained paper.
These are allocation candidates, not source or folded-paper certificates.
"""
from .metric_rectangular_packing import MetricPackingError
from hashlib import sha256
import json


DIRECTIONS = ((0,-1),(1,0),(0,1),(-1,0))


def _plus(a,b):
    return a[0]+b[0],a[1]+b[1]


def _turn(direction, side):
    # The grid's y coordinate increases downwards; this is screen-left/right.
    x,y=direction
    return (y,-x) if side=='left' else (-y,x)


def _inside(n,p):
    return 0<=p[0]<n and 0<=p[1]<n


class _WalkDomain:
    def __init__(self,n,occupied,spend,boundaries=False):
        self.n,self.occupied,self.spend,self.boundaries=n,occupied,spend,boundaries

    def blocked(self,p):
        self.spend()
        return p in self.occupied if _inside(self.n,p) else self.boundaries

    def heading(self,start,side):
        for d in DIRECTIONS:
            if self.blocked(_plus(start,_turn(d,side))):
                return d
        return None

    def walk(self,start,side,*,symmetry=False):
        heading=self.heading(start,side)
        if heading is None or self.blocked(start):
            return None
        initial=heading; point=start; path=[]; states=[]; visited=set()
        while _inside(self.n,point) and point not in visited:
            self.spend()
            if symmetry and point[0]>=self.n//2:
                break
            if point in self.occupied:
                return None
            path.append(point);visited.add(point);states.append((point,heading))
            toward=_turn(heading,side);away=(-toward[0],-toward[1])
            # This transition table is local wall following: round a free
            # outside corner, avoid a blocked front, otherwise advance.
            if not self.blocked(_plus(point,toward)):
                heading=toward
            elif self.blocked(_plus(point,heading)):
                if self.blocked(_plus(point,away)):
                    return None
                heading=away
            point=_plus(point,heading)
        return path,states,initial

    def ray(self,prefix,direction,*,start=None):
        path=list(prefix);seen=set(prefix)
        point=_plus(path[-1],direction) if start is None else start
        if not _inside(self.n,point):
            return None
        if path and abs(point[0]-path[-1][0])+abs(point[1]-path[-1][1])!=1:
            return None
        while _inside(self.n,point):
            self.spend()
            if self.blocked(point) or point in seen:
                return None
            path.append(point);seen.add(point);point=_plus(point,direction)
        return tuple(path) if path else None


def _mirror(n,path):
    seen=set(path)
    return path+[(n-1-x,y) for x,y in reversed(path) if (n-1-x,y) not in seen]


def _valid_path(n,path):
    return (bool(path) and len(set(path))==len(path) and
        all(_inside(n,p) for p in path) and
        all(abs(a[0]-b[0])+abs(a[1]-b[1])==1 for a,b in zip(path,path[1:])))


def _signature(value):
    return sha256(json.dumps(value,separators=(',',':')).encode()).hexdigest()


def _hairpin(layers):
    return any((b[0]-a[0],b[1]-a[1])==(c[0]-d[0],c[1]-d[1])
        for path in layers for a,b,c,d in zip(path,path[1:],path[2:],path[3:]))


def _grow(n,width,occupied,start,side,first,spend,initial=None):
    if not _valid_path(n,first) or set(first)&occupied:
        return None
    layers=[list(first)];used=set(occupied)|set(first)
    heading=initial or _WalkDomain(n,occupied,spend).heading(start,side)
    if heading is None:
        return None
    for _ in range(1,width):
        normal=_turn(heading,'right' if side=='left' else 'left')
        start=_plus(start,normal)
        if not _inside(n,start) or start in used:
            return None
        adjacent=_WalkDomain(n,frozenset(layers[-1]),spend).walk(start,side)
        if adjacent is None:
            return None
        path,_,heading=adjacent
        if not _valid_path(n,path) or any(p in used for p in path):
            return None
        # A layer must really touch its predecessor, rather than switching
        # to an unrelated obstacle on the opposite side of the square.
        previous=set(layers[-1])
        if not any(_plus(p,d) in previous for p in path for d in DIRECTIONS):
            return None
        layers.append(path);used.update(path)
    return layers


def iter_occupied_paths(n,width,occupied,start,side='left',*,spend=None,
                        hug_boundaries=False,area_reqs=None,search_occupied=None):
    """Yield deterministic original-square cell-layer search alternatives.

    ``occupied`` is a cell set; ``start`` is a free cell beside it. ``side``
    specifies the occupied side in screen coordinates. No coordinates or
    width are changed. The caller charges every local operation via ``spend``.
    A zero required bank area disables away/corner deviations, retaining the
    wall walk and straight rays. Off-square clipped-paper modes are excluded.
    """
    spend=spend if spend is not None else lambda:None
    occupied=frozenset(tuple(p) for p in occupied);start=tuple(start)
    if (type(n) is not int or n<=0 or type(width) is not int or not 1<=width<=n
            or side not in ('left','right') or len(start)!=2 or
            any(type(v) is not int for p in occupied|{start} for v in p) or
            any(len(p)!=2 or not _inside(n,p) for p in occupied|{start})):
        raise MetricPackingError('occupied river needs an exact square, width and original cells')
    search=frozenset(map(tuple,search_occupied)) if search_occupied is not None else occupied
    if not occupied<=search or any(len(p)!=2 or any(type(v) is not int for v in p)
                                  or not _inside(n,p) for p in search):
        raise MetricPackingError('occupied river search mask must retain all actual occupied paper')
    if not hug_boundaries and area_reqs is None:
        spend()
        if start in occupied:
            return
        state={}
        while True:
            candidate=_next_path(state,n,width,occupied,start,side,spend,search_occupied=search)
            if candidate is None:
                return
            yield dict(candidate,evidence='SEARCH_CANDIDATE_SOURCE_AND_FOLD_NOT_ESTABLISHED')
    domain=_WalkDomain(n,search,spend,boundaries=hug_boundaries)
    spend()
    if start in occupied:
        return
    walk=domain.walk(start,side,symmetry=hug_boundaries)
    seen=set();count=0
    def result(first,variant,initial=None):
        nonlocal count
        spend()
        signature=tuple(first) if first is not None else None
        if not signature or signature in seen:
            return None
        seen.add(signature)
        layers=_grow(n,width,occupied,start,side,signature,spend,initial)
        if layers is None:
            return None
        count+=1
        return dict(layer_paths=layers,variant=variant,hug_side=side,
            start_cell=list(start),hairpin=_hairpin(layers),
            evidence='SEARCH_CANDIDATE_SOURCE_AND_FOLD_NOT_ESTABLISHED')
    if walk is not None:
        path,states,_=walk
        standard=_mirror(n,path) if hug_boundaries else path
        item=result(standard,'standard')
        if item is not None:
            yield item
        permit_turn=area_reqs is None or all(value!=0 for value in area_reqs.values())
        for index,(point,heading) in enumerate(states):
            prefix=path[:index+1]
            toward=_turn(heading,side);away=(-toward[0],-toward[1])
            for variant,direction in ((('turn_away',away),('straight',heading))
                    if permit_turn else (('straight',heading),)):
                item=result(domain.ray(prefix,direction),variant)
                if item is not None:
                    yield item
            # An inside corner can permit the alternative toward-wall exit
            # when the side is free but the front is occupied. The other
            # outside-corner diagonal proposal would skip a cell, so it never
            # enters this cardinal-path grammar.
            if permit_turn and domain.blocked(_plus(point,heading)):
                item=result(domain.ray(prefix,toward),'corner')
                if item is not None:
                    yield item
    if not count:
        for heading in DIRECTIONS:
            item=result(domain.ray([],heading,start=start),'straight',heading)
            if item is not None:
                yield item


def iter_occupied_bank_bands(n,width,available,*,spend=None,terminal=False,
                              on_reject=None):
    """Place a source-admitted walk beside actual prior original-joint paper.

    An internal edge needs a nonempty coherent child bank wholly inside the
    available cells. All other available banks remain original sibling paper;
    prior occupied paper may lie in several distinct complement components.
    A terminal edge has no child bank: in particular same-side/hairpin material
    is retained here rather than discarded merely for leaving one global bank.
    Remaining available cells belong to the original siblings at the same joint.
    Final full-square owner interfaces and folded metrics remain mandatory.
    """
    cursor=None
    while True:
        band,cursor=occupied_bank_band_next(n,width,available,cursor=cursor,
            spend=spend,terminal=terminal,on_reject=on_reject)
        if band is None:
            return
        yield band


def _next_path(state,n,width,occupied,start,side,spend,cooperative=False,search_occupied=None):
    """One lazy raw choice with JSON-only local continuation state."""
    domain=_WalkDomain(n,occupied if search_occupied is None else search_occupied,spend)
    if not state:
        walk=domain.walk(start,side)
        state.update(phase='standard',path=walk[0] if walk else [],
            states=walk[1] if walk else [],prefix=0,ray=0,seen={},count=0,fallback=0)
    def admit(first,variant,initial=None):
        spend()
        if not first:
            return None
        key=_signature(first)
        if key in state['seen']:
            return None
        state['seen'][key]=True
        layers=_grow(n,width,occupied,start,side,first,spend,
            initial or domain.heading(start,side))
        if layers is None:
            return None
        state['count']+=1
        return dict(layer_paths=layers,variant=variant,hairpin=_hairpin(layers),
            hug_side=side,start_cell=list(start))
    while state['phase']!='done':
        phase=state['phase']
        if phase=='standard':
            state['phase']='rays'
            result=admit([tuple(p) for p in state['path']],'standard')
        elif phase=='rays':
            i=state['prefix']
            if i>=len(state['states']):
                state['phase']='fallback' if not state['count'] else 'done'
                continue
            point,heading=map(tuple,state['states'][i])
            toward=_turn(heading,side);away=(-toward[0],-toward[1])
            ray=state['ray'];state['ray']+=1
            if state['ray']==3:
                state['prefix']+=1;state['ray']=0
            if ray==2 and not domain.blocked(_plus(point,heading)):
                continue
            direction=(away,heading,toward)[ray]
            prefix=[tuple(p) for p in state['path'][:i+1]]
            result=admit(domain.ray(prefix,direction),('turn_away','straight','corner')[ray])
        else:
            if state['fallback']==len(DIRECTIONS):
                state['phase']='done';continue
            heading=DIRECTIONS[state['fallback']];state['fallback']+=1
            result=admit(domain.ray([],heading,start=start),'straight',heading)
        if result is not None:
            return result
        if cooperative:
            return None
    return None


def _stored_band(band):
    """Only plain exact JSON goes into an ordinary allocation cursor."""
    result={key:value for key,value in band.items() if key not in ('banks','ridges')}
    result['banks']=[[list(p) for p in sorted(bank)] for bank in band['banks']]
    result['ridges']=[dict(p1=list(map(str,s.p1)),p2=list(map(str,s.p2)),role=s.role)
                      for s in band['ridges']]
    return result


def _reopened_band(raw):
    from fractions import Fraction as Q
    from .regional_pleats import Segment
    return dict(raw,banks=tuple(frozenset(map(tuple,bank)) for bank in raw['banks']),
        ridges=tuple(Segment(tuple(map(Q,s['p1'])),tuple(map(Q,s['p2'])),s['role'])
                     for s in raw['ridges']))


def occupied_bank_band_next(n,width,available,*,cursor=None,spend=None,
                            terminal=False,on_reject=None,cooperative=False,
                            search_occupied=None):
    """Return ``(band_or_none, cursor)`` without revisiting earlier choices.

    The cursor retains its prepared boundary starts, wall-walk states, local
    prefix/ray position, seen signatures and any remaining child-bank choices.
    New walks retain the original corner-endpoint ridge policy first, then the
    policy omitting exact square-corner endpoint ridges when it changes sources.
    Version-one cursors finish their declared old single-parent/first-policy
    domain; version-two cursors bind the expanded domain explicitly.
    Each raw path and source is constructed once during uninterrupted or JSON
    resumed traversal. Pass a private cursor copy until this call succeeds so
    an interrupted current choice remains on the caller's pending frontier.
    With ``cooperative=True``, a rejected local choice can return no band while
    ``cursor['exhausted']`` remains false; retain that cursor for the next turn.
    """
    from .native_cell_river import build_cell_river
    spend=spend if spend is not None else lambda:None
    available=frozenset(tuple(p) for p in available)
    if cursor is None:
        if (type(n) is not int or n<=0 or type(width) is not int or not 1<=width<n
                or any(len(p)!=2 or any(type(v) is not int for v in p)
                       or not _inside(n,p) for p in available)):
            raise MetricPackingError('occupied river needs exact original square cells and width')
        occupied=set();starts=[]
        for y in range(n):
            for x in range(n):
                spend()
                if (x,y) not in available:
                    occupied.add((x,y))
        search=frozenset(map(tuple,search_occupied)) if search_occupied is not None else frozenset(occupied)
        if not occupied<=search or any(len(p)!=2 or any(type(v) is not int for v in p)
                                      or not _inside(n,p) for p in search):
            raise MetricPackingError('occupied river search mask must retain all actual occupied paper')
        for p in sorted(available,key=lambda p:(p[1],p[0])):
            spend()
            if (p[0] in (0,n-1) or p[1] in (0,n-1)) and any(
                    _plus(p,d) in occupied for d in DIRECTIONS):
                starts.append(list(p))
        cursor=dict(schema='p57.occupied_bank_walk_cursor.v2',n=n,width=width,
            terminal=terminal,available=[list(p) for p in sorted(available)],
            occupied=[list(p) for p in sorted(occupied)],starts=starts,
            search_occupied=[list(p) for p in sorted(search)],
            walk=0,raw={},seen={},pending=None,raw_choices=0,source_choices=0,source_attempts=0,
            bank_rule='all_available_global_components_v2',source_policy_sequence=[True,False],
            source_candidate=None,source_policy_duplicates=0)
        cursor['exhausted']=False
    elif (cursor.get('schema') not in ('p57.occupied_bank_walk_cursor.v1','p57.occupied_bank_walk_cursor.v2') or
            cursor.get('n')!=n or cursor.get('width')!=width or
            cursor.get('terminal')!=terminal or
            frozenset(map(tuple,cursor.get('available',[])))!=available):
        raise MetricPackingError('occupied river continuation differs from original mask or edge')
    if cursor['schema']=='p57.occupied_bank_walk_cursor.v1':
        # An old public cursor finishes its declared old local domain. Do not
        # insert new policies among its already-observed pending siblings.
        if 'source_policy_sequence' not in cursor:
            cursor.update(bank_rule='single_parent_component_legacy_v1',
                source_policy_sequence=[True],source_candidate=None,source_policy_duplicates=0)
        expected_rule='single_parent_component_legacy_v1';expected_policies=[True]
    else:
        expected_rule='all_available_global_components_v2';expected_policies=[True,False]
    if (cursor.get('bank_rule')!=expected_rule or cursor.get('source_policy_sequence')!=expected_policies
            or any(type(value) is not bool for value in cursor['source_policy_sequence'])):
        raise MetricPackingError('occupied river continuation differs from versioned source-policy domain')
    occupied=frozenset(map(tuple,cursor['occupied']))
    search=frozenset(map(tuple,search_occupied)) if search_occupied is not None else occupied
    if search!=frozenset(map(tuple,cursor.get('search_occupied',[]))):
        raise MetricPackingError('occupied river continuation differs from original search mask')
    def reject(stage,candidate,reason):
        spend()
        if on_reject is not None:
            on_reject(dict(stage=stage,variant=candidate['variant'],
                layer_paths=candidate['layer_paths'],reason=reason))
    while True:
        pending=cursor['pending']
        if pending is not None:
            spend()
            child=frozenset(map(tuple,pending['children'].pop(0)))
            band=_reopened_band(pending['band']);candidate=pending['candidate']
            owned=frozenset(tuple(p) for path in candidate['layer_paths'] for p in path)
            if not pending['children']:
                cursor['pending']=None
            return dict(band,candidate_variant=candidate['variant'],
                candidate_hairpin=candidate['hairpin'],candidate_start_cell=candidate['start_cell'],
                hug_side=candidate['hug_side'],child_cells=child,
                sibling_cells=available-owned-child,
                occupied_available_cells=cursor['available']),cursor
        source_candidate=cursor['source_candidate']
        if source_candidate is not None and source_candidate['next_policy']>=len(cursor['source_policy_sequence']):
            cursor['source_candidate']=None;source_candidate=None
        if source_candidate is None and cursor['walk']>=2*len(cursor['starts']):
            cursor['exhausted']=True
            return None,cursor
        if source_candidate is None:
            start=tuple(cursor['starts'][cursor['walk']//2])
            side=('left','right')[cursor['walk']%2]
            candidate=_next_path(cursor['raw'],n,width,occupied,start,side,spend,cooperative,search)
            if candidate is None:
                if cooperative and cursor['raw'].get('phase')!='done':
                    return None,cursor
                cursor['walk']+=1;cursor['raw']={};continue
            cursor['raw_choices']+=1;spend()
            paths=candidate['layer_paths'];key=_signature(paths)
            reverse=_signature([list(reversed(path)) for path in paths])
            if key in cursor['seen'] or reverse in cursor['seen']:
                if cooperative:return None,cursor
                continue
            cursor['seen'][key]=True
            source_candidate=dict(candidate=candidate,next_policy=0,default_ridges=None)
            cursor['source_candidate']=source_candidate
        candidate=source_candidate['candidate'];paths=candidate['layer_paths']
        corner_policy=cursor['source_policy_sequence'][source_candidate['next_policy']]
        source_candidate['next_policy']+=1
        cursor['source_attempts']=cursor.get('source_attempts',0)+1
        try:
            band=build_cell_river(n,width,paths,spend=spend,corner_endpoint_ridges=corner_policy)
        except MetricPackingError as error:
            if getattr(error,'search_diagnostics',{}).get('result')=='RESOURCE_UNKNOWN':
                raise
            reject('source',candidate,str(error))
            if cooperative:return None,cursor
            continue
        ridge_signature=[[list(map(str,s.p1)),list(map(str,s.p2)),s.role] for s in band['ridges']]
        if corner_policy:
            source_candidate['default_ridges']=ridge_signature
        elif ridge_signature==source_candidate['default_ridges']:
            spend();cursor['source_policy_duplicates']+=1
            if cooperative:return None,cursor
            continue
        cursor['source_choices']+=1
        owned=frozenset(tuple(p) for path in paths for p in path)
        if not owned<=available:
            reject('occupied_paper',candidate,'new original owner overlaps retained paper')
            if cooperative:return None,cursor
            continue
        children=[frozenset()] if terminal else [bank for bank in band['banks']
            if bank and bank<=available and (cursor['bank_rule']=='all_available_global_components_v2'
                or any(occupied<=other for other in band['banks'] if other is not bank))]
        if not children:
            reject('child_bank',candidate,
                'no coherent nonempty child bank within available original paper')
            if cooperative:return None,cursor
            continue
        cursor['pending']=dict(band=_stored_band(band),candidate=candidate,
            children=[[list(p) for p in sorted(child)] for child in children])

"""Native bank rectangle proposals with retained loop positions.

A choice cursor retains geometry-loop positions, not an ordinal that requires
replaying earlier proposals. Original owner identities and REAL chart admission
remain the responsibility of the ordinary owner-region frontier.
"""
from copy import deepcopy
from hashlib import sha256
import json

from .metric_rectangular_packing import MetricPackingError


def prioritize_connecting_names(names, branch_priority=None, eligible=None):
    """Rank available connecting owners within their existing choice slots.

    Terminal choices retain their positions. A rectangle caller restricts this
    to the names passing its existing size test, so a single fitting connecting
    owner cannot move across a terminal choice because another owner is too big.
    """
    names=tuple(names)
    if not branch_priority:return names
    slots=[i for i,name in enumerate(names) if name in branch_priority and
           (eligible is None or name in eligible)]
    if len(slots)<2:return names
    ordered=sorted((names[i] for i in slots),key=branch_priority.__getitem__)
    result=list(names)
    for i,name in zip(slots,ordered):result[i]=name
    return tuple(result)


def next_bank_rectangle(cells, names, by_name, n, cursor=None, spend=lambda:None,
                        branch_priority=None):
    """Return ``(name, absolute_rectangle, next_cursor)`` in existing order.

    With no branch priority the sequence matches ``bank_rectangle_choice``:
    width descending, top ascending, then original name order. Optional ranking
    changes only fitting connecting owners' existing name slots. The actual bank
    mask, original names/depths, ranking and square bind every saved cursor.
    """
    names=tuple(names);cells=frozenset(cells)
    if not cells or not names:return None
    for _ in cells:spend()
    for _ in names:spend()
    bound=[n,sorted(cells),[(name,by_name[name]['grid_length']) for name in names]]
    if branch_priority:bound.append(sorted(branch_priority.items()))
    binding=sha256(json.dumps(bound,separators=(',',':')).encode()).hexdigest()
    if cursor is None:
        ax,ay=min(cells,key=lambda p:(p[1],p[0]))
        widths=[]
        for x in range(ax,n):
            spend()
            if (x,ay) not in cells:break
            widths.append(x+1)
        state=dict(schema='p57.native_bank_rectangle_cursor.v1',binding=binding,
            anchor=[ax,ay],widths=widths[::-1],width_index=0,top=ay+1,name_index=0,
            row_checked=False)
    else:
        if cursor.get('schema')!='p57.native_bank_rectangle_cursor.v1' or cursor.get('binding')!=binding:
            raise MetricPackingError('INVALID_REQUEST: bank rectangle cursor changed material or original owners')
        state=deepcopy(cursor)
        ax,ay=state['anchor']
    while state['width_index']<len(state['widths']):
        right=state['widths'][state['width_index']]
        top=state['top']
        if top>n:
            state.update(width_index=state['width_index']+1,top=ay+1,name_index=0,row_checked=False)
            continue
        if not state['row_checked']:
            spend()
            if any((x,top-1) not in cells for x in range(ax,right)):
                state.update(width_index=state['width_index']+1,top=ay+1,name_index=0,row_checked=False)
                continue
            state['row_checked']=True
        ordered=(prioritize_connecting_names(names,branch_priority,
            {name for name in names if min(right-ax,top-ay)>=by_name[name]['grid_length']})
            if branch_priority else names)
        while state['name_index']<len(ordered):
            name=ordered[state['name_index']]
            spend();state['name_index']+=1
            if min(right-ax,top-ay)>=by_name[name]['grid_length']:
                return name,[ax,ay,right,top],deepcopy(state)
        state.update(top=top+1,name_index=0,row_checked=False)
    return None


def terminal_mask_fit(cells, names, by_name, n, spend=lambda:None):
    """Sound necessary conditions for disjoint native terminal rectangles.

    REAL, paired and clipped-return leaf charts all require both owned
    rectangle spans >=k: return spans are 2k or strictly greater than k.
    Each connected bank component must receive at least one complete terminal.
    A terminal rectangle is connected, has area >=k², and needs both component
    bounding spans >=k. These tests never claim that surviving masks tile.
    Callers must exclude internal collar owners from this terminal-only rule.
    """
    cells=frozenset(cells);names=tuple(names)
    if not names:return not cells
    if not cells:return False
    lengths=[by_name[name]['grid_length'] for name in names]
    spend()
    if sum(k*k for k in lengths)>len(cells):return False
    remaining=set(cells);components=[]
    while remaining:
        seed=next(iter(remaining));remaining.remove(seed);component={seed};pending=[seed]
        while pending:
            spend();x,y=pending.pop()
            for neighbor in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if neighbor in remaining:
                    remaining.remove(neighbor);component.add(neighbor);pending.append(neighbor)
        components.append(component)
    if len(components)>len(names):return False
    feasible=[]
    for component in components:
        xs,ys=zip(*component);spans=(max(xs)-min(xs)+1,max(ys)-min(ys)+1)
        compatible=[]
        for index,k in enumerate(lengths):
            spend()
            if min(spans)>=k and len(component)>=k*k:compatible.append(index)
        if not compatible:return False
        feasible.append(compatible)
    for owner in range(len(names)):
        spend()
        if not any(owner in compatible for compatible in feasible):return False
    # Distinct components need distinct original terminal owners. Matching is
    # only a necessary allocation of one witness per component; other owners
    # may share those components in the eventual exact cover.
    matched={}
    def augment(component,seen):
        for owner in feasible[component]:
            spend()
            if owner in seen:continue
            seen.add(owner)
            if owner not in matched or augment(matched[owner],seen):
                matched[owner]=component
                return True
        return False
    return all(augment(index,set()) for index in range(len(components)))


def next_seed_rectangle(names,by_name,n,cursor=None,spend=lambda:None,
                        branch_priority=None):
    """Retain integer boundary-attached owner-footprint choices anywhere.

    A seed need not cover the first square cell: a later occupied-boundary
    river may surround it and cover that cell. Only the real square boundary
    grants free fronts. Complete charts/subtrees remain admitted downstream.
    """
    names=tuple(names)
    if not names:return None
    for _ in names:spend()
    bound=[n,[(name,by_name[name]['grid_length']) for name in names]]
    if branch_priority:bound.append(sorted(branch_priority.items()))
    binding=sha256(json.dumps(bound,separators=(',',':')).encode()).hexdigest()
    if cursor is None:
        state=dict(schema='p57.native_boundary_seed_cursor.v1',binding=binding,
            width=1,height=1,x=0,y=0,name_index=0)
    else:
        if cursor.get('schema')!='p57.native_boundary_seed_cursor.v1' or cursor.get('binding')!=binding:
            raise MetricPackingError('INVALID_REQUEST: boundary seed cursor changed square or original owners')
        state=deepcopy(cursor)
    if all(by_name[name]['grid_length']>n for name in names):return None
    while state['width']<=n:
        w,h,x,y=(state[key] for key in ('width','height','x','y'))
        if h>n:
            state.update(width=w+1,height=1,x=0,y=0,name_index=0);continue
        if x>n-w:
            state.update(height=h+1,x=0,y=0,name_index=0);continue
        if y>n-h:
            state.update(x=x+1,y=0,name_index=0);continue
        if (w==n and h==n) or not (x==0 or y==0 or x+w==n or y+h==n):
            spend();state.update(y=y+1,name_index=0);continue
        ordered=(prioritize_connecting_names(names,branch_priority,
            {name for name in names if min(w,h)>=by_name[name]['grid_length']})
            if branch_priority else names)
        while state['name_index']<len(ordered):
            name=ordered[state['name_index']];spend();state['name_index']+=1
            if min(w,h)>=by_name[name]['grid_length']:
                return name,[x,y,x+w,y+h],deepcopy(state)
        state.update(y=y+1,name_index=0)
    return None

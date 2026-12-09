"""Retained symmetric row-orbit seeds for numeric original terminal stars.

This first family shares the ordinary native allocator and its later material,
joint and signing gates. It neither replaces nor constrains the broader owner
frontier. Each mirrored pair has one independent chart choice.
"""
from copy import deepcopy
from hashlib import sha256
import json

from .general_metric_rectangular_packing import _parse
from .internal_boundary_fronts import leaf_charts
from .internal_reflection_allocation import reflected_record
from .native_star_symmetry import star_source_reflection
from .metric_rectangular_packing import MetricPackingError
from .native_owner_regions import owner_record


def next_star_reflection_seed(tree,n,cursor=None,*,spend=None):
    """Return a complete mirrored seed and retained sibling cursor, or None.

    Fixed owners occupy centered full-width rows. Paired owners split one row
    into its two exact half-squares. Positive heights, orbit orders and every
    compatible existing native chart remain finite choices. Only a genuine
    original numeric involution admits this family; topology-only/name pairing
    does not establish semantic symmetry.
    """
    spend=spend or (lambda:None)
    def debit(count=1):
        for _ in range(count):spend()
    if type(n) is not int or n<=0:
        raise MetricPackingError('star reflection needs an exact positive square')
    binding=sha256(json.dumps([tree,n],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    edges,adjacency,other=_parse(tree)
    root=tree['root']
    for _ in edges:spend()
    if (n%2 or root not in adjacency or len(adjacency[root])<2 or
            len(adjacency[root])!=len(edges) or
            any(len(adjacency[other(edge,root)])!=1 for edge in edges)):
        return None
    if cursor is None:
        try:
            reflection=star_source_reflection(tree,{root:[(edge,None) for edge in adjacency[root]]},spend=debit)
        except MetricPackingError as exc:
            # Ordinary asymmetric inputs keep their entire existing frontier.
            # Budget/deadline exceptions are never converted to exhaustion.
            if not str(exc).startswith(('UNSUPPORTED_REFLECTION:','reflection requires explicit',
                                        'reflection angles must be finite numbers')):
                raise
            return None
        lookup={edge['name']:edge for edge in edges}
        seen=set();orbits=[]
        for name in sorted(lookup):
            spend()
            if name in seen:continue
            mate=reflection['edges'][name]
            seen.update((name,mate));orbits.append([name] if mate==name else [name,mate])
        orbits.sort(key=lambda orbit:(len(orbit)!=1,orbit))
        state=dict(schema='p57.star_reflection_seed_cursor.v1',binding=binding,
            reflection=reflection,orbits=orbits,
            stack=[dict(remaining=list(range(len(orbits))),y=0,owners=[])],published=0)
    else:
        if cursor.get('schema')!='p57.star_reflection_seed_cursor.v1' or cursor.get('binding')!=binding:
            raise MetricPackingError('INVALID_REQUEST: star reflection cursor changed original tree or square')
        state=deepcopy(cursor);reflection=state['reflection'];orbits=state['orbits']
    lookup={edge['name']:edge for edge in edges}
    while state['stack']:
        spend();task=state['stack'].pop();remaining=task['remaining'];y=task['y']
        if not remaining:
            if y==n:
                state['published']+=1
                seed=dict(root=dict(joint=root,star_reflection_seed=True,reflection=reflection),
                    owners=task['owners'],children=[],reflection=reflection,
                    path=[dict(rule='star_reflection_seed',reflection=reflection)],
                    scope='numeric_terminal_star_mirrored_rows_v1')
                # Public seed/cursor records are canonical JSON on both sides
                # of persistence, including the shared reflection helper's
                # tuple rectangles and native fractional chart descriptors.
                return json.loads(json.dumps(seed)),json.loads(json.dumps(state))
            continue
        children=[]
        for orbit_index in remaining:
            orbit=orbits[orbit_index];name=orbit[0];edge=lookup[name];fixed=len(orbit)==1
            highest=n-(len(remaining)-1)
            for top in range(y+1,highest+1):
                spend();rect=(0,y,n if fixed else n//2,top)
                charts=leaf_charts(rect,n,edge['grid_length'],True,invariant=fixed,
                    allow_clipped_return_fronts=True,spend=debit)
                for chart in charts:
                    spend();row=dict(owner_record(edge,root,rect,json_rectangles=True),**chart)
                    owners=[row]
                    if not fixed:
                        owners.append(reflected_record(row,n,reflection,lookup,spend=debit))
                    children.append(dict(remaining=[i for i in remaining if i!=orbit_index],
                        y=top,owners=task['owners']+owners))
        state['stack'].extend(reversed(children))
    return None

"""Typed joint-owned paper without inventing semantic branches.

Only actual centered two-column axis filler rectangles are admitted. Original
branch lengths refer to original branch material; the auxiliary remains in the
same source square, layer checks and physical movement checks.
"""

from copy import deepcopy
from collections import defaultdict
from fractions import Fraction as Q

from .metric_rectangular_packing import MetricPackingError

PREFIX = '@aux:'
POLICY = 'symmetric_two_axis_columns_v1'
RESIDUAL_POLICY = 'central_axis_residual_v1'


def rooted_material_tree(tree):
    """Original undirected incidence rooted at the independent root vertex.

    Return dictionaries of material root node, material tip node and parent
    original edge, keyed by original edge identity. Input arrows and angles are
    preserved; a reader can separately bind their semantic direction sign.
    """
    source = {e['name']: e for e in tree['children']}
    adjacency = defaultdict(list)
    for edge in source.values():
        adjacency[edge['start']].append(edge)
        adjacency[edge['end']].append(edge)
    root = tree.get('root')
    if root not in adjacency or len(source) != len(tree['children']):
        raise MetricPackingError('joint auxiliary needs one original rooted tree')
    carriers, roots, tips, parents = {root:None}, {}, {}, {}
    todo = [root]
    while todo:
        node = todo.pop()
        for edge in adjacency[node]:
            other = edge['end'] if edge['start'] == node else edge['start']
            if edge['name'] == carriers[node]:
                continue
            if other in carriers:
                raise MetricPackingError('joint auxiliary original ancestry is cyclic')
            roots[edge['name']], tips[edge['name']] = node, other
            parents[edge['name']] = carriers[node]
            carriers[other] = edge['name']
            todo.append(other)
    if set(carriers) != set(adjacency):
        raise MetricPackingError('joint auxiliary original ancestry is disconnected')
    return roots, tips, parents

def _context(value):
    raw = value.to_dict() if hasattr(value, 'to_dict') else value
    if not isinstance(raw, dict):
        raw = dict(grid_size=value.grid_size, recovery=value.recovery,
            segments=[dict(p1=list(map(str, s.p1)), p2=list(map(str, s.p2)), role=s.role)
                      for s in value.segments])
    packing = raw.get('packing', raw)
    recovery = packing.get('recovery', raw.get('construction', {}).get('diagnostics', {}).get('recovery', {}))
    rows = recovery.get('joint_auxiliary_material', [])
    if 'joint_auxiliary_material' in raw and raw['joint_auxiliary_material'] != rows:
        raise MetricPackingError('joint auxiliary artifact differs from its emitted source registry')
    return raw, recovery, rows, raw.get('grid_size', packing.get('grid_size'))


def _rect_cells(rect, n):
    if (not isinstance(rect, (list, tuple)) or len(rect) != 4
            or any(type(v) is not int for v in rect)):
        raise MetricPackingError('joint auxiliary needs exact integer source rectangles')
    x0, y0, x1, y1 = rect
    if not 0 <= x0 < x1 <= n or not 0 <= y0 < y1 <= n:
        raise MetricPackingError('joint auxiliary rectangle leaves the original square')
    return {(x, y) for x in range(x0, x1) for y in range(y0, y1)}


def joint_auxiliary_registry(value, tree=None):
    """Read one source-backed registry and verify actual complete cell incidence.

    Runtime owner keys are material identities, never semantic tree edges.
    ``carrier`` is derived from the rooted original tree, not a supplied
    moving-packet flag. A root joint has no carrier and remains anchored.
    """
    raw, recovery, records, n = _context(value)
    if not records:
        return {}
    if type(n) is not int or n < 4 or n % 2 or not isinstance(records, list):
        raise MetricPackingError('axis filler requires the unchanged even source square')
    tree = tree or raw.get('source_tree') or recovery.get('source_tree')
    if not tree or not isinstance(tree.get('children'), list):
        raise MetricPackingError('joint auxiliary needs the independent original tree')
    source = {e['name']: e for e in tree['children']}
    nodes = {v for e in source.values() for v in (e['start'], e['end'])}
    _, material_tips, _ = rooted_material_tree(tree)
    rooted_carriers = {tree['root']:None, **{node:name for name,node in material_tips.items()}}
    allocations = raw.get('allocations', recovery.get('internal_edge_allocations', ()))
    if {a['branch'] for a in allocations} != set(source) or len(allocations) != len(source):
        raise MetricPackingError('joint auxiliary changed the original allocation bijection')
    cells = {}
    def insert(owner, rectangles):
        for rect in rectangles:
            for cell in _rect_cells(rect, n):
                if cell in cells:
                    raise MetricPackingError('semantic and auxiliary source material overlap')
                cells[cell] = owner
    for row in allocations:
        insert(row['branch'], row['owned_rectangles'])
    registry = {}
    for record in records:
        row = deepcopy(record)
        name = row.get('id')
        owner = PREFIX+name if isinstance(name, str) else None
        construction = row.get('construction', {})
        relations = row.get('joint_relations')
        contacts = row.get('owner_side_contacts', [])
        if relations is None:
            relations = ([dict(original_joint=row['original_joint'],
                               root_banks=construction.get('root_banks', []))]
                         if row.get('original_joint') is not None else [])
        if (not isinstance(name, str) or not name or owner in registry or owner in source
                or row.get('kind') != 'axis_filler' or row.get('semantic_edge') is not False
                or 'restored_source_contacts' in row
                or construction.get('policy') not in (POLICY,RESIDUAL_POLICY)
                or construction.get('axis') not in ('vertical', 'horizontal')
                or not isinstance(relations, list) or not isinstance(contacts,list)
                or not (relations or contacts)
                or any(r.get('original_joint') not in nodes for r in relations)
                or len({r['original_joint'] for r in relations}) != len(relations)):
            raise MetricPackingError('unsupported or ambiguous joint auxiliary source class')
        axis = 0 if construction['axis'] == 'vertical' else 1
        rectangles = row.get('owned_rectangles', ())
        if len(rectangles) != 1:
            raise MetricPackingError('one rectangular axis filler required by this source class')
        for rect in rectangles:
            _rect_cells(rect, n)
            if rect[axis] != n//2-1 or rect[axis+2] != n//2+1:
                raise MetricPackingError('axis filler is not the actual two central source columns')
        varying = 1-axis
        if construction['policy'] == POLICY:
            # The original admitted class spans the whole source axis and has
            # only opposite root banks. New residual contacts must not opt out
            # of their source-field reconstruction by using its old name.
            if (rectangles[0][varying] != 0 or rectangles[0][varying+2] != n
                    or contacts or 'ridges' in construction
                    or any(bank.get('bank') not in ('negative', 'positive') or 'endpoint_source' in bank
                           for relation in relations
                           for bank in relation.get('root_banks', ()))):
                raise MetricPackingError('residual auxiliary geometry requires its source-field policy')
        from .native_axis_filler_ridges import axis_filler_ridges
        flag = construction.get('y_ridge_at_border',True)
        if type(flag) is not bool:
            raise MetricPackingError('axis filler ridge style is not a declared source choice')
        expected_ridges = axis_filler_ridges(rectangles[0],n,y_ridge_at_border=flag)
        declared_ridges = construction.get('ridges')
        if declared_ridges is None:
            declared_ridges = [construction.get('ridge',{})]
        try:
            declared_ridge_keys = {tuple(sorted((tuple(map(Q,r['p1'])),tuple(map(Q,r['p2']))))) for r in declared_ridges}
        except (KeyError,TypeError):
            raise MetricPackingError('axis filler lacks its actual retained ridge geometry')
        if declared_ridge_keys != {(s.p1,s.p2) for s in expected_ridges} or len(declared_ridge_keys)!=len(declared_ridges):
            raise MetricPackingError('axis filler ridges differ from the actual rectangle/source style')
        actual_lines = raw.get('packing_segments', raw.get('packing', raw).get('segments', ()))
        for expected in expected_ridges:
            a,b=expected.p1,expected.p2;d=tuple(b[k]-a[k] for k in (0,1));norm2=sum(v*v for v in d)
            intervals=[]
            for line in actual_lines:
                p,q=tuple(map(Q,line['p1'])),tuple(map(Q,line['p2']))
                if (line['role']=='ridge' and all(d[0]*(v[1]-a[1])==d[1]*(v[0]-a[0]) for v in (p,q))):
                    intervals.append(tuple(sorted(sum((v[k]-a[k])*d[k] for k in (0,1))/norm2 for v in (p,q))))
            cursor=Q(0)
            for lo,hi in sorted(intervals):
                if lo>cursor:break
                cursor=max(cursor,hi)
            if cursor<1:
                raise MetricPackingError('axis filler central ridge is absent from emitted source geometry')
        # Reject additional positive-length ridge material inside this patch.
        # A neighboring owner's endpoint or boundary-aligned ridge may touch it.
        x0,y0,x1,y1=map(Q,rectangles[0])
        for line in actual_lines:
            if line['role']!='ridge':continue
            a,b=tuple(map(Q,line['p1'])),tuple(map(Q,line['p2']))
            d=tuple(b[k]-a[k] for k in (0,1));lo,hi=Q(0),Q(1)
            for k,lower,upper in ((0,x0,x1),(1,y0,y1)):
                if d[k]:
                    first,last=sorted(((lower-a[k])/d[k],(upper-a[k])/d[k]))
                    lo,hi=max(lo,first),min(hi,last)
                elif not lower<=a[k]<=upper:
                    lo,hi=Q(1),Q(0)
            if lo>=hi:continue
            mid=tuple(a[k]+(lo+hi)/2*d[k] for k in (0,1))
            if not x0<mid[0]<x1 or not y0<mid[1]<y1:continue
            norm2=sum(v*v for v in d)
            coverage=[]
            for expected in expected_ridges:
                p,q=expected.p1,expected.p2
                if all(d[0]*(v[1]-a[1])==d[1]*(v[0]-a[0]) for v in (p,q)):
                    coverage.append(tuple(sorted(sum((v[k]-a[k])*d[k] for k in (0,1))/norm2 for v in (p,q))))
            cursor=lo
            for first,last in sorted(coverage):
                if first>cursor:break
                cursor=max(cursor,last)
            if cursor<hi:
                raise MetricPackingError('actual auxiliary ridge leaves the reconstructed source class')
        carriers = {}
        for relation in relations:
            joint = relation['original_joint']
            carriers[joint] = rooted_carriers[joint]
        row['joint_relations'] = deepcopy(relations)
        row['joint_carriers'] = carriers
        row['owner_side_contacts'] = deepcopy(contacts)
        if len(relations) == 1:
            row['original_joint'] = relations[0]['original_joint']
            row['carrier'] = next(iter(carriers.values()))
        elif row.get('original_joint') is not None:
            raise MetricPackingError('multi-joint auxiliary must retain its separate joint relations')
        row['runtime_owner'] = owner
        registry[owner] = row
        insert(owner, rectangles)
    if len(cells) != n*n:
        raise MetricPackingError('original plus auxiliary material omits source paper')
    endpoint_context = None
    for owner, row in registry.items():
        adjacent, banks = set(), set()
        axis = 0 if row['construction']['axis'] == 'vertical' else 1
        for (x, y), actual in cells.items():
            if actual != owner:
                continue
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor = cells.get((x+dx, y+dy))
                if neighbor is None or neighbor == owner:
                    continue
                if neighbor in registry:
                    raise MetricPackingError('adjacent auxiliary runs require a reconstructed merged source record')
                if neighbor not in source:
                    raise MetricPackingError('auxiliary touches unbound source material')
                adjacent.add(neighbor)
                if dx:
                    a, b = (x+int(dx > 0), y), (x+int(dx > 0), y+1)
                else:
                    a, b = (x, y+int(dy > 0)), (x+1, y+int(dy > 0))
                rect=row['owned_rectangles'][0]
                bank = ('negative' if a[axis]==b[axis]==n//2-1 else
                        'positive' if a[axis]==b[axis]==n//2+1 else
                        'lower_cap' if a[1-axis]==b[1-axis]==rect[1-axis] else
                        'upper_cap' if a[1-axis]==b[1-axis]==rect[3-axis] else None)
                if bank is None:
                    raise MetricPackingError('axis filler has a non-bank original attachment')
                banks.add((neighbor, a, b, bank))
        if (set(row.get('incident_owners', ())) != adjacent or not adjacent
                or len(row.get('incident_owners', ())) != len(adjacent)):
            raise MetricPackingError('auxiliary incident owners differ from actual source adjacency')
        declared = {}
        by_owner={r['branch']:r for r in allocations}
        def units(contact):
            a,b=tuple(map(Q,contact['p1'])),tuple(map(Q,contact['p2']))
            if (len(a)!=2 or len(b)!=2 or a==b or (a[0]!=b[0] and a[1]!=b[1])
                    or any(v.denominator!=1 for v in (*a,*b)) or contact['owner'] not in adjacent):
                raise MetricPackingError('auxiliary contact is not an actual axial original-owner source segment')
            along=0 if a[0]!=b[0] else 1
            low,high=sorted((int(a[along]),int(b[along])))
            for level in range(low,high):
                p,q=list(a),list(a);p[along],q[along]=level,level+1
                rect=row['owned_rectangles'][0]
                bank=('negative' if p[axis]==q[axis]==n//2-1 else
                      'positive' if p[axis]==q[axis]==n//2+1 else
                      'lower_cap' if p[1-axis]==q[1-axis]==rect[1-axis] else
                      'upper_cap' if p[1-axis]==q[1-axis]==rect[3-axis] else None)
                if bank is None:raise MetricPackingError('auxiliary contact leaves its actual source boundary')
                yield contact['owner'],tuple(p),tuple(q),bank
        from .native_axis_contact_fields import axis_contact_longitudinal_source, SourceContactFieldUnknown
        for relation in row['joint_relations']:
            joint = relation['original_joint']
            for bank in relation.get('root_banks', ()):
                a, b = tuple(map(Q, bank['p1'])), tuple(map(Q, bank['p2']))
                if (len(a) != 2 or len(b) != 2 or bank['owner'] not in adjacent or bank.get('bank') not in ('negative', 'positive','lower_cap','upper_cap')
                        or joint not in (source[bank['owner']]['start'], source[bank['owner']]['end'])
                        or a == b or any(v.denominator != 1 for v in (*a, *b))):
                    raise MetricPackingError('invalid auxiliary source root bank or original joint')
                if row['construction']['policy']==RESIDUAL_POLICY:
                    original_row=by_owner[bank['owner']]
                    if original_row.get('cell_river_paths') is not None:
                        from .native_axis_endpoint_banks import prepare_axis_endpoint_context,axis_ordered_bank_contact
                        if endpoint_context is None:
                            endpoint_context=prepare_axis_endpoint_context(tree,n,allocations,
                                [rect for auxiliary in registry.values() for rect in auxiliary['owned_rectangles']])
                        field=axis_ordered_bank_contact(original_row,n,a,b,endpoint_context)
                        if bank.get('endpoint_source')!=field:
                            raise MetricPackingError('auxiliary endpoint bank differs from its reconstructed ordered source')
                    else:
                        if 'endpoint_source' in bank:
                            raise MetricPackingError('ordered endpoint witness is not an original ribbon source')
                        field=axis_contact_longitudinal_source(original_row,n,a,b)
                    values={Q(e['value']) for e in field['source_events']}
                    if len(values)!=1:
                        raise MetricPackingError('varying owner contact cannot be relabelled as an original joint')
                    value=next(iter(values));k=Q(field['grid_length'])
                    if value not in (0,k):
                        raise SourceContactFieldUnknown('constant interior contact lacks an original-joint source witness')
                    if joint!=(field['origin_joint'] if value==0 else field['tip_joint']):
                        raise MetricPackingError('auxiliary source field is assigned to the wrong original joint')
                for key in units(bank):
                    if key[3]!=bank['bank']:
                        raise MetricPackingError('auxiliary bank label differs from actual source geometry')
                    if key in declared:
                        raise MetricPackingError('source auxiliary bank has duplicate joint assignments')
                    declared[key] = joint
        for contact in row['owner_side_contacts']:
            if contact['owner'] not in adjacent:
                raise MetricPackingError('owner-side auxiliary contact has no original adjacent owner')
            field=axis_contact_longitudinal_source(by_owner[contact['owner']],n,contact['p1'],contact['p2'])
            if contact.get('longitudinal_source')!=field:
                raise MetricPackingError('owner-side field differs from the reconstructed original source')
            values={Q(e['value']) for e in field['source_events']}
            if len(values)<2:
                raise SourceContactFieldUnknown('constant auxiliary contact must retain its original-joint witness')
            for key in units(contact):
                if contact.get('side',key[3])!=key[3]:
                    raise MetricPackingError('owner-side contact label differs from actual source geometry')
                contact['side']=key[3]
                if key in declared:
                    raise MetricPackingError('source auxiliary contact has duplicate semantic assignments')
                declared[key]=None
        if set(declared) != banks:
            raise MetricPackingError('auxiliary declared banks differ from emitted material incidence')
    return registry


def auxiliary_interface_joint(names, source, joints, registry, *, p1=None, p2=None):
    """Legacy joint-only query cannot silently consume a physical owner side."""
    relation=auxiliary_interface_relation(names,source,joints,registry,p1=p1,p2=p2)
    if relation['kind']!='original_joint':
        raise MetricPackingError('owner-side material contact is not an original joint')
    return relation['joint']


def auxiliary_interface_relation(names, source, joints, registry, *, p1=None, p2=None):
    """Classify the exact physical atom, retaining varying original source fields."""
    originals = [source[name] for name in names if name in source]
    auxiliary = [registry[name] for name in names if name in registry]
    if p1 is not None and p2 is not None:
        p1, p2 = tuple(map(Q, p1)), tuple(map(Q, p2))
    if not auxiliary or len(originals)+len(auxiliary) != len(names):
        raise MetricPackingError('unbound auxiliary material interface')
    def contains(segment,p):
        a,b=tuple(map(Q,segment['p1'])),tuple(map(Q,segment['p2']))
        return ((b[0]-a[0])*(p[1]-a[1])==(b[1]-a[1])*(p[0]-a[0])
                and all(min(a[k],b[k])<=p[k]<=max(a[k],b[k]) for k in (0,1)))
    candidates = None
    physical=[]
    for row in auxiliary:
        matched = set()
        for relation in row['joint_relations']:
            if p1 is None or p2 is None:
                matched.add(relation['original_joint'])
                continue
            for bank in relation['root_banks']:
                if bank['owner'] in names and contains(bank,p1) and contains(bank,p2):
                    matched.add(relation['original_joint'])
        if p1 is not None and p2 is not None:
            for contact in row.get('owner_side_contacts',()):
                if contact['owner'] in names and contains(contact,p1) and contains(contact,p2):
                    physical.append(dict(kind='owner_side',owner=contact['owner'],
                        auxiliary_id=row['id'],contact=deepcopy(contact),
                        longitudinal_source=deepcopy(contact['longitudinal_source'])))
        elif row.get('owner_side_contacts'):
            raise MetricPackingError('owner-side classification needs the actual source atom')
        candidates = matched if candidates is None else candidates & matched
    candidates = {j for j in candidates or ()
                  if all(j in (e['start'], e['end']) for e in originals)}
    if physical:
        if len(physical)!=1 or candidates:
            raise MetricPackingError('auxiliary physical atom has ambiguous semantic coverage')
        return physical[0]
    if len(candidates) != 1:
        raise MetricPackingError('auxiliary interface lacks one exact source-bank joint')
    joint = next(iter(candidates))
    if joint not in joints or any(joint not in (e['start'], e['end']) for e in originals):
        raise MetricPackingError('auxiliary interface has no unique original joint')
    return dict(kind='original_joint',joint=joint)



def moving_material_owners(bound, semantic_owners):
    """Carry a joint's paper only with its original incoming carrier subtree."""
    owners = set(semantic_owners)
    for name, row in bound.get('joint_auxiliary_registry', {}).items():
        flags = [carrier is not None and carrier in owners
                 for carrier in row.get('joint_carriers', {row.get('original_joint'):row.get('carrier')}).values()]
        restored=row.get('restored_source_contacts')
        contacts=row.get('owner_side_contacts',()) if restored is None else restored
        contact_owners={c['owner'] for c in contacts if c.get('kind','owner_side')=='owner_side'}
        if contact_owners and (contact_owners & owners or any(flags)):
            from .native_pose import PoseStop
            raise PoseStop('joint_auxiliary_transport',
                'owner-side auxiliary requires an actual split-source transport witness', unknown=True)
        if any(flags) and not all(flags):
            from .native_pose import PoseStop
            raise PoseStop('joint_auxiliary_transport',
                'one auxiliary spans differently carried original joints; a source subdivision is required', unknown=True)
        if flags and all(flags):
            owners.add(name)
    return owners

def material_owner_angle(bound, owner, owner_angles):
    """Use the original carrier's transported frame for inherited contacts."""
    if owner in owner_angles:
        return owner_angles[owner]
    row = bound.get('joint_auxiliary_registry', {}).get(owner)
    if row is None:
        raise MetricPackingError('material owner has no original or auxiliary frame')
    angles = {0. if carrier is None else owner_angles[carrier]
              for carrier in row.get('joint_carriers', {row.get('original_joint'):row.get('carrier')}).values()}
    if len(angles) != 1:
        from .native_pose import PoseStop
        raise PoseStop('joint_auxiliary_transport',
            'joint auxiliary spans different transported frames', unknown=True)
    return next(iter(angles))

"""Optional semantic first proposal for true contour-owner hinge activity.

This proposes a flat-base travel sense, not an M/V assignment or a physical
certificate. Callers may try the proposal as temporary assumptions; ordinary
phase, geometry and layer constraints remain authoritative, and alternatives
must remain available. No source CP or animal-specific data is used.

At an interface with normal n pointing from owner A into owner B, the two
outward material directions are -n and +n. If their requested outgoing travel
signs are sA and sB, the longitudinal derivatives along n are -sA and +sB.
Equal outgoing signs therefore require opposing derivatives (reflection);
opposite signs require equal derivatives (flat). This is a local proposal
criterion only and does not establish compatibility of the complete base.
"""
from __future__ import annotations
from . import _unsupported_native_extension

from collections import defaultdict
from fractions import Fraction
import math


PROJECTION_TIE_TOLERANCE = 1e-9


def _segment_key(p1, p2):
    points = tuple(tuple(Fraction(str(c)) for c in p) for p in (p1, p2))
    if any(len(p) != 2 for p in points) or points[0] == points[1]:
        raise ValueError('nondegenerate two-dimensional source segment required')
    return tuple(sorted(points))


def _branch_directions(recovery, tree):
    edges = tree['children']
    by_name = {edge['name']: edge for edge in edges}
    if not edges or len(by_name) != len(edges):
        raise ValueError('unique original semantic branches required')
    allocations = recovery['internal_edge_allocations']
    allocated = {row['branch']: row for row in allocations}
    if len(allocated) != len(allocations) or set(allocated) != set(by_name):
        raise ValueError('complete unique original branch allocations required')
    if recovery.get('source_tree') != tree:
        raise ValueError('original tree differs from packing source_tree')
    adjacency = defaultdict(list)
    angles = {}
    for name, edge in by_name.items():
        if edge['start'] == edge['end'] or edge.get('children'):
            raise ValueError('flat original tree edges required')
        angle = float(edge['azimuth_angle'])
        elevation = float(edge.get('elevation_angle', 0))
        if not math.isfinite(angle) or not math.isfinite(elevation) or abs(elevation) > 1e-9:
            raise ValueError('finite planar semantic directions required')
        angles[name] = angle
        row = allocated[name]
        if any(row[key] != edge[key] for key in ('start', 'end')):
            raise ValueError('allocation endpoints differ from original branch')
        if row['parent_joint'] not in (edge['start'], edge['end']):
            raise ValueError('allocation parent is not an original endpoint')
        other = edge['end'] if row['parent_joint'] == edge['start'] else edge['start']
        if row.get('child_joint', other) != other:
            raise ValueError('allocation child differs from original endpoint')
        adjacency[edge['start']].append(name)
        adjacency[edge['end']].append(name)
    if len(adjacency) != len(edges) + 1 or tree.get('root') not in adjacency:
        raise ValueError('connected acyclic original tree required')
    spine_name = recovery['spine_branch']
    spine = by_name[spine_name]
    if any(len(adjacency[joint]) < 2 for joint in (spine['start'], spine['end'])):
        raise ValueError('spine must join two internal joints')
    directions = {spine_name: dict(branch=spine_name, parent_joint=spine['start'],
        child_joint=spine['end'], outward_sign=1, basis='oriented_semantic_spine')}
    reached = {spine['start'], spine['end']}
    # The spine's two banks travel away from the chosen spine. Descendants
    # perpendicular to it inherit their parent's actual outward travel sense.
    todo = [(spine['start'], spine_name, -1), (spine['end'], spine_name, 1)]
    while todo:
        joint, incoming, inherited = todo.pop()
        for name in adjacency[joint]:
            if name == incoming:
                continue
            edge, allocation = by_name[name], allocated[name]
            child = edge['end'] if edge['start'] == joint else edge['start']
            if child in reached or allocation['parent_joint'] != joint:
                raise ValueError('allocation parent order must follow the tree away from spine')
            reached.add(child)
            orientation = 1 if edge['start'] == joint else -1
            delta = math.remainder(angles[name], 360) - math.remainder(angles[spine_name], 360)
            projection = orientation * math.cos(math.radians(delta))
            tie = abs(projection) <= PROJECTION_TIE_TOLERANCE
            sense = inherited if tie else (1 if projection > 0 else -1)
            directions[name] = dict(branch=name, parent_joint=joint, child_joint=child,
                outward_sign=sense, projection=projection,
                basis='inherited_parent_travel' if tie else 'semantic_spine_projection')
            todo.append((child, name, sense))
    if reached != set(adjacency):
        raise ValueError('connected original semantic tree required')
    return directions


def build_contour_activity_proposal(packing, tree, model, *, budget=None, deadline_monotonic=None, allow_star=True):
    """Return a JSON-safe partial proposal, keyed by string variable index.

    Exact whole-source geometry is joined through each atom's source ID. A
    variable is omitted if any of its sources is unmapped, ambiguous or asks
    for conflicting activity. Missing metadata never invents a hinge choice.
    True owner interfaces and independently nominated longitudinal tracks
    participate. The latter are inactive preferences only; existing exact
    length constraints remain independent of this proposal.
    """
    if 'spine_branch' not in packing.recovery:
        if not allow_star:
            return dict(schema='p57.native_star_terminal_activity_proposal.v1',status='unsupported',
                supported=False,complete=False,proposal_only=True,physical_certificate=False,
                activity_by_variable_index={},branches=[],interfaces=[],tracks=[],track_count=0,
                skipped=[dict(reason='not_the_default_full_tree_movement_strategy')])
        build_star_activity_proposal = _unsupported_native_extension
        return build_star_activity_proposal(packing,tree,model,budget=budget,deadline_monotonic=deadline_monotonic)
    report = dict(schema='p57.native_contour_activity_proposal.v1',
        status='unsupported', supported=False, complete=False,
        proposal_only=True, physical_certificate=False,
        projection_tie_tolerance=PROJECTION_TIE_TOLERANCE,
        activity_by_variable_index={}, branches=[], interfaces=[], tracks=[],
        track_count=0, skipped=[])
    recovery = packing.recovery
    try:
        directions = _branch_directions(recovery, tree)
        interfaces = recovery['owner_pair_hinge_sources']
        if not isinstance(interfaces, (list, tuple)) or not interfaces:
            raise ValueError('true owner-pair interface sources required')
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        report['skipped'].append(dict(reason='unsupported_semantic_metadata', detail=str(exc)))
        return report
    report['branches'] = list(directions.values())
    by_geometry = defaultdict(list)
    for number, row in enumerate(interfaces):
        detail = dict(interface_index=number)
        try:
            key = _segment_key(row['p1'], row['p2'])
            by_geometry[key].append(detail)
            joint, pair = row['joint'], row['branches']
            if len(pair) != 2 or pair[0] == pair[1]:
                raise ValueError('two distinct original owner branches required')
            signs = []
            for branch in pair:
                direction = directions[branch]
                if joint == direction['parent_joint']:
                    signs.append(direction['outward_sign'])
                elif joint == direction['child_joint']:
                    signs.append(-direction['outward_sign'])
                else:
                    raise ValueError('interface joint is not incident to both original owners')
            detail.update(joint=joint, branches=list(pair), outgoing_signs=signs,
                activity=signs[0] == signs[1],
                p1=list(map(str, key[0])), p2=list(map(str, key[1])))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            detail.update(reason='unsupported_owner_interface', detail=str(exc))
            report['skipped'].append(dict(detail))
        report['interfaces'].append(detail)
    for number, row in enumerate(recovery.get('native_contour_track_sources', ())):
        detail = dict(track_index=number, reason='longitudinal_track_boundary')
        try:
            key = _segment_key(row['p1'], row['p2'])
            by_geometry[key].append(detail)
            if row['branch'] not in directions:
                raise ValueError('track has no original allocated branch')
            detail.update(branch=row['branch'], activity=False,
                p1=list(map(str, key[0])), p2=list(map(str, key[1])))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            detail.update(reason='unsupported_track_source', detail=str(exc))
            report['skipped'].append(dict(detail))
        report['tracks'].append(detail)
    sources = {}
    duplicate_ids = set()
    for source in model.sources:
        if source.id in sources:
            duplicate_ids.add(source.id)
        sources[source.id] = source.segment
    mapped_interfaces = set()
    for index, variable in enumerate(model.variables):
        if variable.kind != 'hinge':
            continue
        detail = dict(variable_index=index, variable=variable.id)
        try:
            if not variable.atoms:
                raise ValueError('hinge variable has no original atoms')
            if any(type(atom) is not int or not 0 <= atom < len(model.atoms)
                   for atom in variable.atoms):
                raise ValueError('hinge variable has an invalid original atom index')
            ids = {model.atoms[atom].source_id for atom in variable.atoms}
            if ids & duplicate_ids:
                raise ValueError('ambiguous model source ID')
            requests = set()
            for source_id in sorted(ids):
                source = sources[source_id]
                if source.role != 'hinge':
                    raise ValueError('whole variable includes a non-hinge source')
                rows = by_geometry.get(_segment_key(source.p1, source.p2), ())
                if len(rows) != 1 or 'activity' not in rows[0]:
                    raise ValueError('source has no unique supported true owner interface')
                requests.add(rows[0]['activity'])
                if 'interface_index' in rows[0]:
                    mapped_interfaces.add(('interface', rows[0]['interface_index']))
                else:
                    mapped_interfaces.add(('track', rows[0]['track_index']))
            if len(requests) != 1:
                raise ValueError('whole variable has conflicting owner activity requests')
            if 'inactive' not in variable.values or not any(v != 'inactive' for v in variable.values):
                raise ValueError('variable has no complete active/inactive menu')
            report['activity_by_variable_index'][str(index)] = requests.pop()
        except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
            report['skipped'].append(dict(detail, reason='unsupported_variable', detail=str(exc)))
    for kind, details in (('interface', report['interfaces']), ('track', report['tracks'])):
        for detail in details:
            number = detail[kind + '_index']
            if 'activity' in detail and (kind, number) not in mapped_interfaces:
                report['skipped'].append({kind + '_index': number,
                    'reason': 'nominated_source_has_no_exact_model_source'})
    report['track_count'] = len(report['tracks'])
    report['supported'] = bool(report['activity_by_variable_index'])
    report['complete'] = report['supported'] and not report['skipped']
    report['status'] = ('complete' if report['complete'] else
                        'partial' if report['supported'] else 'unsupported')
    return report

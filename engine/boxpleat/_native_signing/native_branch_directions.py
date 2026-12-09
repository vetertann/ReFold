"""Optional local longitudinal directions on a native tree base.

These constraints select existing whole-hinge states before materialization.
They do not rotate a saved folded pose, prescribe signs, or certify layers.
Each internal edge supplies an oriented attachment frame. Only terminals
collinear with an incident internal edge are constrained. Noncollinear angles
remain a separate articulation requirement; no solution poses are consulted.
"""
from collections import Counter
from fractions import Fraction as Q
import math

from ..internal_edge_allocation_audit import _cross
from .regional_assignment import AssignmentError


def _fail(message):
    raise AssignmentError('branch_directions', message)


def _collinear_sense(first, second):
    cosine = math.cos(math.radians(first-second))
    if abs(abs(cosine)-1) <= 1e-9:
        return 1 if cosine > 0 else -1
    return None


def _root_points(allocation, joints):
    roots, contours = [], []
    for joint in joints:
        rows = [s for s in allocation.get('root_sides', []) if s['joint'] == joint]
        points = [tuple(map(Q, s[p])) for s in rows for p in ('p1', 'p2')]
        if not points:
            _fail('internal edge lacks its complete original joint contour')
        low = tuple(min(p[d] for p in points) for d in (0, 1))
        high = tuple(max(p[d] for p in points) for d in (0, 1))
        segments = [(tuple(map(Q, row['p1'])), tuple(map(Q, row['p2']))) for row in rows]
        if any(a == b or (a[0] != b[0] and a[1] != b[1]) for a, b in segments):
            _fail('original joint contour requires nonzero axial segments')
        straight = (low[0] == high[0]) != (low[1] == high[1])
        midpoint = tuple((a+b)/2 for a, b in zip(low, high))
        # Retain the old straight-bank marker when it belongs to real support.
        # A polyline bounding-box midpoint need not be on the contour at all.
        root = midpoint if straight and any(
            all(min(a[d], b[d]) <= midpoint[d] <= max(a[d], b[d]) for d in (0, 1))
            for a, b in segments) else min(points)
        roots.append(list(map(str, root)))
        contours.append([[list(map(str, a)), list(map(str, b))] for a, b in segments])
    return roots, contours


def _segment_in_polygon(a, b, polygon):
    """Exact endpoints of a segment clipped against a convex actual face."""
    area = sum(p[0]*q[1]-p[1]*q[0] for p, q in zip(polygon, polygon[1:]+polygon[:1]))
    sense = 1 if area > 0 else -1
    low, high = Q(0), Q(1)
    for p, q in zip(polygon, polygon[1:]+polygon[:1]):
        first, last = sense*_cross(p, q, a), sense*_cross(p, q, b)
        change = last-first
        if change == 0:
            if first < 0:
                return []
        elif change > 0:
            low = max(low, -first/change)
        else:
            high = min(high, -first/change)
        if low > high:
            return []
    return [tuple(a[d]+t*(b[d]-a[d]) for d in (0, 1)) for t in (low, high)]


def _legacy_axis(spec):
    if len(spec['axes']) != 1:
        return False
    for contour in spec['axes'][0]['source_root_contours']:
        points = [tuple(map(Q, point)) for segment in contour for point in segment]
        if not any(len({point[d] for point in points}) == 1 for d in (0, 1)):
            return False
    return True


def direction_specification(tree, packing):
    """Derive local frames from topology, directions and original ownership.

    Collinear adjacent semantic axes share oriented folded directions. Other
    axes retain independent flat-base frames: opening their requested angles
    is shaping, rather than a constraint that a flat base can satisfy.
    """
    edges = tree.get('children', [])
    if not edges or len({e['name'] for e in edges}) != len(edges):
        _fail('unique unsegmented tree branches required')
    degree = Counter(node for edge in edges for node in (edge['start'], edge['end']))
    adjacency = {node: set() for node in degree}
    for edge in edges:
        adjacency[edge['start']].add(edge['end'])
        adjacency[edge['end']].add(edge['start'])
    reached, todo = set(), [next(iter(degree))]
    while todo:
        node = todo.pop()
        if node not in reached:
            reached.add(node)
            todo.extend(adjacency[node]-reached)
    if len(reached) != len(degree) or len(edges) != len(degree)-1:
        _fail('directions require one connected acyclic semantic tree')
    joints = {node for node, count in degree.items() if count > 1}
    internal = [e for e in edges if e['start'] in joints and e['end'] in joints]
    if not internal:
        _fail('directions require at least one internal edge')
    if any(not math.isfinite(float(e.get('azimuth_angle', 0))) or
           not math.isfinite(float(e.get('elevation_angle', 0))) for e in edges):
        _fail('semantic directions must be finite')
    if any(abs(float(e.get('elevation_angle', 0))) > 1e-9 for e in edges):
        _fail('terminal-axis directions currently require a planar semantic tree')
    allocations = packing.recovery.get('internal_edge_allocations', [])
    by_name = {a['branch']: a for a in allocations}
    if len(by_name) != len(allocations) or set(by_name) != {e['name'] for e in edges}:
        _fail('complete original branch ownership required')
    axes, terminals = [], []
    internal_names = {edge['name'] for edge in internal}
    for axis in internal:
        river = by_name[axis['name']]
        axis_joints = [axis['start'], axis['end']]
        roots, contours = _root_points(river, axis_joints)
        axes.append(dict(axis_branch=axis['name'], axis_grid_length=river['grid_length'],
            axis_joints=axis_joints, semantic_azimuth=float(axis['azimuth_angle']),
            source_root_points=roots, source_root_contours=contours))
        for edge in edges:
            if edge['name'] in internal_names:
                continue
            endpoints = joints & {edge['start'], edge['end']}
            if len(endpoints) != 1:
                _fail('every remaining branch must be terminal at an original joint')
            joint = next(iter(endpoints))
            if joint not in axis_joints:
                continue
            sense = _collinear_sense(float(edge['azimuth_angle']), float(axis['azimuth_angle']))
            if sense is None:
                continue
            if joint == edge['end']:
                sense = -sense
            allocation = by_name[edge['name']]
            if not allocation.get('owned_rectangles'):
                _fail('terminal branch lacks admitted rectangular ownership')
            terminals.append(dict(branch=edge['name'], joint=joint,
                axis_branch=axis['name'], root_index=axis_joints.index(joint),
                axis_sense=sense, grid_length=allocation['grid_length'],
                rectangles=allocation['owned_rectangles']))
    relations = []
    for i, first in enumerate(axes):
        for second in axes[i+1:]:
            shared = set(first['axis_joints']) & set(second['axis_joints'])
            if not shared:
                continue
            sense = _collinear_sense(first['semantic_azimuth'], second['semantic_azimuth'])
            if sense is not None:
                relations.append(dict(first_axis=first['axis_branch'], second_axis=second['axis_branch'],
                                      joint=next(iter(shared)), axis_sense=sense))
    if not terminals:
        _fail('no terminal is collinear with an incident semantic internal edge')
    spec = dict(axes=axes, axis_relations=relations, terminals=terminals)
    if len(axes) == 1:
        spec.update({key: value for key, value in axes[0].items() if key != 'semantic_azimuth'})
    return spec

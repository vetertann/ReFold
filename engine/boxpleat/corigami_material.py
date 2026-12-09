"""Fresh material ownership and signed-support readback for the COrigami route.

Only the supplied original tree, packing and emitted signed graph are read.
The result describes base geometry, not a layer certificate or folding motion.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import itertools
import json
import math
import time

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from .internal_edge_allocation_audit import _area
from .native_folded_metrics import _convex_material_polygon
from .native_pose_audit import TOL
from .signed_terminal_audit import label_closure, mapped


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('COrigami material readback deadline expired')


def _parts(geometry, kind):
    if geometry.geom_type == kind:
        return [geometry]
    return [p for child in getattr(geometry, 'geoms', ()) for p in _parts(child, kind)]


def _canonical_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _integer(value, name):
    q = Q(str(value))
    _need(q.denominator == 1, name + ' must be integral')
    return int(q)


def _rect_cells(rect, n):
    x, y, w, h = (_integer(rect[k], 'owner rectangle '+k) for k in ('x', 'y', 'width', 'height'))
    _need(0 <= x < x+w <= n and 0 <= y < y+h <= n, 'owner rectangle outside complete square')
    return {(i, j) for i in range(x, x+w) for j in range(y, y+h)}


def _bind_inputs(tree, base, scale, deadline):
    scale = Q(str(scale))
    _need(scale > 0, 'positive source units per grid required')
    rows = tree['children']
    branches = {b['name']: dict(b) for b in rows}
    _need(rows and len(branches) == len(rows), 'unique original semantic branches required')
    prepared = {b['name']: b for b in base['prepared']['children']}
    packed = base['packed']
    source = {b['name']: b for b in packed['design']['source']['children']}
    _need(set(prepared) == set(source) == set(branches), 'packing omits or adds original branches')
    _need(base['signed']['packed'] == packed, 'signed graph is not bound to supplied packing')
    root_edge = base['root_edge']
    _need(root_edge in branches and branches[root_edge]['start'] == tree['root'],
          'distinguished root edge does not start at original root')
    n = _integer(packed['grid_size'], 'square side')
    _need(n > 0, 'positive square side required')
    specs = []
    for name, branch in branches.items():
        _deadline(deadline)
        length = Q(str(branch['length']))
        expected = length/scale
        _need(length > 0 and expected.denominator == 1, 'original length is not an integral grid reach: '+name)
        for actual in (prepared[name], source[name]):
            _need(actual['start'] == branch['start'] and actual['end'] == branch['end'] and
                  Q(str(actual['length'])) == expected, 'prepared/packed source changed original length or endpoints: '+name)
            for field in ('azimuth_angle', 'elevation_angle'):
                _need(Q(str(actual.get(field, 0))) == Q(str(branch.get(field, 0))),
                      'prepared/packed source changed original direction: '+name)
        specs.append(dict(stick=name, start=branch['start'], end=branch['end'],
                          grid_length=int(expected), requested_source_length=str(length)))
    elements = {**packed['flaps'], **packed['rivers']}
    _need(len(elements) == len(packed['flaps'])+len(packed['rivers']), 'duplicate packing element ids')
    _need({e['stick'] for e in elements.values()} == set(branches), 'packing ownership differs from original branches')
    ownership, owner_rectangles = {}, {}
    for key, element in elements.items():
        _deadline(deadline)
        rects = element.get('rects', [element['rect']] if 'rect' in element else [])
        counts = Counter(q for rect in rects for q in _rect_cells(rect, n))
        _need(counts and all(v == 1 for v in counts.values()), 'empty or overlapping element ownership: '+key)
        ownership[key] = set(counts)
        owner_rectangles[key] = dict(stick=element['stick'], rects=rects)
    coverage = Counter(q for cells in ownership.values() for q in cells)
    _need(set(coverage) == {(x, y) for x in range(n) for y in range(n)} and
          all(v == 1 for v in coverage.values()), 'packing ownership does not partition the complete square')
    spec_by_name = {b['stick']: b for b in specs}
    hugging = []
    for key, river in packed['rivers'].items():
        if river.get('kind') != 'hugging':
            continue
        _deadline(deadline)
        paths = [[(_integer(q['x'], 'path x'), _integer(q['y'], 'path y')) for q in path]
                 for path in river['paths']]
        flat = [q for path in paths for q in path]
        expected = spec_by_name[river['stick']]['grid_length']
        _need(paths and all(paths) and len(paths) == expected == river['width'] and
              len(set(flat)) == len(flat) and set(flat) == ownership[key] and
              all(abs(a[0]-b[0])+abs(a[1]-b[1]) == 1 for path in paths for a, b in zip(path, path[1:])),
              'hugging river paths do not preserve original material width: '+key)
        for end in (0, -1):
            cells = [path[end] for path in paths]
            varying = [d for d in (0, 1) if len({q[d] for q in cells}) > 1]
            if expected == 1:
                continue
            _need(len(varying) == 1, 'hugging path endpoint is not a straight cross-section')
            d = varying[0]; values = sorted(q[d] for q in cells)
            _need(values == list(range(values[0], values[-1]+1)) and
                  len({q[1-d] for q in cells}) == 1, 'hugging endpoint cross-section has a gap')
        hugging.append(dict(stick=river['stick'], disjoint_unit_paths=len(paths), owned_cells=len(flat)))
    contours, branch_contours = defaultdict(list), defaultdict(lambda: defaultdict(list))
    for hinge in packed['hinges']:
        _deadline(deadline)
        ids = hinge['elements']
        _need(len(ids) in (1, 2) and all(k in elements for k in ids), 'invalid packing hinge ownership')
        if len(ids) == 1:
            continue
        names = [elements[k]['stick'] for k in ids]
        a, b = [branches[name] for name in names]
        shared = {a['start'], a['end']} & {b['start'], b['end']}
        _need(len(shared) == 1, 'packing hinge does not identify one original semantic joint')
        joint = next(iter(shared))
        contours[joint].append(hinge)
        for name in names:
            branch_contours[name][joint].append(hinge)
    for name, branch in branches.items():
        _need(branch['start'] in branch_contours[name] and
              (branch['end'] not in contours or branch['end'] in branch_contours[name]),
              'original branch lacks complete material attachment contours: '+name)
    return branches, dict(schema='corigami_material_anchors_v1', square_grid=n,
        source_units_per_grid=str(scale), branches=specs, root_edge=root_edge,
        owner_rectangles=owner_rectangles, complete_joint_contours=dict(contours),
        branch_joint_contours={k: dict(v) for k, v in branch_contours.items()},
        complete_disjoint_owner_cells=len(coverage), hugging_supports=hugging)


def _signed_faces(fold, n, deadline):
    raw = np.asarray(fold['vertices_coords'], float)[:, :2]
    _need(raw.ndim == 2 and raw.shape[1] == 2 and np.isfinite(raw).all(), 'invalid emitted source coordinates')
    # The native exact handoff supports this verified lattice; do not silently
    # round arbitrary geometry into a different square or change a physical gate.
    representative = np.round(raw*2)/2
    _need(np.max(abs(raw-representative))/n < TOL, 'source graph has no verified half-grid representative')
    points = [tuple(Q(str(float(v))) for v in row) for row in representative]
    faces = fold['faces_vertices']
    polygons_exact = [_convex_material_polygon(points, ids, Q(n)) for ids in faces]
    _need(sum(map(_area, polygons_exact), Q(0)) == n*n, 'emitted source faces omit or repeat paper')
    xy = raw/n
    polygons = [Polygon(xy[ids]) for ids in faces]
    _need(all(p.is_valid and p.area > 0 for p in polygons) and
          unary_union(polygons).symmetric_difference(box(0, 0, 1, 1)).area < TOL and
          abs(sum(p.area for p in polygons)-1) < TOL, 'emitted faces do not partition the complete square')
    exact_maps, incidence, visits = label_closure(fold, points)
    edges = {tuple(sorted(edge)): label for edge, label in zip(fold['edges_vertices'], fold['edges_assignment'], strict=True)}
    _need(len(edges) == len(fold['edges_vertices']) and set(edges) == set(incidence), 'emitted graph/face edge mismatch')
    for (a, b), ids in incidence.items():
        _deadline(deadline)
        boundary = any(points[a][d] == points[b][d] and points[a][d] in (0, n) for d in (0, 1))
        _need((edges[a, b] == 'B') == boundary and len(ids) == (1 if boundary else 2), 'emitted graph introduces a slit or nonmanifold edge')
    maps, exported = {}, []
    corners = defaultdict(list); maximum_raw_residual = 0.
    for fi, ids in enumerate(faces):
        _deadline(deadline)
        m = exact_maps[fi]
        A = np.asarray([[float(m[0]), float(m[1])], [float(m[2]), float(m[3])]])
        b = np.asarray([float(m[4])/n, float(m[5])/n])
        dst = xy[ids]@A.T+b
        exact_dst = np.asarray([[float(v)/n for v in mapped(m, points[i])] for i in ids])
        maximum_raw_residual = max(maximum_raw_residual, float(np.max(abs(dst-exact_dst))))
        for vi, position in zip(ids, dst, strict=True): corners[vi].append(position)
        maps[fi] = A, b
        exported.append(dict(face=fi, vertices=ids, matrix=A.tolist(), translation=b.tolist(),
            map_grid_exact=[str(v) for v in m], folded_corners_sheet=dst.tolist()))
    gap = max((float(np.linalg.norm(q-qs[0])) for qs in corners.values() for q in qs), default=0.)
    _need(max(maximum_raw_residual, gap) < TOL, 'exact source representatives separate emitted material')
    return polygons, maps, exported, [[str(v) for v in p] for p in points], dict(
        faces=len(faces), vertices=len(points), edges=len(edges), complete_connected_uncut_square=True,
        maximum_raw_exact_residual_sheet=maximum_raw_residual, max_shared_vertex_gap_sheet=gap,
        exact_signed_map_closure=True, exact_map_adjacency_visits=visits)


def _measure_branches(branches, owned, contours, specs, n, scale, deadline):
    reaches, directions = {}, {}
    for name, branch in branches.items():
        _deadline(deadline)
        root = contours[branch['start']]; axis = np.asarray(root['normal_xy']); level = root['longitudinal_level_sheet']
        cloud = np.asarray([q for piece in owned[name] for q in piece['folded_polygon_sheet']])
        values = cloud@axis; low, high = float(min(values)), float(max(values))
        if branch['end'] in contours:
            end = contours[branch['end']]
            _need(abs(abs(float(axis@np.asarray(end['normal_xy'])))-1) < TOL, 'branch banks are not parallel: '+name)
            other = np.asarray([q for row in end['occurrences'] for q in row['folded_segment_sheet']])@axis
            _need(float(np.ptp(other)) < TOL, 'child support has no common longitudinal level: '+name)
            tip = float(other[0])
            _need(max(abs(low-min(level, tip)), abs(high-max(level, tip))) < TOL, 'internal material exceeds or misses original banks: '+name)
        else:
            _need(min(abs(low-level), abs(high-level)) < TOL, 'terminal material straddles or misses complete root: '+name)
            tip = high if abs(low-level) < TOL else low
        actual = abs(tip-level)*n; expected = specs[name]['grid_length']; error = abs(actual-expected)
        _need(error < TOL*n, 'actual signed material reach changed original length: '+name)
        reaches[name] = dict(requested_grid=expected, measured_grid=actual,
            measured_source_units=actual*float(Q(str(scale))), absolute_error_grid=error,
            root_longitudinal_level_sheet=level, tip_or_child_joint_level_sheet=tip,
            complete_owned_longitudinal_range_sheet=[low, high],
            complete_owned_area_grid_squared=sum(Polygon(p['source_polygon_sheet']).area*n*n for p in owned[name]), matches=True)
        directions[name] = (axis*math.copysign(1., tip-level)).tolist()
    relations = []
    for a, b in itertools.combinations(branches.values(), 2):
        if not ({a['start'], a['end']} & {b['start'], b['end']}):
            continue
        def wanted(branch):
            az, el = map(math.radians, (branch.get('azimuth_angle', 0), branch.get('elevation_angle', 0)))
            return np.array([math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el)])
        dot = float(wanted(a)@wanted(b))
        if abs(abs(dot)-1) > TOL:
            continue
        actual = float(np.asarray(directions[a['name']])@np.asarray(directions[b['name']]))
        _need(abs(actual-dot) < TOL, 'signed material fails original axial direction relation')
        relations.append(dict(first=a['name'], second=b['name'], requested_dot=dot, actual_dot=actual, matches=True))
    return reaches, directions, relations


def build_material_readback(tree, base, scale, *, deadline=None):
    """Bind fresh cell ownership and measure every original signed material reach.

    ``scale`` is semantic units per grid unit; ``base['fold']`` uses grid
    coordinates. Failure raises ValueError/TimeoutError before any valid result.
    Returned face/owner/contour coordinates use normalized sheet units, with
    explicit exact grid representatives alongside them for the native handoff.
    """
    _deadline(deadline)
    if 'linear_chain_context' in base:
        from .native_chain_material_readback import build_chain_material_readback
        return build_chain_material_readback(tree, base, scale, deadline=deadline)
    branches, anchors = _bind_inputs(tree, base, scale, deadline)
    n = anchors['square_grid']; fold = base['fold']
    polygons, maps, face_maps, exact_vertices, material = _signed_faces(fold, n, deadline)
    regions = defaultdict(list)
    for entry in anchors['owner_rectangles'].values():
        for rect in entry['rects']:
            regions[entry['stick']].append(box(rect['x']/n, rect['y']/n,
                (rect['x']+rect['width'])/n, (rect['y']+rect['height'])/n))
    regions = {k: unary_union(v) for k, v in regions.items()}
    owned = defaultdict(list)
    for fi, polygon in enumerate(polygons):
        _deadline(deadline)
        area = 0.
        for name, region in regions.items():
            for part in _parts(polygon.intersection(region), 'Polygon'):
                if part.area <= 1e-16:
                    continue
                _need(not part.interiors, 'owner clipping introduced a material hole')
                area += part.area
                src = np.asarray(part.exterior.coords[:-1]); dst = src@maps[fi][0].T+maps[fi][1]
                owned[name].append(dict(face=fi, source_polygon_sheet=src.tolist(), folded_polygon_sheet=dst.tolist()))
        _need(abs(area-polygon.area) < TOL, 'fresh owner regions do not cover complete emitted face')
    _need(set(owned) == set(branches), 'original branch material missing after clipping')
    contours = {}
    for joint, hinges in anchors['complete_joint_contours'].items():
        images, occurrences = [], []
        for hinge in hinges:
            _deadline(deadline)
            segment = np.asarray([[hinge['segment'][key]['x'], hinge['segment'][key]['y']] for key in ('p1', 'p2')], float)/n
            line = LineString(segment); covered = []
            _need(line.length > 0, 'zero-length original joint contour')
            for fi, polygon in enumerate(polygons):
                for part in _parts(line.intersection(polygon), 'LineString'):
                    if part.length <= 1e-16:
                        continue
                    src = np.asarray(part.coords); dst = src@maps[fi][0].T+maps[fi][1]
                    images.extend(dst); covered.append(part)
                    occurrences.append(dict(hinge_id=hinge['id'], face=fi,
                        source_segment_sheet=src.tolist(), folded_segment_sheet=dst.tolist()))
            _need(covered and line.difference(unary_union(covered)).length < TOL, 'uncovered complete original joint contour')
        points = np.asarray(images)
        _need(len(points) >= 2, 'missing complete joint interval: '+joint)
        i, j = max(itertools.combinations(range(len(points)), 2), key=lambda pair:float(np.linalg.norm(points[pair[0]]-points[pair[1]])))
        delta = points[j]-points[i]; diameter = float(np.linalg.norm(delta))
        _need(diameter > TOL, 'collapsed original joint interval: '+joint)
        tangent = delta/diameter; normal = np.asarray([-tangent[1], tangent[0]])
        levels = points@normal; residual = float(np.ptp(levels))
        _need(residual < TOL, 'original joint is not one folded straight support: '+joint)
        contours[joint] = dict(folded_diameter_grid=diameter*n, straightness_residual_sheet=residual,
            tangent_xy=tangent.tolist(), normal_xy=normal.tolist(), longitudinal_level_sheet=float(levels[0]),
            occurrences=occurrences, collapsed_to_point=False)
    specs = {b['stick']: b for b in anchors['branches']}
    reaches, directions, relations = _measure_branches(branches, owned, contours, specs, n, scale, deadline)
    _deadline(deadline)
    return dict(schema='corigami_complete_material_readback_v1', valid=True, n=n, square_grid=n,
        source_units_per_grid=str(Q(str(scale))), source_to_grid_scale=str(1/Q(str(scale))),
        source_fold_sha256=_canonical_hash(fold), original_tree_sha256=_canonical_hash(tree),
        root_edge=base['root_edge'], anchors=anchors, vertices_grid_exact=exact_vertices,
        face_maps=face_maps, owner_pieces=dict(owned), joint_contours=contours,
        branches=reaches, directions=directions, axial_relations=relations, material=material,
        global_layers_checked=False, physical_folding_sequence_proved=False)

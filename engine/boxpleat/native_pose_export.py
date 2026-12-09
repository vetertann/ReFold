"""Export all retained panels and actual endpoint dihedrals as FOLD."""

from collections import defaultdict

from fractions import Fraction as Q

from functools import lru_cache

from pathlib import Path

import json

import math

import numpy as np

def _source_line(a, b):
    """Exact supporting-line key, independent of endpoint order and scale."""
    dx, dy = b[0]-a[0], b[1]-a[1]
    if dx:
        slope = dy/dx
        return (0, slope, a[1]-slope*a[0])
    if dy:
        return (1, a[0])
    raise ValueError('degenerate source material edge')

@lru_cache(maxsize=32)
def _source_edge_index(vertices, edges):
    """Reuse immutable original-source line intervals across local edits.

    Cache keys contain the exact source bytes' coordinates and topology rather
    than a mutable FOLD object's identity. Buckets retain input edge order so
    overlapping collinear source edges keep the original first-match lineage.
    """
    points = [tuple(Q(str(v)) for v in q) for q in vertices]
    lines = defaultdict(list)
    for i, (u, v) in enumerate(edges):
        a, b = points[u], points[v]
        line = _source_line(a, b)
        axis = line[0]
        lines[line].append((min(a[axis], b[axis]), max(a[axis], b[axis]), i))
    return {line: tuple(rows) for line, rows in lines.items()}

class PoseFoldState:
    """Retain exact source graph facts for one shaping request.

    A refinement changes the current graph while old exact edge lineage remains
    reusable. Only the current graph and panel normals are kept. The lineage
    table has a fixed bound and is cleared when the original source changes.
    """
    def __init__(self):
        self.source_key = None
        self.graph_key = None
        self.graph = None
        self.parents = {}
        self.normals = {}

    def prepare(self, pieces, source_fold, provenance):
        source_key = (tuple(tuple(q) for q in provenance['vertices_exact']),
                      tuple(tuple(edge) for edge in source_fold['edges_vertices']))
        if source_key != self.source_key:
            self.source_key = source_key
            self.graph_key = None
            self.parents.clear()
        polygons = tuple(tuple(tuple(q) for q in p['source_polygon_exact']) for p in pieces)
        if polygons != self.graph_key:
            source_index = _source_edge_index(*source_key)
            self.graph = _material_graph(polygons, source_index, self.parents)
            self.graph_key = polygons
        return self.graph

    def panel_normals(self, pieces):
        current = {}
        normals = []
        for piece in pieces:
            xyz = np.asarray(piece['posed_polygon_grid'])
            key = (xyz.dtype.str, xyz.shape, xyz.tobytes())
            normal = self.normals.get(key)
            if normal is None:
                normal = _panel_normal(xyz)
            current[key] = normal
            normals.append(normal)
        self.normals = current
        return normals

def _panel_normal(xyz):
    normal = sum(np.cross(xyz, np.roll(xyz, -1, axis=0)), np.zeros(3))
    return normal / np.linalg.norm(normal)

def _material_graph(polygons, source_index, parents):
    keys = tuple(sorted({q for polygon in polygons for q in polygon},
                        key=lambda q: tuple(Q(v) for v in q)))
    lookup = {q: i for i, q in enumerate(keys)}
    faces = tuple(tuple(lookup[q] for q in polygon) for polygon in polygons)
    incidence = defaultdict(list)
    for fi, face in enumerate(faces):
        for a, b in zip(face, face[1:]+face[:1]):
            incidence[tuple(sorted((a, b)))].append((fi, a, b, face.index(a), face.index(b)))
    edges = []
    for edge, records in incidence.items():
        segment = tuple(keys[i] for i in edge)
        if segment not in parents:
            a, b = (tuple(Q(v) for v in q) for q in segment)
            line = _source_line(a, b)
            axis = line[0]
            lower, upper = sorted((a[axis], b[axis]))
            source_edge = next((i for lo, hi, i in source_index.get(line, ())
                                if lo <= lower and upper <= hi), None)
            if len(parents) < 16384:
                parents[segment] = source_edge
        else:
            source_edge = parents[segment]
        edges.append((edge, tuple(records), source_edge))
    return keys, faces, tuple(edges)

def _rotation(axis, degrees):
    axis = np.asarray(axis, float)
    length = np.linalg.norm(axis)
    if axis.shape != (3,) or not np.isfinite(axis).all() or length < 1e-8:
        raise ValueError('invalid recorded shaping rotation axis')
    axis = axis/length
    radians = math.radians(degrees)
    skew = np.array([[0., -axis[2], axis[1]], [axis[2], 0., -axis[0]],
                     [-axis[1], axis[0], 0.]])
    return (math.cos(radians)*np.eye(3)+(1-math.cos(radians))*np.outer(axis, axis)
            +math.sin(radians)*skew)

def _source_frame(source, positions):
    design = np.column_stack((np.asarray(source, float), np.ones(len(source))))
    matrix, _, rank, _ = np.linalg.lstsq(design, positions, rcond=None)
    frame = np.column_stack((matrix[0], matrix[1], np.cross(matrix[0], matrix[1])))
    if (rank != 3 or not np.isfinite(positions).all()
            or np.max(abs(design@matrix-positions)) >= 1e-8
            or np.max(abs(frame.T@frame-np.eye(3))) >= 1e-8):
        raise ValueError('clipped-source event does not bind rigid source facets')
    return frame

def _clipped_phase_history(pieces, movements):
    """Validate per-atom phase against reverse-replayed actual facet frames.

    A half-turn endpoint loses its approached sign. Retain that recorded sign
    only for an exact source atom whose incoming facets coincide and whose
    endpoint relative frame is the declared source-axis rotation. All other
    source seams must keep their incoming relative rotation. Later refinements
    can split atoms: source geometry, rather than stale local atom IDs, binds
    the current adjacent children.
    """
    methods = ('native_clipped_source_dihedral_propagation', 'native_window_branch_fold')
    if not any(e.get('method') in methods for e in movements):
        return {}
    source = [[tuple(Q(v) for v in q) for q in p['source_polygon_exact']] for p in pieces]
    edges = defaultdict(list)
    for i, polygon in enumerate(source):
        for a, b in zip(polygon, polygon[1:]+polygon[:1]):
            edges[tuple(sorted((a, b)))].append((i, a, b))
    current = [np.asarray(p['posed_polygon_grid'], float) for p in pieces]
    history = {}
    for ordinal in reversed(range(len(movements))):
        event = movements[ordinal]
        if event.get('method') not in methods:
            turn = float(event.get('turn_degrees', 0.))
            if abs(turn) < 1e-8:
                continue
            convention = event.get('rotation_convention')
            axis = event['axis_direction']
            if convention in (None, 'native_y_turn_v1') and axis == [0., 1., 0.]:
                turn = -turn
            elif convention != 'rodrigues_right_hand_v1':
                raise ValueError('unsupported shaping history before clipped-source phase')
            rotation = _rotation(axis, turn)
            pivot = np.asarray(event['axis_point_grid'], float)
            moving = set(event.get('moving_piece_ids', []))
            current = [(xyz-pivot)@rotation+pivot if i in moving else xyz
                       for i, xyz in enumerate(current)]
            continue
        if event.get('facet_transform_convention') != 'incoming_world_to_endpoint_world':
            raise ValueError('clipped-source phase has no supported facet transform convention')
        rows = event.get('facet_transforms', [])
        transforms = {row.get('piece_id'): row for row in rows}
        if (len(transforms) != len(rows) or set(transforms) != set(range(len(pieces)))
                or any(type(row.get('piece_id')) is not int for row in rows)):
            raise ValueError('clipped-source phase transforms do not cover every retained facet')
        rotations, incoming = [], []
        for i, xyz in enumerate(current):
            row = transforms[i]
            rotation, translation = np.asarray(row['rotation_delta'], float), np.asarray(row['translation_delta'], float)
            if (rotation.shape != (3, 3) or translation.shape != (3,)
                    or not np.isfinite(rotation).all() or not np.isfinite(translation).all()
                    or np.max(abs(rotation.T@rotation-np.eye(3))) >= 1e-8
                    or abs(np.linalg.det(rotation)-1.) >= 1e-8):
                raise ValueError('clipped-source phase transform is not a proper rigid map')
            rotations.append(rotation)
            incoming.append((xyz-translation)@rotation)
        before = [_source_frame(polygon, xyz) for polygon, xyz in zip(source, incoming)]
        after = [_source_frame(polygon, xyz) for polygon, xyz in zip(source, current)]
        atoms = []
        for row in event.get('original_source_cut_segments', []):
            a, b = tuple(Q(v) for v in row['p1']), tuple(Q(v) for v in row['p2'])
            angle = row['fold_angle_degrees']
            if (not a < b or type(angle) not in (int, float) or not math.isfinite(angle)
                    or abs(angle) > 180.):
                raise ValueError('invalid clipped-source phase atom')
            atoms.append((a, b, float(angle)))
        if atoms and event.get('source_crease_angle_convention') != 'right_hand_canonical_source_left_to_right':
            raise ValueError('clipped-source phase has no canonical signed source convention')
        coverage = [[] for _ in atoms]
        phases, tangents = {}, {}
        for edge, records in edges.items():
            a, b = edge
            candidates = []
            for k, (u, v, angle) in enumerate(atoms):
                if _source_line(a, b) != _source_line(u, v):
                    continue
                axis = 0 if v[0] != u[0] else 1
                if u[axis] <= a[axis] <= b[axis] <= v[axis]:
                    candidates.append((k, angle, axis))
            if len(candidates) > 1:
                raise ValueError('clipped-source phase has overlapping atom records')
            if candidates and len(records) != 2:
                raise ValueError('clipped-source phase atom is not an interior material seam')
            if len(records) != 2:
                continue
            left = next((i for i, u, v in records if (u, v) == edge), None)
            right = next((i for i, u, v in records if (v, u) == edge), None)
            if left is None or right is None:
                raise ValueError('clipped-source phase requires opposite source-oriented facet edges')
            for q in edge:
                li, ri = source[left].index(q), source[right].index(q)
                if max(np.linalg.norm(current[left][li]-current[right][ri]),
                       np.linalg.norm(incoming[left][li]-incoming[right][ri])) >= 1e-8:
                    raise ValueError('clipped-source phase separates actual shared source occurrences')
            old_relative, new_relative = before[left].T@before[right], after[left].T@after[right]
            if candidates:
                k, angle, axis = candidates[0]
                u, v, _ = atoms[k]
                wanted = _rotation([float(v[0]-u[0]), float(v[1]-u[1]), 0.], angle)
                if (np.max(abs(old_relative-np.eye(3))) >= 1e-8
                        or np.max(abs(new_relative-wanted)) >= 1e-8):
                    raise ValueError('clipped-source phase disagrees with actual incoming or endpoint facet frames')
                phases[edge] = -angle  # FOLD CCW-left phase is opposite canonical left-to-right.
                coverage[k].append((a[axis], b[axis]))
            elif np.max(abs(old_relative-new_relative)) >= 1e-8:
                raise ValueError('clipped-source event changed an unrecorded source dihedral')
            # Tangents are source oriented in _history_half_turn's first face.
            for i, u, v in records:
                tangents[i, edge] = current[i][source[i].index(v)]-current[i][source[i].index(u)]
        for (a, b, _), intervals in zip(atoms, coverage):
            axis = 0 if b[0] != a[0] else 1
            end = a[axis]
            for lo, hi in sorted(intervals):
                if lo != end:
                    raise ValueError('clipped-source phase atom is not completely bound to material seams')
                end = hi
            if end != b[axis]:
                raise ValueError('clipped-source phase atom escapes actual material seams')
        history[ordinal] = dict(phases=phases, tangents=tangents)
        current = incoming
    return history

def _history_half_turn(records, pieces, movements, source_angle, clipped_history=None,
                       prepared_history=None):
    """Resolve the sign lost at sin(pi)=0 from signed retained-material edits.

    Relative dihedral changes only when exactly one adjacent panel moves.
    Its sign follows the SOURCE-oriented edge tangent in the current frame,
    so one crease pulled through reflected base layers alternates M/V.
    """
    prepared_history = {} if prepared_history is None else prepared_history
    (i, a, b), (j, _, _) = records
    if not movements:
        return source_angle if source_angle is not None and abs(abs(source_angle)-180.) < 1e-7 else None
    first = pieces[i]
    if 'flat_polygon_grid' not in first:
        return None
    # The caller supplies local indices to avoid any geometric nearest match.
    tangent = np.asarray(first['flat_polygon_grid'][b])-first['flat_polygon_grid'][a]
    tangent /= np.linalg.norm(tangent)
    angle = 0. if source_angle is None else float(source_angle)
    touched = source_angle is not None
    edge = (tuple(sorted(tuple(Q(v) for v in first['source_polygon_exact'][k]) for k in (a, b)))
            if clipped_history else None)
    for ordinal, event in enumerate(movements):
        clipped = (clipped_history or {}).get(ordinal)
        if clipped is not None:
            if edge in clipped['phases']:
                angle = clipped['phases'][edge]
                touched = True
            tangent = clipped['tangents'][i, edge].copy()
            tangent /= np.linalg.norm(tangent)
            continue
        if abs(event.get('turn_degrees', 0.)) < 1e-8:
            continue
        prepared = prepared_history.setdefault(ordinal, {})
        if 'moving' not in prepared:
            prepared['moving'] = set(event.get('moving_piece_ids', []))
        moving = prepared['moving']
        left, right = i in moving, j in moving
        if not left and not right:
            continue
        if 'axis_direction' not in event or 'turn_degrees' not in event:
            return None
        raw_axis = event['axis_direction']
        if isinstance(raw_axis, (tuple, list)):
            if 'axis' not in prepared:
                axis = np.asarray(raw_axis, float)
                axis /= np.linalg.norm(axis)
                prepared['axis'] = axis
            axis = prepared['axis']
        else:
            axis = np.asarray(raw_axis, float)
            axis /= np.linalg.norm(axis)
        turn = float(event['turn_degrees'])
        convention = event.get('rotation_convention')
        if convention in (None, 'native_y_turn_v1'):
            # The retained parallel-y motion predates arbitrary axes and uses
            # _turn's opposite sine convention, as does its existing replay.
            if event['axis_direction'] != [0., 1., 0.]:
                return None
            turn = -turn
        elif convention != 'rodrigues_right_hand_v1':
            return None
        if left != right:
            along = float(np.dot(tangent, axis))
            if abs(abs(along)-1.) >= 1e-8:
                return None  # Moving a shared seam about a different axis is unresolved.
            angle += (1. if left else -1.)*along*turn
            touched = True
        if left:
            trig_key = ('trig', turn)
            if trig_key not in prepared:
                radians = math.radians(turn)
                prepared[trig_key] = math.cos(radians), math.sin(radians)
            cosine, sine = prepared[trig_key]
            tangent = (cosine*tangent + sine*np.cross(axis, tangent)
                       +(1-cosine)*np.dot(axis, tangent)*axis)
    if not touched or abs(abs((angle+180.)%360.-180.)-180.) >= 1e-7:
        return None
    # Preserve the approached side at an odd half turn; no arbitrary endpoint
    # normal cross product or reassignment search chooses its M/V label.
    wrapped = (angle+180.)%360.-180.
    return math.copysign(180., angle if abs(abs(wrapped)-180.) < 1e-7 else wrapped)

def native_pose_folds(data, source_fold, provenance, *, reuse=None):
    """Build the exact same material CP and endpoint used by saved export."""
    pieces = data['pieces']
    if reuse is None:
        source_index = _source_edge_index(tuple(tuple(q) for q in provenance['vertices_exact']),
                                         tuple(tuple(edge) for edge in source_fold['edges_vertices']))
        polygons = tuple(tuple(tuple(q) for q in p['source_polygon_exact']) for p in pieces)
        keys, graph_faces, edges = _material_graph(polygons, source_index, {})
        normals = [_panel_normal(np.asarray(p['posed_polygon_grid'])) for p in pieces]
    else:
        keys, graph_faces, edges = reuse.prepare(pieces, source_fold, provenance)
        normals = reuse.panel_normals(pieces)
    faces = [list(face) for face in graph_faces]
    positions = {}
    for face, p in zip(faces, pieces):
        xyz = np.asarray(p['posed_polygon_grid'])
        for v, point in zip(face, xyz):
            positions.setdefault(v, point.tolist())
    clipped_history = _clipped_phase_history(pieces, data.get('movements', []))
    prepared_history = {}
    ev, assignments, angles, lineage = [], [], [], []
    for edge, records, source_edge in edges:
        ev.append(list(edge))
        if len(records) == 1:
            angle, assignment = 0., 'B'
        else:
            (i, a, b, _, _), (j, _, _, _, _) = records
            tangent = np.asarray(positions[b])-positions[a]
            tangent /= np.linalg.norm(tangent)
            angle = math.degrees(math.atan2(float(np.dot(np.cross(normals[i], tangent), normals[j])),
                                            float(np.dot(normals[i], normals[j]))))
            unresolved = False
            if abs(abs(angle)-180) < 1e-7:
                source_angle = (source_fold['edges_foldAngle'][source_edge]
                                if source_edge is not None else None)
                # Translate global vertex IDs to exact source-local positions.
                local_records = [(fi, u, v) for fi, _, _, u, v in records]
                transported = _history_half_turn(local_records, pieces, data.get('movements', []), source_angle,
                                                clipped_history, prepared_history)
                unresolved = transported is None
                if not unresolved:
                    angle = transported
            assignment = 'U' if unresolved else 'F' if abs(angle) < 1e-8 else 'V' if angle > 0 else 'M'
        assignments.append(assignment)
        angles.append(angle)
        lineage.append(dict(source_edge=source_edge, original_faces=[pieces[r[0]]['source_face'] for r in records],
                            added_shaping_crease=source_edge is None and assignment not in ('F', 'B')))
    common = dict(file_spec=1.2, file_creator='native request-driven material shaper',
                  faces_vertices=faces, edges_vertices=ev, edges_assignment=assignments, edges_foldAngle=angles,
                  faces_source_face=[p['source_face'] for p in pieces], faces_owner=[p['owner'] for p in pieces],
                  material_vertices_coords_exact=[list(q) for q in keys], edges_lineage=lineage,
                  native_pose_status=data['status'], native_pose_valid=data['valid'],
                  native_coordinate_units='grid', native_square_grid=data['square_grid'],
                  native_grid_units_per_semantic_unit=data['grid_scale'],
                  native_layer_claim=(
                      'Original certificate applies to source base. Internal shaping bends have endpoint material checks; a physical folding sequence and shaped global layers are unverified.'
                      if data.get('mode') == 'geometric' else
                      'Original certificate applies to source base. Pose has continuous zero-thickness geometric checks; no new global flat layer or finite thickness claim.'))
    shaped = dict(common, vertices_coords=[positions[i] for i in range(len(keys))], frame_classes=['foldedForm'], frame_attributes=['3D'])
    cp = dict(common, vertices_coords=[[float(Q(v)) for v in q] for q in keys], frame_classes=['creasePattern'], frame_attributes=['2D'])
    return shaped, cp

def export_native_pose(pose_path, source_fold, provenance, *, reuse=None):
    data = json.loads(Path(pose_path).read_text())
    pieces = data['pieces']
    shaped, cp = native_pose_folds(data, source_fold, provenance, reuse=reuse)
    base = Path(pose_path).parent
    shaped_path, cp_path = base/'native_shaped.fold', base/'native_shaping_pattern.fold'
    for path, value in ((shaped_path, shaped), (cp_path, cp)):
        path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    reopened = json.loads(shaped_path.read_text())
    readback = np.asarray(reopened['vertices_coords'])
    error = 0.
    for ids, expected in zip(reopened['faces_vertices'], pieces):
        error = max(error, float(np.max(abs(readback[ids]-np.asarray(expected['posed_polygon_grid'])))))
    if error > 1e-8:
        raise ValueError('exported FOLD shared positions differ from validated raw panel occurrences')
    return dict(maximum_exported_fold_occurrence_error_grid=error, shaped_fold_path=str(shaped_path.resolve()), shaping_pattern_path=str(cp_path.resolve()),
                added_shaping_crease_segments=sum(r['added_shaping_crease'] for r in shaped['edges_lineage']),
                retained_piece_count=len(pieces), retained_vertex_count=len(shaped['vertices_coords']))

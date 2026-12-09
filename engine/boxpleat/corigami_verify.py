"""Reopen the complete serialized square and measure original semantic edges.

The verifier consumes no construction object or saved example metadata. Base
layer replay, local endpoint checks and physical motion are separate claims.
"""
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
import math
from pathlib import Path
import time

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

TOL = 1e-8


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _deadline(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('artifact verification exhausted the shared deadline')


def _read(path):
    return json.loads(Path(path).read_text())


def _hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def _original_edges(tree):
    rows = tree['children']
    _need(isinstance(rows, list) and rows, 'original semantic tree has no edges')
    edges = {r['name']: r for r in rows}
    _need(len(edges) == len(rows), 'original semantic edge names are not unique')
    for row in rows:
        _need(all(k in row for k in ('start', 'end', 'length')), 'original edge lacks endpoints or length')
        values = [float(row['length']), float(row.get('azimuth_angle', 0)), float(row.get('elevation_angle', 0))]
        _need(all(math.isfinite(v) for v in values) and values[0] > 0 and abs(values[2]) <= 90,
              'original edge has an invalid length or target')
    return edges


def _partition(polygons, n):
    _need(polygons and all(p.is_valid and p.area > 0 for p in polygons), 'invalid retained source polygon')
    area = float(sum(p.area for p in polygons))
    difference = float(unary_union(polygons).symmetric_difference(box(0, 0, n, n)).area)
    _need(abs(area-n*n) < TOL and difference < TOL, 'retained panels do not cover the complete square exactly once')
    return dict(valid=True, material_area_grid_squared=area, square_difference_area_grid_squared=difference)


def _source_faces(pieces, signed, n, deadline):
    vertices = np.asarray(signed['vertices_coords'], float)[:, :2]*n
    retained = defaultdict(list)
    for p in pieces:
        retained[p['source_face']].append(Polygon(p['source_polygon_grid']))
    _need(set(retained) == set(range(len(signed['faces_vertices']))), 'source face IDs are missing or invented')
    maximum = 0.
    for i, face in enumerate(signed['faces_vertices']):
        _deadline(deadline)
        original = Polygon(vertices[face])
        parts = retained[i]
        difference = float(original.symmetric_difference(unary_union(parts)).area)
        error = max(difference, abs(sum(p.area for p in parts)-original.area))
        maximum = max(maximum, error)
        _need(original.is_valid and original.area > 0 and error < TOL,
              'retained panels change original signed source face '+str(i))
    return dict(valid=True, original_face_count=len(retained), maximum_source_face_area_error_grid_squared=maximum)


def _source_charts(pieces, signed, n, deadline):
    """Bind all retained flat charts to actual signed crease activity."""
    from .signed_terminal_audit import label_closure, mapped
    points = [tuple(Fraction(str(float(v*n))).limit_denominator(10**9) for v in q[:2])
              for q in signed['vertices_coords']]
    maps, _, _ = label_closure(signed, points)
    first = next(p for p in pieces if p['source_face'] == 0)
    source = np.asarray(first['source_polygon_grid'], float)
    flat = np.asarray(first['flat_polygon_grid'], float)
    basis = np.column_stack((source, np.ones(len(source))))
    gauge, _, rank, _ = np.linalg.lstsq(basis, flat, rcond=None)
    _need(rank == 3 and float(np.max(abs(gauge[:2]@gauge[:2].T-np.eye(2)))) < TOL,
          'saved base chart has no common isometric gauge')
    maximum = 0.
    for piece in pieces:
        _deadline(deadline)
        folded = np.asarray([[float(v) for v in mapped(maps[piece['source_face']], tuple(Fraction(v) for v in q))]
                             for q in piece['source_polygon_exact']])
        expected = np.column_stack((folded, np.ones(len(folded))))@gauge
        maximum = max(maximum, float(np.max(abs(expected-np.asarray(piece['flat_polygon_grid'], float)))))
    _need(maximum < TOL, 'saved flat material charts disagree with actual signed CP activity')
    return dict(valid=True, maximum_signed_chart_error_grid=maximum)


def _export(fold, pieces, field, n):
    vertices = np.asarray(fold['vertices_coords'], float)
    _need(vertices.ndim == 2 and vertices.shape[1] in (2, 3) and np.isfinite(vertices).all(), 'invalid exported vertices')
    faces = fold['faces_vertices']
    _need(len(faces) == len(pieces), 'exported face count differs from retained panels')
    incidence = defaultdict(list)
    coordinate_error = 0.
    for i, (ids, piece) in enumerate(zip(faces, pieces)):
        q = np.asarray(piece[field], float)
        actual = vertices[ids]
        _need(actual.shape == (len(q), q.shape[1]), 'exported panel dimension or corner count differs')
        coordinate_error = max(coordinate_error, float(np.max(abs(actual-q))))
        _need(fold['faces_source_face'][i] == piece['source_face'] and fold['faces_owner'][i] == piece['owner'],
              'exported source-face or owner identity differs')
        for u, v in zip(ids, ids[1:]+ids[:1]):
            incidence[tuple(sorted((u, v)))].append(i)
    _need(coordinate_error < TOL, 'exported coordinates differ from actual serialized endpoint')
    edges = [tuple(sorted(e)) for e in fold['edges_vertices']]
    _need(len(edges) == len(set(edges)) and set(incidence) == set(edges), 'exported edges do not equal actual face boundaries')
    _need(len(edges) == len(fold['edges_assignment']), 'exported sign count differs from edge count')
    assignments = dict(zip(edges, fold['edges_assignment']))
    adjacency = defaultdict(set)
    for edge, ids in incidence.items():
        _need(len(ids) == (1 if assignments[edge] == 'B' else 2), 'exported edge is nonmanifold or has an incorrect boundary sign')
        if len(ids) == 2:
            a, b = ids
            adjacency[a].add(b)
            adjacency[b].add(a)
        elif field == 'source_polygon_grid':
            a, b = vertices[list(edge)]
            _need(any(abs(a[k]-b[k]) < TOL and (abs(a[k]) < TOL or abs(a[k]-n) < TOL) for k in (0, 1)),
                  'exported source CP has an interior slit')
    seen, todo = set(), [0]
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(adjacency[i]-seen)
    _need(len(seen) == len(faces), 'exported source faces are disconnected')
    _need(len(vertices)-len(edges)+len(faces) == 1, 'exported square topology is not a disk')
    result = dict(valid=True, faces=len(faces), vertices=len(vertices), maximum_coordinate_error_grid=coordinate_error,
                  connected_faces=len(seen), edge_incidence_valid=True)
    if field == 'source_polygon_grid':
        result.update(_partition([Polygon(vertices[face]) for face in faces], n))
    return result


def _export_signs(actual, expected):
    """Bind printed assignments and angles to freshly measured facet geometry."""
    def records(fold):
        keys = [tuple(Fraction(v) for v in q) for q in fold['material_vertices_coords_exact']]
        edges = [tuple(sorted((keys[a], keys[b]))) for a, b in fold['edges_vertices']]
        _need(len(edges) == len(set(edges)), 'duplicate exported material edge')
        _need(len(edges) == len(fold['edges_foldAngle']), 'exported fold-angle count differs')
        return {e: (label, float(angle)) for e, label, angle in
                zip(edges, fold['edges_assignment'], fold['edges_foldAngle'])}
    measured, wanted = records(actual), records(expected)
    _need(set(measured) == set(wanted), 'exported signed material edges differ from measured endpoint')
    for edge, (label, angle) in wanted.items():
        printed_label, printed_angle = measured[edge]
        _need(printed_label == label and math.isfinite(printed_angle) and abs(printed_angle-angle) < TOL,
              'exported crease assignment or fold angle differs from measured endpoint')
    return dict(valid=True, measured_edge_count=len(wanted), assignments_and_angles_match=True)


def _measure_edges(tree, pose, scale, deadline):
    original = _original_edges(tree)
    _need(set(pose['branches']) == set(original), 'endpoint branches do not equal the original semantic edges')
    _need({p['owner'] for p in pose['pieces']} == set(original), 'retained owner IDs do not equal original edges')
    anchor = pose['anchor_branch']
    _need(anchor in original, 'endpoint anchor is not an original edge')
    anchor_azimuth = float(original[anchor].get('azimuth_angle', 0))
    _need(abs(float(pose['anchor_semantic_azimuth'])-anchor_azimuth) < TOL, 'endpoint anchor angle differs from original tree')
    _need(pose.get('semantic_plane_axes') == [0, 1], 'unsupported semantic endpoint coordinate plane')
    rows, joint_levels = [], defaultdict(list)
    for name, edge in original.items():
        _deadline(deadline)
        spec = pose['branches'][name]
        _need(all(spec.get(k) == edge[k] for k in ('start', 'end')), 'endpoint branch changes original semantic endpoints')
        root, tip = float(spec['root_level_grid']), float(spec['tip_level_grid'])
        semantic_sign = spec.get('semantic_direction_sign', 1)
        _need(semantic_sign in (-1, 1) and root != tip, 'invalid material support orientation')
        joint_levels[edge['start']].append(root if semantic_sign == 1 else tip)
        joint_levels[edge['end']].append(tip if semantic_sign == 1 else root)
        intervals, directions = [], []
        for piece in pose['pieces']:
            if piece['owner'] != name:
                continue
            flat = np.asarray(piece['flat_polygon_grid'], float)
            xyz = np.asarray(piece['posed_polygon_grid'], float)
            lo, hi = float(min(flat[:, 0])), float(max(flat[:, 0]))
            intervals.append((lo, hi))
            # The shaped material tangent is measured at the physical distal
            # support; semantic arrow reversal changes its sign, not its site.
            if np.any(abs(flat[:, 0]-tip) < TOL):
                basis = np.column_stack((flat[:, :2], np.ones(len(flat))))
                fit, _, rank, _ = np.linalg.lstsq(basis, xyz, rcond=None)
                _need(rank == 3 and float(np.max(abs(basis@fit-xyz))) < TOL, 'emitted distal facet is not rigid')
                directions.append(math.copysign(1., tip-root)*semantic_sign*fit[0])
        merged = []
        for lo, hi in sorted(intervals):
            if merged and lo <= merged[-1][1]+TOL:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        _need(merged and abs(merged[0][0]-min(root, tip)) < TOL and abs(merged[-1][1]-max(root, tip)) < TOL,
              'actual retained material misses or exceeds declared branch supports')
        measured = sum(hi-lo for lo, hi in merged)
        requested = float(edge['length'])*scale
        az = math.radians(float(edge.get('azimuth_angle', 0))-anchor_azimuth)
        el = math.radians(float(edge.get('elevation_angle', 0)))
        target = np.array([math.cos(az)*math.cos(el), math.sin(az)*math.cos(el), math.sin(el)])
        errors = [float(np.linalg.norm(direction-target)) for direction in directions]
        rows.append(dict(branch=name, start=edge['start'], end=edge['end'], requested_length=float(edge['length']),
                         requested_length_grid=requested, measured_material_length_grid=measured,
                         measured_material_length=measured/scale, length_matches=bool(abs(measured-requested) < TOL),
                         requested_azimuth_degrees=float(edge.get('azimuth_angle', 0)),
                         requested_elevation_degrees=float(edge.get('elevation_angle', 0)),
                         requested_direction_xyz=target.tolist(), measured_distal_directions_xyz=[v.tolist() for v in directions],
                         distal_facet_count=len(directions), maximum_direction_error_norm=max(errors) if errors else None,
                         direction_matches=bool(errors and max(errors) < TOL)))
    _need(all(max(levels)-min(levels) < TOL for levels in joint_levels.values()), 'original semantic joint has inconsistent flat material attachment levels')
    return rows


def verify_corigami_result(tree_path, signed_fold_path, pose_path, shaped_fold_path, cp_fold_path, *,
                           square_grid, grid_scale, base_proof_path=None, base_proof_sha256=None,
                           output_path=None, deadline_monotonic=None):
    """Measure saved outputs against original edges; return a JSON-safe receipt.

    ``signed_fold_path`` uses a normalized [0,1] source square. Endpoint and
    exported FOLD coordinates use grid units. ``grid_scale`` is grid units per
    semantic length unit. A supplied replayable base proof is required for full
    acceptance, together with its independently published ``base_proof_sha256``
    completeness anchor; a geometric endpoint never establishes shaped layers
    or motion.
    """
    started = time.perf_counter()
    result = dict(schema='corigami_saved_output_verification_v1', valid=False, status='FAILED',
                  base_global_proof=dict(checked=False, valid=False), posed_local_geometry=dict(valid=False),
                  edges=[], physical_folding_sequence_proved=False, shaped_global_layers_checked=False,
                  length_interpretation='Retained longitudinal material extent; bent root-to-tip chords may be shorter.')
    try:
        _deadline(deadline_monotonic)
        n, scale = float(square_grid), float(grid_scale)
        _need(math.isfinite(n) and n > 0 and math.isfinite(scale) and scale > 0, 'invalid square size or semantic scale')
        paths = dict(tree=tree_path, signed_fold=signed_fold_path, pose=pose_path,
                     shaped_fold=shaped_fold_path, cp_fold=cp_fold_path)
        if base_proof_path is not None:
            paths['base_proof'] = base_proof_path
        result['input_sha256'] = {k: _hash(v) for k, v in paths.items()}
        tree, signed, pose = _read(tree_path), _read(signed_fold_path), _read(pose_path)
        _need(abs(float(pose['square_grid'])-n) < TOL and abs(float(pose['grid_scale'])-scale) < TOL,
              'serialized endpoint changes requested square or scale')
        pieces = pose['pieces']
        material = _partition([Polygon(p['source_polygon_grid']) for p in pieces], n)
        material['source_faces'] = _source_faces(pieces, signed, n, deadline_monotonic)
        material['signed_charts'] = _source_charts(pieces, signed, n, deadline_monotonic)
        occurrences = defaultdict(list)
        maximum_error = flat_error = 0.
        for p in pieces:
            _deadline(deadline_monotonic)
            source = np.asarray(p['source_polygon_grid'], float)
            exact = np.asarray([[float(Fraction(v)) for v in q] for q in p['source_polygon_exact']])
            flat, xyz = np.asarray(p['flat_polygon_grid'], float), np.asarray(p['posed_polygon_grid'], float)
            _need(source.shape == exact.shape and source.ndim == 2 and source.shape[1] == 2 and
                  flat.shape == xyz.shape == (len(source), 3) and np.isfinite(flat).all() and np.isfinite(xyz).all() and
                  float(np.max(abs(source-exact))) < TOL, 'invalid serialized material coordinates')
            for i, j in combinations(range(len(source)), 2):
                length = np.linalg.norm(source[i]-source[j])
                maximum_error = max(maximum_error, abs(float(length-np.linalg.norm(xyz[i]-xyz[j]))))
                flat_error = max(flat_error, abs(float(length-np.linalg.norm(flat[i]-flat[j]))))
            for q, point in zip(p['source_polygon_exact'], xyz):
                occurrences[tuple(Fraction(v) for v in q)].append(point)
        seam = max((float(np.linalg.norm(a-b)) for points in occurrences.values() for a, b in combinations(points, 2)), default=0.)
        _need(max(maximum_error, flat_error, seam) < TOL, 'actual retained material loses isometry or shared source continuity')
        material.update(maximum_panel_distance_error_grid=maximum_error, maximum_flat_distance_error_grid=flat_error,
                        maximum_shared_vertex_gap_grid=seam)
        result['material'] = material
        result['edges'] = _measure_edges(tree, pose, scale, deadline_monotonic)
        result['requested_direction_count'] = len(result['edges'])
        result['attained_direction_count'] = sum(r['direction_matches'] for r in result['edges'])
        result['retained_length_count'] = sum(r['length_matches'] for r in result['edges'])
        posed_fold, cp_fold = _read(shaped_fold_path), _read(cp_fold_path)
        result['exports'] = dict(posed=_export(posed_fold, pieces, 'posed_polygon_grid', n),
                                 cp=_export(cp_fold, pieces, 'source_polygon_grid', n))
        _deadline(deadline_monotonic)
        # Reconstruct the admitted local-check input from serialized facets,
        # rather than accepting the shaper's reported boolean.
        from .native_local_foldability import audit_local_shaping
        source_vertices = [[str(Fraction(str(float(v*n))).limit_denominator(10**9)) for v in q[:2]]
                           for q in signed['vertices_coords']]
        source_fold = dict(signed, edges_foldAngle=[180. if a == 'V' else -180. if a == 'M' else 0.
                                                  for a in signed['edges_assignment']])
        bound = dict(n=n, scale=scale, fold=source_fold, provenance=dict(vertices_exact=source_vertices),
                     pieces=[dict(source_face=p['source_face'], owner=p['owner'],
                                  source=[tuple(Fraction(v) for v in q) for q in p['source_polygon_exact']],
                                  flat=np.asarray(p['flat_polygon_grid'], float)) for p in pieces])
        result['posed_local_geometry'] = audit_local_shaping(bound, [np.asarray(p['posed_polygon_grid'], float) for p in pieces],
                                                            movements=pose.get('movements', []))
        from .native_pose_export import native_pose_folds
        measured_posed, measured_cp = native_pose_folds(pose, source_fold, bound['provenance'])
        result['exports']['posed']['signs'] = _export_signs(posed_fold, measured_posed)
        result['exports']['cp']['signs'] = _export_signs(cp_fold, measured_cp)
        if base_proof_path is not None:
            _deadline(deadline_monotonic)
            from .layer_certificate import read_layer_certificate
            replay = read_layer_certificate(base_proof_path, signed, expected_certificate_sha256=base_proof_sha256)
            result['base_global_proof'] = dict(checked=True, valid=replay['replay']['valid'],
                                               certificate_sha256=replay['sha256'], replay=replay['replay'])
        _deadline(deadline_monotonic)
        _need(result['posed_local_geometry']['valid'], 'reopened endpoint fails local geometry/crease checks')
        _need(result['base_global_proof']['valid'], 'base global layer proof is absent or does not replay')
        _need(all(r['length_matches'] and r['direction_matches'] for r in result['edges']),
              'reopened endpoint misses an original material length or requested direction')
        _need(result['input_sha256'] == {k: _hash(v) for k, v in paths.items()}, 'serialized inputs changed during verification')
        result.update(valid=True, status='PASS_COMPLETE_SQUARE_LENGTHS_AND_DIRECTIONS')
    except (OSError, ValueError, KeyError, TypeError, IndexError, TimeoutError, np.linalg.LinAlgError) as error:
        result['first_failure'] = str(error)
        if isinstance(error, TimeoutError):
            result['status'] = 'UNKNOWN_DEADLINE'
    result['wall_seconds'] = time.perf_counter()-started
    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result

"""Admit a freshly constructed signed base and shape its original tree exactly.

The optional cross-engine route uses the ordinary native layer and geometric
kernels. It never substitutes a geometric endpoint for a physical motion proof.
Only the verified half-grid, axis-parallel material class is admitted here.
"""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
import json
import math
import time

import numpy as np

from .native_pose import PoseStop, _deadline, _material_topology, _requests, _run
from .native_pose_frame import derive_parallel_joint_frame, derive_terminal_frame
from .signed_terminal_audit import label_closure

TOL = 1e-8


def _need(value, message):
    if not value:
        raise ValueError(message)


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def _half_grid(value):
    raw = np.asarray(value, dtype=float)
    _need(raw.size and np.isfinite(raw).all(), 'material coordinates must be finite and nonempty')
    exact = np.round(raw*2)/2
    _need(np.max(abs(raw-exact)) < TOL,
          'signed material is outside the verified half-grid handoff class')
    return exact


def _physical_hierarchy(tree, branches, joint_images):
    """Root at the actual finite joint, preserving every semantic arrow."""
    adjacency = defaultdict(list)
    for name, branch in branches.items():
        adjacency[branch['start']].append(name)
        adjacency[branch['end']].append(name)
    root = tree.get('root')
    _need(root in adjacency, 'original tree root is absent')
    if root not in joint_images:
        _need(len(adjacency[root]) == 1, 'root has no finite material attachment')
        edge = branches[adjacency[root][0]]
        root = edge['end'] if edge['start'] == root else edge['start']
    _need(root in joint_images, 'source has no supported finite root joint')
    seen, pending, specs = {root}, [(root, None)], {}
    while pending:
        node, parent = pending.pop()
        for name in adjacency[node]:
            if name == parent:
                continue
            branch = branches[name]
            tip = branch['end'] if branch['start'] == node else branch['start']
            _need(tip not in seen, 'original tree is cyclic or has parallel edges')
            seen.add(tip)
            specs[name] = dict(material_root_joint=node, material_tip_semantic_node=tip,
                               semantic_direction_sign=1 if branch['start'] == node else -1,
                               parent=parent)
            pending.append((tip, name))
    _need(set(specs) == set(branches), 'original tree is disconnected')
    return specs


def _bind_material(tree, base, material, scale, fold, order, deadline):
    _deadline(deadline)
    n = material['square_grid']
    vertices = _half_grid(np.asarray(fold['vertices_coords'], dtype=float)[:, :2]*n)
    branches = {b['name']: dict(b) for b in tree['children']}
    _need(branches and len(branches) == len(tree['children']), 'original branches must have unique identities')
    root_edge = base.get('root_edge')
    _need(root_edge in branches, 'prepared root edge is not an original branch')
    # Frame helpers choose their first supported original anchor. Prefer the
    # prepared root edge without inventing a distinguished semantic name.
    branches = {name: branches[name] for name in [root_edge, *[k for k in branches if k != root_edge]]}
    raw_maps = material['face_maps']
    _need(len(raw_maps) == len(fold['faces_vertices']), 'incomplete material face maps')
    source_maps, _, _ = label_closure(fold, [tuple(Q(str(float(v))) for v in row) for row in vertices])
    maps = []
    for fi, row in enumerate(raw_maps):
        _deadline(deadline)
        _need(row['face'] == fi and row['vertices'] == fold['faces_vertices'][fi], 'source face identity changed')
        raw_matrix = np.asarray(row['matrix'], dtype=float)
        matrix = np.round(raw_matrix)
        offset = _half_grid(np.asarray(row['translation'], dtype=float)*n)
        _need(np.max(abs(matrix-raw_matrix)) < TOL and np.array_equal(matrix@matrix.T, np.eye(2)),
              'source face chart is not an exact axial isometry')
        corners = vertices[fold['faces_vertices'][fi]]@matrix.T+offset
        _need(np.max(abs(corners-np.asarray(row['folded_corners_sheet'])*n)) < TOL,
              'exact face chart differs from emitted signed corners')
        exact_map = tuple(Q(str(float(v))) for v in (*matrix[0], *matrix[1], *offset))
        _need(exact_map == source_maps[fi], 'material face map differs from actual signed-source closure')
        maps.append(exact_map)
    _need(set(material['owner_pieces']) == set(branches), 'ownership does not cover exactly the original branches')
    pieces = []
    for owner, rows in material['owner_pieces'].items():
        _need(rows, 'original branch has no material: '+owner)
        for row in rows:
            _deadline(deadline)
            src = _half_grid(np.asarray(row['source_polygon_sheet'])*n)
            fi = row['face']
            _need(type(fi) is int and 0 <= fi < len(maps), 'owner clip refers to an absent face')
            matrix = np.asarray(maps[fi][:4], dtype=float).reshape(2, 2)
            offset = np.asarray(maps[fi][4:], dtype=float)
            _need(np.max(abs(src@matrix.T+offset-np.asarray(row['folded_polygon_sheet'])*n)) < TOL,
                  'exact owner chart differs from actual signed material')
            pieces.append(dict(id=len(pieces), source_face=fi, owner=owner,
                source=[tuple(Q(str(float(v))) for v in point) for point in src], map=maps[fi]))
    # The exact topology gate rejects lost paper, nonmanifold ownership,
    # interior slits, disconnected material and separated source seams.
    edges, incidence = _material_topology(pieces, n, deadline)
    joint_images = {}
    for joint, contour in material['joint_contours'].items():
        images = []
        for occurrence in contour['occurrences']:
            _deadline(deadline)
            fi = occurrence['face']
            src = _half_grid(np.asarray(occurrence['source_segment_sheet'])*n)
            matrix = np.asarray(maps[fi][:4], dtype=float).reshape(2, 2)
            offset = np.asarray(maps[fi][4:], dtype=float)
            exact = src@matrix.T+offset
            _need(np.max(abs(exact-np.asarray(occurrence['folded_segment_sheet'])*n)) < TOL,
                  'actual complete attachment differs from exact source map')
            images.extend(tuple(Q(str(float(v))) for v in point) for point in exact)
        _need(images, 'original joint contour is absent: '+joint)
        joint_images[joint] = images
    if len(joint_images) == 1:
        frame = derive_terminal_frame(branches, joint_images, pieces, 1/scale)
        levels = {frame['joint']: frame['joint_level']}
    else:
        frame = derive_parallel_joint_frame(branches, joint_images)
        levels = frame['joints']
    gauge = np.asarray(frame['gauge'], dtype=float)
    _need(np.max(abs(gauge-np.round(gauge))) < TOL and np.linalg.det(gauge) > 0,
          'joint frame is outside the verified axial handoff class')
    gauge = np.round(gauge)
    # Transport the exact maps by the same proper gauge. Native rank convention
    # and the original paper normal are preserved.
    for piece in pieces:
        matrix = gauge@np.asarray(piece['map'][:4], dtype=float).reshape(2, 2)
        offset = gauge@np.asarray(piece['map'][4:], dtype=float)
        piece['map'] = tuple(Q(str(float(v))) for v in (*matrix[0], *matrix[1], *offset))
    edges, incidence = _material_topology(pieces, n, deadline)
    for piece in pieces:
        piece['flat'] = np.asarray([[float(x), float(y), 0.] for x, y in piece['flat_exact']])
    hierarchy = _physical_hierarchy(tree, branches, joint_images)
    for name, branch in branches.items():
        _deadline(deadline)
        spec = hierarchy[name]
        root, tip_node = spec['material_root_joint'], spec['material_tip_semantic_node']
        _need(root in levels, 'branch root lacks a finite material attachment: '+name)
        root_level = levels[root]
        cloud = np.concatenate([piece['flat'] for piece in pieces if piece['owner'] == name])
        lo, hi = float(min(cloud[:, 0])), float(max(cloud[:, 0]))
        tip_level = levels[tip_node] if tip_node in levels else (hi if abs(lo-root_level) < TOL else lo)
        expected = float(Q(str(branch['length']))/Q(str(scale)))
        _need(math.isfinite(expected) and expected > 0 and
              abs(abs(tip_level-root_level)-expected) < TOL and
              abs(lo-min(root_level, tip_level)) < TOL and abs(hi-max(root_level, tip_level)) < TOL,
              'actual branch material misses its original length or attachment: '+name)
        branch.update(spec, root_level_grid=float(root_level), tip_level_grid=float(tip_level), length_grid=expected)
    descendants = {}
    for name in branches:
        seen, pending = set(), [name]
        while pending:
            curr = pending.pop()
            _need(curr not in seen, 'cyclic material branch hierarchy')
            seen.add(curr)
            pending.extend(k for k, b in branches.items() if b['parent'] == curr)
        descendants[name] = seen
    bound = dict(n=n, scale=float(1/scale), pieces=pieces, branches=branches, descendants=descendants,
        edges=edges, incidence=incidence, rank={f: i for i, f in enumerate(order)}, order=order,
        fold=fold, provenance=dict(grid_size=n, vertices_exact=[[str(Q(str(float(v)))) for v in row] for row in vertices]),
        semantic_tree=tree, anchor=frame['anchor'], anchor_azimuth=float(branches[frame['anchor']].get('azimuth_angle', 0)),
        sense=1, material_frame=frame['evidence'])
    if 'chain_material_binding' in material:
        bound['chain_material_binding'] = deepcopy(material['chain_material_binding'])
    return bound


def _saved_native_layer_order(base, fold, n):
    """Transport an untrusted native witness across export's index changes.

    Full signed edges and cyclic face polygons must match on the admitted
    half-grid. Fresh geometry constraints, never the signer's stored tables,
    decide whether the transported order is valid.
    """
    evidence = base.get('native_signing')
    if evidence is None or (isinstance(evidence, dict) and 'layer_order' not in evidence):
        return None  # Historical receipts retain the ordinary search route.
    _need(isinstance(evidence, dict) and evidence.get('valid') is True,
          'saved native layer witness lacks an accepted source')
    source, order = evidence['fold'], evidence['layer_order']
    def inventory(payload):
        vertices = [tuple(int(round(v*2)) for v in row)
                    for row in _half_grid(np.asarray(payload['vertices_coords'], dtype=float)[:, :2]*n)]
        _need(len(set(vertices)) == len(vertices), 'saved native layer witness has duplicate vertices')
        edges = {}
        _need(len(payload['edges_vertices']) == len(payload['edges_assignment']),
              'saved native layer witness has incomplete signed edges')
        for edge, sign in zip(payload['edges_vertices'], payload['edges_assignment']):
            key = tuple(sorted(vertices[v] for v in edge))
            _need(len(edge) == 2 and key not in edges, 'saved native layer witness has duplicate edges')
            edges[key] = sign
        faces, winding = [], []
        for face in payload['faces_vertices']:
            polygon = tuple(vertices[v] for v in face)
            _need(len(polygon) >= 3, 'saved native layer witness has an invalid face')
            area = sum(a[0]*b[1]-b[0]*a[1] for a, b in zip(polygon, polygon[1:]+polygon[:1]))
            _need(area != 0, 'saved native layer witness has a zero-area face')
            winding.append(1 if area > 0 else -1)
            cycles = [polygon[i:]+polygon[:i] for i in range(len(polygon))]
            reverse = polygon[::-1]
            cycles.extend(reverse[i:]+reverse[:i] for i in range(len(reverse)))
            faces.append(min(cycles))
        _need(len(set(faces)) == len(faces), 'saved native layer witness has duplicate faces')
        return set(vertices), edges, faces, winding
    source_vertices, source_edges, source_faces, source_winding = inventory(source)
    vertices, edges, faces, winding = inventory(fold)
    _need(source_vertices == vertices and source_edges == edges and set(source_faces) == set(faces),
          'saved native layer witness differs from emitted signed paper')
    _need(isinstance(order, list) and all(type(face) is int for face in order)
          and len(order) == len(faces) and set(order) == set(range(len(faces))),
          'saved native layer witness is not a complete face permutation')
    target = {face: index for index, face in enumerate(faces)}
    transported = [target[source_faces[face]] for face in order]
    winding_changes = {source_winding[index] != winding[target[face]]
                       for index, face in enumerate(source_faces)}
    _need(len(winding_changes) == 1, 'saved native layer witness has inconsistent face winding changes')
    winding_reversed = next(iter(winding_changes))
    # Both global checks root their folded coordinate frame at face zero.
    # Crossing an M/V edge reverses that frame's normal and total-order sense.
    incidence = defaultdict(list)
    for index, polygon in enumerate(faces):
        for a, b in zip(polygon, polygon[1:]+polygon[:1]):
            incidence[tuple(sorted((a, b)))].append(index)
    adjacency = defaultdict(list)
    for edge, incident in incidence.items():
        _need(edge in edges and len(incident) in (1, 2),
              'saved native layer witness has an invalid face incidence')
        if len(incident) == 2:
            a, b = incident
            flip = edges[edge] in ('M', 'V')
            adjacency[a].append((b, flip))
            adjacency[b].append((a, flip))
    parity, pending = {0: False}, [0]
    while pending:
        face = pending.pop()
        for other, flip in adjacency[face]:
            expected = parity[face] != flip
            if other in parity:
                _need(parity[other] == expected, 'saved native layer witness has inconsistent face parity')
            else:
                parity[other] = expected
                pending.append(other)
    _need(len(parity) == len(faces), 'saved native layer witness is disconnected')
    # Adjacent M/V ranks use folded face winding, so a global reversal of
    # serialized face cycles changes their convention too. These two changes
    # may cancel; neither depends on whether the supplied order happens to fit.
    if parity[target[source_faces[0]]] != winding_reversed:
        transported.reverse()
    return transported


def admit_signed_base(tree, base, material, out, scale, *, deadline=None, tree_path=None,
                      report=None, stage=None):
    """Bind complete source paper and replay the native global base certificate.

    Shared by exact and VLM shaping. No movement requests or shape generation
    take place before this admission returns.
    """
    from . import flatfold, layer_certificate
    from .regional_assignment_check import GLOBAL_ARGUMENTS
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = dict(tree=str(Path(tree_path).resolve()) if tree_path is not None else str((out/'tree.json').resolve()),
                 signed_base=str((out/'signed_base.fold').resolve()),
                 base_proof=str((out/'base-layer-certificate.json').resolve()))
    if report is None:
        report = {'paths': paths, 'stages': {}}
    else:
        report['paths'].update(paths)
    if stage is None:
        @contextmanager
        def stage(name):
            report['stage'] = name
            began = time.monotonic()
            try:
                _deadline(deadline)
                yield
            finally:
                report['stages'][name] = {'wall_seconds': time.monotonic()-began}
    with stage('source_binding'):
        _need(type(scale) in (int, float, Q) and math.isfinite(float(scale)) and scale > 0,
              'semantic grid scale must be finite and positive')
        scale = Q(str(scale))
        _need(material.get('valid') is True, 'fresh complete material readback was not accepted')
        _need(material.get('source_fold_sha256') == _digest(base['fold']),
              'material readback is not bound to this signed source')
        _need(material.get('original_tree_sha256') == _digest(tree) and
              Q(material['source_units_per_grid']) == Q(str(scale)),
              'material readback is not bound to the original tree and grid scale')
        n = material['square_grid']
        _need(type(n) is int and n > 0, 'material square must be a positive integer')
        fold = deepcopy(base['fold'])
        fold['vertices_coords'] = [[float(v)/n for v in row[:2]] for row in fold['vertices_coords']]
        fold['edges_foldAngle'] = [180. if a == 'V' else -180. if a == 'M' else 0.
                                  for a in fold['edges_assignment']]
        if tree_path is None:
            _save(paths['tree'], tree)
        else:
            _need(json.loads(Path(tree_path).read_bytes()) == tree,
                  'original tree bytes differ from the supplied semantic tree')
        _save(paths['signed_base'], fold)
        source_hashes = dict(tree=_digest(tree), candidate=_digest(fold), material=_digest(material))
        positions = [row['folded_corners_sheet'] for row in material['face_maps']]
        saved_order = _saved_native_layer_order(base, fold, n)
    with stage('native_base_proof_and_replay'):
        witness_arguments = {} if saved_order is None else {'saved_layer_order': saved_order}
        checked = flatfold.global_flat_foldable(fold, folded_positions=positions, **GLOBAL_ARGUMENTS,
            use_native_layer_solver=True, certificate_mode='compact',
            layer_solver_deadline_monotonic=deadline, **witness_arguments)._to_owned_dict()
        proof_route = 'regenerated_inputs_saved_order' if saved_order is not None else 'fresh_layer_search'
        report['base_global_proof'] = dict(valid=False, route=proof_route,
            status=checked.get('status'), conflicts=checked.get('conflicts', []))
        if saved_order is not None:
            report['base_global_proof']['layer_order_search_performed'] = False
        _need(checked['valid'], 'native complete signed-base layer check did not accept' +
              (' the saved order against regenerated constraints' if saved_order is not None else ''))
        published = layer_certificate.write_layer_certificate(paths['base_proof'], checked['metrics']['certificate_compact'])
        replayed = layer_certificate.read_layer_certificate(paths['base_proof'], fold,
            expected_ledger=checked['metrics']['certificate_trusted_ledger'],
            expected_certificate_sha256=published['sha256'])
        _need(replayed['replay']['valid'], 'native saved base certificate did not replay')
        report['base_global_proof'].update(valid=True, certificate_sha256=published['sha256'],
            replay=replayed['replay'], source_fold_sha256=sha256(Path(paths['signed_base']).read_bytes()).hexdigest())
    report['base_global_proof']['checked'] = True
    native = base.get('native_packing', {})
    if native.get('packing', {}).get('recovery', {}).get('options', {}).get('folded_attachments'):
        with stage('folded_attachment_proof'):
            from .native_folded_attachments import verify_folded_attachments
            witness = verify_folded_attachments(base['fold'], native, physical_check=dict(
                material=material, complete_square=material.get('valid') is True,
                global_layers_checked=True, certificate_replay=replayed['replay']))
            report['paths']['folded_attachment_proof'] = str((out/'folded_attachment_proof.json').resolve())
            _save(out/'folded_attachment_proof.json', witness)
            report['folded_attachment_proof'] = witness
            _need(witness.get('valid') is True,
                  'complete folded attachment proof rejected: '+str(witness.get('reason')))
    return dict(fold=fold, checked=checked, published=published,
                source_hashes=source_hashes, square_grid=n, scale=scale, paths=paths, report=report)


def shape_signed_base(tree, base, material, out, scale, *, deadline=None, tree_path=None):
    """Return a fail-closed, JSON-compatible report for a fresh signed base.

    ``base['fold']`` is in grid units; persisted ``signed_base.fold`` is in
    normalized sheet units and owns the native base certificate. Pose/export
    coordinates remain grid units. ``scale`` is semantic units per grid unit.
    ``deadline`` is the caller's shared absolute monotonic deadline.
    """
    from .native_geometric_pose import continue_geometric_pose
    from .corigami_verify import verify_corigami_result
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    paths = dict(tree=str(Path(tree_path).resolve()) if tree_path is not None else str((out/'tree.json').resolve()), signed_base=str((out/'signed_base.fold').resolve()),
                 base_proof=str((out/'base-layer-certificate.json').resolve()))
    report = dict(schema='corigami_native_pose_v1', valid=False, status='REJECTED', stage='source_binding',
        paths=paths, stages={}, physical_folding_sequence_proved=False, shaped_global_layers_checked=False,
        coordinate_units=dict(signed_base='normalized_sheet', pose='grid', semantic_units_per_grid=str(scale)))
    @contextmanager
    def stage(name):
        report['stage'] = name
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            _deadline(deadline)
            yield
        finally:
            report['stages'][name] = dict(wall_seconds=time.perf_counter()-wall, cpu_seconds=time.process_time()-cpu)
    started = time.perf_counter()
    try:
        admission = admit_signed_base(tree, base, material, out, scale, deadline=deadline,
            tree_path=tree_path, report=report, stage=stage)
        fold, checked, published = (admission[key] for key in ('fold', 'checked', 'published'))
        source_hashes, n = admission['source_hashes'], admission['square_grid']
        scale = admission['scale']
        with stage('exact_material_handoff'):
            bound = _bind_material(tree, base, material, scale, fold, checked['layer_order'], deadline)
            report['material_binding'] = dict(classification='half_grid_axis_parallel_material_v1',
                original_faces=len(fold['faces_vertices']), initial_owner_pieces=len(bound['pieces']),
                anchor_branch=bound['anchor'], frame=bound['material_frame'])
        with stage('strict_motion_assessment'):
            strict = _run(bound, [], out/'strict', source_hashes, deadline)
            report['strict_assessment'] = {key: strict.get(key) for key in
                ('valid', 'status', 'stage', 'first_failure', 'stop_kind', 'pose_path', 'report_path')}
            _need(strict.get('endpoint_readback', {}).get('valid') is True,
                  'strict assessment did not retain valid complete material')
            allowed = strict.get('valid') is True or strict.get('stage') in (
                'continuous_arc', 'inherited_contact', 'fixed_stack_departure')
            oriented = any(abs(float(b.get('elevation_angle', 0))) >= TOL for b in bound['branches'].values())
            if oriented and strict.get('stage') == 'movement_request':
                allowed = True
            _need(allowed, 'strict assessment failed outside the supported geometric continuation boundary')
            requests = _requests(bound, [], allow_elevation=True)
            strict['requested_actions'] = [dict(id=r['id'], input_index=r['input_index'], branch=r['branch'],
                target_degrees=r['target'], azimuth_angle=r['azimuth_angle'], elevation_angle=r['elevation_angle']) for r in requests]
        with stage('exact_geometric_shaping_and_export'):
            geometric = continue_geometric_pose(bound, [], out/'native', source_hashes, deadline, strict,
                profile='oriented', axis_policy='exact_target', strategy='auto', angle_policy='exact')
            report['geometric'] = geometric
            paths.update(pose=geometric['pose_path'], shaped_fold=geometric.get('shaped_fold_path'),
                         cp_fold=geometric.get('shaping_pattern_path'), pose_report=geometric['report_path'])
            _need(geometric.get('valid') is True and geometric.get('local_shaped_cp_check', {}).get('valid') is True,
                  'exact geometric shaping or its local CP checks did not accept')
            _need(len(geometric.get('attained_requested_action_ids', ())) == len(tree['children']),
                  'exact geometric shaping did not attain every original branch target')
        with stage('independent_emitted_artifact_verification'):
            verification = verify_corigami_result(paths['tree'], paths['signed_base'], paths['pose'],
                paths['shaped_fold'], paths['cp_fold'], square_grid=n, grid_scale=float(1/scale),
                base_proof_path=paths['base_proof'], base_proof_sha256=published['sha256'],
                output_path=out/'verification.json',
                deadline_monotonic=deadline)
            report['verification'] = verification
            paths['verification'] = str((out/'verification.json').resolve())
            _need(verification.get('valid') is True, 'independent emitted-artifact verification did not accept')
        report.update(valid=True, status='GEOMETRIC_POSE_COMPLETE', stage='complete')
    except (PoseStop, ValueError, KeyError, TypeError, IndexError, OSError, TimeoutError) as exc:
        report.update(valid=False, status='UNKNOWN' if isinstance(exc, TimeoutError) or isinstance(exc, PoseStop) and exc.unknown else 'REJECTED',
                      first_failure=str(exc), failure_stage=getattr(exc, 'stage', report['stage']))
    report['wall_seconds'] = time.perf_counter()-started
    _save(out/'corigami_pose_report.json', report)
    return report

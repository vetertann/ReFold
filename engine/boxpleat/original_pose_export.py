"""Save original-segment states in the standard VLM artifact contract."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def _camera_matrix(anchor):
    angle = math.radians(anchor)
    return np.array([[math.sin(angle), math.cos(angle), 0.],
                     [0., 0., 1.], [math.cos(angle), -math.sin(angle), 0.]])


def read_original_export(directory, material):
    """Reopen every artifact and measure the saved mesh independently."""
    from scripts.corigami_mesh_readback import read_mesh
    directory = Path(directory)
    mesh = _read(directory/'mesh.json')
    payload = _read(directory/'original_branch_pose_state.json')
    shaped = _read(directory/'shaped.fold')
    native = _read(directory/'native_shaped.fold')
    cp = _read(directory/'cp.fold')
    measured = read_mesh(mesh, mesh['original_semantic_tree'], material)
    n = material['square_grid']
    source = np.asarray(mesh['vertices_2d'], float)+.5
    posed = np.asarray(mesh['vertices_3d'], float)
    from .photo_first_pose import world_rotation
    matrix = _camera_matrix(payload['anchor_semantic_azimuth'])
    if payload.get('photo_world_orientation'):
        matrix = matrix @ world_rotation(payload['photo_world_orientation'])
    if (shaped['faces_vertices'] != mesh['faces'] or native['faces_vertices'] != mesh['faces']
            or cp['faces_vertices'] != mesh['faces']
            or np.max(abs(np.asarray(shaped['vertices_coords'])-posed)) >= 1e-8
            or np.max(abs(np.asarray(native['vertices_coords'])@matrix.T/n-posed)) >= 1e-8
            or np.max(abs(np.asarray(cp['vertices_coords'])-(1-source))) >= 1e-8
            or np.max(abs(np.asarray(shaped['file_frames'][0]['vertices_coords'])-(1-source))) >= 1e-8):
        raise ValueError('Saved original pose FOLD/CP differs from the independently measured mesh.')
    # Coordinate agreement alone must not allow user-facing exports to change
    # their edge graph, assignments or angles relative to the retained native CP.
    for field in ('edges_vertices', 'edges_assignment', 'edges_foldAngle'):
        if shaped[field] != native[field] or cp[field] != native[field]:
            raise ValueError('Saved FOLD/CP crease data differs from retained native material: '+field)
    incidence = {}
    normals = []
    native_xyz = np.asarray(native['vertices_coords'], float)
    for fi, ids in enumerate(native['faces_vertices']):
        polygon = native_xyz[ids]
        normal = np.sum(np.cross(polygon,np.roll(polygon,-1,axis=0)),axis=0)
        normals.append(normal/np.linalg.norm(normal))
        for a,b in zip(ids,ids[1:]+ids[:1]):
            incidence.setdefault(tuple(sorted((a,b))),[]).append((fi,a,b))
    maximum_dihedral_error = 0.
    for edge, assignment, recorded in zip(native['edges_vertices'],native['edges_assignment'],native['edges_foldAngle'],strict=True):
        records = incidence.get(tuple(sorted(edge)),[])
        if len(records) == 1:
            if assignment != 'B' or abs(recorded) > 1e-8:
                raise ValueError('Saved FOLD mislabels a source-sheet boundary.')
            continue
        if len(records) != 2 or assignment == 'B':
            raise ValueError('Saved FOLD has nonmanifold or mislabeled interior material.')
        (i,a,b),(j,_,_) = records
        tangent = native_xyz[b]-native_xyz[a]; tangent /= np.linalg.norm(tangent)
        angle = math.degrees(math.atan2(np.cross(normals[i],tangent)@normals[j],normals[i]@normals[j]))
        error = abs((angle-recorded+180)%360-180)
        maximum_dihedral_error = max(maximum_dihedral_error,error)
        if error > 1e-6:
            raise ValueError('Saved FOLD dihedral differs from actual saved facet normals.')
        expected_assignment = 'F' if abs(recorded) < 1e-8 else 'V' if recorded > 0 else 'M'
        if assignment not in (expected_assignment,'U') or assignment == 'U' and abs(abs(recorded)-180) > 1e-7:
            raise ValueError('Saved FOLD assignment disagrees with its actual crease angle.')
    if len(payload['pieces']) != len(mesh['faces']):
        raise ValueError('Saved pose material-piece count differs from the mesh.')
    owner_samples = []
    for ids, piece in zip(mesh['faces'], payload['pieces']):
        src = np.asarray(piece['source_polygon_grid'], float)/n
        xyz = np.asarray(piece['posed_polygon_grid'], float)@matrix.T/n
        if (np.max(abs(source[ids]-src)) >= 1e-8 or np.max(abs(posed[ids]-xyz)) >= 1e-8
                or mesh['faces_owner'][len(owner_samples)] != piece['owner']):
            raise ValueError('Saved original pose occurrences differ from the actual exported mesh.')
        owner_samples.append(piece['owner'])
        # Owner labels must agree with the independently admitted source map.
        from shapely.geometry import Polygon
        from shapely.ops import unary_union
        allowed = unary_union([Polygon(p['source_polygon_sheet']) for p in material['owner_pieces'][piece['owner']]])
        if Polygon(src).difference(allowed).area >= 1e-10:
            raise ValueError('Saved face labels claim another original branch paper.')
    measured.update(valid=True, exports_match_measured_mesh=True,
                    maximum_saved_fold_dihedral_error_deg=maximum_dihedral_error,
                    half_turn_phase_evidence='Endpoint normals verify half-turn magnitude; approached M/V sign remains native history evidence.',
                    input_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in
                                  (directory/'mesh.json', directory/'shaped.fold', directory/'cp.fold',
                                   directory/'original_branch_pose_state.json', directory/'native_shaped.fold')},
                    evidence='Reopened source-owned facets, original material paths, source seams and FOLD vertices.')
    return measured


def export_original_pose_state(state, directory, tree, root, validation_python, deadline, *, view_frame=None):
    from .native_pose_export import export_native_pose
    from .shaper_vlm_views import render_state_external
    directory, root = Path(directory), Path(root)
    directory.mkdir(parents=True, exist_ok=False)
    payload = state.to_payload()
    payload_path = directory/'original_branch_pose_state.json'
    _write(payload_path, payload)
    _write(directory/'shaped.json', payload)
    export_native_pose(payload_path, state.bound['fold'], state.bound['provenance'])
    native = _read(directory/'native_shaped.fold')
    native_cp = _read(directory/'native_shaping_pattern.fold')
    n = payload['square_grid']
    from .photo_first_pose import world_rotation
    matrix = _camera_matrix(payload['anchor_semantic_azimuth'])
    if payload.get('photo_world_orientation'):
        matrix = matrix @ world_rotation(payload['photo_world_orientation'])
    source = np.asarray(native_cp['vertices_coords'], float)/n
    posed = np.asarray(native['vertices_coords'], float)@matrix.T/n
    mesh = dict(vertices_2d=(source-.5).tolist(), vertices_3d=posed.tolist(),
                faces=native['faces_vertices'], faces_owner=native['faces_owner'],
                faces_source_face=native['faces_source_face'], grid_size=n,
                original_semantic_tree=state.bound['semantic_tree'],
                **({'photo_world_orientation': payload['photo_world_orientation']} if payload.get('photo_world_orientation') else {}),
                original_pose_coordinate_frame='Official camera X lateral, Y up, Z anterior; proper rotation of saved native state.',
                semantic_to_sheet=float(state.bound['scale'])/n)
    _write(directory/'mesh.json', mesh)
    cp = dict(native_cp, vertices_coords=(1-source).tolist(),
              native_coordinate_units='sheet', source_chart='Mirrored COrigami display source chart; native_shaping_pattern.fold preserves original grid source.')
    shaped = dict(native, vertices_coords=posed.tolist(), native_coordinate_units='sheet',
                  file_frames=[dict(cp, frame_parent=0, frame_inherit=False)])
    _write(directory/'cp.fold', cp)
    _write(directory/'shaped.fold', shaped)
    command = [str(validation_python), '-m', 'boxpleat.original_pose_export',
               str(root), str(directory)]
    remaining = deadline-time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Original-pose export deadline expired.')
    completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                               text=True, capture_output=True, timeout=remaining, check=False)
    if completed.returncode:
        raise ValueError('Saved original-pose readback failed: '+completed.stderr[-2000:])
    measured = _read(directory/'mesh_readback.json')
    if not measured.get('valid'):
        raise ValueError(measured.get('reason', 'Saved original-pose mesh rejected.'))
    render_state_external(mesh, tree, directory/'render.png', frame=view_frame, deadline=deadline)
    return dict(state=state, directory=directory, checks=measured)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path); parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    try:
        path = args.root/'material.json'
        if not path.exists():
            path = args.root/'material_readback.json'
        material = _read(path)
        if material.get('valid') is not True:
            raise ValueError('Original signed material admission missing.')
        result = read_original_export(args.directory, material)
    except Exception as error:
        result = dict(valid=False, reason=str(error), exception=type(error).__name__)
    _write(args.directory/'mesh_readback.json', result)


if __name__ == '__main__':
    main()

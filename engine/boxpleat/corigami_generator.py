"""Fresh opt-in COrigami construction followed by native material admission.

No saved constructor output is an input to this route. Native-specific search
controls are rejected explicitly rather than silently ignored.
"""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
import subprocess
import sys
from pathlib import Path
import time


def validate_request(*, grid, grid_candidates=None, grid_scale=5,
                     movements=None, wall_seconds=60, shaper='exact', target=None, max_steps=6,
                     shaper_reference_image=None, tree_prompt=None, photo_guided=False, position_from_tree=False, photo_first_pose=False,
                     detail_shaping=False, **unsupported):
    if type(grid) is not int or grid <= 0 or grid_candidates is not None:
        raise ValueError('COrigami currently requires one explicit positive --grid')
    if type(grid_scale) not in (int, float) or not math.isfinite(grid_scale) or grid_scale <= 0:
        raise ValueError('grid_scale must be finite positive grid units per semantic unit')
    if movements != []:
        raise ValueError('COrigami currently requires the complete --shape target; base-only and movement-list requests are unsupported')
    if shaper not in ('exact', 'vlm'):
        raise ValueError('shaper must be exact or vlm')
    if type(max_steps) is not int or max_steps <= 0:
        raise ValueError('max_steps must be a positive integer')
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise ValueError('target must be nonempty natural language')
    if type(position_from_tree) is not bool or (position_from_tree and shaper != 'vlm'):
        raise ValueError('position_from_tree requires the VLM shaper')
    if type(photo_guided) is not bool or (photo_guided and (shaper != 'vlm' or shaper_reference_image is None)):
        raise ValueError('photo_guided requires the VLM shaper and a reference photo')
    if type(photo_first_pose) is not bool or (photo_first_pose and (not photo_guided or position_from_tree)):
        raise ValueError('photo_first_pose requires photo-guided VLM shaping and excludes position_from_tree')
    if type(detail_shaping) is not bool or (detail_shaping and not photo_guided):
        raise ValueError('detail_shaping requires photo-guided VLM shaping')
    if tree_prompt is not None and (not isinstance(tree_prompt, str) or not tree_prompt.strip()):
        raise ValueError('tree_prompt must contain a description of the model')
    if shaper_reference_image is not None:
        if shaper != 'vlm':
            raise ValueError('shaper_reference_image requires the VLM shaper')
        from .shaper_vlm_client import _image_mime, ShaperVLMError
        try:
            with Path(shaper_reference_image).open('rb') as image:
                _image_mime(image.read(12))  # Header only; no base64 work during argument checks.
        except ShaperVLMError as error:
            raise ValueError(str(error)) from error
    if unsupported:
        raise ValueError('COrigami does not support native request option: '+next(iter(unsupported)))
    if type(wall_seconds) not in (int, float) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
        raise ValueError('wall_seconds must be finite and positive')


def _write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


@contextmanager
def _request_lock(output):
    import fcntl
    if not output.is_dir() or any(output.iterdir()):
        raise ValueError('COrigami requires its exclusively reserved empty output directory')
    with (output/'.corigami_request.lock').open('x+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError('this COrigami request is already running') from error
        yield


def _portable(value, output):
    """Keep returned artifact links usable when the whole request is moved."""
    if isinstance(value, dict):
        return {key: _portable(item, output) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_portable(item, output) for item in value]
    if isinstance(value, (str, Path)):
        string = str(value)
        if string.startswith(str(output)+'/'):
            return str(Path(string).relative_to(output))
        return string
    return value


def _default_target(tree):
    """Describe semantic inputs without proposing geometric construction data."""
    branches = '; '.join(
        f"{row['name']} from {row['start']} to {row['end']}, length {row['length']}, "
        f"azimuth {row.get('azimuth_angle', 0)} degrees, elevation {row.get('elevation_angle', 0)} degrees"
        for row in tree['children'])
    return ('Shape the original semantic tree while preserving its complete square and all requested '
            'branch lengths. Aim for each original direction and separate distinct terminal branches. '
            + branches)


def _bind_vlm_fold(mesh, fold):
    """Check the user-facing FOLD is the measured mesh, allowing face winding."""
    import numpy as np
    def same_coordinates(actual, wanted):
        actual, wanted = np.asarray(actual, float), np.asarray(wanted, float)
        return actual.shape == wanted.shape and np.isfinite(actual).all() and np.max(abs(actual-wanted), initial=0.) < 1e-7
    if not same_coordinates(fold.get('vertices_coords', []), mesh['vertices_3d']):
        raise ValueError('saved VLM shaped FOLD posed vertices differ from the measured mesh')
    def loops(faces):
        canonical = []
        for face in faces:
            row = tuple(face)
            if len(row) < 3:
                raise ValueError('saved VLM shaped FOLD has a degenerate face loop')
            reverse = row[::-1]
            canonical.append(min(row[i:]+row[:i] for i in range(len(row))))
            canonical[-1] = min(canonical[-1], min(reverse[i:]+reverse[:i] for i in range(len(row))))
        return sorted(canonical)
    if loops(fold.get('faces_vertices', [])) != loops(mesh['faces']):
        raise ValueError('saved VLM shaped FOLD material faces differ from the measured mesh')
    source_checked = False
    for frame in fold.get('file_frames', []):
        if 'creasePattern' in frame.get('frame_classes', []) and 'vertices_coords' in frame:
            # COrigami's FOLD source frame mirrors its centered mesh chart.
            if not same_coordinates(frame['vertices_coords'], .5-np.asarray(mesh['vertices_2d'], float)):
                raise ValueError('saved VLM shaped FOLD source coordinates differ from the measured mesh')
            source_checked = True
    return dict(posed_vertices_match=True, material_face_loops_match=True, source_frame_checked=source_checked)


def _shape_vlm(tree, base, material, output, scale, deadline, target, max_steps, report, progress):
    """Admit the same fresh base, then independently measure the VLM's saved mesh."""
    from .corigami_base import ROOT
    from .corigami_pose import admit_signed_base
    progress('native_base_proof_and_replay')
    began = time.monotonic()
    admission = admit_signed_base(tree, base, material, output/'pose', scale,
        deadline=deadline, tree_path=output/'tree.json')
    proof = admission['report']
    _write(output/'pose'/'base_admission.json', proof)
    report['artifacts'].update(base_admission='pose/base_admission.json',
        signed_base='pose/signed_base.fold', base_proof='pose/base-layer-certificate.json')
    report['base_global_proof'] = proof['base_global_proof']
    if 'folded_attachment_proof' in proof:
        report['artifacts']['folded_attachment_proof'] = 'pose/folded_attachment_proof.json'
    base_hashes = {name: sha256((output/path).read_bytes()).hexdigest()
                   for name, path in report['artifacts'].items()
                   if name in ('signed_base', 'base_proof')}
    report['signed_accepted'] = True
    report['timings_seconds']['native_base_proof_and_replay'] = time.monotonic()-began

    original_segments = (base.get('linear_chain_context') is not None
                         or report.get('position_from_tree', False)
                         or report.get('photo_first_pose', False)
                         or report.get('detail_shaping', False))
    if original_segments:
        # Preserve the already admitted source and order. The worker binds the
        # original segments; optional tree positioning happens in that worker.
        _write(output/'pose'/'original_pose_source.json', dict(
            schema='original_branch_pose_source_v1', root_edge=base['root_edge'],
            layer_order=admission['checked']['layer_order'],
            source_hashes=admission['source_hashes'],
            semantic_units_per_grid=str(scale),
            signed_fold_sha256=base_hashes['signed_base']))
        report['artifacts']['original_pose_source'] = 'pose/original_pose_source.json'
        base_hashes['original_pose_source'] = sha256((output/'pose/original_pose_source.json').read_bytes()).hexdigest()
        report['shaping_tools_scope'] = 'original_measured_segments'

    progress('vlm_shape')
    photo_guided = report.get('photo_guided', False)
    if photo_guided:
        target = (target or 'Pose and shape the folded paper to resemble the photographed subject.').strip()
        report.update(target_authority='reference_photo', original_direction_targets_required=False)
    else:
        target = target.strip() if target is not None else _default_target(tree)
    report['target'] = target
    # Original material posing uses the native geometry environment; ordinary
    # combined flap tools keep their existing engine interpreter.
    runtime_python = Path(sys.executable) if original_segments else Path(os.environ.get('P57_ENGINE_PYTHON', ROOT.parent/'.venv-engine/bin/python'))
    command = [str(runtime_python), '-m', 'boxpleat.shaper_vlm_worker',
        '--output', str(output), '--target', target, '--max-steps', str(max_steps),
        '--deadline', str(deadline), '--validation-python', sys.executable]
    if report.get('position_from_tree'):
        command.append('--position-from-tree')
    if report.get('photo_first_pose'):
        command.append('--photo-first-pose')
    if photo_guided:
        command.append('--photo-guided')
    if report.get('detail_shaping'):
        command.append('--detail-shaping')
    if report.get('shaper_reference_image'):
        command.extend(['--shaper-reference-image', str(output/report['shaper_reference_image']['path'])])
    report['artifacts']['vlm_worker_log'] = 'vlm_worker.log'
    environment = {**os.environ, 'PYTHONHASHSEED': '0', 'MPLBACKEND': 'Agg', 'PYTHONPATH': str(ROOT)}
    began = time.monotonic()
    failure = None
    try:
        with (output/'vlm_worker.log').open('x') as log:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, timeout=max(.001, deadline-time.monotonic()), check=False)
        report['vlm_worker_exitcode'] = result.returncode
    except subprocess.TimeoutExpired as exc:
        failure = TimeoutError('shared request deadline expired during VLM shaping')
    report['timings_seconds']['vlm_shape'] = time.monotonic()-began
    worker_path = output/'vlm'/'report.json'
    if not worker_path.is_file():
        if failure is not None:
            raise failure
        raise ValueError('VLM worker did not save a report')
    raw_worker = worker_path.read_bytes()
    worker = json.loads(raw_worker)
    report['artifacts']['vlm_report'] = 'vlm/report.json'
    report['vlm_report_sha256'] = sha256(raw_worker).hexdigest()
    report['model_calls'] = report.get('tree_model_calls', 0) + worker.get('model_calls', 0)
    for key in ('shaping_model_calls', 'reference_pose_description_calls', 'reference_pose_description_seconds'):
        if key in worker:
            report[key] = worker[key]
    report['vlm_status'] = worker.get('status')
    report['model_assessed_visual_outcome'] = worker.get('model_assessed_visual_outcome', 'unresolved')
    report['vlm'] = worker

    # Resolve every worker link against the request root, keeping the original
    # nested report as evidence rather than flattening paths into the wrong base.
    saved_paths = {}
    for key, value in worker.get('artifacts', {}).items():
        if value is None:
            continue
        path = (output/value).resolve()
        path.relative_to(output)
        if not path.is_file():
            raise ValueError('VLM artifact is missing: '+key)
        saved_paths[key] = path
        report['artifacts']['vlm_'+key] = str(path.relative_to(output))

    progress('independent_vlm_mesh_readback')
    if 'mesh' not in saved_paths:
        raise ValueError('VLM worker did not emit a final mesh')
    from scripts.corigami_mesh_readback import read_mesh
    mesh_path = saved_paths['mesh']
    mesh_bytes = mesh_path.read_bytes()
    prepared_path = output/'base'/'prepared.json'
    material_path = output/'material.json'
    prepared = json.loads(prepared_path.read_bytes())
    saved_material = json.loads(material_path.read_bytes())
    if prepared != base['prepared'] or saved_material != material:
        raise ValueError('VLM readback inputs differ from the admitted source')
    for name, digest in base_hashes.items():
        if sha256((output/report['artifacts'][name]).read_bytes()).hexdigest() != digest:
            raise ValueError('VLM worker changed admitted source evidence: '+name)
    mesh = json.loads(mesh_bytes)
    measured = read_mesh(mesh, prepared, saved_material)
    all_directions_met = measured['matched_directions'] == measured['requested_directions']
    report['all_requested_directions_met'] = all_directions_met
    if 'shaped_fold' not in saved_paths:
        raise ValueError('VLM worker did not emit a final shaped FOLD')
    shaped_bytes = saved_paths['shaped_fold'].read_bytes()
    fold_binding = _bind_vlm_fold(mesh, json.loads(shaped_bytes))
    verification = dict(valid=True, input_sha256=dict(
        mesh=sha256(mesh_bytes).hexdigest(), prepared=sha256(prepared_path.read_bytes()).hexdigest(),
        material=sha256(material_path.read_bytes()).hexdigest(), vlm_report=sha256(raw_worker).hexdigest(),
        shaped_fold=sha256(shaped_bytes).hexdigest(),
        **base_hashes),
        base_global_proof=proof['base_global_proof'], shaped_fold_binding=fold_binding, **measured)
    _write(output/'vlm_verification.json', verification)
    report['artifacts']['verification'] = 'vlm_verification.json'
    report['verification'] = verification
    if failure is not None:
        raise failure
    if report['vlm_worker_exitcode'] != 0 or worker.get('valid') is not True:
        raise ValueError('VLM run did not complete: '+str(worker.get('status')))
    report.update(accepted=True, run_completed=True,
        target_accepted=(worker.get('target_accepted') is True and
                         (worker.get('model_assessed_visual_outcome') == 'met' if photo_guided else all_directions_met)),
        geometric_pose_accepted=True, status='VLM_CANDIDATE_VERIFIED', stage='complete',
        physical_validity='STATIC_BASE_GLOBAL_CHECK_ACCEPTED; SAVED_MESH_GEOMETRY_VERIFIED',
        motion='UNVERIFIED', useful_shape='UNVERIFIED')


def generate_corigami_reserved(tree_path, output, *, grid, grid_candidates=None,
                               grid_scale=5, fallback_grid=None, movements=None, wall_seconds=60,
                               shaper='exact', target=None, max_steps=6, shaper_reference_image=None,
                               base_algorithm='corigami', square_tips=False, edge_first_body=False, terminal_surplus=False, corigami_branch_order=False, folded_attachments=False, shared_strip_joints=None, packing_work_limit=None,
                               tree_prompt=None, photo_guided=False, position_from_tree=False, photo_first_pose=False,
                               detail_shaping=False, **arguments):
    """Run under the same exclusive-directory/supervisor contract as native."""
    if type(square_tips) is not bool:
        raise ValueError('square_tips must be a boolean')
    if square_tips and base_algorithm != 'native':
        raise ValueError('square_tips requires the native base algorithm')
    if type(edge_first_body) is not bool:
        raise ValueError('edge_first_body must be a boolean')
    if edge_first_body and base_algorithm != 'native':
        raise ValueError('edge_first_body requires the native base algorithm')
    if type(folded_attachments) is not bool:
        raise ValueError('folded_attachments must be a boolean')
    if folded_attachments and base_algorithm != 'native':
        raise ValueError('folded_attachments requires the native base algorithm')
    if type(corigami_branch_order) is not bool:
        raise ValueError('corigami_branch_order must be a boolean')
    if corigami_branch_order and base_algorithm != 'native':
        raise ValueError('corigami_branch_order requires the native base algorithm')
    from .native_defaults import resolve_native_options, validate_fallback_grid
    validate_fallback_grid(base_algorithm, grid, fallback_grid)
    shared_strip_joints, packing_work_limit = resolve_native_options(
        base_algorithm, shared_strip_joints, packing_work_limit)
    if folded_attachments and not shared_strip_joints:
        raise ValueError('folded_attachments requires shared_strip_joints')
    if folded_attachments:
        conflicting = [name for name, enabled in (('square_tips', square_tips),
            ('edge_first_body', edge_first_body), ('terminal_surplus', terminal_surplus),
            ('corigami_branch_order', corigami_branch_order)) if enabled]
        if conflicting:
            raise ValueError('folded_attachments does not support '+', '.join(conflicting))
    if type(terminal_surplus) is not bool:
        raise ValueError('terminal_surplus must be a boolean')
    if terminal_surplus and base_algorithm != 'native':
        raise ValueError('terminal_surplus requires the native base algorithm')
    validate_request(grid=grid, grid_candidates=grid_candidates, grid_scale=grid_scale,
        movements=movements, wall_seconds=wall_seconds, shaper=shaper,
        target=target, max_steps=max_steps, shaper_reference_image=shaper_reference_image,
        photo_guided=photo_guided, tree_prompt=tree_prompt, position_from_tree=position_from_tree, photo_first_pose=photo_first_pose,
        detail_shaping=detail_shaping, **arguments)
    output = Path(output).resolve()
    with _request_lock(output):
        started = time.monotonic()
        deadline = started+wall_seconds
        stage = 'input'
        report = dict(schema='p57.native_generator.v2', base_algorithm=base_algorithm, square_tips=square_tips,
            requested_square_grid=grid, square_grid=grid, fallback_grid=fallback_grid, packing_attempts=[],
            edge_first_body=edge_first_body, terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order, folded_attachments=folded_attachments, shared_strip_joints=shared_strip_joints, packing_work_limit=packing_work_limit,
            accepted=False, run_completed=False, target_accepted=False, shaper=shaper, position_from_tree=position_from_tree, photo_first_pose=photo_first_pose,
            detail_shaping=detail_shaping,
            construction_accepted=False, signed_accepted=False,
            pose_requested=movements is not None, pose_accepted=False,
            geometric_pose_accepted=False, engine_backend='boxpleat.engine', model_calls=0,
            simulations=0, physical_validity='UNVERIFIED', motion='UNVERIFIED',
            useful_shape='UNVERIFIED', timings_seconds={}, artifacts={})

        def remaining():
            value = deadline-time.monotonic()
            if value <= 0:
                raise TimeoutError('whole COrigami request deadline exhausted')
            return value

        def progress(name):
            nonlocal stage
            stage = name
            remaining()
            _write(output/'progress.json', dict(stage=stage, accepted=False,
                elapsed_seconds=time.monotonic()-started))

        try:
            if (tree_path is None) == (tree_prompt is None):
                raise ValueError('supply exactly one tree_path or tree_prompt')
            if photo_guided:
                report['photo_guided'] = True
            if tree_prompt is not None:
                from .prompt_tree import generate_prompt_tree
                progress('tree_generation')
                began = time.monotonic()
                generation = output/'tree-generation'
                try:
                    tree_path = generate_prompt_tree(tree_prompt, grid=grid, grid_scale=grid_scale,
                                                     deadline=deadline, output=generation)
                finally:
                    report['timings_seconds']['tree_generation'] = time.monotonic()-began
                    evidence = generation/'generation.json'
                    if evidence.is_file():
                        report['artifacts']['tree_generation'] = str(evidence.relative_to(output))
                        report['tree_model_calls'] = json.loads(evidence.read_text()).get('model_calls', 0)
                        report['model_calls'] = report['tree_model_calls']
            tree_bytes = Path(tree_path).read_bytes()
            tree = json.loads(tree_bytes)
            if not isinstance(tree, dict) or not isinstance(tree.get('children'), list):
                raise ValueError('a flat semantic branch list is required')
            if any(not isinstance(row, dict) or row.get('children') for row in tree['children']):
                raise ValueError('nested child-list syntax is unsupported; use a flat branch list with original start/end graph joints')
            (output/'tree.json').write_bytes(tree_bytes)
            report['artifacts']['tree'] = 'tree.json'
            scale = Fraction(1)/Fraction(str(grid_scale))
            reference = {}
            if shaper_reference_image is not None:
                source = Path(shaper_reference_image).resolve()
                raw = source.read_bytes()
                snapshot = output/('shaper-reference' + source.suffix.lower())
                snapshot.write_bytes(raw)
                reference = dict(shaper_reference_image=dict(path=snapshot.name,
                    source_path=str(source), sha256=sha256(raw).hexdigest(),
                    role='pose_and_form_target' if photo_guided else 'external_visual_target_reference_only'))
                report.update(reference)
                report['artifacts']['shaper_reference_image'] = snapshot.name
            request = dict(schema=('p57.native_request.v1' if base_algorithm == 'native'
                else 'p57.corigami_request.v1'), base_algorithm=base_algorithm,
                tree_source='generated_from_text' if tree_prompt is not None else 'supplied_tree',
                photo_guided=photo_guided, position_from_tree=position_from_tree, photo_first_pose=photo_first_pose, detail_shaping=detail_shaping,
                tree='tree.json', tree_sha256=sha256((output/'tree.json').read_bytes()).hexdigest(),
                original_input_sha256=sha256(tree_bytes).hexdigest(), square_grid=grid,
                requested_square_grid=grid, fallback_grid=fallback_grid, packing_attempts=[],
                grid_units_per_semantic_unit=grid_scale, semantic_units_per_grid=str(scale),
                shape_requested=movements is not None, wall_seconds=wall_seconds,
                shaper=shaper, target=target, max_steps=max_steps, square_tips=square_tips,
                edge_first_body=edge_first_body, terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order, folded_attachments=folded_attachments, shared_strip_joints=shared_strip_joints, packing_work_limit=packing_work_limit,
                deadline_monotonic=deadline, resume_supported=False,
                source_policy='fresh tree-only construction; no saved packing, signs or maps', **reference)
            _write(output/'request.json', request)
            progress('construct_signed_base')
            if base_algorithm == 'native':
                from .native_base import build_signed_base
            elif base_algorithm == 'corigami':
                from .corigami_base import build_signed_base
            else:
                raise ValueError('base_algorithm must be native or corigami')
            began = time.monotonic()
            from .construction_errors import CorigamiBaseError
            native_options = ({'square_tips': square_tips, 'edge_first_body': edge_first_body,
                'terminal_surplus': terminal_surplus, 'corigami_branch_order': corigami_branch_order,
                'folded_attachments': folded_attachments, 'shared_strip_joints': shared_strip_joints,
                'packing_work_limit': packing_work_limit} if base_algorithm == 'native' else {})

            def save_attempts():
                request['packing_attempts'] = report['packing_attempts']
                request['square_grid'] = report['square_grid']
                _write(output/'request.json', request)
                _write(output/'report.json', _portable(report, output))

            for attempt_grid in ([grid] if fallback_grid is None else [grid, fallback_grid]):
                remaining()  # The original whole-request deadline is never renewed.
                report['square_grid'] = attempt_grid
                attempt = dict(square_grid=attempt_grid, status='RUNNING', artifacts='base')
                report['packing_attempts'].append(attempt)
                save_attempts()
                try:
                    base = build_signed_base(tree, attempt_grid, scale, output/'base',
                        wall_seconds=remaining(), deadline=deadline, **native_options)
                except Exception as error:
                    attempt.update(status='RESOURCE_UNKNOWN' if (isinstance(error, TimeoutError) or
                        getattr(error, 'resource_unknown', False) is True) else 'REJECTED',
                        stage=getattr(error, 'stage', stage), reason=str(error),
                        packing_failure_kind=getattr(error, 'packing_failure_kind', None))
                    save_attempts()
                    eligible = (base_algorithm == 'native' and fallback_grid is not None and
                        attempt_grid == grid and isinstance(error, CorigamiBaseError) and
                        error.stage == 'packing' and error.packing_failure_kind in ('no_layout', 'work_limit'))
                    if not eligible:
                        raise
                    remaining()  # A hard deadline is never a packing retry signal.
                    archive = output/f'base-grid-{grid}-failure'
                    (output/'base').rename(archive)
                    attempt['artifacts'] = archive.name
                    report['artifacts']['first_packing_failure'] = archive.name
                    save_attempts()
                    first_report = dict(report, status=attempt['status'], stage=attempt['stage'],
                        reason=attempt['reason'], packing_failure_kind=attempt['packing_failure_kind'])
                    _write(archive/'generator_report.json', _portable(first_report, output))
                    _write(archive/'generator_request.json', request)
                    progress('packing_grid_fallback')
                    # This event stays available even if a poll misses the stage.
                    _write(output/'progress.json', dict(stage='packing_grid_fallback', accepted=False,
                        elapsed_seconds=time.monotonic()-started, requested_square_grid=grid,
                        square_grid=fallback_grid, fallback_grid=fallback_grid,
                        packing_attempts=report['packing_attempts']))
                    continue
                attempt['status'] = 'SIGNED_CANDIDATE'
                save_attempts()
                break
            remaining()
            report['timings_seconds']['construct_signed_base'] = time.monotonic()-began
            report['base_stages'] = base.get('stages', {})
            report['artifacts'].update(tree='tree.json', base='base/result.json')
            if base_algorithm == 'native':
                report['artifacts']['native_packing'] = 'base/native_packing.json'

            if 'folded_attachment_search' in base:
                report['artifacts']['folded_attachment_search'] = 'base/folded_attachment_search.json'
            if 'folded_attachment_geometry' in base:
                report['artifacts']['folded_attachment_geometry'] = 'base/folded_attachment_geometry.json'

            progress('material_readback')
            from .corigami_material import build_material_readback
            began = time.monotonic()
            material = build_material_readback(tree, base, scale, deadline=deadline)
            if position_from_tree or photo_first_pose or detail_shaping:
                from .native_original_material_paths import bind_original_material_paths
                material = bind_original_material_paths(tree, material, deadline=deadline)
            if material.get('valid') is not True:
                raise ValueError('fresh complete material and branch-length readback rejected')
            remaining()
            _write(output/'material.json', material)
            report['timings_seconds']['material_readback'] = time.monotonic()-began
            report['artifacts']['material'] = 'material.json'
            report['construction_accepted'] = True

            if shaper == 'vlm':
                _shape_vlm(tree, base, material, output, scale, deadline,
                    target, max_steps, report, progress)
                remaining()
                report['elapsed_seconds'] = time.monotonic()-started
                report['wall_seconds'] = wall_seconds
                _write(output/'report.json', _portable(report, output))
                return _portable(report, output)

            progress('shape_and_verify')
            from .corigami_pose import shape_signed_base
            began = time.monotonic()
            pose = shape_signed_base(tree, base, material, output/'pose', scale, deadline=deadline, tree_path=output/'tree.json')
            remaining()
            report['timings_seconds']['shape_and_verify'] = time.monotonic()-began
            report['artifacts']['pose_report'] = 'pose/corigami_pose_report.json'
            if 'folded_attachment_proof' in pose:
                report['artifacts']['folded_attachment_proof'] = 'pose/folded_attachment_proof.json'
            if pose.get('valid') is not True:
                raise ValueError('fresh native pose/export verification rejected: '+str(pose.get('first_failure', pose.get('status'))))
            verification = pose.get('verification')
            if not isinstance(verification, dict) or verification.get('valid') is not True:
                raise ValueError('independent verification of emitted files is missing or rejected')
            proof = verification.get('base_global_proof', {})
            if proof.get('checked') is not True or proof.get('valid') is not True:
                raise ValueError('native signed-base layer proof was not independently admitted')
            paths = pose.get('paths', {})
            verified_paths = dict(tree='tree', signed_base='signed_fold', pose='pose',
                shaped_fold='shaped_fold', cp_fold='cp_fold', base_proof='base_proof')
            for key, bound_key in verified_paths.items():
                path = Path(paths[key]).resolve()
                path.relative_to(output)
                if verification.get('input_sha256', {}).get(bound_key) != sha256(path.read_bytes()).hexdigest():
                    raise ValueError('independent verification does not bind emitted artifact: '+key)
                report['artifacts'][key] = str(path.relative_to(output))
            if json.loads(Path(paths['tree']).read_bytes()) != tree:
                raise ValueError('verified pose uses a different semantic tree')
            verification_path = Path(paths['verification']).resolve()
            verification_path.relative_to(output)
            if json.loads(verification_path.read_bytes()) != verification:
                raise ValueError('saved independent verification differs from returned evidence')
            report['artifacts']['verification'] = str(verification_path.relative_to(output))
            compact_verification = {key: verification.get(key) for key in (
                'valid', 'status', 'requested_direction_count', 'attained_direction_count',
                'retained_length_count', 'physical_folding_sequence_proved', 'shaped_global_layers_checked')}
            report.update(signed_accepted=True, geometric_pose_accepted=True,
                accepted=True, run_completed=True, target_accepted=True, status='GEOMETRIC_POSE_ACCEPTED', stage='complete',
                physical_validity='STATIC_BASE_GLOBAL_CHECK_ACCEPTED; GEOMETRIC_POSE_VERIFIED',
                motion='UNVERIFIED', verification=compact_verification,
                pose_stages=pose.get('stages', {}), strict_assessment=_portable(pose.get('strict_assessment', {}), output))
            remaining()
        except Exception as error:
            report.update(accepted=False, status='RESOURCE_UNKNOWN' if (isinstance(error, TimeoutError)
                or getattr(error,'resource_unknown',False) is True) else 'REJECTED',
                stage=stage, reason=str(error), exception_type=type(error).__name__)
        report['elapsed_seconds'] = time.monotonic()-started
        report['wall_seconds'] = wall_seconds
        _write(output/'report.json', _portable(report, output))
        return _portable(report, output)

"""Bounded visual shaping over an admitted base or explicitly selected saved paper.

Use the bundled engine interpreter for toolbox execution. Independent readback
runs with the validation interpreter, whose environment includes Shapely. Saved original
paper can enter the opt-in detail stage; unreviewed candidates are never accepted.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def remaining(deadline):
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError('The shared shaping deadline expired.')
    return seconds


def readback(root, mesh_path, destination):
    """Parent-interpreter entry: inspect the saved facets, never formulas."""
    sys.path.insert(0, str(ROOT))
    from scripts.corigami_mesh_readback import read_mesh
    material_path = root / 'material.json'
    if not material_path.exists():
        material_path = root / 'material_readback.json'
    try:
        material = read(material_path)
        if material.get('valid') is not True:
            raise ValueError('Independent signed-base material admission is missing.')
        measured = read_mesh(read(mesh_path), read(root / 'base/prepared.json'), material)
        measured.update(valid=True, original_lengths_retained=len(material['branches']),
                        evidence='saved full-precision mesh and admitted signed-base material map')
    except Exception as error:
        measured = dict(valid=False, reason=str(error), exception=type(error).__name__)
    write(destination, measured)


def validate_mesh(root, mesh_path, destination, python, deadline):
    command = [str(python), str(Path(__file__).resolve()), '--readback',
               str(root), str(mesh_path), str(destination)]
    result = subprocess.run(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, timeout=remaining(deadline), check=False)
    if result.returncode:
        raise RuntimeError('Independent mesh readback process failed: ' + result.stderr[-2000:])
    measured = read(destination)
    if measured.get('valid') is not True:
        raise ValueError('Independent candidate readback rejected: ' + measured.get('reason', 'unknown reason'))
    return measured


def export_state(state, solved, directory, tree, root, validation_python, deadline, *, view_frame=None):
    from . import engine as bp
    from .shaper_vlm_views import render_state

    remaining(deadline)
    directory.mkdir(parents=True, exist_ok=False)
    shaped = state.to_shaped(solved)
    (directory / 'shaped.json').write_text(bp.dumps(shaped, indent=2) + '\n')
    cp = bp.to_fold(shaped, include_faces=True, ndigits=None, hinge_assignment='F')
    if not cp.get('faces_vertices') or not set(cp['edges_assignment']) <= {'B', 'M', 'V', 'F'}:
        raise ValueError('Candidate is not a complete assigned crease pattern.')
    write(directory / 'cp.fold', cp)
    mesh = bp.build_folded_mesh_3d(shaped)
    mesh_data = dict(vertices_2d=[list(map(float, p)) for p in mesh.vertices_2d],
                     vertices_3d=[list(map(float, p)) for p in mesh.vertices_3d],
                     faces=[list(map(int, f)) for f in mesh.faces])
    request = read(root / 'request.json')
    mesh_data['grid_size'] = request['square_grid']
    mesh_data['semantic_to_sheet'] = float(request['grid_units_per_semantic_unit']) / request['square_grid']
    write(directory / 'mesh.json', mesh_data)
    # The standard upstream FOLD exporter rounds coordinates. Keep full precision
    # in both frames so the user artifact agrees with the independently read mesh.
    folded = bp.mesh_to_fold_dict(mesh, 'VLM-selected COrigami shaping; layers unverified')
    folded['vertices_coords'] = mesh_data['vertices_3d']
    folded['file_frames'][0]['vertices_coords'] = [[.5-x, .5-y] for x, y in mesh_data['vertices_2d']]
    folded['edges_foldAngle'] = list(map(float, mesh.edges_fold_angle))
    write(directory / 'shaped.fold', folded)
    measured = validate_mesh(root, directory / 'mesh.json', directory / 'mesh_readback.json',
                             validation_python, deadline)
    render_state(mesh_data, tree, directory / 'render.png',
                 **({'frame': view_frame} if view_frame is not None else {}))
    remaining(deadline)
    return dict(state=state, directory=directory, checks=measured)


def original_segment_backend(root, tree, deadline):
    """Bind admitted original paper, with no exact shaping or owner aliases."""
    from fractions import Fraction
    from .corigami_pose import _bind_material, _digest
    from .original_branch_pose import OriginalBranchPoseState, execute_tool as execute_original
    from .original_pose_export import export_original_pose_state

    source = read(root / 'pose/original_pose_source.json')
    if source.get('schema') != 'original_branch_pose_source_v1':
        raise ValueError('Original segment posing requires admitted source metadata.')
    fold_path = root / 'pose/signed_base.fold'
    if sha256(fold_path.read_bytes()).hexdigest() != source['signed_fold_sha256']:
        raise ValueError('Original segment signed source changed after admission.')
    fold, material = read(fold_path), read(root / 'material.json')
    if not any(key in material for key in ('chain_material_binding', 'original_material_binding')):
        raise ValueError('Original-material posing requires admitted continuous source-owned material paths.')
    for name, value in [('tree', tree), ('material', material), ('candidate', fold)]:
        if _digest(value) != source['source_hashes'][name]:
            raise ValueError('Original segment source differs from admission: ' + name)
    bound = _bind_material(tree, {'root_edge': source['root_edge']}, material,
        Fraction(source['semantic_units_per_grid']), fold, source['layer_order'], deadline)
    state = OriginalBranchPoseState.from_bound(bound,
        source_hashes=source['source_hashes'], deadline=deadline)

    def execute(current, name, arguments, *, photo_target=False):
        # Validate only the real original-material catalog. Combined owners are
        # never substituted for a requested original name or joint.
        from .shaper_vlm_tools_validation import validate_arguments
        try:
            catalog = {row['name']: row for row in current.tool_catalog()}
            if name not in catalog:
                raise ValueError('Tool is unsupported for original measured segments: ' + str(name))
            validate_arguments(arguments, catalog[name]['parameters'])
            if photo_target:
                from .shaper_vlm_catalog import validate_photo_arguments
                validate_photo_arguments(name, arguments)
            candidate, evidence = execute_original(current, name, arguments,
                deadline=deadline, photo_target=photo_target)
            return candidate, dict(evidence, semantic_arguments=arguments,
                validation='Candidate geometry only; saved-mesh readback and model review remain required.')
        except (ValueError, TypeError, KeyError, IndexError, AssertionError, OverflowError) as error:
            return current, dict(ok=False, tool=name, message=str(error), semantic_arguments=arguments)

    return state, lambda current: current.describe(deadline=deadline), lambda current: current.tool_catalog(), execute, export_original_pose_state


def compact_original_readback(checks):
    """Model feedback only; full saved facets, paths and hashes stay on disk."""
    keys = ('valid', 'complete_square', 'original_lengths_retained', 'matched_directions',
            'requested_directions', 'max_shared_source_gap_grid', 'max_facet_isometry_error_grid',
            'shaped_global_layers_checked', 'physical_folding_sequence_proved')
    result = {key:checks[key] for key in keys if key in checks}
    branch_keys = ('branch', 'wanted_deg', 'distal_heading_samples_deg', 'all_distal_headings_match',
                   'length_grid', 'measured_length_grid', 'requested_length_grid', 'length_matches')
    result['branches'] = [{key:row[key] for key in branch_keys if key in row}
                          for row in checks.get('branches', [])]
    result['original_material_lengths'] = [{key:value for key,value in row.items()
        if key != 'source_path_segments'} for row in checks.get('original_material_lengths', [])]
    result['original_material_joints'] = [{key:value for key,value in row.items()
        if key != 'source_segments'} for row in checks.get('original_material_joints', [])]
    result['full_evidence'] = 'mesh_readback.json and original_branch_pose_state.json in the current state directory'
    return result


def comparison_views(accepted, current):
    """Show current paper first and its accepted predecessor only when different."""
    images, labels, seen = [], [], {}
    for label, item in [('current folded mesh (candidate if pending)', current),
                        ('most recent accepted paper', accepted)]:
        path = item['directory'] / 'render.png'
        digest = sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            labels[seen[digest]] += '; also ' + label
        else:
            seen[digest] = len(images)
            images.append(path)
            labels.append(label + ': actual folded mesh views')
    return images, labels


def direction_summary(checks, tree):
    """Summarize original named branches from measured distal-heading booleans.

    Missing/ambiguous rows are unverified; aggregate counts and tool results do
    not promote a branch to verified. Raw readback remains in the observation.
    """
    expected = [branch['name'] for branch in tree.get('children', [])
                if isinstance(branch, dict) and isinstance(branch.get('name'), str)]
    rows = checks.get('branches', [])
    rows = rows if isinstance(rows, list) else []
    verified, unmatched, unverified = [], [], []
    for name in expected:
        matches = [row for row in rows if isinstance(row, dict) and row.get('branch') == name]
        measured = (matches[0].get('all_distal_headings_match')
                    if checks.get('valid') is True and len(matches) == 1 else None)
        (verified if measured is True else unmatched if measured is False else unverified).append(name)
    return dict(verified_directions=verified, unmatched_directions=unmatched,
                unverified_directions=unverified, original_branch_count=len(expected),
                verified_direction_count=len(verified))


def current_paper_summary(current, accepted, tree, pending, phase='posing', *, reference_image=None):
    now = direction_summary(current['checks'], tree)
    before = direction_summary(accepted['checks'], tree)
    summary = dict(current=dict(candidate_status='pending_acceptance' if pending else 'accepted', **now),
        accepted_before=before,
        newly_verified_directions=[name for name in now['verified_directions']
                                   if name not in before['verified_directions']],
        lost_verified_directions=[name for name in before['verified_directions']
                                  if name not in now['verified_directions']],
        evidence='Per-original-branch all_distal_headings_match in independent saved-mesh readback; '
                 'direction verification only, separate from candidate acceptance and visible shape.',
        next_action=('Preserve verified directions; advance to their unmatched smaller branches. '
                     'Assess the visible overall pose and use pose_finished when ready for shaping; '
                     'all directions need not be verified and no score threshold changes phase.'
                     if phase == 'posing' else
                     'Shape visible flap forms while preserving original targets and verified directions.') +
                    ' Review pending paper against accepted_before; history failures do not undo current verification.')
    if reference_image is not None:
        def headings(item):
            return [dict(branch=row.get('branch'),
                         distal_heading_samples_deg=row.get('distal_heading_samples_deg', []))
                    for row in item['checks'].get('branches', []) if isinstance(row, dict)]
        summary = dict(current=dict(candidate_status='pending_acceptance' if pending else 'accepted',
                                    measured_branch_directions=headings(current)),
            accepted_before=dict(measured_branch_directions=headings(accepted)),
            evidence='Actual distal-heading samples from independent saved-mesh readback; '
                     'visible pose and form require assessment of folded paper against the reference image.',
            next_action=('Choose branch azimuths and elevations from the reference image and assess the visible pose; '
                         'use pose_finished when ready for shaping.' if phase == 'posing' else
                         'Refine flap forms while preserving the photo-directed pose you accepted.') +
                        ' Preserve original branches, material lengths and the complete square. '
                        'Review pending paper against accepted_before using actual folded mesh views.')
    return summary


def _visual_rows(judgment):
    rows = judgment.get('visual_evidence')
    if not isinstance(rows, list) or not rows:
        return []
    return [row for row in rows if isinstance(row, dict)
            and row.get('status') in ('met', 'failed', 'unverified')
            and row.get('view') == 'current_folded_mesh'
            and isinstance(row.get('feature'), str) and row['feature'].strip()
            and isinstance(row.get('observation'), str) and row['observation'].strip()]


def candidate_change(accepted, candidate):
    """Compare saved geometry exactly, independent of JSON formatting and scores."""
    before = read(accepted['directory'] / 'mesh.json')
    after = read(candidate['directory'] / 'mesh.json')
    fields = ('vertices_2d', 'vertices_3d', 'faces')
    if any(not isinstance(mesh.get(field), list) or not mesh[field]
           for mesh in (before, after) for field in fields):
        raise ValueError('Saved mesh comparison requires vertices_2d, vertices_3d and faces.')
    changed = [field for field in fields if before[field] != after[field]]
    result = dict(mesh_changed=bool(changed), changed_mesh_fields=changed,
                shaped_state_changed=(read(accepted['directory'] / 'shaped.json')
                                      != read(candidate['directory'] / 'shaped.json')),
                accepted_directory=str(accepted['directory']),
                candidate_directory=str(candidate['directory']),
                comparison='exact parsed saved arrays; no numeric tolerance')
    if 'original_semantic_tree' in before or 'original_semantic_tree' in after:
        from .original_pose_readback import compare_original_meshes
        material = read(candidate['material_path'])
        measured = compare_original_meshes(before, after, material)
        destination = candidate['directory'] / 'original_material_comparison.json'
        write(destination, measured)
        result['original_material_comparison'] = dict(path=str(destination),
            valid=measured['valid'], branches=[{key:value for key,value in row.items()
                if key != 'corresponding_vertices'} for row in measured['owners']],
            joints=measured.get('original_joint_angles', []), evidence='Independent saved-facet comparison on common source refinement.')
    return result


def candidate_benefit(response, change):
    judgment = response.get('judgment', {})
    if not isinstance(judgment, dict):
        return False
    benefit = judgment.get('candidate_benefit', {})
    if not isinstance(benefit, dict) or not _visual_rows(judgment):
        return False
    return ((change['mesh_changed'] or (change['shaped_state_changed']
                                      and benefit.get('kind') == 'useful_intermediate'))
            and benefit.get('kind') in ('improvement', 'useful_intermediate')
            and benefit.get('view') == 'current_folded_mesh'
            and isinstance(benefit.get('comparison'), str) and bool(benefit['comparison'].strip())
            and (benefit['kind'] != 'useful_intermediate'
                 or isinstance(benefit.get('next_use'), str) and bool(benefit['next_use'].strip())))


def photo_candidate_review(response, change, *, phase, views_available):
    """Check compact model evidence; this does not verify image semantics.

    A fixed posing checkpoint exposes cumulative drift during shaping. Unrelated
    obscured details may stay unresolved; the required gain/pose comparisons may
    not silently pass when the model cannot assess them.
    """
    def concrete(value):
        return (isinstance(value, str) and bool(value.strip())
                and '<' not in value and '>' not in value)
    issues = []
    judgment = response.get('judgment', {})
    review = judgment.get('photo_comparison') if isinstance(judgment, dict) else None
    if not views_available:
        issues.append('Required current, accepted or posing-checkpoint views are unavailable.')
    if not candidate_benefit(response, change) or not change.get('mesh_changed'):
        issues.append('Photo retention requires a changed mesh and demonstrated visual benefit.')
    if not isinstance(review, dict):
        return dict(keep=False, issues=issues + ['Feature-specific photo comparison is missing.'])
    improved, worsened = review.get('improved'), review.get('worsened')
    if not isinstance(improved, list) or not improved:
        issues.append('No feature-specific improvement was reported.')
    else:
        visual_features = {row['feature'] for row in _visual_rows(judgment) if row['status'] != 'unverified'}
        for row in improved:
            if (not isinstance(row, dict)
                    or not all(concrete(row.get(key)) for key in ('feature', 'comparison'))
                    or row.get('feature') not in visual_features):
                issues.append('Improvement lacks matching current-mesh feature evidence and a comparison with accepted paper.')
                break
    if not isinstance(worsened, list):
        issues.append('What worsened was not explicitly reviewed.')
    elif worsened:
        issues.append('A reported regression prevents retention.')
    # The same typed comparison may accompany the photo comparison or live
    # inside it. Do not choose between contradictory duplicate evidence.
    nested = 'pose_preservation' in review
    sibling = 'pose_preservation' in judgment
    if nested and sibling and review['pose_preservation'] != judgment['pose_preservation']:
        issues.append('Conflicting pose preservation evidence was reported in both positions.')
    preservation = review.get('pose_preservation') if nested else judgment.get('pose_preservation')
    for baseline in ['accepted_before'] + (['posing_checkpoint'] if phase == 'shaping' else []):
        row = preservation.get(baseline) if isinstance(preservation, dict) else None
        if (not isinstance(row, dict) or row.get('status') not in ('preserved', 'improved')
                or not concrete(row.get('comparison'))):
            issues.append(f'Pose comparison with {baseline} is missing, regressed or unverified.')
    return dict(keep=not issues, issues=list(dict.fromkeys(issues)),
                preservation_sources=[path for path, present in (
                    ('judgment.photo_comparison.pose_preservation', nested),
                    ('judgment.pose_preservation', sibling)) if present],
                provenance='Structured model visual comparison; image semantics and physical proof remain unverified.')


def stop_judgment(response, checks, tree, *, rolled_back=False, phase='shaping', reference_image=None):
    """Check consistency, not image semantics: visual statements remain model claims."""
    raw = response.get('judgment', {})
    judgment = raw if isinstance(raw, dict) else {}
    rows = _visual_rows(judgment)
    issues = judgment.get('unresolved_issues')
    declared_issues = issues if isinstance(issues, list) and all(isinstance(x, str) and x.strip() for x in issues) else []
    contradictions = []
    if phase != 'shaping':
        contradictions.append('Posing stopped before the explicit pose_finished handoff; shaping remains unresolved.')
    if judgment.get('outcome') not in ('met', 'unresolved'):
        contradictions.append('Stop lacks a structured met/unresolved outcome.')
    if not isinstance(issues, list) or declared_issues != issues:
        contradictions.append('Stop lacks a valid unresolved_issues list.')
    raw_rows = judgment.get('visual_evidence')
    if not isinstance(raw_rows, list) or not rows or len(rows) != len(raw_rows):
        contradictions.append('Concrete visual evidence from the current folded mesh is missing or malformed.')
    contradictions.extend('Visual feature ' + row['feature'] + ' is ' + row['status'] + '.'
                          for row in rows if row['status'] != 'met')
    expected = [branch.get('name') for branch in tree.get('children', [])]
    measured_rows = checks.get('branches', [])
    measured_rows = measured_rows if isinstance(measured_rows, list) else []
    checked_names = [row.get('branch') for row in measured_rows if isinstance(row, dict)]
    if (not expected or checks.get('requested_directions') != len(expected)
            or sorted(str(x) for x in checked_names) != sorted(str(x) for x in expected)):
        contradictions.append('Checked branches do not cover the original requested branches.')
    if reference_image is None and (type(checks.get('matched_directions')) is not int
            or checks.get('matched_directions') != checks.get('requested_directions')
            or not measured_rows or any(not isinstance(row, dict)
                or row.get('all_distal_headings_match') is not True for row in measured_rows)):
        contradictions.append('Not all original requested directions are measured as met.')
    if checks.get('valid') is not True or checks.get('complete_square') is not True:
        contradictions.append('Complete square geometry has not been verified.')
    if not expected or checks.get('original_lengths_retained') != len(expected):
        contradictions.append('All original requested material lengths have not been verified.')
    if rolled_back:
        contradictions.append('Pending edit was rolled back; its visual assessment does not establish the selected state.')
    if judgment.get('outcome') == 'unresolved' and not declared_issues:
        contradictions.append('Unresolved stop did not name its remaining issue.')
    outcome = 'met' if judgment.get('outcome') == 'met' and not contradictions and not declared_issues else 'unresolved'
    return dict(outcome=outcome, claimed_outcome=judgment.get('outcome'),
                visual_evidence=rows, unresolved_issues=list(dict.fromkeys(declared_issues + contradictions)),
                contradictions=contradictions,
                target_authority='reference_image' if reference_image is not None else 'semantic_tree',
                original_direction_targets_required=reference_image is None,
                provenance='model visual assessment; deterministic consistency check only; physical proof separate')


def run_loop(initial, *, choose_action, tool_catalog, execute_tool, observe,
             export_candidate, target, tree, max_steps, deadline, trace,
             checkpoint=lambda: None, reference_image=None, reference_pose_description=None,
             photo_guided=False, candidate_check=None, detail_shaping=False,
             start_in_detail=False, detail_observe=None):
    """Pure orchestration seam for offline tests; immutable states permit rollback.

    An apply or stop keeps a pending candidate only with explicit visual benefit.
    Unsupported edits and discard responses roll it back. Posing advances only
    through the model's explicit pose_finished decision. A final review and phase
    handoff may follow the last tool attempt; unseen edits are never accepted.
    """
    from .shaper_vlm_catalog import phase_catalog
    from .shaper_vlm_client import validate_decision

    accepted, pending = initial, None
    posing_checkpoint = initial if start_in_detail else None
    photo_reference = reference_image if photo_guided else None
    phase, pose_scores = 'shaping' if start_in_detail else 'posing', []
    model_calls = responses = applied = kept = discarded = 0
    status, reason, completed = 'STEP_LIMIT', 'The shaping action budget was exhausted.', False
    history = []
    final_judgment = dict(outcome='unresolved', claimed_outcome=None, visual_evidence=[],
                          unresolved_issues=['No structured final visual assessment was completed.'])
    detail_parts = [row['name'] for row in tree.get('children', []) if isinstance(row, dict) and 'name' in row]
    final_detail = dict(valid=False, parts=[], issues=['No final per-part detail assessment was completed.'])
    def remember(event):
        # Feed back decision history, not all old mesh facet/branch diagnostics.
        compact = {key: event[key] for key in ('turn', 'action', 'reason',
            'disposition', 'failure', 'tool', 'arguments', 'attempt', 'state_directory',
            'deterministic_repeat_of_turn', 'candidate_review', 'stop_judgment',
            'candidate_change', 'visual_improvement_credited', 'phase', 'pose_score',
            'phase_transition', 'photo_candidate_review', 'detail_assessment', 'detail_shaping', 'stage') if key in event}
        if isinstance(event.get('tool_result'), dict):
            compact['tool_result'] = {key: event['tool_result'][key]
                for key in ('ok', 'message', 'validation') if key in event['tool_result']}
        if isinstance(event.get('post_checks'), dict):
            compact['post_checks'] = {key: event['post_checks'][key]
                for key in ('valid', 'complete_square', 'matched_directions', 'requested_directions')
                if key in event['post_checks']}
        history.append(compact)
        checkpoint()
    try:
        if detail_shaping and not photo_guided:
            raise ValueError('Detail shaping requires photo-guided mode.')
        if start_in_detail and not detail_shaping:
            raise ValueError('A saved detail start requires detail shaping.')
        if photo_guided and reference_image is None:
            raise ValueError('Photo-guided shaping requires a reference photo.')
        if photo_guided and not start_in_detail and (not isinstance(reference_pose_description, str)
                                            or not reference_pose_description.strip()):
            raise ValueError('Photo shaping requires a model-generated reference pose description.')
        while True:
            current = pending if pending is not None else accepted
            observation = detail_observe if detail_shaping and phase == 'shaping' and detail_observe else observe
            view, images = observation(current, accepted, pending is not None)
            # Put current measured placement first, ahead of the larger raw
            # diagnostics and history. This changes guidance, never execution.
            view = dict(current_paper_summary=current_paper_summary(
                current, accepted, tree, pending is not None, phase, reference_image=photo_reference), **view)
            view['phase'] = phase
            view['detail_shaping'] = detail_shaping and phase == 'shaping'
            view['stage'] = 'photo_detail' if view['detail_shaping'] else phase
            if view['detail_shaping']:
                view['original_detail_part_names'] = detail_parts
                view['detail_review_parts'] = [pending['detail_part']] if pending is not None else []
            view['target_authority'] = ('reference_image_for_form_fixed_accepted_pose_for_posture' if view['detail_shaping']
                                        else 'reference_image' if photo_guided else 'semantic_tree')
            view['photo_guided'] = photo_guided
            view['original_direction_targets_required'] = not photo_guided
            if photo_guided and posing_checkpoint is not None:
                checkpoint_view = posing_checkpoint['directory'] / 'render.png'
                view['image_labels'] = [*view.get('image_labels', ['actual rendered paper view'] * len(images)),
                    'Posing checkpoint: actual folded mesh at pose_finished; compare cumulative pose changes.']
                images = [*images, checkpoint_view]
                view['posing_checkpoint_directory'] = str(posing_checkpoint['directory'])
                view['posing_checkpoint_mesh_readback'] = (compact_original_readback(posing_checkpoint['checks'])
                    if view.get('backend') == 'original_signed_material' else posing_checkpoint['checks'])
            if reference_image is not None:
                if photo_guided and reference_pose_description is not None:
                    view['reference_pose_description'] = reference_pose_description
                images = [*images, Path(reference_image['path'])]
                view['image_labels'] = [*view.get('image_labels',
                    ['actual rendered paper view'] * (len(images)-1)),
                    'External visual target reference only; this is not the generated paper. ' +
                    (('Reference image guides local form only. Fixed accepted paper and posing_checkpoint govern stance, '
                      'joint posture, supports, heights and headings. Original tree governs branch structure and lengths. ')
                     if view['detail_shaping'] else
                    (('Reference image governs pose and form, including branch azimuth and elevation. '
                      'Original tree governs branch structure and lengths; original directions are diagnostic only. ')
                     if photo_guided else 'Original tree governs branch counts, lengths and directions. ')) +
                    'Judge current paper only from actual folded mesh views.']
                view['external_visual_target'] = {key: reference_image[key] for key in ('role', 'sha256')}
            view['current_state_directory'] = str(current['directory'])
            if pending is not None:
                view['candidate_change'] = pending['candidate_change']
            if photo_guided:
                view['photo_comparison_required_baselines'] = ['accepted_before'] + (
                    ['posing_checkpoint'] if phase == 'shaping' else [])
                view['photo_comparison_views_available'] = all(
                    (item['directory'] / 'render.png').is_file()
                    for item in [current, accepted] + ([posing_checkpoint] if posing_checkpoint else []))
            available = phase_catalog(tool_catalog(current['state']), phase, max_steps-applied)
            if view['detail_shaping']:
                from .shaper_detail import detail_catalog
                available = detail_catalog(available)
                view['detail_tool_limit'] = ('Only currently admitted local pose-preserving form tools are exposed. '
                    'An empty catalog means diagnose the visible detail gaps and stop unresolved; do not propose prerequisites or restart posing.')
            remaining(deadline)
            model_calls += 1
            event = dict(turn=model_calls, stage=view['stage'] if view['detail_shaping'] else 'model',
                         detail_shaping=view['detail_shaping'], phase=phase, pre_checks=current['checks'],
                         current_paper_summary=view['current_paper_summary'],
                         pending_review=pending is not None, remaining_steps=max_steps-applied,
                         catalog_names=[row.get('name', row.get('tool')) if isinstance(row, dict) else row for row in available],
                         input_images=[dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest()
                                            if path.is_file() else None,
                                            label=view.get('image_labels', [])[index]
                                            if index < len(view.get('image_labels', [])) else 'actual rendered view')
                                       for index, path in enumerate(images)])
            if reference_image is not None:
                event['external_visual_target'] = reference_image
                if photo_guided:
                    event['reference_pose_description'] = reference_pose_description
            trace.append(event)
            checkpoint()
            response = choose_action(task=target, tree=tree, catalog=available,
                state=view, history=history, images=images,
                remaining_steps=max_steps-applied, deadline=deadline, phase=phase)
            responses += 1
            event['choice'] = response
            validate_decision(response, catalog=available, phase=phase,
                              remaining_steps=max_steps-applied, state=view)
            if phase == 'posing':
                event['pose_score'] = response['pose_score']
                pose_scores.append(dict(turn=model_calls, pose_score=response['pose_score'],
                                        reason=response.get('reason', ''),
                                        state_directory=str(current['directory'])))
            checkpoint()
            action = response.get('action')
            event['action'] = action
            event['reason'] = response.get('reason', '')
            if action not in ('apply', 'stop', 'discard'):
                raise ValueError('The VLM returned an unknown action.')
            if action == 'discard':
                if pending is None:
                    event.update(disposition='rejected', failure='No pending candidate exists to discard.')
                    remember(event)
                    status, reason = 'INVALID_ACTION', event['failure']
                    break
                event.update(disposition='discarded', discarded_directory=str(pending['directory']))
                pending = None
                discarded += 1
                remember(event)
                # Shaping may finish after its final discard. In posing, show
                # restored paper once more so the model can stop or explicitly
                # hand off. No pending candidate remains to discard again.
                if applied >= max_steps and phase == 'shaping':
                    completed, status, reason = True, 'COMPLETED', response.get('reason', 'Final candidate discarded.')
                    break
                continue
            rolled_back = False
            if pending is not None:
                event['candidate_change'] = pending['candidate_change']
                event['visual_improvement_credited'] = False
            keep_pending = pending is not None and candidate_benefit(response, pending['candidate_change'])
            if pending is not None and photo_guided:
                event['photo_candidate_review'] = photo_candidate_review(response, pending['candidate_change'],
                    phase=phase, views_available=view['photo_comparison_views_available'])
                keep_pending = event['photo_candidate_review']['keep']
            if pending is not None and view['detail_shaping']:
                from .shaper_detail import detail_assessment
                event['detail_assessment'] = detail_assessment(response, [pending['detail_part']])
                keep_pending = keep_pending and event['detail_assessment']['valid']
            if pending is not None and not keep_pending:
                unchanged = not pending['candidate_change']['mesh_changed']
                event.update(candidate_review=('rolled_back_unchanged_mesh' if unchanged
                                                else 'rolled_back_no_demonstrated_benefit'),
                             discarded_directory=str(pending['directory']))
                if unchanged:
                    event['failure'] = ('The emitted mesh is unchanged from the accepted predecessor; '
                                        'the claimed improvement is rejected. A changed nonvisual state '
                                        'requires useful_intermediate evidence and a concrete next use.')
                pending = None
                discarded += 1
                rolled_back = True
                if action == 'apply':
                    # These arguments were chosen for the child. Re-render and ask on
                    # restored paper rather than silently reinterpret the same request.
                    event.update(disposition='discarded',
                                 reason='Pending edit rolled back without demonstrated benefit; proposed next tool was not executed.')
                    remember(event)
                    continue
            if pending is not None:
                event['candidate_review'] = ('model_evidence_of_benefit'
                    if pending['candidate_change']['mesh_changed'] else 'kept_nonvisual_intermediate')
                event['visual_improvement_credited'] = (pending['candidate_change']['mesh_changed']
                    and response['judgment']['candidate_benefit']['kind'] == 'improvement')
                event['kept_directory'] = str(pending['directory'])
                accepted, pending = pending, None
                kept += 1
            event['disposition'] = 'kept' if 'kept_directory' in event else 'reviewed'
            if action == 'stop':
                final_judgment = stop_judgment(response, accepted['checks'], tree,
                    rolled_back=rolled_back, phase=phase, reference_image=photo_reference)
                if view['detail_shaping']:
                    from .shaper_detail import detail_assessment
                    final_detail = detail_assessment(response, [])
                    event['detail_assessment'] = final_detail
                    if not final_detail['valid'] or any(row['status'] != 'met' for row in final_detail['parts']):
                        final_judgment['outcome'] = 'unresolved'
                        final_judgment['unresolved_issues'] = list(dict.fromkeys([
                            *final_judgment['unresolved_issues'], *final_detail['issues'],
                            *('Photo detail remains '+row['status']+': '+row['part']
                              for row in final_detail['parts'] if row['status'] != 'met')]))
                event['stop_judgment'] = final_judgment
                completed, status = True, 'COMPLETED'
                reason = ('Visual and measured targets assessed met; physical proof remains separate.'
                          if final_judgment['outcome'] == 'met' else
                          'Stopped unresolved: ' + '; '.join(final_judgment['unresolved_issues']))
                # Keep the raw response for audit, not its contradicted success as canonical reason.
                event['reason'] = reason
                remember(event)
                break
            if response.get('tool') == 'pose_finished':
                # A reviewed phase decision, never geometry execution or an
                # attempt. A rolled-back child already continued above.
                event.update(tool='pose_finished', arguments={},
                             disposition='phase_transition',
                             state_directory=str(accepted['directory']),
                             phase_transition=dict(previous='posing', current='shaping'))
                if photo_guided:
                    posing_checkpoint = accepted
                    event['posing_checkpoint_directory'] = str(accepted['directory'])
                phase = 'shaping'
                remember(event)
                # Even with no attempts left, collect a fresh shaping assessment
                # instead of converting a pose score into final success.
                continue
            if applied >= max_steps:
                event['failure'] = 'A shaping tool cannot run during final review.'
                remember(event)
                status, reason = 'INVALID_ACTION', event['failure']
                break
            name, arguments = response.get('tool'), response.get('arguments', {})
            event.update(tool=name, arguments=arguments, state_directory=str(accepted['directory']))
            for previous in reversed(history):
                if (previous.get('state_directory') == str(accepted['directory'])
                        and previous.get('tool') == name and previous.get('arguments') == arguments):
                    event['deterministic_repeat_of_turn'] = previous['turn']
                    break
            names = {row.get('name', row.get('tool')) if isinstance(row, dict) else row for row in available}
            applied += 1
            event['attempt'] = applied
            if name not in names or not isinstance(arguments, dict):
                event.update(disposition='rejected', failure='Tool or arguments are outside the current legal catalog.')
                remember(event)
                continue
            remaining(deadline)
            try:
                if photo_guided:
                    from .shaper_vlm_catalog import validate_photo_arguments
                    validate_photo_arguments(name, arguments)
                candidate, outcome = execute_tool(accepted['state'], name, arguments,
                    **({'photo_target': True} if photo_guided else {}))
                event['tool_result'] = outcome
                if outcome.get('ok') is not True:
                    event['disposition'] = 'tool_failed'
                else:
                    exported = export_candidate(candidate, applied)
                    change = candidate_change(accepted, exported)
                    event.update(post_checks=exported['checks'], candidate_directory=str(exported['directory']))
                    if candidate_check is not None:
                        admission = candidate_check(accepted, exported, name, arguments)
                        if admission is not None:
                            change[name] = admission.get('compact', {})
                            event['candidate_change'] = change
                            if admission.get('valid') is not True:
                                raise ValueError('Saved candidate failed '+name+' material admission: ' +
                                                 str(admission.get('failure', admission.get('compact', {}))))
                    if view['detail_shaping']:
                        from .shaper_detail import check_detail_pose
                        admission = check_detail_pose(posing_checkpoint['directory'], exported['directory'],
                                                      initial['material_path'])
                        write(exported['directory'] / 'detail_pose_comparison.json', admission)
                        change['detail_pose_preservation'] = admission
                        if admission.get('valid') is not True:
                            raise ValueError(admission.get('failure', 'Detail edit changed the accepted pose.'))
                    event.update(post_checks=exported['checks'], candidate_change=change,
                                 candidate_directory=str(exported['directory']),
                                 visual_improvement_credited=False)
                    if not change['mesh_changed'] and not change['shaped_state_changed']:
                        event.update(disposition='no_change_rejected',
                            failure='Tool execution succeeded, but saved mesh and shaped state are unchanged; accepted predecessor preserved.')
                        discarded += 1
                    else:
                        pending = dict(exported, candidate_change=change, detail_part=arguments.get('element_name'))
                        event['disposition'] = 'pending_review'
            except Exception as error:
                event.update(disposition='candidate_rejected', failure=str(error), exception=type(error).__name__)
                if isinstance(error, TimeoutError):
                    raise
            remember(event)
    except Exception as error:
        status = 'TIMED_OUT' if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)) else 'PROVIDER_FAILED'
        reason = str(error)
        if trace and trace[-1].get('stage') in ('model', 'photo_detail') and 'choice' in trace[-1]:
            trace[-1].update(disposition='invalid_response', failure=reason, exception=type(error).__name__)
        if trace and trace[-1].get('stage') in ('model', 'photo_detail') and 'choice' not in trace[-1]:
            trace[-1].update(disposition='model_failed', failure=reason, exception=type(error).__name__)
            metadata = getattr(error, 'metadata', None)
            if isinstance(metadata, dict):
                trace[-1]['model_error_metadata'] = metadata
            for attribute in ('model', 'usage'):
                value = getattr(error, attribute, None)
                if value is not None:
                    trace[-1]['_' + attribute] = value
        checkpoint()
    if pending is not None:
        trace.append(dict(stage='finalize', phase=phase, disposition='discarded_unreviewed',
                          discarded_directory=str(pending['directory']), reason=reason))
        discarded += 1
        checkpoint()
    return accepted, dict(status=status, reason=reason, completed=completed, phase=phase,
        detail_shaping=detail_shaping, detail_start='selected_saved_paper' if start_in_detail else 'pose_finished_handoff',
        detail_assessment=final_detail if detail_shaping else None,
        photo_guided=photo_guided,
        posing_checkpoint_directory=str(posing_checkpoint['directory']) if posing_checkpoint else None,
        target_authority='reference_image' if photo_guided else 'semantic_tree',
        original_direction_targets_required=not photo_guided,
        original_direction_comparison_role='diagnostic_only' if photo_guided else 'target_requirement',
        pose_finished=phase == 'shaping', pose_scores=pose_scores,
        pose_score=pose_scores[-1]['pose_score'] if pose_scores else None,
        model_calls=model_calls, model_responses=responses, tool_attempts=applied,
        kept_candidates=kept, discarded_candidates=discarded,
        target_accepted=final_judgment['outcome'] == 'met',
        model_assessed_visual_outcome=final_judgment['outcome'],
        claimed_visual_outcome=final_judgment['claimed_outcome'], stop_judgment=final_judgment)


def run(output, target, max_steps, deadline, validation_python, shaper_reference_image=None, *, photo_guided=False, position_from_tree=False, photo_first_pose=False,
        detail_shaping=False, start_state=None):
    began = time.monotonic()
    root = Path(output).resolve()
    directory = root / 'vlm'
    directory.mkdir(exist_ok=False)
    trace = []
    def portable(value):
        if isinstance(value, dict):
            return {k: portable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [portable(v) for v in value]
        if isinstance(value, str) and value.startswith(str(root) + os.sep):
            return str(Path(value).relative_to(root))
        return value
    def checkpoint():
        write(directory / 'trace.json', portable(trace))
    report = dict(valid=False, geometry_valid=False, status='STARTING', reason='',
                  model_calls=0, model_responses=0, artifacts={},
                  shaped_global_layers_checked=False, physical_folding_sequence_proved=False,
                  useful_shape='VLM judgement; no physical validity claim')
    try:
        if photo_first_pose and (not photo_guided or position_from_tree or start_state is not None):
            raise ValueError('Photo first pose requires photo guidance and a fresh base, without tree positioning.')
        if detail_shaping and not photo_guided:
            raise ValueError('Detail shaping requires --photo-guided and a reference photo.')
        if start_state is not None and (not detail_shaping or position_from_tree):
            raise ValueError('--start-state requires --detail-shaping and cannot reset from tree targets.')
        reference = None
        if shaper_reference_image is not None:
            reference = read(root/'request.json')['shaper_reference_image']
            path = Path(shaper_reference_image).resolve()
            if path != (root/reference['path']).resolve() or sha256(path.read_bytes()).hexdigest() != reference['sha256']:
                raise ValueError('External visual target differs from the request snapshot.')
            reference = dict(reference, path=str(path))
            report['shaper_reference_image'] = portable(reference)
            report['artifacts']['shaper_reference_image'] = str(path.relative_to(root))
        if photo_guided and reference is None:
            raise ValueError('Photo-guided shaping requires a reference photo.')
        from .shaper_vlm_client import choose_action

        tree = read(root / 'tree.json')
        signed_path = root / 'base/signed.json'
        report['source_signed_sha256'] = sha256(signed_path.read_bytes()).hexdigest()
        original_segments = (root / 'base/linear_chain_context.json').exists() or position_from_tree or photo_first_pose or detail_shaping
        if (position_from_tree or photo_first_pose) and not (root / 'pose/original_pose_source.json').is_file():
            raise ValueError('Tree positioning requires admitted original-material source metadata.')
        if original_segments:
            state, describe, tool_catalog, execute_tool, export_original = original_segment_backend(root, tree, deadline)
            solved = None
            context = nullcontext()
            report.update(shaping_tools_scope='original_measured_segments',
                form_shaping_supported=True,
                form_shaping_status='NARROW_BRANCH_WITH_LOCAL_AND_SAVED_MESH_ADMISSION')
            def export_current(current, destination, *, view_frame=None):
                result = export_original(current, destination, tree, root, validation_python,
                                         deadline, view_frame=view_frame)
                return dict(result, material_path=root / 'material.json')
        else:
            from . import engine as bp
            from .engine import timeout
            from .engine.shaping.state import describe
            from .shaper_vlm_tools import tool_catalog, execute_tool
            solved = bp.loads(signed_path.read_text())
            state = bp.ShapingState.from_solved(solved)
            context = timeout.cooperative_timeout(remaining(deadline))
            report['shaping_tools_scope'] = 'combined_engine_elements'
            def export_current(current, destination, *, view_frame=None):
                return export_state(current, solved, destination, tree, root, validation_python,
                                    deadline, view_frame=view_frame)
        artifact_files = dict(mesh='mesh.json', shaped_fold='shaped.fold', cp_fold='cp.fold',
            render='render.png', mesh_readback='mesh_readback.json', shaped_record='shaped.json')
        if original_segments:
            artifact_files.update(original_pose_state='original_branch_pose_state.json',
                native_shaped_fold='native_shaped.fold', native_cp_fold='native_shaping_pattern.fold')
        def preserve_exports(current):
            for key, filename in artifact_files.items():
                shutil.copyfile(current['directory'] / filename, directory / filename)
                report['artifacts'][key] = str((directory / filename).relative_to(root))
            report.update(geometry_valid=True, output_preserved=True)
        with context:
            photo_targets = None
            photo_initial = None
            reference_pose_description = None
            if photo_first_pose:
                from .shaper_vlm_client import describe_photo_first_pose
                from .photo_first_pose import position_from_photo, measure_targets
                description_began = time.monotonic()
                report.update(photo_first_pose=True, reference_pose_description_calls=1,
                    reference_pose_description_responses=0, model_calls=1,
                    photo_initial_targets_attained=False, stage='photo_first_pose_targets')
                write(directory / 'report.json', report)
                event = dict(stage='photo_first_pose_targets', disposition='started', photo_sha256=reference['sha256'])
                trace.append(event)
                checkpoint()
                try:
                    selected = describe_photo_first_pose(Path(reference['path']), tree, state.bound['anchor'], deadline=deadline)
                    photo_targets = {key: value for key, value in selected.items() if not key.startswith('_')}
                    reference_pose_description = photo_targets['description']
                    report.update(reference_pose_description_responses=1, model_responses=1)
                    write(directory / 'photo_pose_targets.json', dict(photo_targets,
                        model=selected.get('_model'), usage=selected.get('_usage'), photo_sha256=reference['sha256'],
                        tree_sha256=sha256((root/'tree.json').read_bytes()).hexdigest(),
                        authority='Photo-selected semantic headings; original tree attachments and lengths frozen.'))
                    report['artifacts']['photo_pose_targets'] = 'vlm/photo_pose_targets.json'
                    event['disposition'] = 'completed'
                except Exception as error:
                    event.update(disposition='failed', failure=str(error))
                    # Only a failed first provider call needs this extra export.
                    # Preserve a visible, independently checked base while the
                    # request remains failed; no automatic photo pose is claimed.
                    try:
                        preserved = export_current(state, directory / 'base')
                        preserve_exports(preserved)
                        report.update(initial_pose_source='signed_base',
                            base_preserved_after_photo_model_failure=True)
                        report['artifacts']['initial_render'] = 'vlm/base/render.png'
                    except Exception as preservation_error:
                        report['base_preservation_failure'] = str(preservation_error)
                    raise
                finally:
                    report['reference_pose_description_seconds'] = time.monotonic()-description_began
                    write(directory / 'report.json', report)
                    checkpoint()
                event = dict(stage='photo_positioning', disposition='started')
                trace.append(event)
                checkpoint()
                try:
                    candidate, position_report = position_from_photo(state, photo_targets, directory / 'photo-position', deadline=deadline)
                    photo_initial = export_current(candidate, directory / 'photo-initial')
                    verified = measure_targets(photo_initial['checks'], photo_targets)
                    write(directory / 'photo_position_readback.json', verified)
                    report['artifacts']['photo_position_readback'] = 'vlm/photo_position_readback.json'
                    if not verified['valid']:
                        raise ValueError('Independent photo-positioned mesh readback did not verify every selected branch heading.')
                    state = candidate
                    report.update(position_from_tree=False, initial_pose_source='photo',
                        photo_initial_targets_attained=True, photo_world_orientation=state.bound['photo_world_orientation'])
                    event.update(disposition='independently_verified', checks=verified)
                except (ValueError, AssertionError) as error:
                    # Failed whole-set construction is diagnostic only. Resume the
                    # ordinary model loop from the still-admitted unedited base.
                    photo_initial = None
                    state.bound['photo_world_orientation'] = dict(photo_targets['body_orientation'],
                        kind='rigid_global_posture_v1', anchor_branch=state.bound['anchor'],
                        anchor_semantic_azimuth=state.bound['anchor_azimuth'])
                    report.update(initial_pose_source='signed_base', photo_initial_failure=str(error),
                                  photo_world_orientation=state.bound['photo_world_orientation'])
                    failed_report = directory / 'photo-position/pose_report.json'
                    if failed_report.is_file():
                        failure = read(failed_report)
                        report['photo_initial_rejected_targets'] = failure.get('final_requested_action_states', [])
                        report['photo_initial_first_failure'] = failure.get('first_failure')
                    event.update(disposition='rejected_returned_to_signed_base', failure=str(error))
                report['artifacts']['photo_position_report'] = 'vlm/photo-position/pose_report.json'
                report['stage'] = 'shaping'
                checkpoint()
            if start_state is not None:
                from .original_pose_resume import load_original_state
                state, resume = load_original_state(state, start_state, read(root / 'material.json'), deadline=deadline)
                report.update(position_from_tree=False, initial_pose_source='saved_accepted_paper',
                              resumed_paper=resume, detail_shaping=True)
                trace.append(dict(stage='saved_paper_admission', disposition='independently_verified', **resume))
            elif position_from_tree:
                from .tree_position_start import position_original_from_tree
                state, position_report = position_original_from_tree(state, directory / 'tree-position', deadline=deadline)
                report.update(position_from_tree=True, initial_pose_source='tree',
                    tree_positioning_status=position_report['status'])
                report['artifacts']['tree_position_report'] = 'vlm/tree-position/pose_report.json'
                report['artifacts']['tree_position_state'] = 'vlm/tree-position/native_pose.json'
            elif not photo_first_pose:
                report.update(position_from_tree=False, initial_pose_source='signed_base')
            initial = photo_initial if photo_initial is not None else export_current(state, directory / 'base')
            if start_state is not None:
                # Fresh exports must retain the exact saved paper, not merely a
                # matching semantic pose or independently centered picture.
                for field in ('vertices_2d', 'vertices_3d', 'faces', 'faces_owner'):
                    if read(Path(start_state) / 'mesh.json')[field] != read(initial['directory'] / 'mesh.json')[field]:
                        raise ValueError('Resumed paper changed during fresh export: ' + field)
                report['resumed_paper']['fresh_export_matches_selected_mesh'] = True
            if position_from_tree:
                verified = direction_summary(initial['checks'], tree)
                if verified['verified_direction_count'] != verified['original_branch_count']:
                    raise ValueError('Independent tree-positioned mesh readback did not verify every original direction.')
                trace.append(dict(stage='tree_positioning', disposition='independently_verified',
                    exact_state_retained=True, checks=initial['checks']))
            view_frame = None
            if photo_guided:
                from .shaper_vlm_views import photo_view_frame, render_state
                if original_segments:
                    from .shaper_vlm_views import render_state_external as render_state
                initial_mesh = read(initial['directory'] / 'mesh.json')
                view_frame = photo_view_frame(initial_mesh, tree)
                render_state(initial_mesh, tree, initial['directory'] / 'render.png', frame=view_frame,
                             **({'deadline': deadline} if original_segments else {}))
                write(directory / 'view_frame.json', view_frame)
                report['artifacts']['view_frame'] = 'vlm/view_frame.json'
            report['artifacts']['base_render'] = str((initial['directory']/'render.png').relative_to(root))
            report['artifacts']['initial_render'] = report['artifacts']['base_render']
            trace.append(dict(stage='base', disposition='independently_verified', checks=initial['checks']))
            checkpoint()
            # A provider interruption must still leave a visible original base.
            preserve_exports(initial)
            report.update(status='RUNNING', geometry_valid=True, output_preserved=True)
            write(directory / 'report.json', report)

            if photo_guided and start_state is None and not photo_first_pose:
                from .shaper_vlm_client import describe_reference_pose
                description_began = time.monotonic()
                report.update(reference_pose_description_calls=1, reference_pose_description_responses=0,
                              shaping_model_calls=0, shaping_model_responses=0, model_calls=1,
                              stage='reference_pose_description')
                description_record = dict(source='model', photo_sha256=reference['sha256'],
                                          status='STARTING', model=None, usage=None)
                description_event = dict(stage='reference_pose_description', photo_sha256=reference['sha256'])
                trace.append(description_event)
                checkpoint()
                try:
                    result = describe_reference_pose(Path(reference['path']), deadline=deadline)
                    report['reference_pose_description_responses'] = 1
                    report['model_responses'] = 1
                    if not isinstance(result, dict):
                        raise ValueError('Reference pose description response must be an object.')
                    description_record.update(model=result.get('_model'), usage=result.get('_usage'))
                    reference_pose_description = result.get('description')
                    if not isinstance(reference_pose_description, str) or not reference_pose_description.strip():
                        raise ValueError('Reference pose description response is empty or malformed.')
                    description_record.update(description=reference_pose_description, status='COMPLETED')
                    description_event['disposition'] = 'completed'
                except Exception as error:
                    description_record.update(status='FAILED', reason=str(error), exception=type(error).__name__)
                    for attribute in ('model', 'usage'):
                        if getattr(error, attribute, None) is not None:
                            description_record[attribute] = getattr(error, attribute)
                    description_event.update(disposition='failed', failure=str(error))
                    raise
                finally:
                    description_seconds = time.monotonic()-description_began
                    description_record['elapsed_seconds'] = description_seconds
                    report['reference_pose_description_seconds'] = description_seconds
                    write(directory / 'reference_pose_description.json', portable(description_record))
                    report['artifacts']['reference_pose_description'] = 'vlm/reference_pose_description.json'
                    description_event['artifact'] = 'vlm/reference_pose_description.json'
                    checkpoint()
                report['stage'] = 'shaping'

            if photo_guided and start_state is not None:
                report.update(reference_pose_description_calls=0, reference_pose_description_responses=0,
                              reference_pose_description_source='not_requested_for_saved_detail_start')

            def observe(current, accepted, pending, *, detail=False):
                view = describe(current['state'])
                view['initial_pose_source'] = report['initial_pose_source']
                view['initial_pose_automatically_aimed'] = position_from_tree or report.get('photo_initial_targets_attained', False)
                if photo_first_pose:
                    view['photo_first_pose_targets'] = photo_targets
                    view['photo_initial_targets_attained'] = report['photo_initial_targets_attained']
                    view['photo_initial_failure'] = report.get('photo_initial_failure')
                    failed_rows = report.get('photo_initial_rejected_targets', [])
                    rejected_names = {row['branch'] for row in failed_rows if not row.get('attained')}
                    view['photo_initial_rejected_targets'] = [row for row in photo_targets['branches']
                        if row['branch'] in rejected_names]
                    view['photo_initial_rejected_target_native_diagnostics'] = dict(
                        frame='Internal fixed anchor frame; global requested headings are listed separately above.',
                        states=failed_rows, first_failure=report.get('photo_initial_first_failure'))
                if original_segments:
                    view.pop('elements', None)  # Same original rows already appear once above.
                    if detail:
                        # Detail choices use current legal form actions, measured
                        # widths and actual paper views; joint-bend recipes are
                        # unrelated and expensive repeated prompt material.
                        view['original_branches'] = [{key: value for key, value in row.items()
                            if key not in ('legal_joint_bends', 'joint_pivot_grid', 'joint_axis_direction',
                                           'finite_joint_span_grid', 'joint_bend_unavailable_reason')}
                            for row in view.get('original_branches', [])]
                    view['tool_support'] = dict(posing='Only the current original-material catalog is executable.',
                        form_shaping='narrow_branch folds side paper within a selected original branch while preserving '
                                     'its accepted root, distal support and other owners. Saved-mesh width and pose '
                                     'checks gate each candidate; visible usefulness still needs model review.')
                checks = compact_original_readback if original_segments else lambda value: value
                view.update(independent_mesh_readback=checks(current['checks']),
                    accepted_mesh_readback=checks(accepted['checks']), candidate_pending_review=pending,
                    requested_tree_preserved=True, shaped_global_layers_checked=False,
                    physical_folding_sequence_proved=False,
                    review_contract='apply/stop keeps a pending candidate only with concrete visual benefit or a useful intermediate; otherwise it rolls back; discard restores accepted state')
                images, labels = comparison_views(accepted, current)
                if detail:
                    from .shaper_vlm_views import render_detail_state_external
                    detail_path = current['directory'] / 'detail-regions.png'
                    if not detail_path.is_file():
                        render_detail_state_external(read(current['directory'] / 'mesh.json'), tree, detail_path,
                                                     frame=view_frame, deadline=deadline)
                    images.append(detail_path)
                    labels.append('Current actual paper detail crops. Full mesh retains ordinary occlusion; '
                        'each region has its own zoom. Compare shape with the photo; use measured sections for width change.')
                if original_segments and pending:
                    from .shaper_vlm_views import render_joint_review, render_width_review
                    joint_images, joint_labels = render_joint_review(current, accepted, tree, frame=view_frame, deadline=deadline)
                    images.extend(joint_images)
                    labels.extend(joint_labels)
                    width_images, width_labels = render_width_review(current, accepted, tree, frame=view_frame, deadline=deadline)
                    images.extend(width_images)
                    labels.extend(width_labels)
                view['image_labels'] = labels
                return view, images

            def export_candidate(candidate, number):
                return export_current(candidate, directory / ('step-%03d' % number), view_frame=view_frame)

            def check_candidate(before, after, tool, arguments):
                if not original_segments or tool != 'narrow_branch':
                    return None
                from .original_width_readback import check_narrow_candidate
                result = check_narrow_candidate(before['directory'], after['directory'],
                    arguments['element_name'], root / 'material.json')
                write(after['directory'] / 'original_width_comparison.json', result)
                return result

            accepted, outcome = run_loop(initial, choose_action=choose_action,
                tool_catalog=tool_catalog, execute_tool=execute_tool, observe=observe,
                export_candidate=export_candidate, target=target, tree=tree,
                max_steps=max_steps, deadline=deadline, trace=trace, checkpoint=checkpoint,
                reference_image=reference, reference_pose_description=reference_pose_description, photo_guided=photo_guided,
                candidate_check=check_candidate, detail_shaping=detail_shaping, start_in_detail=start_state is not None,
                detail_observe=lambda current, accepted, pending: observe(current, accepted, pending, detail=True))
            report.update(portable(outcome))
            if photo_guided:
                report.update(shaping_model_calls=outcome['model_calls'], shaping_model_responses=outcome['model_responses'],
                    model_calls=outcome['model_calls']+report['reference_pose_description_calls'],
                    model_responses=outcome['model_responses']+report['reference_pose_description_responses'])
            report['geometry_valid'] = accepted['checks'].get('valid') is True
            report['valid'] = report['geometry_valid'] and outcome['completed'] and outcome['model_responses'] > 0
            measured = accepted['checks']
            report.update(matched_directions=measured.get('matched_directions'),
                requested_directions=measured.get('requested_directions'),
                all_requested_directions_met=(type(measured.get('matched_directions')) is int
                    and measured.get('matched_directions') == measured.get('requested_directions')),
                complete_source_square=measured.get('complete_square') is True,
                original_lengths_retained=measured.get('original_lengths_retained'),
                final_is_base=accepted is initial and not position_from_tree and not report.get('photo_initial_targets_attained') and start_state is None,
                final_is_initial_state=accepted is initial, final_reviewed=outcome['completed'],
                target_text=target, useful_shape=outcome['model_assessed_visual_outcome'],
                useful_shape_provenance='model visual assessment; not a topology or physical folding proof')
            if report['valid']:
                report['status'] = 'COMPLETED_TARGETS_MET' if report['target_accepted'] else 'COMPLETED_UNRESOLVED'
            for key, filename in artifact_files.items():
                shutil.copyfile(accepted['directory'] / filename, directory / filename)
                report['artifacts'][key] = str((directory / filename).relative_to(root))
            comparison_path = accepted['directory'] / 'original_material_comparison.json'
            if original_segments and comparison_path.exists():
                shutil.copyfile(comparison_path, directory / comparison_path.name)
                report['artifacts']['original_material_comparison'] = str((directory / comparison_path.name).relative_to(root))
            width_path = accepted['directory'] / 'original_width_comparison.json'
            if width_path.is_file():
                shutil.copyfile(width_path, directory / width_path.name)
                report['artifacts']['original_width_comparison'] = str((directory / width_path.name).relative_to(root))
            for filename, key in [('detail-regions.png', 'detail_views'),
                                  ('detail_pose_comparison.json', 'detail_pose_comparison')]:
                source = accepted['directory'] / filename
                if detail_shaping and source.is_file():
                    shutil.copyfile(source, directory / filename)
                    report['artifacts'][key] = str((directory / filename).relative_to(root))
            report['output_preserved'] = True
            report['selected_state_source'] = str(accepted['directory'].relative_to(root))
            from .shaper_vlm_views import render_comparison
            if original_segments:
                from .shaper_vlm_views import render_comparison_external as render_comparison
            render_comparison(read(initial['directory'] / 'mesh.json'),
                read(accepted['directory'] / 'mesh.json'), tree, directory / 'comparison.png',
                **({'deadline': deadline} if original_segments else {}),
                **({'reference_image': Path(reference['path']), 'frame': view_frame} if photo_guided else {}))
            report['artifacts']['comparison'] = 'vlm/comparison.png'
    except Exception as error:
        report.update(valid=False, status='TIMED_OUT' if isinstance(error, (TimeoutError, subprocess.TimeoutExpired)) else 'FAILED',
                      reason=str(error), exception=type(error).__name__)
    finally:
        # Trace paths are portable along with the entire generated request.
        checkpoint()
        report['artifacts']['trace'] = 'vlm/trace.json'
        report['elapsed_seconds'] = time.monotonic() - began
        report['artifacts']['report'] = 'vlm/report.json'
        write(directory / 'report.json', report)
    return report


def main():
    if len(sys.argv) == 5 and sys.argv[1] == '--readback':
        readback(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target', required=True)
    parser.add_argument('--shaper-reference-image', type=Path)
    parser.add_argument('--photo-guided', action='store_true',
                        help='Use the supplied photo as pose/form authority with regression review.')
    parser.add_argument('--position-from-tree', action='store_true',
                        help='Position the admitted original paper from tree targets before VLM posing.')
    parser.add_argument('--photo-first-pose', action='store_true',
                        help='Choose all semantic headings and body posture from the photo before first positioning.')
    parser.add_argument('--detail-shaping', action='store_true',
                        help='After pose acceptance, refine photo detail using admitted local pose-preserving tools.')
    parser.add_argument('--start-state', type=Path,
                        help='Start detail shaping directly from this saved original-paper state directory.')
    parser.add_argument('--max-steps', type=int, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--validation-python', type=Path,
                        default=Path(os.environ.get('P57_VALIDATION_PYTHON', ROOT.parent / '.venv/bin/python')))
    args = parser.parse_args()
    if args.max_steps < 1 or not math.isfinite(args.deadline):
        parser.error('--max-steps must be positive and --deadline finite')
    report = run(args.output, args.target, args.max_steps, args.deadline, args.validation_python, args.shaper_reference_image,
        photo_guided=args.photo_guided, position_from_tree=args.position_from_tree, photo_first_pose=args.photo_first_pose,
        detail_shaping=args.detail_shaping, start_state=args.start_state)
    print(json.dumps(report, indent=2))
    if not report['valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()

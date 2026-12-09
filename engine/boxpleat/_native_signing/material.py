"""Native emitted-material reconstruction and unchanged saved physical gates."""
from . import _unsupported_native_extension
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import json,math,time
from pathlib import Path
from tempfile import TemporaryDirectory
from . import regional_assignment as ra
from .regional_assignment_check import material_faces,occurrences,ArtifactError

def materialize(model, domains, counts, *, activity=None, effective_hinges=None, owner_binding=None):
    """Merge inactive crease subdivisions, retaining their full original ledger and square."""
    selected = ra.SearchResult('candidate', domains, counts, 'native structural hinge selection')
    full_fold, original = ra.candidate_artifacts(model, selected)
    central_activity = model.construction.get('diagnostics', {}).get('central_source_activity')
    if central_activity is not None:
        original['central_source_activity'] = central_activity
    seed_context = model.construction.get('diagnostics', {}).get('seed_source_activity')
    if seed_context is not None:
        original['seed_source_activity'] = seed_context
    if activity is not None:
        activity_provenance = _unsupported_native_extension
        original['pleat_activity'] = activity_provenance(model, domains, activity)
    if effective_hinges is not None:
        if activity is None:
            raise ra.AssignmentError('effective_hinge', 'effective hinges require the trusted activity model')
        effective_hinge_provenance = _unsupported_native_extension
        original['effective_hinge_segments'] = effective_hinge_provenance(model, domains, effective_hinges)
    if owner_binding is not None:
        if activity is None or effective_hinges is None:
            raise ra.AssignmentError('release_owner', 'owner release requires trusted activity and effective hinges')
        release_owner_provenance = _unsupported_native_extension
        original['release_owner_binding'] = release_owner_provenance(model, domains, owner_binding)
    retained = [(atom, label) for atom, label in zip(model.atoms, full_fold['edges_assignment'])
                if label != 'F' or central_activity is not None]
    vertices = sorted({p for atom, _ in retained for p in (atom.p1, atom.p2)})
    indices = {p: i for i, p in enumerate(vertices)}
    edges = [[indices[atom.p1], indices[atom.p2]] for atom, _ in retained]
    retained_subdivision = central_activity is not None
    try:
        faces = material_faces(vertices, edges, [atom.role for atom, _ in retained], model.grid_size)
    except ArtifactError as exc:
        if str(exc) != 'nonconvex face unsupported':
            raise
        # Preserve a convex decomposition of the identical coplanar material.
        # This is decided before candidate admission, never after a layer failure.
        retained_subdivision = True
        retained = list(zip(model.atoms, full_fold['edges_assignment']))
        vertices = list(model.vertices)
        indices = {p: i for i, p in enumerate(vertices)}
        edges = [[indices[atom.p1], indices[atom.p2]] for atom, _ in retained]
        faces = material_faces(vertices, edges, [atom.role for atom, _ in retained], model.grid_size)
    incidence = defaultdict(list)
    for fid, face in enumerate(faces):
        for x, y in zip(face, face[1:]+face[:1]):
            incidence[tuple(sorted((x, y)))].append(fid)
    labels = [label for _, label in retained]
    fold = dict(
        file_spec=1.2, file_creator='own P57 native structural hinge rules',
        frame_classes=['creasePattern'], frame_attributes=['2D'],
        vertices_coords=[[float(c/model.grid_size) for c in p] for p in vertices],
        edges_vertices=edges, edges_assignment=labels,
        edges_foldAngle=[dict(B=0, F=0, M=-180, V=180)[label] for label in labels],
        faces_vertices=faces)

    def exact_point(p):
        return list(map(str, p))

    provenance = dict(
        schema='p57.native_structural_hinges.v1', native_dynamic_subdivision=True,
        grid_size=model.grid_size, vertices_exact=[exact_point(p) for p in vertices],
        atoms=[dict(
            id=i, p1=exact_point(atom.p1), p2=exact_point(atom.p2),
            role=atom.role, source_id=atom.source_id,
            faces=incidence[tuple(sorted(edges[i]))])
            for i, (atom, _) in enumerate(retained)],
        material=dict(vertex_count=len(vertices), atom_count=len(edges), face_count=len(faces),
                      area_exact=str(model.grid_size**2), faces_vertices=faces),
        sources=original['sources'], hinge_choices=original['hinge_choices'],
        removed_inactive_atoms=[dict(
            id=atom.id, p1=exact_point(atom.p1), p2=exact_point(atom.p2), source_id=atom.source_id)
            for atom, label in zip(model.atoms, full_fold['edges_assignment']) if label == 'F'],
        full_source_assignment=original, full_support_fold=full_fold,
        inactive_subdivision_retained=retained_subdivision,
        physical_certificate_reused=False)
    if seed_context is not None:
        provenance['seed_source_activity'] = seed_context
    if central_activity is not None:
        provenance['central_source_activity'] = central_activity
    central = model.construction['diagnostics'].get('central_source_construction')
    if central is not None:
        provenance['central_source_construction'] = central
    groups = list(range(len(faces)))
    def root(face):
        while groups[face] != face:
            face = groups[face]
        return face
    for edge, label in zip(edges, labels):
        if label == 'F':
            left, right = incidence[tuple(sorted(edge))]
            groups[root(right)] = root(left)
    provenance['physical_material_face_count'] = len({root(face) for face in range(len(faces))})
    return fold, provenance


def _persist_and_replay_evidence(directory, fold, provenance, compact, trusted, input_hashes):
    """Write, close, reopen and independently replay one proof before admission."""
    from ..layer_certificate import (
        certificate_ledger, make_layer_certificate, write_layer_certificate, read_layer_certificate,
    )

    certificate = make_layer_certificate(
        fold, provenance=provenance, order=compact['order'],
        overlap_pairs=compact['overlap_pairs'], fixed_orders=compact['fixed_orders'],
        constraints=compact['constraints'], input_hashes=input_hashes)
    ledger = certificate_ledger(
        fold, provenance, overlap_pairs=trusted['overlap_pairs'],
        fixed_orders=trusted['fixed_orders'], constraints=trusted['constraints'])
    path = Path(directory)/'global.json'
    started = time.monotonic()
    written = write_layer_certificate(path, certificate)
    write_seconds = time.monotonic()-started
    started = time.monotonic()
    reopened = read_layer_certificate(
        path, fold, provenance=provenance,
        expected_ledger=ledger, expected_certificate_sha256=written['sha256'],
        expected_input_hashes=input_hashes)
    read_replay_seconds = time.monotonic()-started
    if reopened['sha256'] != written['sha256'] or reopened['bytes'] != written['bytes']:
        raise ValueError('readback layer certificate bytes differ from completed write')
    return (dict(file='global.json', bytes=written['bytes'], sha256=written['sha256']),
            reopened['replay'], dict(write=write_seconds, read_and_replay=read_replay_seconds,
                **{key: reopened[key] for key in ('read_wall_seconds', 'replay_wall_seconds')
                   if key in reopened}))


def check_saved_candidate(fold_path, provenance_path, expected_sources, *, deadline_monotonic=None,
                          evidence_directory=None, allow_pleat_activity=False,
                          allow_effective_hinge_segments=False, expected_release_owner_context=None,
                          expected_central_source_axis=None, expected_central_source_construction=None,
                          expected_seed_source_context=None, source_budget=None,
                          source_work_limit=5_000_000):
    """Existing independent material, occurrence, local and layer gates."""
    from ..flatfold import local_flat_foldable, global_flat_foldable
    from .regional_assignment_check import GLOBAL_ARGUMENTS, independent_atoms, verify_groups

    paths = dict(candidate=fold_path, provenance=provenance_path)
    saved = {key: Path(path).read_bytes() for key, path in paths.items()}
    fold, provenance = (json.loads(saved[key]) for key in ('candidate', 'provenance'))
    report = dict(valid=False, global_calls=0,
                  saved_inputs_sha256={key: sha256(value).hexdigest() for key, value in saved.items()})
    shared_source_budget = source_budget is not None
    if source_budget is None:
        if type(source_work_limit) is not int or source_work_limit <= 0:
            raise ValueError('source replay work limit must be a positive integer')
        source_budget = ra.WorkBudget(local_work_limit=source_work_limit)
    source_before = source_budget.local_work
    def finish(**values):
        report.update(values)
        return report
    try:
        if type(allow_pleat_activity) is not bool:
            raise ArtifactError('provenance', 'invalid trusted pleat-activity option')
        if type(allow_effective_hinge_segments) is not bool or (allow_effective_hinge_segments and not allow_pleat_activity):
            raise ArtifactError('provenance', 'effective hinges require the trusted pleat-activity option')
        n = provenance['grid_size']
        vertices = [tuple(map(Q, p)) for p in provenance['vertices_exact']]
        edges, labels = fold['edges_vertices'], fold['edges_assignment']
        if not (len(edges) == len(labels) == len(provenance['atoms']) == len(fold['edges_foldAngle'])
                and len(vertices) == len(fold['vertices_coords'])):
            raise ArtifactError('representation', 'saved candidate dimensions differ')
        for point, raw in zip(vertices, fold['vertices_coords']):
            if (not isinstance(raw, list) or len(raw) != 2 or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    or abs(float(c/n)-value) > 1e-12 for c, value in zip(point, raw))):
                raise ArtifactError('representation', 'candidate normalization differs from exact source coordinates')
        if any(label not in ('B', 'F', 'M', 'V') or type(angle) not in (int, float)
               or angle != dict(B=0, F=0, M=-180, V=180).get(label)
               for label, angle in zip(labels, fold['edges_foldAngle'])):
            raise ArtifactError('representation', 'candidate activity and angle disagree')
        full, original = provenance['full_support_fold'], provenance['full_source_assignment']
        if original['sources'] != expected_sources:
            raise ArtifactError('provenance', 'saved original sources differ from frozen structural/pleat input')
        full_vertices = [tuple(map(Q, p)) for p in original['vertices_exact']]
        source_atoms = independent_atoms(expected_sources, n)
        full_edges, full_labels = full['edges_vertices'], full['edges_assignment']
        if not (len(full_edges) == len(full_labels) == len(original['atoms'])
                == len(full['edges_foldAngle']) and len(full_vertices) == len(full['vertices_coords'])):
            raise ArtifactError('representation', 'original full-support dimensions differ')
        keys = [tuple(sorted(full_vertices[v] for v in edge)) for edge in full_edges]
        if len(keys) != len(set(keys)) or set(keys) != set(source_atoms):
            raise ArtifactError('provenance', 'original support differs from independently split sources')
        central_readback = None
        if expected_central_source_axis is not None:
            context = expected_central_source_construction
            if (expected_central_source_axis not in ('vertical', 'horizontal') or
                    not isinstance(context, dict) or provenance.get('central_source_construction') != context):
                raise ArtifactError('provenance', 'central construction differs from trusted source geometry')
            rewrite_central_construction = _unsupported_native_extension
            base = context['original_geometry']
            _, _, central_readback = rewrite_central_construction(base['construction'],
                tuple(ra._segment(row) for row in base['structural_segments']),
                axis=expected_central_source_axis, budget=source_budget,
                deadline_monotonic=deadline_monotonic)
            if central_readback != context:
                raise ArtifactError('provenance', 'central source geometry differs from frozen construction replay')
        owner_readback = verify_groups(expected_sources, source_atoms, full_vertices, full_edges, original, full_labels,
                      allow_joint_strip_rule='joint_strip_rule' in original,
                      allow_pleat_activity=allow_pleat_activity,
                      allow_effective_hinge_segments=allow_effective_hinge_segments,
                      expected_release_owner_context=expected_release_owner_context,
                      expected_seed_source_context=expected_seed_source_context,
                      expected_central_source_context=expected_central_source_construction,
                      source_budget=source_budget,
                      source_deadline_monotonic=deadline_monotonic)
        if provenance.get('seed_source_activity') != expected_seed_source_context:
            raise ArtifactError('provenance', 'seed source context differs from trusted source request')
        if owner_readback is not None:
            report['release_owner_readback'] = owner_readback
        if expected_central_source_axis is None:
            if any(key in provenance for key in ('central_source_construction', 'central_source_rewrite', 'central_source_emitted_sources')):
                raise ArtifactError('provenance', 'central rewrite lacks a trusted requested axis')
            if expected_central_source_construction is not None:
                raise ArtifactError('provenance', 'central construction context lacks a trusted axis')
        else:
            if expected_central_source_axis not in ('vertical', 'horizontal'):
                raise ArtifactError('provenance', 'invalid trusted central rewrite axis')
            context = expected_central_source_construction
            if not isinstance(context, dict) or provenance.get('central_source_construction') != context:
                raise ArtifactError('provenance', 'central construction differs from trusted source geometry')
            if central_readback is None:
                raise ArtifactError('provenance', 'central source has no actual geometry replay')
            geometry = context['transformed_geometry']
            geometry_keys = lambda records: {(row['role'], tuple(map(Q,row['p1'])), tuple(map(Q,row['p2']))) for row in records}
            if geometry_keys(expected_sources) != geometry_keys(geometry['structural_segments']+geometry['pleats']):
                raise ArtifactError('provenance', 'signed central sources differ from replayed source geometry')
            manifest = context['transform_manifest']
            report['central_source_readback'] = dict(valid=True, axis=expected_central_source_axis,
                removed_role_counts=manifest['removed_role_counts'],
                added_diagonal_count=manifest['added_diagonal_count'],
                sign_policy='ordinary native source menus on transformed topology',
                original_ownership_retained=True)
        keep_flat_support = provenance.get('inactive_subdivision_retained') is True
        expected = {key: label for key, label in zip(keys, full_labels)
                    if keep_flat_support or label != 'F'}
        emitted = {tuple(sorted(vertices[v] for v in edge)): label for edge, label in zip(edges, labels)}
        if len(emitted) != len(edges) or emitted != expected:
            raise ArtifactError('provenance', 'active material differs from independently replayed whole-source decisions')
        for eid, (edge, atom) in enumerate(zip(edges, provenance['atoms'])):
            source = source_atoms[tuple(sorted(vertices[v] for v in edge))]
            if (atom['id'] != eid or tuple(map(Q, atom['p1'])) != vertices[edge[0]]
                    or tuple(map(Q, atom['p2'])) != vertices[edge[1]]
                    or atom['role'] != source['role'] or atom['source_id'] != source['source_id']):
                raise ArtifactError('provenance', 'material atom differs from independent source identity')
        faces = material_faces(vertices, edges, [atom['role'] for atom in provenance['atoms']], n)
        if faces != fold['faces_vertices']:
            raise ArtifactError('material', 'saved faces differ from independent material reconstruction')
        report['material'] = dict(vertex_count=len(vertices), atom_count=len(edges),
                                  face_count=len(faces), complete_square=True)
        actual, occurrence_metrics = occurrences(fold, [tuple(c/n for c in p) for p in vertices])
        report.update(face_occurrences=actual, occurrences=occurrence_metrics)
        local = local_flat_foldable(fold, realized_state=True, folded_positions=actual).to_dict()
        report['local'] = local
        if not local['valid']:
            return finish(stage='local', reason='existing realized local check rejected')
        arguments = dict(GLOBAL_ARGUMENTS, use_native_layer_solver=True,
                         layer_solver_deadline_monotonic=deadline_monotonic,
                         certificate_mode='compact')
        report.update(checker_arguments=arguments, global_calls=1)
        started = time.monotonic()
        glob = global_flat_foldable(fold, folded_positions=actual, **arguments)._to_owned_dict()
        report['evidence_timings_seconds'] = dict(global_check=time.monotonic()-started)
        report['global'] = glob
        if not (glob['valid'] and glob['status'] == 'feasible'):
            return finish(stage='global', reason='existing global layer check returned '+glob['status'])
        metrics = glob['metrics']
        compact = metrics.pop('certificate_compact', None)
        trusted = metrics.pop('certificate_trusted_ledger', None)
        if not metrics.get('certificate_inputs_included') or compact is None or trusted is None:
            return finish(stage='certificate', reason='checker omitted complete certificate inputs')
        if compact['order'] != glob['layer_order']:
            return finish(stage='certificate', reason='certificate differs from accepted layer order')
        # Direct diagnostic calls on historical output use fresh temporary paper
        # evidence. Ordinary selection explicitly persists in its new candidate.
        if evidence_directory is None:
            with TemporaryDirectory(prefix='p57-native-evidence-') as directory:
                evidence, replay, timings = _persist_and_replay_evidence(
                    directory, fold, provenance, compact, trusted, report['saved_inputs_sha256'])
            evidence.update(file=None, storage='temporary_readback')
        else:
            evidence, replay, timings = _persist_and_replay_evidence(
                evidence_directory, fold, provenance, compact, trusted, report['saved_inputs_sha256'])
            evidence['storage'] = 'candidate_directory'
        report['evidence_timings_seconds'].update(timings)
        report['certificate_evidence'] = evidence
        report['certificate_replay'] = replay
        if not replay['valid']:
            return finish(stage='certificate', reason='complete layer certificate replay rejected')
        if any(Path(paths[key]).read_bytes() != value for key, value in saved.items()):
            return finish(stage='certificate', reason='saved candidate changed during certificate admission')
        return finish(valid=True, stage='accepted')
    except ra.BudgetExceeded as exc:
        if shared_source_budget:
            raise
        return finish(stage='source_replay', status='RESOURCE_UNKNOWN', reason=str(exc))
    except TimeoutError as exc:
        if shared_source_budget:
            raise
        return finish(stage='source_replay', status='RESOURCE_UNKNOWN', reason=str(exc))
    except ArtifactError as exc:
        return finish(stage=exc.stage, reason=str(exc))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return finish(stage='certificate', reason='saved evidence admission failed: '+str(exc))
    finally:
        report['source_replay_work_used'] = source_budget.local_work-source_before
        report['source_replay_shared_budget'] = shared_source_budget

"""Private process for the bundled signed-base constructor."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import subprocess
import time

from .corigami_base import _save, CorigamiBaseError


def load_engine(request):
    """Load the bundled geometry backend."""
    from . import engine as bp
    from .engine import timeout
    if request.get('backend') != 'boxpleat.engine':
        raise ValueError('The hybrid requires its project-owned engine.')
    return bp, timeout, dict(backend='boxpleat.engine',
        source_revision=bp.SOURCE_REVISION, source_repository=bp.SOURCE_REPOSITORY,
        module_file=bp.__file__)


def _candidate_keys(native):
    """Keep owner associations in dedup; the crease-only hash is diagnostic."""
    physical_lines = sorted((tuple(sorted((tuple(str(v) for v in line.p1),
        tuple(str(v) for v in line.p2)))), line.role) for line in native.packing.segments)
    physical_hash = sha256(json.dumps(physical_lines).encode()).hexdigest()
    owners = sorted((row['branch'], row['start'], row['end'], row['grid_length'],
        tuple(sorted(tuple(rect) for rect in row['owned_rectangles'])))
        for row in native.allocations)
    named_hash = sha256(json.dumps([physical_lines, owners]).encode()).hexdigest()
    return physical_hash, named_hash


def run(out, *, load_backend=load_engine):
    begun = time.monotonic()
    stage = 'input'
    try:
        request_path = out / 'request.json'
        request = json.loads(request_path.read_text())
        required = {'prepared', 'root_edge', 'grid_size', 'source_units_per_grid',
                    'deadline_monotonic'}
        if not isinstance(request, dict) or not required <= set(request):
            raise ValueError('The constructor worker request lacks its required input properties.')
        if (not isinstance(request['prepared'], dict) or
                not isinstance(request['root_edge'], str) or not request['root_edge'] or
                type(request['grid_size']) is not int or request['grid_size'] <= 0 or
                type(request['deadline_monotonic']) not in (int, float) or
                not math.isfinite(request['deadline_monotonic'])):
            raise ValueError('The constructor worker request has invalid input properties.')
        stage = 'runtime'
        # The loader is fixed by the selected worker, never by model input.
        bp, timeout, backend_runtime = load_backend(request)
        stages = {'runtime_seconds': time.monotonic() - begun}
        def remaining():
            value = request['deadline_monotonic'] - time.monotonic()
            if value <= 0:
                raise TimeoutError('The shared request deadline expired.')
            return value
        n = request['grid_size']
        native_candidates = None
        candidate_route_resolved = False
        seen_layouts = set()
        candidate_search = None
        def save_candidate_search():
            if candidate_search is not None:
                _save(out/'folded_attachment_search.json', candidate_search)
        with timeout.cooperative_timeout(remaining()):
            while True:
                try:
                    stage = 'prepare'; started = time.monotonic()
                    prepared = request['prepared']
                    chain_context = None
                    design = bp.prepare(prepared)
                    stages['prepare_seconds'] = time.monotonic() - started
                    stage = 'packing'; started = time.monotonic()
                    packer = request.get('packer', 'corigami')
                    if packer == 'native_p57':
                        from copy import deepcopy
                        from .native_packer import build_packing
                        from .native_defaults import DEFAULT_PACKING_WORK_LIMIT
                        from .native_engine_adapter import adapt_packing
                        native_tree = deepcopy(request['native_tree'])
                        lengths = {row['name']: row['length'] for row in request['prepared']['children']}
                        for row in native_tree['children']:
                            row['length'] = lengths[row['name']] / 5
                        _save(out / 'native_input.json', native_tree)
                        if request.get('folded_attachments') and not candidate_route_resolved:
                            from .native_folded_attachments import (folded_attachment_domain,
                                iter_folded_attachment_packings)
                            candidate_route_resolved = True
                            if folded_attachment_domain(native_tree):
                                native_candidates = iter_folded_attachment_packings(native_tree,
                                    square_grid_size=n,
                                    max_search_states=request.get('packing_work_limit', DEFAULT_PACKING_WORK_LIMIT),
                                    deadline_monotonic=request['deadline_monotonic'])
                                candidate_search = dict(schema='native_folded_attachment_search_v1',
                                    candidate_limit=32, attempts=[], duplicate_layouts=0,
                                    charged_work=0, stop=None)
                        if native_candidates is not None:
                            if len(candidate_search['attempts']) >= candidate_search['candidate_limit']:
                                candidate_search['stop'] = 'CANDIDATE_LIMIT'
                                save_candidate_search()
                                raise CorigamiBaseError('folded_attachment_search',
                                    'The 32-candidate layered attachment allowance was exhausted.',
                                    resource_unknown=True)
                            try:
                                native = next(native_candidates)
                            except StopIteration as exhausted:
                                candidate_search['stop'] = 'FAMILY_EXHAUSTED'
                                candidate_search['frontier'] = exhausted.value
                                save_candidate_search()
                                error = ValueError('Native layered attachment family exhausted after rejected candidates.')
                                # A rejected signed/handoff candidate is not a packing failure.
                                if not candidate_search['attempts']:
                                    error.packing_failure_kind = 'no_layout'
                                raise error
                            candidate_search['charged_work'] = native.packing.recovery['search']['charged_work']
                            physical_hash, named_hash = _candidate_keys(native)
                            if named_hash in seen_layouts:
                                candidate_search['duplicate_layouts'] += 1
                                save_candidate_search()
                                continue
                            seen_layouts.add(named_hash)
                            candidate_search['attempts'].append(dict(index=len(candidate_search['attempts'])+1,
                                unsigned_cp_sha256=physical_hash, named_layout_sha256=named_hash, status='PENDING'))
                            save_candidate_search()
                        else:
                            native = build_packing(native_tree, n, deadline=request['deadline_monotonic'],
                                square_tips=request.get('square_tips', False),
                                edge_first_body=request.get('edge_first_body', False),
                                terminal_surplus=request.get('terminal_surplus', False),
                                corigami_branch_order=request.get('corigami_branch_order', False),
                                shared_strip_joints=request.get('shared_strip_joints', True),
                                folded_attachments=request.get('folded_attachments', False),
                                max_search_states=request.get('packing_work_limit', DEFAULT_PACKING_WORK_LIMIT))
                        _save(out / 'native_packing.json', native.to_dict())
                        stage = 'native_packing_handoff'
                        native_context = native.packing.recovery.get('semantic_target_context')
                        if request.get('shared_strip_joints', True) and native_context is not None:
                            from .shared_strip_joints import validated_chain_context, reduced_chain_tree
                            from .native_linear_chains import build_linear_chain_bundle
                            from .semantic_target_mapping import validate_semantic_target_bundle
                            from .corigami_base import prepare_input
                            validated_chain_context(native_tree, native_context)
                            original = request['native_tree']
                            chain_context = validate_semantic_target_bundle(original, build_linear_chain_bundle(original))
                            reduced = reduced_chain_tree(original, chain_context)
                            prepared, reduced_root, _ = prepare_input(reduced, request['source_units_per_grid'])
                            if reduced_root != request['root_edge']:
                                raise ValueError('Shared strips changed the distinguished root edge.')
                            # Independent conversion must agree with native allocation metrics.
                            actual = {row['branch']: row['grid_length'] for row in native.allocations}
                            if actual != {row['name']: row['length'] for row in prepared['children']}:
                                raise ValueError('Shared-strip native lengths differ from original path sums.')
                            _save(out / 'linear_chain_context.json', chain_context)
                            _save(out / 'original_prepared.json', request['prepared'])
                            design = bp.prepare(prepared)
                        packed = adapt_packing(design, native)
                        backend_runtime['packing_backend'] = 'native_p57'
                    elif packer == 'corigami':
                        config = bp.PackingTaskConfig(use_sweep=False, max_retries=1,
                            max_cps_per_grid_size=1, max_number_of_cps=1,
                            timeout_seconds=remaining(), sweep_timeout_seconds=remaining(),
                            packing_config=bp.PackingConfig(recovery=False,
                                remove_central_crease=False, use_level_shifter=False))
                        options = bp.PackerOptions(grid_size=n, max_solutions=1,
                            timeout_seconds=remaining(), per_grid_timeout_seconds=remaining(), num_workers=1)
                        packed = bp.pack(design, config=config, packer_options=options)
                        backend_runtime['packing_backend'] = 'corigami'
                    else:
                        raise ValueError('Unknown packing backend: '+str(packer))
                    if packed.grid_size != n:
                        raise ValueError('Packing changed the requested square.')
                    stages['packing_seconds'] = time.monotonic() - started
                    stage = 'signing'; started = time.monotonic()
                    solving = replace(bp.DEFAULT_SOLVER_CONFIG, max_steps=8000,
                        max_time_limit=remaining(), max_number_of_cps=1,
                        remove_central_crease=False, check_local_flat_foldability=True,
                        check_global_flat_foldability=True, use_python_flat_folder=True,
                        allow_constraint_relaxation=False, recovery=False, num_workers=1)
                    if packer == 'native_p57' and chain_context is None and native.packing.recovery.get('chart_version') == 'native_contour_wrap_v1':
                        stage = 'native_source_signing'
                        from .engine import bus
                        try:
                            subprocess.run([request['validation_python'], '-m', 'boxpleat.native_signing_worker', str(out)],
                                stdin=subprocess.DEVNULL, timeout=remaining(), check=True)
                        except subprocess.TimeoutExpired as error:
                            raise TimeoutError('The shared request deadline expired during native source signing.') from error
                        except subprocess.CalledProcessError as error:
                            failure_path = out/'native_signing_failure.json'
                            failure = json.loads(failure_path.read_text()) if failure_path.is_file() else {}
                            if failure.get('timed_out'):
                                raise TimeoutError(failure.get('reason', 'Native source signing timed out.')) from error
                            raise CorigamiBaseError(stage, failure.get('reason', 'Native source signing failed.'),
                                resource_unknown=failure.get('resource_unknown') is True) from error
                        native_signed = json.loads((out/'native_signing_result.json').read_text())
                        expected_hashes = {path.name: sha256(path.read_bytes()).hexdigest()
                            for path in (out/'native_input.json',out/'native_packing.json')}
                        if native_signed.get('valid') is not True or native_signed.get('input_sha256') != expected_hashes:
                            raise ValueError('Native source signs are not bound to this fresh allocation.')
                        solved = bus.SolvedCreasePattern(packed=packed, creases=bp.from_fold(native_signed['fold'],grid_size=n),
                            config=solving, is_globally_flat_foldable=True)
                        backend_runtime['signing_backend'] = 'native_p57_sources'
                    else:
                        solved = bp.solve_best(packed, config=solving, scale_factor=1)
                        backend_runtime['signing_backend'] = backend_runtime['backend']
                    if solved.grid_size != n or solved.central_crease_removed or not solved.is_globally_flat_foldable:
                        raise ValueError('Signing did not retain the requested admitted square.')
                    stages['signing_with_backend_layers_seconds'] = time.monotonic() - started
                    stage = 'export'; started = time.monotonic()
                    fold = bp.to_fold(solved, include_faces=True, ndigits=None)
                    if not set(fold['edges_assignment']) <= {'B', 'M', 'V', 'F'} or not fold.get('faces_vertices'):
                        raise ValueError('Constructor output is not a complete signed crease pattern.')
                    fold['vertices_coords'] = [[float(v) * n for v in xy] for xy in fold['vertices_coords']]
                    fold['grid_size'] = n
                    packed_record = json.loads(bp.dumps(packed))
                    signed_record = json.loads(bp.dumps(solved))
                    _save(out / 'prepared.json', prepared)
                    _save(out / 'packed.json', packed_record)
                    _save(out / 'signed.json', signed_record)
                    _save(out / 'base.fold', fold)
                    if (packer == 'native_p57' and
                            native.packing.recovery.get('options', {}).get('folded_attachments')):
                        stage = 'folded_attachment_geometry'
                        from .native_folded_attachments import verify_folded_attachments
                        witness = verify_folded_attachments(fold, native)
                        _save(out / 'folded_attachment_geometry.json', witness)
                        if witness.get('geometry_valid') is not True:
                            raise ValueError('Signed folded attachments rejected: '+str(witness.get('reason')))
                    stages['export_seconds'] = time.monotonic() - started
                    remaining()
                    if candidate_search is not None:
                        candidate_search['attempts'][-1].update(status='SIGNED_GEOMETRY_ACCEPTED')
                        candidate_search['stop'] = 'SIGNED_GEOMETRY_ACCEPTED'
                        save_candidate_search()
                    break
                except Exception as error:
                    unresolved = (isinstance(error, TimeoutError) or
                        getattr(error, 'resource_unknown', False) is True or
                        getattr(error, 'search_diagnostics', {}).get('result') == 'RESOURCE_UNKNOWN')
                    if (candidate_search is not None and not unresolved and
                            stage in ('native_packing_handoff', 'signing', 'native_source_signing',
                                      'folded_attachment_geometry') and
                            isinstance(error, (ValueError, RuntimeError))):
                        candidate_search['attempts'][-1].update(status='REJECTED', stage=stage,
                            reason=str(error)[:300])
                        save_candidate_search()
                        continue
                    if candidate_search is not None:
                        if candidate_search['attempts'] and candidate_search['attempts'][-1]['status'] == 'PENDING':
                            candidate_search['attempts'][-1].update(status='RESOURCE_UNKNOWN' if unresolved else 'ERROR',
                                stage=stage, reason=str(error)[:300])
                        if candidate_search['stop'] is None:
                            candidate_search['stop'] = 'RESOURCE_UNKNOWN' if unresolved else 'ERROR'
                        diagnostics = getattr(error, 'search_diagnostics', {})
                        if diagnostics:
                            candidate_search['frontier'] = diagnostics
                            candidate_search['charged_work'] = diagnostics.get('charged_work', candidate_search['charged_work'])
                        save_candidate_search()
                    raise
        bound_files = ['prepared.json', 'packed.json', 'signed.json', 'base.fold']
        if request.get('packer') == 'native_p57':
            bound_files.extend(['native_input.json', 'native_packing.json'])
            if chain_context is not None:
                bound_files.extend(['linear_chain_context.json', 'original_prepared.json'])
            if (out/'folded_attachment_search.json').is_file():
                bound_files.append('folded_attachment_search.json')
            if (out/'folded_attachment_geometry.json').is_file():
                bound_files.append('folded_attachment_geometry.json')
            if (out/'native_signing_result.json').is_file():
                bound_files.append('native_signing_result.json')
        result = dict(status='SIGNED_CANDIDATE', root_edge=request['root_edge'], grid_size=n,
            source_units_per_grid=request['source_units_per_grid'], stages=stages,
            request_sha256=sha256(request_path.read_bytes()).hexdigest(),
            files_sha256={name: sha256((out / name).read_bytes()).hexdigest()
                          for name in bound_files},
            runtime=dict(backend_runtime, python=sys.version, executable=sys.executable), native_admission_required=True)
        _save(out / 'result.json', result)
    except Exception as error:
        diagnostics = getattr(error, 'search_diagnostics', {})
        resource_unknown = (getattr(error,'resource_unknown',False) is True or
                            diagnostics.get('result') == 'RESOURCE_UNKNOWN')
        _save(out / 'failure.json', dict(stage=stage, reason=str(error), exception=type(error).__name__,
            timed_out=isinstance(error, TimeoutError), resource_unknown=resource_unknown,
            search_diagnostics=diagnostics,
            packing_failure_kind=(getattr(error, 'packing_failure_kind', None)
                if stage == 'packing' and request.get('packer') == 'native_p57'
                and not (candidate_search and candidate_search['attempts']) else None)))
        raise


if __name__ == '__main__':
    run(Path(sys.argv[1]).resolve())

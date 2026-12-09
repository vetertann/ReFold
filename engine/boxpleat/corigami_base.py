"""Fresh COrigami-derived signed-base construction in the project-owned engine.

This boundary supplies candidate paper only. Native ownership, original-length
and layer admission remain the caller's responsibility before shaping/export.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import time

from .construction_errors import CorigamiBaseError


ROOT = Path(__file__).resolve().parent.parent


class NonIntegralLengthError(CorigamiBaseError):
    """Otherwise valid input has lengths outside the requested grid quantum."""

    def __init__(self, branches):
        self.branches = branches
        super().__init__('input', 'Every original length must be an exact positive integer at the requested grid scale.')


def _save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def prepare_input(tree, scale):
    """Convert only semantic units/root convention; never infer geometry."""
    from .llm_semantics import validate_semantic_tree, _flatten_segments
    from .native_auxiliary_material import rooted_material_tree

    if validate_semantic_tree(tree) is None:
        raise CorigamiBaseError('input', 'A valid semantic tree is required.')
    source = deepcopy(tree)
    rows = _flatten_segments(source['children'])
    flat = {**source, 'children': rows}
    rooted_material_tree(flat)  # Reject duplicate identities, cycles and disconnection.
    try:
        quantum = Fraction(str(scale))
    except (ValueError, ZeroDivisionError) as error:
        raise CorigamiBaseError('input', 'The grid scale must be positive and finite.') from error
    if quantum <= 0:
        raise CorigamiBaseError('input', 'The grid scale must be positive and finite.')
    root_edge = next((row['name'] for row in rows if row['start'] == source['root']), None)
    if root_edge is None:
        raise CorigamiBaseError('input', 'The engine path requires an authored edge starting at the root joint.')
    prepared = {**source, 'root': root_edge, 'complexity': source.get('complexity', 1), 'children': []}
    nonintegral = []
    for row in rows:
        if 'width' in row or row.get('shaping_flap'):
            raise CorigamiBaseError('input', 'The engine base path does not yet bind explicit width or shaping-flap requests.')
        length = Fraction(str(row['length'])) / quantum
        if length <= 0:
            raise CorigamiBaseError('input', 'Every original length must be an exact positive integer at the requested grid scale.')
        if not -90 <= row['elevation_angle'] <= 90:
            raise CorigamiBaseError('input', 'The engine elevation domain is -90 to 90 degrees.')
        if length.denominator != 1:
            nonintegral.append(dict(name=row['name'], length=row['length'], grid_length=str(length)))
    if nonintegral:
        raise NonIntegralLengthError(nonintegral)
    for row in rows:
        length = Fraction(str(row['length'])) / quantum
        prepared['children'].append({key: value for key, value in row.items() if key != 'shaping_flap'} | {'length': int(length)})
    return prepared, root_edge, quantum


def build_signed_base(tree: dict, square: int, scale, out: Path, *,
                      wall_seconds=60., deadline=None, python=None) -> dict:
    """Build fresh candidate paper using the locally owned engine."""
    return _build_signed_base(tree, square, scale, out, wall_seconds=wall_seconds,
        deadline=deadline, python=python,
        worker_module='boxpleat.corigami_base_worker',
        request_metadata={'backend': 'boxpleat.engine'})


def _build_signed_base(tree: dict, square: int, scale, out: Path, *,
                      wall_seconds=60., deadline=None, python=None,
                      worker_module, request_metadata) -> dict:
    """Shared process/handoff boundary: build one fresh fixed-square candidate, or raise without admitting it.

    ``scale`` is semantic source units per paper grid unit. ``prepared``,
    ``packed`` and ``signed`` are engine JSON dictionaries. Returned
    FOLD coordinates and ``base.fold`` are in [0, square] grid units. The
    subprocess shares the caller's monotonic deadline; no retries or fallback
    to another constructor occur here.
    """
    started = time.monotonic()
    if type(square) is not int or square <= 0:
        raise CorigamiBaseError('input', 'The requested square must be a positive integer.')
    if type(wall_seconds) not in (int, float) or not math.isfinite(wall_seconds) or wall_seconds <= 0:
        raise CorigamiBaseError('input', 'The shared wall allowance must be positive and finite.')
    if deadline is not None and (not isinstance(deadline, (int, float)) or not math.isfinite(deadline)):
        raise CorigamiBaseError('input', 'The shared monotonic deadline must be finite.')
    stop = min(started + wall_seconds, deadline) if deadline is not None else started + wall_seconds
    prepared, root_edge, quantum = prepare_input(tree, scale)
    if time.monotonic() >= stop:
        raise TimeoutError('The shared request deadline expired before engine construction.')
    runtime_python = Path(python) if python is not None else Path(os.environ.get('P57_ENGINE_PYTHON', ROOT.parent / '.venv-engine/bin/python'))
    if not runtime_python.is_file():
        raise CorigamiBaseError('runtime', f'The Python 3.14 constructor runtime is unavailable: {runtime_python}')
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    request = dict(prepared=prepared, root_edge=root_edge, grid_size=square,
                   source_units_per_grid=str(quantum), deadline_monotonic=stop,
                   **request_metadata)
    _save(out / 'request.json', request)
    request_hash = sha256((out / 'request.json').read_bytes()).hexdigest()
    environment = {**os.environ, 'PYTHONHASHSEED': '0', 'MPLBACKEND': 'Agg', 'PYTHONPATH': str(ROOT)}
    command = [str(runtime_python.absolute()), '-m', worker_module, str(out)]
    try:
        with (out / 'worker.log').open('x') as log:
            subprocess.run(command, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT,
                           timeout=max(.001, stop - time.monotonic()), check=True)
    except subprocess.TimeoutExpired as error:
        raise TimeoutError('The shared request deadline expired during engine construction.') from error
    except (OSError, subprocess.CalledProcessError) as error:
        failure_path = out / 'failure.json'
        failure = json.loads(failure_path.read_text()) if failure_path.is_file() else {}
        if failure.get('timed_out'):
            raise TimeoutError(failure.get('reason', 'The engine stage timed out.')) from error
        raise CorigamiBaseError(failure.get('stage', 'worker'),
                                failure.get('reason', 'The constructor worker could not finish.'),
                                resource_unknown=failure.get('resource_unknown') is True,
                                packing_failure_kind=failure.get('packing_failure_kind')) from error
    if time.monotonic() >= stop:
        raise TimeoutError('The shared request deadline expired before engine handoff.')
    try:
        result = json.loads((out / 'result.json').read_text())
        records = {}
        for filename, key in [('prepared.json', 'prepared'), ('packed.json', 'packed'),
                              ('signed.json', 'signed'), ('base.fold', 'fold')]:
            raw = (out / filename).read_bytes()
            if result.get('files_sha256', {}).get(filename) != sha256(raw).hexdigest():
                raise ValueError('Saved output does not match its worker byte binding: ' + filename)
            records[key] = json.loads(raw)
        if 'native_signing_result.json' in result.get('files_sha256', {}):
            raw = (out / 'native_signing_result.json').read_bytes()
            if result['files_sha256']['native_signing_result.json'] != sha256(raw).hexdigest():
                raise ValueError('Saved native signing evidence changed after export')
            records['native_signing'] = json.loads(raw)
        for filename, key in [('folded_attachment_search.json', 'folded_attachment_search'),
                              ('native_packing.json', 'native_packing'),
                              ('folded_attachment_geometry.json', 'folded_attachment_geometry'),
                              ('linear_chain_context.json', 'linear_chain_context'),
                              ('original_prepared.json', 'original_prepared')]:
            if filename in result.get('files_sha256', {}):
                raw = (out / filename).read_bytes()
                if result['files_sha256'][filename] != sha256(raw).hexdigest():
                    raise ValueError('Saved original chain evidence changed after export')
                records[key] = json.loads(raw)
    except (OSError, ValueError) as error:
        raise CorigamiBaseError('handoff', 'The engine worker did not save complete readable records.') from error
    if result.get('request_sha256') != request_hash or result.get('status') != 'SIGNED_CANDIDATE':
        raise CorigamiBaseError('handoff', 'The engine result is not bound to this fresh request.')
    if request_metadata.get('folded_attachments'):
        from .native_folded_attachments import folded_attachment_domain
        native = records.get('native_packing', {})
        active = native.get('packing', {}).get('recovery', {}).get('options', {}).get('folded_attachments') is True
        expected_native = deepcopy(tree)
        lengths = {row['name']: row['length'] for row in prepared['children']}
        for row in expected_native['children']:
            row['length'] = lengths[row['name']] / 5
        expected_active = folded_attachment_domain(expected_native)
        if active is not expected_active or (active and
                records.get('folded_attachment_geometry', {}).get('geometry_valid') is not True):
            raise CorigamiBaseError('handoff', 'Folded attachment evidence is missing or rejected.')
    expected_prepared = prepared
    if 'linear_chain_context' in records:
        if not request_metadata.get('shared_strip_joints') or records.get('original_prepared') != prepared:
            raise CorigamiBaseError('handoff', 'Shared-strip evidence differs from requested originals.')
        from .shared_strip_joints import reduced_chain_tree
        reduced = reduced_chain_tree(tree, records['linear_chain_context'])
        expected_prepared, _, _ = prepare_input(reduced, quantum)
    if (records['prepared'] != expected_prepared or result.get('root_edge') != root_edge or
            result.get('grid_size') != square):
        raise CorigamiBaseError('handoff', 'The engine result changed the requested tree or square.')
    if not all(isinstance(value, dict) for value in records.values()) or not isinstance(result.get('stages'), dict):
        raise CorigamiBaseError('handoff', 'The engine output has an invalid record type.')
    if time.monotonic() >= stop:
        raise TimeoutError('The shared request deadline expired while reading engine records.')
    result.update(records)
    result['stages']['worker_wall_seconds'] = time.monotonic() - started
    return result

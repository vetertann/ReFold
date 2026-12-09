"""Resume explicitly selected original paper without resetting its refined facets."""
from copy import deepcopy
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon


def restore_original_state(admitted, payload, *, deadline=None):
    """Bind saved refinements to admitted source charts, then rerun local checks.

    The payload supplies its actual posed facets. Source ownership, flat charts,
    dimensions and branch semantics come from the independently admitted base.
    """
    from .native_internal_bend import _panel_map
    from .native_pose import _material_topology, _deadline
    from .original_branch_pose import OriginalBranchPoseState

    _deadline(deadline)
    expected = admitted.to_payload()
    for key in ('schema', 'original_branch_pose', 'source_hashes', 'square_grid',
                'grid_scale', 'branches', 'anchor_branch', 'anchor_semantic_azimuth',
                'source_layer_order', 'material_frame', 'chain_material_binding'):
        if payload.get(key) != expected.get(key):
            raise ValueError('Saved original paper differs from admitted source: ' + key)
    bound = deepcopy(admitted.bound)
    if payload.get('photo_world_orientation'):
        from .photo_first_pose import world_rotation
        orientation = payload['photo_world_orientation']
        if (orientation.get('anchor_branch') != bound['anchor'] or
                orientation.get('anchor_semantic_azimuth') != bound['anchor_azimuth']):
            raise ValueError('Saved global posture differs from its admitted anchor.')
        world_rotation(orientation)
        bound['photo_world_orientation'] = deepcopy(orientation)
    inventory = {}
    for piece in bound['pieces']:
        inventory.setdefault((piece['source_face'], piece['owner']), []).append(piece)
    pieces, maps, positions = [], [], []
    for index, row in enumerate(payload['pieces']):
        _deadline(deadline)
        source = [tuple(Fraction(v) for v in point) for point in row['source_polygon_exact']]
        polygon = Polygon(np.asarray(source, float))
        prototype = next((piece for piece in inventory.get((row['source_face'], row['owner']), [])
                          if polygon.difference(Polygon(np.asarray(piece['source'], float))).area < 1e-10), None)
        if prototype is None:
            raise ValueError('Saved facet is outside its admitted original source owner.')
        chart = _panel_map(prototype, prototype['flat'])
        flat = np.asarray([chart(point) for point in source])
        if (np.asarray(row['flat_polygon_grid']).shape != flat.shape
                or not np.allclose(flat, row['flat_polygon_grid'], rtol=0, atol=1e-8)
                or not np.allclose(np.asarray(source, float), row['source_polygon_grid'], rtol=0, atol=1e-8)):
            raise ValueError('Saved facet flat/source coordinates differ from admitted source charts.')
        piece = dict(prototype, id=index, source=source)
        for key in ('material_role', 'auxiliary_id', 'original_joint', 'original_joints', 'original_semantic_owner'):
            if key in row:
                if key == 'original_semantic_owner' and row[key] != row['owner']:
                    raise ValueError('Saved original semantic owner differs from admitted source ownership.')
                if key in prototype and row[key] != prototype[key]:
                    raise ValueError('Saved material metadata differs from admitted source: '+key)
                piece[key] = deepcopy(row[key])
        piece['flat'] = np.asarray(row['flat_polygon_grid'], float)
        pieces.append(piece)
        xyz = np.asarray(row['posed_polygon_grid'], float)
        if xyz.shape != flat.shape or not np.isfinite(xyz).all():
            raise ValueError('Saved original paper has invalid posed facet coordinates.')
        maps.append(_panel_map(piece, xyz))
        positions.append(xyz)
    bound['pieces'] = pieces
    bound['edges'], bound['incidence'] = _material_topology(pieces, bound['n'], deadline)
    # Topology may insert shared source vertices. Interpolate them on each saved
    # rigid facet, preserving its exact original source chart and posed endpoint.
    for index, piece in enumerate(pieces):
        saved_source = [tuple(Fraction(v) for v in point)
                        for point in payload['pieces'][index]['source_polygon_exact']]
        if piece['source'] != saved_source:
            piece['flat'] = np.asarray([[float(x), float(y), 0.] for x, y in piece['flat_exact']])
            positions[index] = np.asarray([maps[index](point) for point in piece['source']])
    state = OriginalBranchPoseState(bound, positions, deepcopy(payload.get('movements', [])),
                                    deepcopy(admitted.source_hashes))
    state._validate(deadline=deadline)
    return state


def load_original_state(admitted, directory, material, *, deadline=None):
    """Independently reopen a complete saved state, retaining selection provenance."""
    from .original_pose_export import read_original_export

    directory = Path(directory).resolve()
    path = directory / 'original_branch_pose_state.json'
    payload = json.loads(path.read_text())
    measured = read_original_export(directory, material)
    if measured.get('valid') is not True:
        raise ValueError('Selected original paper failed independent saved-artifact admission.')
    state = restore_original_state(admitted, payload, deadline=deadline)
    return state, dict(directory=str(directory), selection='explicit_start_state_argument',
        state_sha256=sha256(path.read_bytes()).hexdigest(),
        source_hashes=deepcopy(state.source_hashes), input_sha256=measured['input_sha256'],
        saved_exports_independently_reopened=True,
        local_shaping_valid=state.local_check.get('valid') is True,
        shaped_global_layers_checked=False, physical_folding_sequence_proved=False)

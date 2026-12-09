"""Bind source-owned material paths for the optional original-tree pose start."""
from copy import deepcopy
from fractions import Fraction as Q

import numpy as np
from shapely.geometry import LineString, Polygon

from .native_linear_chains import _source_path
from .signed_terminal_audit import mapped


def bind_original_material_paths(tree, material, *, deadline=None):
    """Measure generic signed facets without inventing a shared-strip binding.

    Existing shared-strip paths are retained exactly. Unsupported axial source
    classes or a missing continuous original path fail before model admission.
    """
    from .corigami_material import _deadline, _need, _parts, TOL
    if 'chain_material_binding' in material:
        return material
    result = deepcopy(material)
    n = material['square_grid']
    maps = {row['face']: tuple(map(Q, row['map_grid_exact'])) for row in material['face_maps']}
    originals = {row['name']: row for row in tree['children']}
    paths = []
    for name, original in originals.items():
        _deadline(deadline)
        raw_axis = np.asarray(material['directions'][name], float)
        axial = np.round(raw_axis)
        _need(np.max(abs(raw_axis-axial)) < TOL and float(axial@axial) == 1,
              'Original-material positioning requires an exact axial signed frame: '+name)
        axis = tuple(Q(int(v)) for v in axial)
        frame = (axis, (-axis[1], axis[0]))
        own = []
        for row in material['owner_pieces'][name]:
            raw = np.asarray(row['source_polygon_sheet'])*n
            exact = np.round(raw*2)/2
            _need(np.max(abs(raw-exact)) < TOL,
                  'Original-material positioning source is outside the verified half-grid class: '+name)
            own.append(dict(source_face=row['face'], map=maps[row['face']],
                source=[tuple(Q(str(float(v))) for v in point) for point in exact]))
        levels = [sum(axis[d]*mapped(piece['map'], q)[d] for d in (0, 1))
                  for piece in own for q in piece['source']]
        _need(levels, 'Original-material positioning has no source-owned facets: '+name)
        lo, hi = min(levels), max(levels)
        requested = Q(str(original['length']))/Q(material['source_units_per_grid'])
        _need(hi-lo == requested,
              'Actual source-owned longitudinal span changes the requested length: '+name)
        try:
            measured = _source_path(own, frame, lo, hi, deadline)
        except ValueError as error:
            raise ValueError('Original-material positioning is unsupported for '+name+
                             ': no continuous source-owned path spans its requested length.') from error
        _need(Q(measured['material_length_grid']) == requested,
              'Actual continuous source path changes requested original length: '+name)
        for witness in measured['source_segments']:
            a, b = tuple(map(Q, witness['p1'])), tuple(map(Q, witness['p2']))
            squared = sum((x-y)**2 for x,y in zip(a,b))
            _need(squared == Q(witness['length_grid'])**2,
                  'Source-path interval length differs from its actual segment geometry: '+name)
        paths.append(dict(branch=name, requested_length_grid=str(requested), **measured))
    # Generic contour occurrences formerly identify faces only. Clip them to
    # each actual owner so joint/tangent checks use original material identity.
    for joint, contour in result['joint_contours'].items():
        occurrences = []
        for row in contour['occurrences']:
            _deadline(deadline)
            line = LineString(row['source_segment_sheet'])
            for name, pieces in result['owner_pieces'].items():
                for piece in pieces:
                    if piece['face'] != row['face']:
                        continue
                    for part in _parts(line.intersection(Polygon(piece['source_polygon_sheet'])), 'LineString'):
                        if part.length <= TOL:
                            continue
                        source = np.asarray([part.coords[0], part.coords[-1]])
                        chart = material['face_maps'][row['face']]
                        folded = source@np.asarray(chart['matrix']).T+np.asarray(chart['translation'])
                        occurrences.append(dict(row, owner=name, source_segment_sheet=source.tolist(),
                                                folded_segment_sheet=folded.tolist()))
        _need(occurrences, 'Original-material positioning has no owner-bound joint support: '+joint)
        contour['occurrences'] = occurrences
    result['original_material_binding'] = dict(schema='native_original_source_material_paths_v1',
        source_material_paths=paths, original_segment_count=len(paths),
        evidence='Continuous paths in actual source-owned signed facets; no chain reconstruction.',
        physical_bends_proved=False, shaped_layers_checked=False)
    return result

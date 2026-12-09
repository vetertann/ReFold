"""Independent all-distal-facet readback of a fresh upstream geometric mesh.

Read actual facet tangents rather than a constructor formula: every distinct material tangent touching a distal support must match.
"""
from itertools import combinations
from math import atan2, cos, degrees, radians, sin

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree


def _polygons(value):
    if value.geom_type == 'Polygon':
        if value.area > 1e-12:
            yield value
    elif hasattr(value, 'geoms'):
        for child in value.geoms:
            yield from _polygons(child)


def _contact_points(value):
    """Endpoints suffice for the affine maps on each shared source segment."""
    if value.geom_type == 'Point':
        yield value.coords[0]
    elif value.geom_type in ('LineString', 'LinearRing'):
        yield from value.coords
    elif hasattr(value, 'geoms'):
        for child in value.geoms:
            yield from _contact_points(child)


def read_mesh(mesh, prepared, material):
    """Measure actual saved facets using freshly bound signed-base owner maps."""
    n = material['square_grid']
    xy = np.asarray(mesh['vertices_2d'], float) + .5
    xyz = np.asarray(mesh['vertices_3d'], float)
    if not np.isfinite(xy).all() or not np.isfinite(xyz).all():
        raise ValueError('Nonfinite saved mesh coordinates.')
    polygons, transforms = [], []
    isometry, fit = 0., 0.
    for ids in mesh['faces']:
        source, posed = xy[ids], xyz[ids]
        basis = np.column_stack((source, np.ones(len(ids))))
        transform, _, rank, _ = np.linalg.lstsq(basis, posed, rcond=None)
        if rank != 3:
            raise ValueError('Degenerate saved source facet.')
        polygon = Polygon(source)
        if not polygon.is_valid or polygon.area <= 0:
            raise ValueError('Invalid saved source facet.')
        polygons.append(polygon); transforms.append(transform)
        fit = max(fit, float(np.max(abs(basis@transform-posed))))
        for a, b in combinations(range(len(ids)), 2):
            isometry = max(isometry, abs(float(np.linalg.norm(source[a]-source[b])-np.linalg.norm(posed[a]-posed[b]))))
    area = sum(p.area for p in polygons)
    coverage = unary_union(polygons).symmetric_difference(box(0, 0, 1, 1)).area
    if abs(area-1) >= 1e-7 or coverage >= 1e-7 or max(isometry, fit) >= 1e-7:
        raise ValueError('The saved mesh lost source paper or facet geometry.')
    index = STRtree(polygons)
    shared_gap = 0.
    for i, polygon in enumerate(polygons):
        for j in index.query(polygon, predicate='intersects'):
            j = int(j)
            if j <= i:
                continue
            # Use source geometry rather than vertex identities: exported
            # neighbors can duplicate vertices or split one edge at a T-joint.
            contact = polygon.boundary.intersection(polygons[j].boundary)
            for point in _contact_points(contact):
                source = np.array([point[0], point[1], 1.])
                gap = float(np.linalg.norm(source@transforms[i]-source@transforms[j]))
                shared_gap = max(shared_gap, gap)
    if shared_gap >= 1e-7:
        raise ValueError('The saved mesh separated shared source paper seams: '
                         f'max gap {shared_gap*n:.12g} grid units.')
    if mesh.get('original_semantic_tree') is not None:
        from boxpleat.corigami_material import _canonical_hash
        prepared = mesh['original_semantic_tree']
        if _canonical_hash(prepared) != material['original_tree_sha256']:
            raise ValueError('Saved original tree differs from signed material admission.')
    rows = []
    for branch in prepared['children']:
        name = branch['name']; directions = []
        reach = material['branches'][name]
        axis = np.asarray(material['joint_contours'][branch['start']]['normal_xy'])
        tip = reach['tip_or_child_joint_level_sheet']
        sign = 1. if tip > reach['root_longitudinal_level_sheet'] else -1.
        az, el = radians(branch['azimuth_angle']), radians(branch['elevation_angle'])
        wanted = np.array([sin(az)*cos(el), sin(el), cos(az)*cos(el)])
        for piece in material['owner_pieces'][name]:
            chart = material['face_maps'][piece['face']]
            tangent = axis@np.asarray(chart['matrix'])
            shift = float(axis@np.asarray(chart['translation']))
            polygon = Polygon(piece['source_polygon_sheet'])
            if max(sign*(float(tangent@p)+shift-tip) for p in polygon.exterior.coords) < -1e-8:
                continue
            for i in index.query(polygon, predicate='intersects'):
                i = int(i)
                for overlap in _polygons(polygon.intersection(polygons[i])):
                    if max(sign*(float(tangent@p)+shift-tip) for p in overlap.exterior.coords) < -1e-8:
                        continue
                    vector = sign*tangent@transforms[i][:2]
                    norm = np.linalg.norm(vector)
                    if norm <= 1e-8:
                        raise ValueError('Degenerate distal material tangent.')
                    vector /= norm
                    if not any(np.linalg.norm(vector-old) < 1e-7 for old in directions):
                        directions.append(vector)
        headings = [[degrees(atan2(v[0], v[2])), degrees(atan2(v[1], np.hypot(v[0], v[2])))] for v in directions]
        errors = [degrees(atan2(np.linalg.norm(np.cross(v, wanted)), v@wanted)) for v in directions]
        rows.append(dict(branch=name, wanted_deg=[branch['azimuth_angle'], branch['elevation_angle']],
            distal_heading_samples_deg=headings, distal_direction_samples_xyz=[v.tolist() for v in directions], errors_deg=errors,
            all_distal_headings_match=bool(errors) and max(errors) < .05))
    result = dict(complete_square=True, mesh_faces=len(polygons), material_area_grid_squared=area*n*n,
        source_square_error_grid_squared=coverage*n*n, max_facet_isometry_error_grid=isometry*n,
        max_affine_fit_error_grid=fit*n, max_shared_source_gap_grid=shared_gap*n,
        direction_tolerance_deg=.05,
        matched_directions=sum(r['all_distal_headings_match'] for r in rows), requested_directions=len(rows),
        branches=rows, shaped_global_layers_checked=False, physical_folding_sequence_proved=False)
    if 'chain_material_binding' in material or 'original_material_binding' in material:
        from boxpleat.original_pose_readback import measure_original_material
        result.update(measure_original_material(mesh, material, polygons, transforms, index))
    return result

"""Measure original paper paths and before/after facets from saved meshes.

No constructor state, requested-length counter, or per-vertex identity is used
as a measurement. Source coordinates identify paper across subdivisions.
"""
from itertools import combinations
from fractions import Fraction
import math

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree

from scripts.corigami_mesh_readback import _contact_points, _polygons

TOL = 1e-7


def mesh_charts(mesh):
    source = np.asarray(mesh['vertices_2d'], float)+.5
    posed = np.asarray(mesh['vertices_3d'], float)
    polygons, transforms = [], []
    for ids in mesh['faces']:
        polygons.append(Polygon(source[ids]))
        transform, _, rank, _ = np.linalg.lstsq(
            np.column_stack((source[ids], np.ones(len(ids)))), posed[ids], rcond=None)
        if rank != 3:
            raise ValueError('Degenerate source chart during original-material readback.')
        transforms.append(transform)
    return polygons, transforms, STRtree(polygons)


def _image(point, charts):
    polygons, transforms, index = charts
    point = np.asarray(point, float)
    ids = [int(i) for i in index.query(Point(point).buffer(1e-10))
           if polygons[int(i)].distance(Point(point)) < 1e-9]
    if not ids:
        raise ValueError('Original source witness is absent from the saved paper.')
    images = [np.r_[point, 1.]@transforms[i] for i in ids]
    if any(np.linalg.norm(p-images[0]) >= TOL for p in images):
        raise ValueError('Original source witness has separated saved paper occurrences.')
    return images[0]


def _segment(a, b, charts, n):
    """Split at every actual saved face; measure the resulting 3D polyline."""
    polygons, _, index = charts
    a, b = np.asarray(a, float), np.asarray(b, float)
    delta = b-a
    squared = float(delta@delta)
    if squared <= 1e-20:
        raise ValueError('Degenerate original source path segment.')
    line = LineString([a, b]); times = [0., 1.]
    for i in index.query(line, predicate='intersects'):
        contact = line.intersection(polygons[int(i)])
        times.extend(float((np.asarray(p)-a)@delta/squared) for p in _contact_points(contact))
    times = sorted({round(float(np.clip(t, 0, 1)), 12) for t in times})
    source = [a+t*delta for t in times]
    posed = [_image(p, charts) for p in source]
    # Check every intervening interval is present, rather than bridging a hole.
    for x, y in zip(source, source[1:]):
        _image((x+y)/2, charts)
    return dict(source_points_grid=(np.asarray(source)*n).tolist(),
                posed_points_grid=(np.asarray(posed)*n).tolist(),
                source_length_grid=float(np.linalg.norm(delta))*n,
                measured_length_grid=sum(float(np.linalg.norm(y-x))*n for x,y in zip(posed, posed[1:])))


def measure_original_material(mesh, material, polygons=None, transforms=None, index=None):
    n = material['square_grid']
    charts = mesh_charts(mesh) if polygons is None else (polygons, transforms, index)
    anchors = {row['stick']: row for row in material['anchors']['branches']}
    rows = []
    binding = material.get('chain_material_binding', material.get('original_material_binding'))
    if binding is None:
        raise ValueError('Original-material readback requires admitted continuous source-owned paths.')
    paths = binding['source_material_paths']
    if {row['branch'] for row in paths} != set(anchors) or len(paths) != len(anchors):
        raise ValueError('Original material paths do not cover every original branch once.')
    for path in paths:
        name = path['branch']; segments = []
        owner = material['owner_pieces'][name]
        for segment in path['source_segments']:
            a, b = (np.asarray([float(Fraction(v)) for v in segment[k]])/n for k in ('p1', 'p2'))
            candidates = [Polygon(p['source_polygon_sheet']) for p in owner if p['face'] == segment['source_face']]
            from shapely.ops import unary_union
            if not candidates or LineString([a,b]).difference(unary_union(candidates).buffer(1e-10)).length > 1e-9:
                raise ValueError('Original source path leaves its independently bound owner: '+name)
            segments.append(_segment(a, b, charts, n))
        actual = sum(row['measured_length_grid'] for row in segments)
        source = sum(row['source_length_grid'] for row in segments)
        requested = float(anchors[name]['grid_length'])
        matches = abs(actual-requested) < TOL*n and abs(source-requested) < TOL*n
        if not matches:
            raise ValueError('Saved mesh changes original material path length: '+name)
        rows.append(dict(branch=name, requested_length_grid=requested,
                         measured_length_grid=actual, measured_source_length_grid=source,
                         length_matches=matches, source_path_segments=segments))
    joints = []
    for name, contour in material['joint_contours'].items():
        segments = [_segment(*np.asarray(row['source_segment_sheet']), charts, n)
                    for row in contour['occurrences']]
        points = np.asarray([p for row in segments for p in row['posed_points_grid']])
        a, b = max(combinations(points, 2), key=lambda pair: np.linalg.norm(pair[0]-pair[1]))
        direction = b-a; diameter = float(np.linalg.norm(direction))
        residual = float(np.max(np.linalg.norm(np.cross(points-a, direction/diameter), axis=1))) if diameter else math.inf
        joints.append(dict(joint=name, owner_branches=sorted({r['owner'] for r in contour['occurrences']}),
                           diameter_grid=diameter, straightness_residual_grid=residual,
                           source_segments=segments))
    return dict(original_lengths_retained=sum(row['length_matches'] for row in rows),
                original_material_lengths=rows, original_material_joints=joints,
                original_length_evidence='Sum of actual saved 3D source-path intervals, split at all saved facets.')


def compare_original_meshes(before, after, material):
    """Compare every owner on the common facet refinement, including all vertices.

    The displacement difference is affine on each intersection. Its maximum
    norm is attained at an intersection vertex, so this also bounds its interior.
    """
    from scripts.corigami_mesh_readback import read_mesh
    empty = {'children': []}
    before_check = read_mesh(before, empty, material)
    after_check = read_mesh(after, empty, material)
    old, new = mesh_charts(before), mesh_charts(after)
    n = material['square_grid']; rows = []
    for owner, pieces in material['owner_pieces'].items():
        points = set()
        for piece in pieces:
            polygon = Polygon(piece['source_polygon_sheet'])
            for i in old[2].query(polygon, predicate='intersects'):
                clipped = polygon.intersection(old[0][int(i)])
                for j in new[2].query(clipped, predicate='intersects'):
                    for atom in _polygons(clipped.intersection(new[0][int(j)])):
                        points.update(tuple(p) for p in atom.exterior.coords[:-1])
        if not points:
            raise ValueError('Original owner missing from saved before/after paper: '+owner)
        records = []
        for point in sorted(points):
            a, b = _image(point, old)*n, _image(point, new)*n
            records.append(dict(source_grid=(np.asarray(point)*n).tolist(), before_xyz_grid=a.tolist(),
                                after_xyz_grid=b.tolist(), displacement_grid=float(np.linalg.norm(b-a))))
        maximum = max(row['displacement_grid'] for row in records)
        rows.append(dict(branch=owner, maximum_corresponding_vertex_displacement_grid=maximum,
                         unchanged=maximum < TOL*n, corresponding_vertices=records))
    joints = []
    for joint, contour in material['joint_contours'].items():
        owners = sorted({row['owner'] for row in contour['occurrences']})
        if len(owners) != 2:
            continue
        angles = []
        for check in (before_check, after_check):
            directions = {row['branch']:row['distal_direction_samples_xyz'] for row in check['branches']}
            values = []
            for a in directions.get(owners[0], []):
                for b in directions.get(owners[1], []):
                    a, b = np.asarray(a), np.asarray(b)
                    values.append(math.degrees(math.atan2(np.linalg.norm(np.cross(a,b)), a@b)))
            angles.append(values)
        joints.append(dict(joint=joint, branches=owners,
                           before_distal_tangent_angles_deg=angles[0], after_distal_tangent_angles_deg=angles[1],
                           interpretation='Angle between all original branch distal material tangents; no centerline chord substitution.'))
    return dict(schema='original_saved_mesh_comparison_v1', valid=True,
                owners=rows, before_measurements=before_check, after_measurements=after_check,
                original_joint_angles=joints,
                evidence='Every vertex of the common source-face/owner refinement, including both saved meshes vertices.',
                shaped_global_layers_checked=False, physical_folding_sequence_proved=False)


def _joint_tangents(mesh, material, branch, joint):
    """Longitudinal material tangents on actual owner facets incident to a joint.

    This deliberately samples the root of the lower segment, rather than its
    distal tangent, which can differ after an internal shaping fold.
    """
    polygons, transforms, index = mesh_charts(mesh)
    tree = {b['name']: b for b in mesh['original_semantic_tree']['children']}
    reach = material['branches'][branch]
    axis = np.asarray(material['joint_contours'][tree[branch]['start']]['normal_xy'])
    sense = 1 if reach['tip_or_child_joint_level_sheet'] > reach['root_longitudinal_level_sheet'] else -1
    vectors = []
    for piece in material['owner_pieces'][branch]:
        polygon = Polygon(piece['source_polygon_sheet'])
        chart = material['face_maps'][piece['face']]
        source_tangent = sense*axis@np.asarray(chart['matrix'])
        contacts = [LineString(row['source_segment_sheet']) for row in material['joint_contours'][joint]['occurrences']
                    if row['owner'] == branch and row['face'] == piece['face']]
        for line in contacts:
            for i in index.query(polygon, predicate='intersects'):
                i = int(i)
                intersection = polygon.intersection(polygons[i])
                if intersection.area <= 1e-12 or intersection.intersection(line).length <= 1e-10:
                    continue
                direction = source_tangent@transforms[i][:2]
                direction /= np.linalg.norm(direction)
                if not any(np.linalg.norm(direction-v) < TOL for v in vectors):
                    vectors.append(direction)
    if not vectors:
        raise ValueError('No actual joint-adjacent owner tangent: '+branch+' at '+joint)
    return vectors


def compare_joint_motion(before, after, material, branch, joint, parent):
    """Compact independent original-joint audit for an actual selected edit."""
    comparison = compare_original_meshes(before, after, material)
    n = material['square_grid']; old, new = mesh_charts(before), mesh_charts(after)
    support_sources = set()
    for row in material['joint_contours'][joint]['occurrences']:
        support_sources.update(tuple(p) for p in row['source_segment_sheet'])
        for charts in (old,new):
            # Include every saved facet's subdivision of the actual joint.
            line = LineString(row['source_segment_sheet'])
            for i in charts[2].query(line, predicate='intersects'):
                support_sources.update(tuple(p) for p in _contact_points(line.intersection(charts[0][int(i)])))
    old_axis = np.asarray([_image(p, old)*n for p in sorted(support_sources)])
    new_axis = np.asarray([_image(p, new)*n for p in sorted(support_sources)])
    span = max(float(np.linalg.norm(b-a)) for a,b in combinations(old_axis,2))
    joint_motion = float(np.max(np.linalg.norm(new_axis-old_axis,axis=1)))
    angles = []
    for mesh in (before,after):
        upper = _joint_tangents(mesh,material,parent,joint)
        lower = _joint_tangents(mesh,material,branch,joint)
        flexion = [math.degrees(math.atan2(np.linalg.norm(np.cross(a,b)),a@b)) for a in upper for b in lower]
        angles.append(dict(parent_toward_joint_tangents_xyz=[v.tolist() for v in upper],
                           branch_away_from_joint_tangents_xyz=[v.tolist() for v in lower],
                           bend_between_semantic_tangents_deg=flexion,
                           included_joint_angle_deg=[180-v for v in flexion]))
    for measured, check in zip(angles, (comparison['before_measurements'], comparison['after_measurements'])):
        distal = {row['branch']:row['distal_direction_samples_xyz'] for row in check['branches']}
        differences = {}
        for name, key in ((parent,'parent_toward_joint_tangents_xyz'), (branch,'branch_away_from_joint_tangents_xyz')):
            differences[name] = [math.degrees(math.atan2(np.linalg.norm(np.cross(a,b)),np.dot(a,b)))
                                 for a in measured[key] for b in distal[name]]
        measured['local_to_distal_tangent_difference_deg'] = differences
    # Distal support: all source vertices on the original lower segment tip.
    tree = {b['name']:b for b in before['original_semantic_tree']['children']}
    reach = material['branches'][branch]
    axis = np.asarray(material['joint_contours'][tree[branch]['start']]['normal_xy'])
    tip = reach['tip_or_child_joint_level_sheet']; distal = set()
    for piece in material['owner_pieces'][branch]:
        chart = material['face_maps'][piece['face']]
        tangent = axis@np.asarray(chart['matrix']); shift = axis@np.asarray(chart['translation'])
        distal.update(tuple(p) for p in piece['source_polygon_sheet'] if abs(tangent@p+shift-tip) < TOL)
    if not distal:
        raise ValueError('No original distal support vertices in saved paper.')
    distal_rows = [dict(source_grid=(np.asarray(p)*n).tolist(), before_xyz_grid=(_image(p,old)*n).tolist(),
                     after_xyz_grid=(_image(p,new)*n).tolist(),
                     displacement_grid=float(np.linalg.norm(_image(p,new)-_image(p,old)))*n) for p in sorted(distal)]
    per_owner = [{k:v for k,v in row.items() if k!='corresponding_vertices'} |
                 {'corresponding_vertex_count':len(row['corresponding_vertices'])} for row in comparison['owners']]
    return dict(schema='original_joint_saved_mesh_audit_v1', valid=True, branch=branch, parent_branch=parent,joint=joint,
                actual_joint_axis_span_grid=span, maximum_actual_joint_axis_displacement_grid=joint_motion,
                maximum_distal_support_displacement_grid=max(r['displacement_grid'] for r in distal_rows),
                distal_support_vertices=distal_rows, before_joint_angles=angles[0],after_joint_angles=angles[1],
                joint_angle_evidence='All positive-area original owner facets touching the actual joint source interface; not distal tangents or root-to-tip chords.',
                per_owner=per_owner, stationary_owner_count=sum(r['unchanged'] for r in per_owner),
                before_original_lengths=[{k:v for k,v in row.items() if k!='source_path_segments'}
                    for row in comparison['before_measurements']['original_material_lengths']],
                after_original_lengths=[{k:v for k,v in row.items() if k!='source_path_segments'}
                    for row in comparison['after_measurements']['original_material_lengths']],
                shaped_global_layers_checked=False,physical_folding_sequence_proved=False)

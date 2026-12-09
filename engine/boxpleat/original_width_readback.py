"""Section widths and joint/tip motion read from saved original-paper meshes.

Sections are fixed in the original signed material frame. Their complete 3D
diameter is independent of camera direction and includes folded-under paper.
It measures occupied cross-section extent, not the unchanged paper arc length,
an image silhouette, or a proof of layer compatibility.
"""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, Point, Polygon

from scripts.corigami_mesh_readback import _contact_points
from .original_pose_readback import (TOL, _image, _joint_tangents,
                                     compare_original_meshes, mesh_charts)


def _section_segments(material, branch, fraction):
    """Intersect the original owner with one fixed longitudinal material level."""
    if not 0 <= fraction <= 1:
        raise ValueError('Material section fraction must be between zero and one.')
    reach = material['branches'][branch]
    root, tip = (reach[key] for key in ('root_longitudinal_level_sheet',
                                      'tip_or_child_joint_level_sheet'))
    joint = next(row['start'] for row in material['anchors']['branches']
                 if row['stick'] == branch)
    axis = np.asarray(material['joint_contours'][joint]['normal_xy'], float)
    level = root + fraction*(tip-root)
    segments = []
    for piece in material['owner_pieces'][branch]:
        chart = material['face_maps'][piece['face']]
        gradient = axis @ np.asarray(chart['matrix'])
        shift = axis @ np.asarray(chart['translation'])
        squared = float(gradient @ gradient)
        if squared < 1e-15:
            raise ValueError('Degenerate original longitudinal material chart.')
        point = gradient*(level-shift)/squared
        tangent = np.array([-gradient[1], gradient[0]])/np.sqrt(squared)
        polygon = Polygon(piece['source_polygon_sheet'])
        # The extent derives from actual source vertices, including translated
        # charts, rather than assuming every chart is near the sheet origin.
        span = max(np.linalg.norm(np.asarray(p)-point) for p in polygon.exterior.coords)+1.
        cut = polygon.intersection(LineString([point-span*tangent, point+span*tangent]))
        parts = [cut] if cut.geom_type in ('LineString', 'Point') else getattr(cut, 'geoms', [])
        for part in parts:
            if part.geom_type == 'LineString' and part.length > 1e-10:
                segments.append(LineString([part.coords[0], part.coords[-1]]))
            elif part.geom_type == 'Point' and fraction in (0., 1.):
                segments.append(part)
    if not segments:
        raise ValueError('No original material at selected branch station: '+branch)
    return level, segments


def _common_section_points(segments, charts):
    points = set()
    for segment in segments:
        points.update(tuple(p) for p in segment.coords)
        for polygons, _, index in charts:
            for i in index.query(segment, predicate='intersects'):
                points.update(tuple(p) for p in _contact_points(segment.intersection(polygons[int(i)])))
    # Source points are shared across both saved meshes even when one has
    # additional creases. A missing interval must never be bridged by a chord.
    for segment in segments:
        if segment.geom_type == 'Point':
            continue
        a, b = np.asarray(segment.coords[0]), np.asarray(segment.coords[-1])
        delta = b-a
        times = sorted({float(np.clip((np.asarray(p)-a)@delta/(delta@delta), 0., 1.))
                        for p in points if segment.distance(Point(p)) < 1e-9})
        for left, right in zip(times, times[1:]):
            for chart in charts:
                _image(a+(left+right)*.5*delta, chart)
    return sorted(points)


def _point_motion(points, old, new, n):
    rows = []
    for point in points:
        a, b = _image(point, old)*n, _image(point, new)*n
        rows.append(dict(source_grid=(np.asarray(point)*n).tolist(),
                         before_xyz_grid=a.tolist(), after_xyz_grid=b.tolist(),
                         displacement_grid=float(np.linalg.norm(b-a))))
    return rows


def _diameter(points):
    return max((float(np.linalg.norm(b-a)) for a, b in combinations(points, 2)), default=0.)


def compare_branch_width(before, after, material, branch, *, station_fractions=(.25, .5, .75)):
    """Compare actual section envelopes and corresponding root/tip material.

    Every saved face break in either mesh is included in both evaluations.
    Because each interval maps affinely, its endpoint cloud attains the full
    section diameter and the largest corresponding-material displacement.
    """
    n = material['square_grid']
    old, new = mesh_charts(before), mesh_charts(after)
    sections = []
    for fraction in station_fractions:
        level, segments = _section_segments(material, branch, fraction)
        rows = _point_motion(_common_section_points(segments, (old, new)), old, new, n)
        widths = [_diameter([np.asarray(row[key]) for row in rows])
                  for key in ('before_xyz_grid', 'after_xyz_grid')]
        sections.append(dict(station_fraction=fraction, original_longitudinal_level_grid=level*n,
            before_width_3d_grid=widths[0], after_width_3d_grid=widths[1],
            width_reduction_grid=widths[0]-widths[1],
            width_ratio=widths[1]/widths[0] if widths[0] > 1e-12 else None,
            corresponding_material_points=rows))
    supports = {}
    for name, fraction in (('root', 0.), ('distal', 1.)):
        _, segments = _section_segments(material, branch, fraction)
        rows = _point_motion(_common_section_points(segments, (old, new)), old, new, n)
        maximum = max(row['displacement_grid'] for row in rows)
        supports[name] = dict(maximum_corresponding_material_displacement_grid=maximum,
                              unchanged=maximum < TOL*n, corresponding_material_points=rows)
    return dict(schema='original_saved_mesh_branch_width_v1', branch=branch,
        section_width_definition='Maximum Euclidean distance between any two points of the complete actual 3D material section; no camera projection.',
        fixed_stations='Fractions of the original signed owner longitudinal interval; identical source paper before and after.',
        stations=sections, supports=supports,
        shaped_global_layers_checked=False, physical_folding_sequence_proved=False)


def _tangent_set_change(before, after):
    """Angular Hausdorff distance, allowing subdivision to repeat tangents."""
    if not before or not after:
        raise ValueError('Missing original material tangent during width readback.')
    def angle(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float(np.arctan2(np.linalg.norm(np.cross(a,b)), a@b))
    return max(max(min(angle(a,b) for b in after) for a in before),
               max(min(angle(a,b) for a in before) for b in after))


def check_narrow_candidate(before_directory, after_directory, branch, material_path):
    """Admission from saved paper, using the existing geometric tolerance.

    This is a local form-change check: at least one of the three declared
    sections narrows, none widens, and the accepted original pose stays fixed.
    It neither assigns a fitness weight nor imposes a new useful-shape score.
    """
    result = dict(schema='original_saved_mesh_narrowing_audit_v1', branch=branch,
                  valid=False, shaped_global_layers_checked=False,
                  physical_folding_sequence_proved=False,
                  input_meshes=dict(before=str((Path(before_directory)/'mesh.json').resolve()),
                                    after=str((Path(after_directory)/'mesh.json').resolve())))
    try:
        load = lambda path: json.loads(Path(path).read_text())
        before, after = (load(Path(folder)/'mesh.json')
                         for folder in (before_directory, after_directory))
        material = load(material_path)
        tolerance = TOL*material['square_grid']
        result['width_comparison'] = widths = compare_branch_width(before, after, material, branch)
        result['material_comparison'] = comparison = compare_original_meshes(before, after, material)
        others = [row for row in comparison['owners'] if row['branch'] != branch]
        joint = next(row['start'] for row in material['anchors']['branches'] if row['stick'] == branch)
        root_change = _tangent_set_change(_joint_tangents(before, material, branch, joint),
                                           _joint_tangents(after, material, branch, joint))
        tangents = [next(row['distal_direction_samples_xyz'] for row in comparison[key]['branches']
                         if row['branch'] == branch) for key in ('before_measurements', 'after_measurements')]
        distal_change = _tangent_set_change(*tangents)
        compact = dict(branch=branch,
            units='Lengths and motions are in square-grid units; tangent changes are in degrees.',
            evidence_scope='Saved geometric endpoint readback; model visual acceptance, complete layers and folding motion are separate.',
            width_definition='Complete actual 3D material section diameter; identical source stations, no camera projection.',
            station_fractions=[row['station_fraction'] for row in widths['stations']],
            before_width_3d_grid=[row['before_width_3d_grid'] for row in widths['stations']],
            after_width_3d_grid=[row['after_width_3d_grid'] for row in widths['stations']],
            narrowed_station_count=sum(row['width_reduction_grid'] > tolerance for row in widths['stations']),
            no_sampled_station_widened=all(row['width_reduction_grid'] >= -tolerance for row in widths['stations']),
            maximum_root_motion_grid=widths['supports']['root']['maximum_corresponding_material_displacement_grid'],
            maximum_distal_support_motion_grid=widths['supports']['distal']['maximum_corresponding_material_displacement_grid'],
            maximum_other_owner_motion_grid=max((row['maximum_corresponding_vertex_displacement_grid'] for row in others), default=0.),
            maximum_root_tangent_change_deg=float(np.degrees(root_change)),
            maximum_distal_tangent_change_deg=float(np.degrees(distal_change)),
            complete_square_before=comparison['before_measurements']['complete_square'],
            complete_square_after=comparison['after_measurements']['complete_square'],
            material_area_before_grid_squared=comparison['before_measurements']['material_area_grid_squared'],
            material_area_after_grid_squared=comparison['after_measurements']['material_area_grid_squared'],
            before_original_lengths_retained=comparison['before_measurements']['original_lengths_retained'],
            after_original_lengths_retained=comparison['after_measurements']['original_lengths_retained'])
        checks = dict(section_narrows=compact['narrowed_station_count'] > 0,
            no_sampled_section_widens=compact['no_sampled_station_widened'],
            root_support_fixed=compact['maximum_root_motion_grid'] < tolerance,
            distal_support_fixed=compact['maximum_distal_support_motion_grid'] < tolerance,
            other_owners_fixed=all(row['unchanged'] for row in others),
            root_tangents_fixed=root_change < TOL, distal_tangents_fixed=distal_change < TOL)
        result.update(valid=all(checks.values()), compact=compact, checks=checks,
                      tolerance_grid=tolerance, tangent_tolerance_radians=TOL)
        if not result['valid']:
            result['failure'] = 'Saved narrowing candidate failed: '+', '.join(key for key,value in checks.items() if not value)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result['failure'] = str(exc)
    return result

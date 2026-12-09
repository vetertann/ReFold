"""Opt-in local detail policy over the ordinary visual shaping lifecycle."""
from copy import deepcopy
import json
from pathlib import Path


def detail_catalog(catalog):
    """Expose only current-paper admitted, pose-preserving local form tools.

    Other tools in the shared facade can move accepted joints or whole branches.
    Adding a tool here requires its own pose-preserving material admission.
    """
    result = []
    for source in catalog:
        if source.get('name') != 'narrow_branch':
            continue
        row = deepcopy(source)
        eligibility = row.get('eligibility', {})
        if eligibility.get('available') is not True or not eligibility.get('elements'):
            continue
        element = row['parameters']['properties']['element_name']
        element['enum'] = [name for name in element.get('enum', []) if name in eligibility['elements']]
        if element['enum']:
            result.append(row)
    return result


def detail_assessment(response, required_parts):
    """Validate per-part observations without claiming to verify image semantics."""
    judgment = response.get('judgment', {})
    rows = judgment.get('detail_assessment', []) if isinstance(judgment, dict) else []
    issues = []
    accepted = []
    if not required_parts:
        required_parts = [row.get('part') for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
        if not required_parts or any(not isinstance(part, str) or not part.strip() for part in required_parts):
            return dict(valid=False, parts=[], issues=['Compact photo detail assessments are missing.'])
    for part in dict.fromkeys(required_parts):
        matches = [row for row in rows if isinstance(row, dict) and row.get('part') == part] if isinstance(rows, list) else []
        if len(matches) != 1:
            issues.append('Missing or ambiguous photo detail assessment: ' + part)
            continue
        row = matches[0]
        if (row.get('status') not in ('met', 'failed', 'unverified') or
                any(not isinstance(row.get(key), str) or not row[key].strip()
                    or '<' in row[key] or '>' in row[key]
                    for key in ('feature', 'reference_observation', 'current_observation', 'comparison'))):
            issues.append('Incomplete photo detail evidence: ' + part)
        else:
            accepted.append(row)
    return dict(valid=not issues, parts=accepted, issues=issues,
                provenance='Structured model observation of supplied photo and actual paper; image semantics unverified.')


def check_detail_pose(checkpoint_directory, after_directory, material_path):
    """Compare every original joint/support/tangent with the fixed accepted pose.

    Width edits may accumulate on different owners. Root and distal material
    supports and joint-adjacent directions must remain unchanged in the actual
    saved meshes; whole-owner equality would wrongly prohibit local form work.
    """
    import numpy as np
    from shapely.geometry import Point, Polygon
    from .original_pose_readback import TOL, compare_original_meshes
    from .original_width_readback import (_section_segments, _common_section_points,
        _point_motion, mesh_charts)

    load = lambda path: json.loads(Path(path).read_text())
    before, after = [load(Path(folder)/'mesh.json') for folder in (checkpoint_directory, after_directory)]
    material = load(material_path)
    old, new = mesh_charts(before), mesh_charts(after)
    n = material['square_grid']
    comparison = compare_original_meshes(before, after, material)
    rows = []
    for owner in comparison['owners']:
        name = owner['branch']
        supports, boundaries = [], []
        for fraction in (0., .25, .75, 1.):
            _, segments = _section_segments(material, name, fraction)
            records = _point_motion(_common_section_points(segments, (old, new)), old, new, n)
            boundaries.extend(records)
            if fraction in (0., 1.):
                supports.append(max(row['displacement_grid'] for row in records))
        reach = material['branches'][name]
        root, tip = (reach[key] for key in ('root_longitudinal_level_sheet', 'tip_or_child_joint_level_sheet'))
        joint = next(row['start'] for row in material['anchors']['branches'] if row['stick'] == name)
        axis = np.asarray(material['joint_contours'][joint]['normal_xy'], float)
        charts = [(Polygon(piece['source_polygon_sheet']), material['face_maps'][piece['face']])
                  for piece in material['owner_pieces'][name]]
        protected = []
        for record in [*owner['corresponding_vertices'], *boundaries]:
            point = np.asarray(record['source_grid'], float)/n
            for polygon, chart in charts:
                if polygon.distance(Point(point)) > 1e-10:
                    continue
                flat = np.asarray(chart['matrix'])@point + np.asarray(chart['translation'])
                fraction = (axis@flat-root)/(tip-root)
                if fraction <= .25+TOL or fraction >= .75-TOL:
                    protected.append(record['displacement_grid'])
                    break
        if not protected:
            raise ValueError('No protected original end-region evidence: '+name)
        maximum = max(protected)
        rows.append(dict(part=name, root_motion_grid=supports[0], distal_motion_grid=supports[1],
            maximum_protected_end_region_motion_grid=maximum,
            protected_end_regions_fixed=maximum < TOL*n,
            supports_fixed=max(supports) < TOL*n))
    valid = all(row['supports_fixed'] and row['protected_end_regions_fixed'] for row in rows)
    return dict(valid=valid, parts=rows, tolerance_grid=TOL*n,
        failure='' if valid else 'Local detail edit changed the fixed accepted pose.',
        checkpoint_directory=str(checkpoint_directory),
        evidence='Saved common-refinement vertices clipped to complete proximal/distal quarters; affine displacement bounds each protected facet region, including supports and their tangent frames.',
        shaped_global_layers_checked=False, physical_folding_sequence_proved=False)

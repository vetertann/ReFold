"""Read back persisted native material endpoints without calling the shaper."""

from collections import defaultdict

from pathlib import Path

import itertools

import json

import math

import numpy as np

from shapely.geometry import Polygon, box

from shapely.ops import unary_union

TOL = 1e-8

def audit_native_pose(path):
    data = json.loads(Path(path).read_text())
    pieces = data['pieces']
    n = data['square_grid']
    result = {'valid': False, 'stage': 'serialized_material_readback'}
    try:
        def need(ok, message):
            if not ok:
                raise ValueError(message)
        need(pieces, 'no retained paper')
        polygons = [Polygon(p['source_polygon_grid']) for p in pieces]
        need(all(p.is_valid and p.area > 0 for p in polygons), 'invalid material polygon')
        total = sum(p.area for p in polygons)
        cover = unary_union(polygons)
        need(abs(total-n*n) < TOL and cover.symmetric_difference(box(0, 0, n, n)).area < TOL,
             'material is not the complete original square exactly once')
        vertices = defaultdict(list)
        rigidity = flat_rigidity = 0.
        for p in pieces:
            src = np.asarray(p['source_polygon_grid'], float)
            dst = np.asarray(p['posed_polygon_grid'], float)
            flat = np.asarray(p['flat_polygon_grid'], float)
            need(dst.shape == (len(src), 3) and np.isfinite(dst).all(), 'invalid emitted coordinates')
            for i, j in itertools.combinations(range(len(src)), 2):
                length = np.linalg.norm(src[i]-src[j])
                rigidity = max(rigidity, abs(float(length-np.linalg.norm(dst[i]-dst[j]))))
                flat_rigidity = max(flat_rigidity, abs(float(length-np.linalg.norm(flat[i]-flat[j]))))
            for xy, xyz in zip(p['source_polygon_exact'], dst):
                vertices[tuple(xy)].append(xyz)
        seam = max((float(np.linalg.norm(a-b)) for ps in vertices.values()
                    for a, b in itertools.combinations(ps, 2)), default=0.)
        need(max(rigidity, flat_rigidity, seam) < TOL, 'paper rigidity or shared material contact failed')
        rows = []
        for branch, spec in data['branches'].items():
            roots, tips = [], []
            for p in pieces:
                if p['owner'] != branch:
                    continue
                for flat, dst in zip(p['flat_polygon_grid'], p['posed_polygon_grid']):
                    if abs(flat[0]-spec['root_level_grid']) < TOL:
                        roots.append(np.asarray(dst))
                    if abs(flat[0]-spec['tip_level_grid']) < TOL:
                        tips.append(np.asarray(dst))
            need(roots and tips, 'actual root or distal material support absent: '+branch)
            origin = min(roots, key=lambda q: q[1])
            end = max(roots, key=lambda q: q[1])
            axis = end-origin
            extent = np.linalg.norm(axis)
            need(extent > TOL, 'finite root support absent: '+branch)
            axis /= extent
            need(max(np.linalg.norm((q-origin)-axis*((q-origin)@axis)) for q in roots) < TOL,
                 'root support is not collinear: '+branch)
            reaches = [float(np.linalg.norm((q-origin)-axis*((q-origin)@axis))) for q in tips]
            need(max(abs(v-spec['length_grid']) for v in reaches) < TOL,
                 'requested emitted branch reach changed: '+branch)
            projections = [float((q-origin)@axis) for q in tips]
            need(min(projections) > -TOL and max(projections) < extent+TOL,
                 'distal support projects beyond finite root support: '+branch)
            delta = np.mean(tips, axis=0)-np.mean(roots, axis=0)
            delta -= axis*(delta@axis)
            direction = math.degrees(math.atan2(delta[2], delta[0]))
            if spec.get('semantic_direction_sign',1) < 0:
                direction = (direction+360.)%360.-180.
            rows.append({'branch': branch, 'requested_grid': spec['length_grid'],
                         'measured_grid': sum(reaches)/len(reaches),
                         'actual_distal_support_reaches_grid': reaches,
                         'root_support_endpoints_grid': [origin.tolist(), end.tolist()],
                         'direction_degrees': direction})
        result.update(valid=True, stage='complete', material_area_grid_squared=total,
                      maximum_piece_pair_distance_error_grid=rigidity,
                      maximum_flat_pair_distance_error_grid=flat_rigidity,
                      maximum_shared_vertex_gap_grid=seam, branch_measurements=rows)
    except (ValueError, KeyError, TypeError) as exc:
        result['first_failure'] = str(exc)
    return result

"""Fold a real free-edge cap while retaining both original end regions.

A chord of the actual side boundary defines one deterministic crease inside
the end quarters and the current distal rigid chart. Straight-sided rectangles
have no such cap. This is tapered edge shaping, never uniform-width narrowing.
"""
from fractions import Fraction as Q
from itertools import combinations

import numpy as np

from .internal_edge_allocation_audit import _area, _clip
from .native_internal_bend import _panel_map
from .native_material_refinement import refine_material_topology
from .native_pose import PoseStop, _deadline

TOL = 1e-8


def _need(ok, reason):
    if not ok:
        raise PoseStop('free_edge_taper', reason, unknown=True)


def _section(poly, x):
    points = set()
    for a, b in zip(poly, poly[1:]+poly[:1]):
        if a[0] == x:
            points.add(a)
        if a[0] != b[0] and min(a[0], b[0]) <= x <= max(a[0], b[0]):
            t = (x-a[0])/(b[0]-a[0])
            points.add((x, a[1]+t*(b[1]-a[1])))
    return points


def section_diameter(bound, positions, branch, fraction=Q(1, 2)):
    """Measure every actual facet occurrence of one material cross-section."""
    spec = bound['branches'][branch]
    x = Q(str(spec['root_level_grid']))+fraction*(Q(str(spec['tip_level_grid']))-Q(str(spec['root_level_grid'])))
    points = []
    for p, xyz in zip(bound['pieces'], positions):
        if p['owner'] != branch:
            continue
        # The current flat chart and current posed facet share source vertices.
        chart = [tuple(Q(str(float(v))) for v in row[:2]) for row in p['flat']]
        for q in _section(chart, x):
            basis = np.column_stack((np.asarray(p['flat'])[:, :2], np.ones(len(p['flat']))))
            matrix = np.linalg.lstsq(basis, xyz, rcond=None)[0]
            points.append(np.array([float(q[0]), float(q[1]), 1.])@matrix)
    _need(points, 'selected branch has no material at the measured shaft station')
    return max((float(np.linalg.norm(a-b)) for a, b in combinations(points, 2)), default=0.)


def fold_edge_cap(bound, positions, branch, side, *, deadline=None):
    """Return one cap endpoint, preserving all material outside that cap."""
    _deadline(deadline)
    _need(branch in bound['branches'], 'unknown original branch')
    _need(side in (-1, 1), 'unknown deterministic cap side')
    spec = bound['branches'][branch]
    root, tip = (Q(str(spec[k])) for k in ('root_level_grid', 'tip_level_grid'))
    _need(root != tip, 'zero-length branch has no shaft')
    gauge = bound.get('sense', 1)
    _need(gauge in (-1, 1), 'branch has no exact flat material chart')
    pieces = bound['pieces']
    own = [i for i, p in enumerate(pieces) if p['owner'] == branch]
    _need(own, 'selected branch owns no paper')
    def chart(piece, q):
        m = piece['map']
        return gauge*(m[0]*q[0]+m[1]*q[1]+m[4]), gauge*(m[2]*q[0]+m[3]*q[1]+m[5])
    # Earlier posing may have inserted several proximal folds. Start at the
    # real boundary of the retained distal rigid chart, rather than forcing a
    # chord through those hinges or selecting fixture-specific fractions.
    distal = [i for i in own if any(chart(pieces[i], q)[0] == tip for q in pieces[i]['source'])]
    _need(distal, 'branch has no actual distal material')
    def frame(i):
        flat = np.asarray(pieces[i]['flat'])
        basis = np.column_stack((flat[:, :2], np.ones(len(flat))))
        fitted, _, rank, _ = np.linalg.lstsq(basis, positions[i], rcond=None)
        _need(rank == 3 and np.max(abs(basis@fitted-positions[i])) < TOL,
              'incoming cap material is not rigid')
        return fitted
    tip_frame = frame(distal[0])
    _need(all(np.max(abs(frame(i)-tip_frame)) < TOL for i in distal),
          'distal material has more than one actual chart frame')
    prior_bend_end = max((max((chart(pieces[i], q)[0]-root)/(tip-root) for q in pieces[i]['source'])
                         for i in own if np.max(abs(frame(i)-tip_frame)) >= TOL), default=Q(0))
    start_fraction = max(Q(1, 4), prior_bend_end)
    _need(start_fraction < Q(1, 2), 'prior bends leave no distal rigid cap across the middle station')
    stations = [root+(tip-root)*f for f in (start_fraction, Q(3, 4))]
    border = []
    for x in stations:
        points = {q for i in own for q in _section([chart(pieces[i], v) for v in pieces[i]['source']], x)}
        _need(points, 'shaft station has no actual side material')
        border.append((x, (min if side < 0 else max)(q[1] for q in points)))
    a, b = border
    slope = (b[1]-a[1])/(b[0]-a[0])
    # Positive signed distance selects the outer cap.
    line_chart = (-side*slope, Q(side), side*(slope*a[0]-a[1]))
    refined, parents, moving, cuts = [], [], [], []
    for i, piece in enumerate(pieces):
        _deadline(deadline)
        groups = [(piece['source'], False)]
        if piece['owner'] == branch:
            m = piece['map']; A, B, C = line_chart
            line = (gauge*(A*m[0]+B*m[2]), gauge*(A*m[1]+B*m[3]), gauge*(A*m[4]+B*m[5])+C)
            fixed = _clip(piece['source'], line)
            cap = _clip(piece['source'], tuple(-v for v in line))
            groups = [(poly, flag) for poly, flag in ((fixed, False), (cap, True)) if len(poly) >= 3 and _area(poly) > 0]
            _need(sum((_area(poly) for poly, _ in groups), Q(0)) == _area(piece['source']), 'cap refinement changed paper area')
            for poly, flag in groups:
                if flag:
                    for q in poly:
                        u = (chart(piece, q)[0]-root)/(tip-root)
                        _need(Q(1, 4) <= u <= Q(3, 4), 'side chord would move protected end-region material')
            crossings = sorted({q for poly, _ in groups for q in poly if line[0]*q[0]+line[1]*q[1]+line[2] == 0})
            if len(crossings) >= 2 and any(flag for _, flag in groups):
                cuts.append((i, crossings[0], crossings[-1]))
        for poly, flag in groups:
            refined.append(dict(piece, id=len(refined), source=list(poly)))
            parents.append(i); moving.append(flag)
    _need(any(moving) and cuts, 'actual side is straight or has no foldable free-edge cap')
    edges, incidence = refine_material_topology(bound, refined, parents, deadline)
    previous = [_panel_map(p, xyz) for p, xyz in zip(pieces, positions)]
    flat_maps = [_panel_map(p, p['flat']) for p in pieces]
    hinge_points = [previous[i](q) for i, p, r in cuts for q in (p, r)]
    pivot = hinge_points[0]
    far = max(hinge_points, key=lambda p: np.linalg.norm(p-pivot))
    axis = far-pivot
    _need(np.linalg.norm(axis) > TOL, 'cap crease has no finite current hinge')
    axis /= np.linalg.norm(axis)
    _need(max(np.linalg.norm(np.cross(p-pivot, axis)) for p in hinge_points) < TOL,
          'side cap crosses prior bends and has no single actual straight hinge')
    rotation = 2*np.outer(axis, axis)-np.eye(3)
    result_positions = []
    for i, piece in enumerate(refined):
        piece['flat'] = np.asarray([flat_maps[parents[i]](q) for q in piece['source']])
        current = np.asarray([previous[parents[i]](q) for q in piece['source']])
        result_positions.append((current-pivot)@rotation.T+pivot if moving[i] else current)
    for q, ids in incidence.items():
        points = [result_positions[i][refined[i]['source'].index(q)] for i in ids]
        _need(max((np.linalg.norm(a-b) for a, b in combinations(points, 2)), default=0.) < TOL,
              'cap fold would separate another material edge or point')
    result = dict(bound, pieces=refined, edges=edges, incidence=incidence)
    result.pop('exact_overlap_cache', None)
    event = dict(branch=branch, method='free_edge_taper_fold', recipe='edge_taper',
        status='GEOMETRIC_ENDPOINT', stage='complete', changed_material=True,
        turn_degrees=180., rotation_convention='rodrigues_right_hand_v1',
        axis_point_grid=pivot.tolist(), axis_direction=axis.tolist(),
        moving_owners=[branch], moving_piece_ids=[i for i, flag in enumerate(moving) if flag],
        refinement_parent_piece_ids=parents, protected_longitudinal_fractions=[0., .25, .75, 1.],
        crease_longitudinal_fractions_exact=[str(start_fraction), '3/4'],
        original_source_cut_segments=[dict(source_face=pieces[i]['source_face'], p1=list(map(str, p)), p2=list(map(str, r))) for i, p, r in cuts],
        continuous_stack_motion_verified=False, source_layer_certificate_scope='original admitted base')
    return result, result_positions, event

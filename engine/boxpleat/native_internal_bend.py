"""Inset branch folds on the complete native source paper.

The crease is specified in the current longitudinal branch chart and pulled
back separately into every incident source panel.  Refinement preserves the
original square and all shared source vertices.  The endpoint is geometric
evidence.  Moving through an inherited stack requires a separate motion test.
"""

from fractions import Fraction as Q

from itertools import combinations

import math

import numpy as np

from .internal_edge_allocation_audit import _area, _clip

def _panel_map(piece, positions):
    """Interpolate one existing rigid panel at exact source coordinates."""
    source = piece['source']
    a = source[0]
    for ib, ic in combinations(range(1, len(source)), 2):
        b, c = source[ib], source[ic]
        u = (b[0]-a[0], b[1]-a[1])
        v = (c[0]-a[0], c[1]-a[1])
        determinant = u[0]*v[1]-u[1]*v[0]
        if determinant:
            break
    else:
        raise ValueError('source panel has no positive-area basis')
    origin = np.asarray(positions[0], float)
    first = np.asarray(positions[ib], float)-origin
    second = np.asarray(positions[ic], float)-origin

    def position(q):
        d = (q[0]-a[0], q[1]-a[1])
        x = (d[0]*v[1]-d[1]*v[0])/determinant
        y = (u[0]*d[1]-u[1]*d[0])/determinant
        return origin+float(x)*first+float(y)*second
    return position

def bend_terminal(bound, state, owner_angles, branch, target, *, deadline=None, inset=.1):
    """Return refined paper and a distal branch turn without mutating inputs.

    All descendants of a carrier are transported with its distal paper.  The
    selected branch itself must still have one rigid longitudinal frame.
    Previous folds on other branches may be retained.  Shared-point checks
    reject any unsupported attachment, including contacts at a single vertex.
    """
    from .native_pose import PoseStop, _deadline, _material_topology, _turn, _wrap
    from .native_pose_audit import TOL

    def need(ok, message):
        if not ok:
            raise PoseStop('internal_branch_bend', message, unknown=True)

    _deadline(deadline)
    need(branch in bound['branches'], 'internal bend has an unknown branch')
    need(bound.get('sense') in (-1, 1), 'internal bend needs an exact axial source frame')
    need(math.isfinite(target) and math.isfinite(inset) and inset > 0,
         'internal bend target and positive inset must be finite')
    pieces, spec = bound['pieces'], bound['branches'][branch]
    need(len(state) == len(pieces), 'internal bend state does not bind every source panel')
    root, tip = Q(str(spec['root_level_grid'])), Q(str(spec['tip_level_grid']))
    sense = 1 if tip > root else -1
    offset = Q(str(inset))
    need(0 < offset < abs(tip-root), 'internal bend inset reaches or exceeds branch support')
    axis_level = root+sense*offset
    angle = float(owner_angles[branch])
    actual = _wrap(angle+(180. if sense < 0 else 0.)+
                   (180. if spec.get('semantic_direction_sign', 1) < 0 else 0.))
    turn = _wrap(float(target)-actual)
    own = [i for i, p in enumerate(pieces) if p['owner'] == branch]
    need(own, 'internal bend branch owns no source paper')
    first = own[0]
    translation = np.asarray(state[first][0])-_turn(pieces[first]['flat'][:1], np.zeros(3), angle)[0]
    for i in own:
        _deadline(deadline)
        expected = _turn(pieces[i]['flat'], np.zeros(3), angle)+translation
        need(np.max(abs(expected-np.asarray(state[i]))) < TOL,
             'selected branch already has an internal bend or unsupported frame')
    axis_point = _turn(np.asarray([[float(axis_level), 0., 0.]]), np.zeros(3), angle)[0]+translation
    from .native_auxiliary_material import moving_material_owners
    carried = moving_material_owners(bound, bound['descendants'][branch])-{branch}
    refined, parents, distal, cuts = [], [], [], []
    gauge = bound['sense']
    for i, piece in enumerate(pieces):
        _deadline(deadline)
        source = piece['source']
        if piece['owner'] == branch:
            m = piece['map']
            line = (sense*gauge*m[0], sense*gauge*m[1], sense*(gauge*m[4]-axis_level))
            proximal = _clip(source, line)
            moved = _clip(source, tuple(-v for v in line))
            groups = [(proximal, False), (moved, True)]
            groups = [(poly, flag) for poly, flag in groups if len(poly) >= 3 and _area(poly) > 0]
            need(sum((_area(poly) for poly, _ in groups), Q(0)) == _area(source),
                 'internal bend subdivision changed source area')
            cut_points = sorted({q for poly, _ in groups for q in poly
                                 if line[0]*q[0]+line[1]*q[1]+line[2] == 0})
            if len(cut_points) >= 2:
                cuts.append(dict(source_face=piece['source_face'],
                    p1=list(map(str, cut_points[0])), p2=list(map(str, cut_points[-1]))))
        else:
            groups = [(source, piece['owner'] in carried)]
        for poly, moving in groups:
            refined.append(dict(piece, id=len(refined), source=list(poly)))
            parents.append(i)
            distal.append(moving)
    need(any(distal) and cuts, 'internal bend has no positive-area distal source')
    # Refine neighboring edges at every new exact source point before mapping
    # the complete paper. This removes T-junctions without moving neighbors.
    edges, incidence = _material_topology(refined, bound['n'], deadline)
    previous_maps = [_panel_map(p, q) for p, q in zip(pieces, state)]
    new_state = []
    for i, piece in enumerate(refined):
        _deadline(deadline)
        piece['flat'] = np.asarray([[gauge*float(x), gauge*float(y), 0.]
                                    for x, y in piece['flat_exact']])
        current = np.asarray([previous_maps[parents[i]](q) for q in piece['source']])
        new_state.append(_turn(current, axis_point, turn) if distal[i] else current)
    for q, ids in incidence.items():
        _deadline(deadline)
        positions = [new_state[i][refined[i]['source'].index(q)] for i in ids]
        need(max((np.linalg.norm(a-b) for a, b in combinations(positions, 2)), default=0.) < TOL,
             'internal bend would separate a shared source edge or point')
    result = dict(bound, pieces=refined, edges=edges, incidence=incidence)
    result.pop('exact_overlap_cache', None)
    angles = dict(owner_angles)
    for owner in carried | {branch}:
        if owner in angles:
            angles[owner] = _wrap(angles[owner]+turn)
    row = dict(branch=branch, method='inset_transverse_branch_fold',
        status='GEOMETRIC_ENDPOINT', stage='complete', changed_material=abs(turn) > TOL,
        initial_direction_degrees=actual, target_direction_degrees=float(target),
        distal_direction_degrees=_wrap(actual+turn), turn_degrees=turn,
        inset_grid=float(offset), source_longitudinal_level=str(axis_level),
        axis_point_grid=axis_point.tolist(), axis_direction=[0., 1., 0.],
        moving_owners=sorted(carried | {branch}),
        moving_piece_ids=[i for i, moving in enumerate(distal) if moving],
        refinement_parent_piece_ids=parents,
        original_source_cut_segments=cuts, continuous_stack_motion_verified=False,
        source_layer_certificate_scope='original admitted base')
    return result, new_state, angles, row

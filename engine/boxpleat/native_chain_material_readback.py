"""Original-joint witnesses on the unchanged signed paper of shared strips.

Subdivision assigns real source facets to the original segments. It creates no
crease and proves neither a physical bend nor a shaped layer order.
"""
from collections import defaultdict
from copy import deepcopy
from fractions import Fraction as Q
import itertools

import numpy as np

from .internal_edge_allocation_audit import _area, _clip
from .native_linear_chains import _source_path
from .signed_terminal_audit import mapped


def build_chain_material_readback(tree, base, scale, *, deadline=None):
    from .corigami_material import (_canonical_hash, _deadline, _measure_branches,
        _need, build_material_readback, TOL)
    from .native_pose import _material_topology
    from .semantic_target_mapping import validate_semantic_target_bundle
    from .shared_strip_joints import reduced_chain_tree

    context = base['linear_chain_context']
    keys = ('detailed_target', 'chain_mapping', 'reduced_metric_tree')
    bundle = {key: context[key] for key in keys}
    validated = validate_semantic_target_bundle(tree, bundle)
    _need(context == validated,
          'shared-strip context differs from independently requested originals')
    reduced = reduced_chain_tree(tree, context)
    metric_base = {key: value for key, value in base.items() if key != 'linear_chain_context'}
    metric = build_material_readback(reduced, metric_base, scale, deadline=deadline)
    n = metric['square_grid']
    maps = {row['face']: tuple(map(Q, row['map_grid_exact'])) for row in metric['face_maps']}
    originals = {row['name']: row for row in tree['children']}
    pieces, paths = [], []
    for chain in context['chain_mapping']:
        _deadline(deadline)
        owner = chain['old_metric']['name']
        direction = np.asarray(metric['directions'][owner])
        axial = np.round(direction)
        _need(np.max(abs(axial-direction)) < TOL and float(axial@axial) == 1,
              'shared-strip material requires an exact axial signed frame')
        axis = tuple(Q(int(v)) for v in axial)
        frame = (axis, (-axis[1], axis[0]))
        cloud = []
        for row in metric['owner_pieces'][owner]:
            raw = np.asarray(row['source_polygon_sheet'])*n
            exact = np.round(raw*2)/2
            _need(np.max(abs(raw-exact)) < TOL,
                  'shared-strip source is outside the verified half-grid class')
            cloud.append(dict(source_face=row['face'], map=maps[row['face']],
                source=[tuple(Q(str(float(v))) for v in point) for point in exact]))
        start_joint = chain['old_metric']['start']
        root_images = metric['joint_contours'][start_joint]['occurrences']
        root_levels = set()
        for row in root_images:
            raw = np.asarray(row['source_segment_sheet'])*n
            exact = np.round(raw*2)/2
            _need(np.max(abs(raw-exact)) < TOL,
                  'shared-strip source joint is outside the verified half-grid class')
            for point in exact:
                q = tuple(Q(str(float(v))) for v in point)
                dst = mapped(maps[row['face']], q)
                root_levels.add(sum(axis[d]*dst[d] for d in (0, 1)))
        _need(len(root_levels) == 1, 'shared-strip root is not one exact folded level')
        origin = next(iter(root_levels))
        before = sum((_area(p['source']) for p in cloud), Q(0))
        chain_pieces = []
        for segment in chain['ordered_segments']:
            name = segment['segment']
            lo, hi = (origin+Q(v)/Q(str(scale)) for v in segment['path_interval'])
            own = []
            for source in cloud:
                _deadline(deadline)
                m = source['map']
                ax, ay = axis[0]*m[0]+axis[1]*m[2], axis[0]*m[1]+axis[1]*m[3]
                intercept = axis[0]*m[4]+axis[1]*m[5]
                poly = _clip(source['source'], (-ax, -ay, lo-intercept))
                poly = _clip(poly, (ax, ay, intercept-hi)) if poly else []
                if len(poly) < 3 or _area(poly) <= 0:
                    continue
                _need(all((2*v).denominator == 1 for q in poly for v in q),
                      'original subdivision is outside the verified half-grid handoff class')
                piece = dict(source, owner=name, packed_owner=owner, source=poly, id=len(pieces))
                pieces.append(piece); own.append(piece); chain_pieces.append(piece)
            _need(own, 'original shared-strip segment has no material: '+name)
            measured = _source_path(own, frame, lo, hi, deadline)
            for witness in measured['source_segments']:
                a, b = tuple(map(Q,witness['p1'])), tuple(map(Q,witness['p2']))
                squared = sum((x-y)**2 for x,y in zip(a,b))
                _need(squared == Q(witness['length_grid'])**2,
                      'measured source-polyline length differs from its actual segment geometry')
                m = maps[witness['source_face']]
                witness.update(source_squared_length_grid=str(squared),
                    folded_p1_grid_exact=list(map(str,mapped(m,a))),
                    folded_p2_grid_exact=list(map(str,mapped(m,b))))
            requested = Q(str(originals[name]['length']))/Q(str(scale))
            _need(Q(measured['material_length_grid']) == requested,
                  'actual source path changes original segment length: '+name)
            paths.append(dict(branch=name, packed_owner=owner,
                requested_length_grid=str(requested), **measured))
        _need(sum((_area(p['source']) for p in chain_pieces), Q(0)) == before,
              'shared-strip original subdivision changes complete source area')
    _need(sum((_area(p['source']) for p in pieces), Q(0)) == n*n,
          'shared-strip original material does not cover the complete square')
    edges, _ = _material_topology(pieces, n, deadline)
    occurrences = defaultdict(list)
    for line, ids in edges.items():
        _deadline(deadline)
        owners = {pieces[i]['owner'] for i in ids}
        if len(owners) == 1:
            continue
        _need(len(ids) == 2 and len(owners) == 2, 'original joint lacks two material sides')
        a, b = (originals[name] for name in owners)
        common = {a['start'], a['end']} & {b['start'], b['end']}
        _need(len(common) == 1, 'restored material interface joins unrelated original segments')
        joint = next(iter(common))
        for index in ids:
            p = pieces[index]
            occurrences[joint].append(dict(face=p['source_face'], owner=p['owner'],
                packed_owner=p['packed_owner'], source_segment_grid_exact=[list(map(str,q)) for q in line],
                source_segment_sheet=[[float(v)/n for v in q] for q in line],
                folded_segment_grid_exact=[list(map(str,mapped(p['map'],q))) for q in line],
                folded_segment_sheet=[[float(v)/n for v in mapped(p['map'],q)] for q in line]))
    incident = defaultdict(set)
    for name, row in originals.items():
        for node in (row['start'], row['end']): incident[node].add(name)
    _need(set(occurrences) == {node for node,names in incident.items() if len(names)>1},
          'original shared-strip joint interface missing from actual source paper')
    private = {node for row in context['chain_mapping'] for node in row['internal_nodes']}
    contours = {}
    for joint, rows in occurrences.items():
        points = sorted({tuple(map(Q, p)) for row in rows for p in row['folded_segment_grid_exact']})
        a, b = max(itertools.combinations(points, 2), key=lambda pair:sum((x-y)**2 for x,y in zip(*pair)))
        tangent = (b[0]-a[0], b[1]-a[1])
        _need(tangent != (0,0) and all((q[0]-a[0])*tangent[1] == (q[1]-a[1])*tangent[0] for q in points),
              'original restored joint is not one finite straight support: '+joint)
        norm = float(sum(v*v for v in tangent))**.5
        t = np.asarray([float(v)/norm for v in tangent]); normal = np.asarray([-t[1], t[0]])
        contours[joint] = dict(folded_diameter_grid=norm, straightness_residual_sheet=0.,
            tangent_xy=t.tolist(), normal_xy=normal.tolist(),
            longitudinal_level_sheet=float(normal@np.asarray([float(v)/n for v in a])),
            occurrences=rows, collapsed_to_point=False, actual_two_sided_material_interface=True,
            status='material subdivision, not pre-existing hinge' if joint in private else 'original packing interface')
    owned = defaultdict(list)
    for p in pieces:
        owned[p['owner']].append(dict(face=p['source_face'], packed_owner=p['packed_owner'],
            source_polygon_sheet=[[float(v)/n for v in q] for q in p['source']],
            folded_polygon_sheet=[[float(v)/n for v in mapped(p['map'],q)] for q in p['source']]))
    specs = {name: dict(grid_length=float(Q(str(b['length']))/Q(str(scale)))) for name,b in originals.items()}
    reaches, directions, relations = _measure_branches(originals, owned, contours, specs, n, scale, deadline)
    result = deepcopy(metric)
    result.update(original_tree_sha256=_canonical_hash(tree), owner_pieces=dict(owned),
        joint_contours=contours, branches=reaches, directions=directions, axial_relations=relations,
        chain_material_binding=dict(schema='native_shared_strip_material_binding_v1', status='CONSUMED',
            original_segment_count=len(originals), source_material_paths=paths,
            original_joint_count=len(contours), original_joint_interfaces='actual two-sided source edges',
            private_joints_are_new_material_subdivisions=True, shaped_layers_checked=False,
            physical_bends_proved=False),
        reduced_metric_anchors=metric['anchors'])
    result['anchors'] = dict(schema='native_original_chain_material_anchors_v1', square_grid=n,
        branches=[dict(stick=name, start=b['start'], end=b['end'], grid_length=specs[name]['grid_length'],
            requested_source_length=str(b['length'])) for name,b in originals.items()],
        root_edge=base['root_edge'], complete_disjoint_owner_cells=n*n,
        complete_joint_contours={node:dict(occurrences=rows) for node,rows in occurrences.items()},
        ownership_basis='actual signed-face source subdivisions')
    return result

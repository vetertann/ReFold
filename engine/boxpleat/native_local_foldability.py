"""Angle-aware admission of the actual retained shaping panels.

Flat vertices retain the native Kawasaki/Maekawa/crimp contract. A vertex
incident to a partial dihedral instead has a measured rigid-frame closure
contract; passing it does not establish flat foldability, layers or motion.
"""

from collections import defaultdict

from copy import deepcopy

from fractions import Fraction as Q

from itertools import combinations

import numpy as np

from shapely.geometry import Polygon, box

from shapely.ops import unary_union

from .flatfold import maekawa, crimping

from .flat_subdivision_diagnostic import ActiveRayDiagnosticState, diagnose_active_rays

from .native_pose_audit import TOL

from .native_pose_export import PoseFoldState, native_pose_folds

class LocalShapingState:
    """Retain source facts and measured local facts for one shaping request.

    Source topology is independent of the current pose. Refinement replaces its
    previous topology, while unchanged source polygons remain reusable. Facet
    fits bind to measured coordinates. Rejected trials and rollback therefore
    require no assumed edit history.
    """
    def __init__(self):
        self.folds = PoseFoldState()
        self.diagnostic = ActiveRayDiagnosticState()
        self.source_key = None
        self.source_partition = None
        self.source_topology = None
        self.polygons = {}
        self.partition_builds = 0
        self.partition_reuses = 0

def _source_partition(cp, n, reuse):
    points = np.asarray(cp['vertices_coords'])
    exact = tuple(tuple(point) for point in cp['material_vertices_coords_exact'])
    faces = tuple(tuple(face) for face in cp['faces_vertices'])
    key = n, exact, tuple(tuple(point) for point in points), faces
    if reuse is not None and reuse.source_key == key:
        reuse.partition_reuses += 1
        return reuse.source_partition
    edge_faces = defaultdict(list)
    vertex_faces = defaultdict(set)
    polygons, retained = [], {}
    previous = reuse.polygons if reuse is not None else {}
    for fi, face in enumerate(faces):
        polygon_key = tuple((exact[v], tuple(points[v])) for v in face)
        polygon = previous.get(polygon_key)
        if polygon is None:
            polygon = Polygon(points[list(face)])
        retained[polygon_key] = polygon
        polygons.append(polygon)
        for v in face:
            vertex_faces[v].add(fi)
        for a, b in zip(face, face[1:]+face[:1]):
            edge_faces[tuple(sorted((a, b)))].append(fi)
    area = sum(p.area for p in polygons)
    if (any(not p.is_valid or p.area <= 0 for p in polygons)
            or abs(area-n*n) >= TOL
            or unary_union(polygons).symmetric_difference(box(0, 0, n, n)).area >= TOL):
        raise ValueError('shaped source panels do not partition the complete original square')
    if len(points)-len(edge_faces)+len(polygons) != 1:
        raise ValueError('shaped source topology is not a disk')
    partition = edge_faces, vertex_faces, len(polygons), area
    if reuse is not None:
        reuse.source_key = key
        reuse.source_partition = partition
        reuse.source_topology = None
        reuse.polygons = retained
        reuse.partition_builds += 1
    return partition

def _source_topology(cp, n, edge_faces, face_count, reuse):
    if reuse is not None and reuse.source_topology is not None:
        return reuse.source_topology
    boundary = set()
    adjacency = defaultdict(set)
    for (a, b), ids in edge_faces.items():
        if len(ids) == 1:
            qa, qb = (tuple(Q(v) for v in cp['material_vertices_coords_exact'][v]) for v in (a, b))
            if not any(qa[k] == qb[k] and qa[k] in (0, n) for k in (0, 1)):
                raise ValueError('shaping introduced an interior slit')
            boundary.update((a, b))
        elif len(ids) == 2:
            adjacency[ids[0]].add(ids[1]); adjacency[ids[1]].add(ids[0])
        else:
            raise ValueError('shaped source edge is nonmanifold')
    seen, pending = {0}, [0]
    while pending:
        for j in adjacency[pending.pop()]-seen:
            seen.add(j); pending.append(j)
    if len(seen) != face_count:
        raise ValueError('shaped source is disconnected')
    if reuse is not None:
        reuse.source_topology = boundary
    return boundary

def _payload(bound, state, movements):
    return dict(square_grid=bound['n'], grid_scale=bound.get('scale', 1),
        status='LOCAL_SHAPING_CANDIDATE', valid=False, mode='geometric', movements=movements,
        pieces=[dict(source_face=p['source_face'], owner=p['owner'],
            source_polygon_exact=[[str(v) for v in q] for q in p['source']],
            flat_polygon_grid=p['flat'].tolist(), posed_polygon_grid=np.asarray(xyz).tolist())
            for p, xyz in zip(bound['pieces'], state)])

def audit_local_shaping(bound, state, *, movements=None, reuse=None):
    """Read the same source CP/dihedrals as export, never constructor formulas."""
    result = dict(valid=False, contract='angle_aware_native_shaped_cp_v1',
        shaped_global_layers_checked=False, physical_folding_sequence_proved=False)
    try:
        if len(state) != len(bound['pieces']):
            raise ValueError('shaping state does not cover every retained panel')
        payload = _payload(bound, state, movements or [])
        # Production bindings contain the original signed source. Tiny material
        # controls may have no original crease: exporter then derives all signs.
        source = bound.get('fold', dict(edges_vertices=[], edges_foldAngle=[]))
        provenance = bound.get('provenance', dict(vertices_exact=[]))
        _, cp = native_pose_folds(payload, source, provenance,
                                  **({'reuse': reuse.folds} if reuse is not None else {}))
        positions = [np.asarray(row, float) for row in state]
        diagnostic = diagnose_active_rays(cp, positions,
                                          **({'reuse': reuse.diagnostic} if reuse is not None else {}))
        fits = diagnostic['face_fits']
        if diagnostic['nonrigid_faces'] or diagnostic['unresolved_edges']:
            raise ValueError('source facets are nonrigid or crease activity is unresolved')
        n = bound['n']
        edge_faces, vertex_faces, face_count, area = _source_partition(cp, n, reuse)
        occurrences = defaultdict(list)
        for face, xyz in zip(cp['faces_vertices'], positions):
            for v, p in zip(face, xyz):
                occurrences[v].append(p)
        gap = max((float(np.linalg.norm(a-b)) for rows in occurrences.values()
                   for a, b in combinations(rows, 2)), default=0.)
        if gap >= TOL:
            raise ValueError('shaped shared material occurrences separate')
        frames = {}
        def frame(face):
            if face not in frames:
                matrix = np.asarray(fits[face]['affine_matrix'])
                frames[face] = np.column_stack((matrix, np.cross(matrix[:, 0], matrix[:, 1])))
            return frames[face]
        boundary = _source_topology(cp, n, edge_faces, face_count, reuse)
        flat_vertices, nonflat_vertices, failures = [], [], []
        maximum_closure = 0.
        for row in diagnostic['vertices']:
            vertex = row['vertex']
            if vertex in boundary:
                continue
            partial = [eid for eid in row['active_edges']
                       if abs(abs(cp['edges_foldAngle'][eid])-180.) > TOL]
            if not partial:
                flat_vertices.append(vertex)
                if not row['numeric_condition_pass']:
                    failures.append(dict(vertex=vertex, check='realized_state_kawasaki',
                                         active_degree=row['active_degree'], residual_deg=row['residual_deg']))
                for eid in row['active_edges']:
                    if diagnostic['edge_details'][eid].get('half_turn_map_delta', float('inf')) >= TOL:
                        failures.append(dict(vertex=vertex, edge=eid, check='measured_half_turn_parity'))
                continue
            # Recover a cyclic fan using the source mesh, then compose the
            # measured proper rotations between adjacent facet frames. No
            # hypothetical flattening or generated fold map enters this check.
            local = defaultdict(list)
            for eid in row['incident_edges']:
                ids = edge_faces[tuple(sorted(cp['edges_vertices'][eid]))]
                if len(ids) != 2:
                    raise ValueError('interior nonflat vertex has an open facet fan')
                a, b = ids
                local[a].append((b, eid)); local[b].append((a, eid))
            if set(local) != vertex_faces[vertex] or any(len(rows) != 2 for rows in local.values()):
                raise ValueError('nonflat vertex does not have one complete cyclic facet fan')
            first = min(local); current = first; previous_edge = None
            rotation = np.eye(3); visited = set()
            while current not in visited:
                visited.add(current)
                following, edge = next((j, eid) for j, eid in local[current] if eid != previous_edge)
                relative = frame(following)@frame(current).T
                rotation = relative@rotation
                previous_edge, current = edge, following
            closure = float(np.max(abs(rotation-np.eye(3))))
            maximum_closure = max(maximum_closure, closure)
            if current != first or visited != vertex_faces[vertex] or closure >= TOL:
                failures.append(dict(vertex=vertex, check='measured_nonflat_frame_closure', residual=closure))
            nonflat_vertices.append(vertex)
        # Reuse the native strict sign predicates unchanged, selecting exactly
        # the vertices to which their all-half-turn premise applies.
        flat_set = set(flat_vertices)
        for check in (maekawa(cp), crimping(cp)):
            failures.extend(dict(row, check=check.check) for row in check.failing_vertices
                            if row['vertex'] in flat_set)
        partial_edges = [i for i, angle in enumerate(cp['edges_foldAngle'])
                         if TOL < abs(angle) < 180.-TOL]
        result.update(valid=not failures,
            classification=('NONFLAT_GEOMETRIC_ENDPOINT' if partial_edges else
                            'FLAT_ENDPOINT_REJECTED_LOCAL_CP' if failures else 'LOCAL_FLAT_FOLDABLE_CP'),
            all_half_turn_vertex_ids=flat_vertices, partial_dihedral_vertex_ids=nonflat_vertices,
            partial_dihedral_edge_ids=partial_edges,
            maximum_nonflat_rotation_closure_error=maximum_closure,
            maximum_shared_vertex_gap_grid=gap, checked_panel_count=face_count,
            material_area_grid_squared=area, failures=failures,
            partial_contract='measured rigid facet frames, cyclic closure and complete material; no flat-layer claim')
    except (ValueError, KeyError, TypeError, IndexError, np.linalg.LinAlgError) as exc:
        result['first_failure'] = str(exc)
    return result

def require_local_shaping(bound, state, *, movements=None, reuse=None):
    from .native_pose import PoseStop
    report = audit_local_shaping(bound, state, movements=movements, reuse=reuse)
    if not report['valid']:
        raise PoseStop('shaped_cp_local_foldability',
            report.get('first_failure', 'shaped CP fails native local flat-foldability'), witness=report)
    return report

class ShapingTransaction:
    """One atomic semantic unit, including refinement IDs and action history."""
    def __init__(self, bound, state, angles, report, completed):
        self.saved = bound, state, angles
        self.report, self.completed = report, completed
        self.report_before = deepcopy(report)
        self.completed_before = set(completed)

    def restore(self):
        self.report.clear(); self.report.update(self.report_before)
        self.completed.clear(); self.completed.update(self.completed_before)
        return self.saved

def shaping_request_units(bound, requests):
    """Pair only explicitly declared involutions, never names or resemblance.

    The kth action on each partner forms one unit. A missing mate is an invalid
    symmetric request; silently completing one side would violate its contract.
    """
    from .native_pose import PoseStop
    branches = bound['branches']
    pairing = bound.get('shaping_symmetry_partners')
    if pairing is None:
        pairing = {k: b['symmetry_partner'] for k, b in branches.items() if 'symmetry_partner' in b}
    def need(ok, reason):
        if not ok:
            raise PoseStop('shaping_symmetry_binding', reason)
    need(isinstance(pairing, dict), 'shaping symmetry must be an explicit partner map')
    for name, mate in pairing.items():
        need(name in branches and mate in branches and pairing.get(mate) == name,
             'shaping partners must be a reciprocal original-branch involution')
        need(branches[name]['length_grid'] == branches[mate]['length_grid'],
             'shaping partners have different requested material lengths')
        parent, other = branches[name].get('parent'), branches[mate].get('parent')
        need((parent == other) or pairing.get(parent) == other,
             'shaping partner map does not preserve original ancestry')
    queues = defaultdict(list)
    for i, request in enumerate(requests):
        queues[request['branch']].append(i)
    used, units = set(), []
    for i, request in enumerate(requests):
        if i in used:
            continue
        name = request['branch']; mate = pairing.get(name, name)
        ids = [i]
        if mate != name:
            ordinal = queues[name].index(i)
            need(ordinal < len(queues[mate]), 'symmetric shaping request has no partner action')
            j = queues[mate][ordinal]
            need(j not in used, 'symmetric action pairing is inconsistent')
            ids.append(j)
        used.update(ids)
        units.append([requests[j] for j in ids])
    return units

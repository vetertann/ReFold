"""Transport signed material frames through the current folded paper.

This measures rigid motions of the same source faces; it does not fit a branch
axis to a silhouette. A region with incompatible motions has no single posture
and is rejected rather than replaced by a majority pose.
"""
from collections.abc import Mapping, Sequence

import numpy as np

from .. import folder_3d
from . import heuristics_3d
from . import geometric_simple_fold


class _KinkedMaterial(ValueError):
  """The sampled source region does not have one rigid rotation."""


def _coherent_rotation(base, current, points, label):
  """Measures one source-region rotation, requiring all sampled faces to agree."""
  base_faces = base.locate_faces(points)
  current_faces = current.locate_faces(points)
  if not len(points) or np.any(base_faces < 0) or np.any(current_faces < 0):
    raise ValueError(f'Current material pose unavailable for {label}: unmapped paper.')
  rotations = (
      current.face_matrices[current_faces, :3, :3]
      @ np.transpose(base.face_matrices[base_faces, :3, :3], (0, 2, 1))
  )
  if not np.isfinite(rotations).all() or not np.allclose(
      rotations, rotations[0], atol=1e-6, rtol=0.0
  ):
    raise _KinkedMaterial(f'Current material pose ambiguous for {label}: kinked material.')
  result = rotations[0]
  if not np.allclose(result.T @ result, np.eye(3), atol=1e-6, rtol=0.0) or not np.isclose(np.linalg.det(result), 1.0, atol=1e-6):
    raise ValueError(f'Current material pose unavailable for {label}: non-rigid face map.')
  return result


def _flat_model(graph):
  """Builds material transforms in the exact flat graph's coordinate frame."""
  vertices = np.asarray(graph['vertices_coords'], dtype=float)
  folded = graph['folded_vertices']
  matrices = []
  for face in graph['face_vertices']:
    target = [folded[i] for i in face]
    if any(p is None for p in target):
      raise ValueError('Current material pose unavailable: flat graph is incomplete.')
    source = vertices[np.asarray(face, dtype=int)]
    coeff, _, rank, _ = np.linalg.lstsq(
        np.column_stack([source, np.ones(len(source))]), np.asarray(target), rcond=None
    )
    if rank < 3 or not np.allclose(np.column_stack([source, np.ones(len(source))]) @ coeff, target, atol=1e-6, rtol=0):
      raise ValueError('Current material pose unavailable: non-rigid flat graph face.')
    mat = np.eye(4)
    mat[:2, :2] = coeff[:2].T
    mat[:2, 3] = coeff[2]
    mat[:3, 2] = np.cross(mat[:3, 0], mat[:3, 1])
    matrices.append(mat)
  return folder_3d.FoldedModel(
      vertices_2d=vertices, vertices_3d=np.zeros((len(vertices), 3)),
      faces=tuple(np.asarray(f, dtype=int) for f in graph['face_vertices']),
      edges=np.asarray(graph['edge_vertices'], dtype=int),
      assignments=tuple(graph['edge_assignments']), fold_angles=np.zeros(len(graph['edge_vertices'])),
      face_matrices=np.asarray(matrices),
  )


def _material_intersection_points(base, current, element):
  """One strict interior point per positive-area source-face intersection.

  Triangles are convex, so clipping their intersections to each material
  rectangle gives convex polygons whose arithmetic means are interior. Taking
  every base/current triangle pair covers crossing faces and concave regions.
  """
  base_index = folder_3d._TriangleIndex.build(base.vertices_2d, base.faces)
  current_index = folder_3d._TriangleIndex.build(current.vertices_2d, current.faces)
  rects = geometric_simple_fold._limiting_polygon_rectangles(element)
  points = []
  for a, u, v in zip(current_index.a, current_index.u, current_index.v):
    triangle = [tuple(a), tuple(a + u), tuple(a + v)]
    for rect in rects:
      x0, x1 = sorted((rect.x_start, rect.x_start + rect.x_len))
      y0, y1 = sorted((rect.y_start, rect.y_start + rect.y_len))
      polygon = geometric_simple_fold._clip_polygon_to_rectangle(triangle, x0, y0, x1, y1)
      if geometric_simple_fold._polygon_area(polygon) <= 1e-12:
        continue
      xy = np.asarray(polygon)
      low, high = xy.min(axis=0), xy.max(axis=0)
      boxes = base_index.tri_boxes
      candidates = np.flatnonzero((boxes[:, 0] < high[0]) & (boxes[:, 1] > low[0])
                                  & (boxes[:, 2] < high[1]) & (boxes[:, 3] > low[1]))
      for index in candidates:
        b = base_index.a[index]
        bu, bv = base_index.u[index], base_index.v[index]
        boundary = [b, b + bu, b + bv]
        sign = np.sign(bu[0] * bv[1] - bu[1] * bv[0])
        clipped = polygon
        for start, end in zip(boundary, boundary[1:] + boundary[:1]):
          edge = end - start
          def distance(point):
            delta = np.asarray(point) - start
            return sign * (edge[0] * delta[1] - edge[1] * delta[0])
          def intersect(first, second):
            da, db = distance(first), distance(second)
            return tuple(np.asarray(first) + da / (da - db) * (np.asarray(second) - first))
          clipped = geometric_simple_fold._clip_half_plane(clipped, lambda p: distance(p) >= 0, intersect)
          if not clipped:
            break
        if geometric_simple_fold._polygon_area(clipped) > 1e-12:
          points.append(np.asarray(clipped).mean(axis=0))
  return np.asarray(points).reshape(-1, 2)


def _landmark_root_motion(base, current, spec, to_native):
  """Defines a root frame from its unchanged semantic span and signed face.

  Surrounding pleats need not move as a single panel. Their rotations are not
  used to vote for a root direction: the existing two axis landmarks and the
  existing signed reference face define it, or the measurement fails.
  """
  source = spec.get('root_reference_point')
  if source is None:
    raise ValueError('Current material pose unavailable: signed root reference point is missing.')
  axes = np.asarray(spec['root_axis_points'])
  base_axes, current_axes = base.locate(axes), current.locate(axes)
  base_axis = base_axes[1] - base_axes[0]
  current_axis = current_axes[1] - current_axes[0]
  if not np.isfinite(current_axis).all() or not np.isclose(
      np.linalg.norm(base_axis), np.linalg.norm(current_axis), atol=1e-6, rtol=0):
    raise ValueError('Current material pose ambiguous for root: semantic span changed length.')
  source = np.asarray(source, dtype=float).reshape(1, 2)
  base_face, current_face = int(base.locate_faces(source)[0]), int(current.locate_faces(source)[0])
  if base_face < 0 or current_face < 0:
    raise ValueError('Current material pose unavailable: root reference face is unmapped.')
  for model, face in ((base, base_face), (current, current_face)):
    if folder_3d._min_distance_to_face_boundary(source[0], model.vertices_2d[model.faces[face]]) <= 1e-9:
      raise ValueError('Current material pose ambiguous for root: reference lies on a crease.')
  normal = (current.face_matrices[current_face, :3, :3]
            @ base.face_matrices[base_face, :3, :3].T @ spec['up_reference'])
  if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9 or np.linalg.norm(current_axis) < 1e-9:
    raise ValueError('Current material pose ambiguous for root: axis or reference normal is degenerate.')
  normal = normal / np.linalg.norm(normal)
  forward = current_axis / np.linalg.norm(current_axis)
  if not np.isclose(np.dot(forward, normal), 0.0, atol=1e-6, rtol=0):
    raise ValueError('Current material pose ambiguous for root: axis and reference face disagree.')
  current_basis = np.column_stack([np.cross(forward, normal), forward, normal])
  return current_basis @ to_native.T


def measure(state, base_postures: Mapping[str, heuristics_3d.PostureMatrix], *,
            names: Sequence[str] | None = None, model=None, graph_data=None, elements=None):
  """Returns current-root and flat-graph postures with matched signed axes.

  ``base_postures`` are the existing planner's unshaped signed material frames.
  Both returned dictionaries retain that local y/z convention. The current
  frame has +y along the base root and +z from its signed reference face. The
  graph frame is exactly the graph used to inscribe the new crease.
  """
  spec = state.root_frame_spec
  if spec is None or spec['up_reference'] is None or spec['root_axis_points'] is None:
    raise ValueError('Current material pose unavailable: signed root frame is missing.')
  base = state.base_model
  current = folder_3d.fold_3d(state.pattern) if model is None else model
  graph = _flat_model(state.graph_data if graph_data is None else graph_data)
  axis_points = base.locate(np.asarray(spec['root_axis_points']))
  forward = axis_points[1] - axis_points[0]
  normal = np.asarray(spec['up_reference'], dtype=float)
  if not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-9:
    raise ValueError('Current material pose unavailable: root normal is degenerate.')
  normal = normal / np.linalg.norm(normal)
  forward = forward - np.dot(forward, normal) * normal
  if not np.isfinite(forward).all() or np.linalg.norm(forward) < 1e-9:
    raise ValueError('Current material pose unavailable: root direction is degenerate.')
  forward = forward / np.linalg.norm(forward)
  to_native = np.column_stack([np.cross(forward, normal), forward, normal])
  try:
    root_motion = _coherent_rotation(base, current, spec['root_points'], 'root')
  except _KinkedMaterial:
    root_motion = _landmark_root_motion(base, current, spec, to_native)
  output = {'current': {}, 'graph': {}}
  for name in (base_postures if names is None else names):
    element = state.element(name) if elements is None else elements[name]
    current_points = _material_intersection_points(base, current, element)
    graph_points = _material_intersection_points(base, graph, element)
    motion = _coherent_rotation(base, current, current_points, name)
    graph_motion = _coherent_rotation(base, graph, graph_points, name + ' flat graph')
    original = base_postures[name].value
    output['current'][name] = heuristics_3d.PostureMatrix.from_matrix(
        to_native.T @ root_motion.T @ motion @ to_native @ original)
    output['graph'][name] = heuristics_3d.PostureMatrix.from_matrix(
        graph_motion @ to_native @ original)
  return output

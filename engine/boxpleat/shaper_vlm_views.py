"""Deterministic diagnostic views of the saved, full-precision paper mesh.

Coordinates are upstream's official camera frame: X lateral, Y dorsal/up,
Z anterior. These are geometric views, not a layer-order or motion certificate.
No pose, thickness, exploded layers, or hidden paper is invented for display.
"""
from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path
import math

import numpy as np

# Rows are screen right, screen up, toward viewer. Top looks from +Y
# and has anterior +Z at the top. These are projection bases, not pose changes.
_TOP = np.array([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
_OBLIQUE = np.array([[.866025403784, 0., -.5],
                     [-.25, .866025403784, -.433012701892],
                     [.433012701892, .5, .75]])
_VIEWS = (("Top · X / Z", _TOP), ("Oblique · same camera axes", _OBLIQUE))


def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    return plt


def _mesh_arrays(mesh):
    source = np.asarray(mesh['vertices_2d'], dtype=float)
    posed = np.asarray(mesh['vertices_3d'], dtype=float)
    if (source.ndim != 2 or source.shape[1] != 2 or
            posed.shape != (len(source), 3) or not len(source) or
            not np.isfinite(source).all() or not np.isfinite(posed).all()):
        raise ValueError('Expected finite corresponding source 2D and official-camera 3D vertices')
    faces = []
    for row in mesh['faces']:
        if (len(row) < 3 or any(type(i) is not int or not 0 <= i < len(source) for i in row)):
            raise ValueError('Invalid mesh face indices')
        faces.append(np.asarray(row, dtype=int))
    if not faces:
        raise ValueError('The saved paper mesh has no faces')
    return source, posed, faces


def target_joints(tree: dict, scale: float = 1.) -> dict[str, np.ndarray]:
    """Recover original semantic target positions in upstream camera axes.

    This integrates the declared absolute directions and lengths; it does not
    infer directions from the output mesh or change the requested proportions.
    """
    branches = tree['children']
    if not branches:
        raise ValueError('Target needs at least one original semantic branch')
    adj = defaultdict(list)
    for branch in branches:
        az, el = (math.radians(float(branch.get(k, 0.)))
                  for k in ('azimuth_angle', 'elevation_angle'))
        length = float(branch['length']) * scale
        delta = length * np.array([math.sin(az)*math.cos(el), math.sin(el),
                                    math.cos(az)*math.cos(el)])
        if not np.isfinite(delta).all() or length <= 0:
            raise ValueError('Target length and angles must be finite; length must be positive')
        adj[branch['start']].append((branch['end'], delta))
        adj[branch['end']].append((branch['start'], -delta))
    # Original P57 trees name a joint root; upstream prepared trees name a stick.
    root = tree.get('root')
    if root not in adj:
        root_branch = next((b for b in branches if b['name'] == root), branches[0])
        root = root_branch['start']
    points = {root: np.zeros(3)}
    queue = deque([root])
    while queue:
        node = queue.popleft()
        for other, delta in adj[node]:
            wanted = points[node] + delta
            if other not in points:
                points[other] = wanted
                queue.append(other)
            elif not np.allclose(points[other], wanted, atol=1e-9, rtol=0):
                raise ValueError('Target graph has inconsistent directions or a cycle')
    if len(points) != len(adj):
        raise ValueError('Disconnected semantic target')
    # Translation only; orientation and dimensions stay unchanged.
    center = (np.min(list(points.values()), axis=0) + np.max(list(points.values()), axis=0))/2
    return {name: point-center for name, point in points.items()}


def _limits(arrays, rotation):
    projected = np.concatenate(arrays) @ rotation[:2].T
    lo, hi = projected.min(axis=0), projected.max(axis=0)
    center = (lo+hi)/2
    half = max(float(np.max(hi-lo))*.59, .025)
    return center, half


def _axes(ax, title, limits):
    center, half = limits
    ax.set(xlim=(center[0]-half, center[0]+half),
           ylim=(center[1]-half, center[1]+half), aspect='equal')
    ax.set_title(title, fontsize=11, pad=9)
    ax.set_facecolor('#f2f5f7')
    ax.tick_params(labelsize=7, length=2, colors='#68747c')
    for spine in ax.spines.values():
        spine.set_color('#d3dce1')


def _draw_mesh(ax, posed, source, faces, rotation, title, limits):
    from matplotlib.collections import PolyCollection
    screen = posed @ rotation.T
    items = []
    light = np.array([-.25, -.75, .61]); light /= np.linalg.norm(light)
    for index, ids in enumerate(faces):
        polygon = screen[ids]
        vertices = posed[ids]
        normal = np.sum(np.cross(vertices, np.roll(vertices, -1, axis=0)), axis=0)
        norm = np.linalg.norm(normal)
        normal = normal/norm if norm > 1e-15 else np.array([0., 1., 0.])
        shade = .72 + .28*abs(float(normal @ light))
        # Stable mild source-chart color differences keep flat facets legible.
        center = source[ids].mean(axis=0)
        tint = .96 + .04*math.sin(float(center @ np.array([31., 19.])))
        base = np.array([.91, .72, .43]) if normal @ rotation[2] >= 0 else np.array([.83, .88, .94])
        color = np.clip(base*shade*tint, 0, 1)
        area = abs(float(np.sum(polygon[:, 0]*np.roll(polygon[:, 1], -1) -
                                polygon[:, 1]*np.roll(polygon[:, 0], -1))))/2
        # Coplanar tie ordering is display-only, never a claimed physical order.
        items.append((round(float(polygon[:, 2].mean()), 10), -area, index,
                      polygon[:, :2], color))
    items.sort(key=lambda row: row[:3])
    ax.add_collection(PolyCollection([r[3] for r in items],
        facecolors=[r[4] for r in items], edgecolors='#695a48',
        linewidths=.32, antialiaseds=True))
    _axes(ax, title, limits)


def _draw_target(ax, tree, points, rotation, title, limits, labels=True):
    for i, branch in enumerate(tree['children'], 1):
        segment = np.array([points[branch['start']], points[branch['end']]]) @ rotation[:2].T
        ax.plot(segment[:, 0], segment[:, 1], color='#197581', lw=2.3,
                marker='o', markersize=2.8)
        if labels:
            midpoint = segment.mean(axis=0)
            ax.annotate(str(i), midpoint, xytext=(3, 3), textcoords='offset points',
                        fontsize=7, color='#9b3f34',
                        bbox=dict(facecolor='white', alpha=.75, edgecolor='none', pad=.3))
    _axes(ax, title, limits)


def _scale(mesh, tree):
    value = mesh.get('semantic_to_sheet', tree.get('_semantic_to_sheet'))
    if value is None:
        return 1., False
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('semantic_to_sheet must be finite and positive')
    return value, True


def photo_view_frame(mesh: dict, tree: dict) -> dict:
    """Freeze photo-review cameras, material origin and sheet-unit scale.

    The side camera follows the original tree's longest horizontal axis. It is
    chosen once, never refitted to a candidate or inferred from the photograph.
    A source-paper anchor removes the mesh exporter's independent centering.
    The frame reserves the maximum material distance from that anchor, rather
    than fitting the current pose, so folded and spread poses share one scale.
    This is a display frame, not a change to the saved geometry.
    """
    source, _, _ = _mesh_arrays(mesh)
    center = (source.min(axis=0) + source.max(axis=0)) / 2
    anchor = source[np.argmin(np.linalg.norm(source-center, axis=1))]
    radius = float(np.max(np.linalg.norm(source-anchor, axis=1)))
    points = np.array(list(target_joints(tree).values()))[:, [0, 2]]
    centered = points-points.mean(axis=0)
    values, vectors = np.linalg.eigh(centered.T @ centered)
    # A tied/vertical target has no preferred horizontal axis. Keep +Z, the
    # official anterior direction, rather than accepting an unstable PCA axis.
    axis = (vectors[:, -1] if values[-1]-values[0] > max(values[-1], 1.)*1e-10
            else np.array([0., 1.]))
    sign_index = 1 if abs(axis[1]) > 1e-10 else 0
    if axis[sign_index] < 0:
        axis = -axis
    longitudinal = np.array([axis[0], 0., axis[1]])
    up = np.array([0., 1., 0.])
    lateral = np.cross(up, longitudinal)
    # Rows map the unchanged official frame into a fixed subject-relative
    # camera frame. All cameras retain dorsal +Y as vertical/up.
    basis = np.array([lateral, up, longitudinal])
    side = np.array([longitudinal, up, -lateral])
    return dict(kind='fixed_material_photo_views', anchor_source=anchor.tolist(),
                half=max(radius*1.08, .025),
                views=[dict(name=name, rotation=rotation.tolist()) for name, rotation in (
                    ('Side · original tree axis / up', side),
                    ('Oblique · fixed original tree axes', _OBLIQUE @ basis),
                    ('Top · original tree axes', _TOP @ basis))])


def _material_anchor(source, posed, faces, point):
    """Locate one unchanged material point, including after face subdivision."""
    distances = np.linalg.norm(source-point, axis=1)
    ids = np.flatnonzero(distances <= 1e-10)
    if len(ids):
        return posed[ids[0]]
    # The source facets are planar paper polygons. At a shared edge either
    # incident rigid face gives the same material position on valid paper.
    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            edge = source[b]-source[a]
            length2 = float(edge @ edge)
            if length2 <= 1e-20:
                continue
            t = float((point-source[a]) @ edge) / length2
            if -1e-10 <= t <= 1+1e-10 and np.linalg.norm(source[a]+t*edge-point) <= 1e-10:
                return posed[a]+t*(posed[b]-posed[a])
        # Winding parity handles concave facets without a triangulation guess.
        polygon = source[face]
        inside = False
        for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
            if ((a[1] > point[1]) != (b[1] > point[1]) and
                    point[0] < (b[0]-a[0])*(point[1]-a[1])/(b[1]-a[1])+a[0]):
                inside = not inside
        if inside:
            for i in range(1, len(face)-1):
                tri = face[[0, i, i+1]]
                matrix = (source[tri[1:]]-source[tri[0]]).T
                if abs(float(np.linalg.det(matrix))) > 1e-15:
                    weights = np.linalg.solve(matrix, point-source[tri[0]])
                    return posed[tri[0]] + weights @ (posed[tri[1:]]-posed[tri[0]])
    raise ValueError('Fixed view material anchor is missing from the saved paper')


def _framed_mesh(source, posed, faces, frame):
    if frame.get('kind') != 'fixed_material_photo_views':
        raise ValueError('Unknown fixed paper view frame')
    anchor = np.asarray(frame['anchor_source'], dtype=float)
    half = float(frame['half'])
    if anchor.shape != (2,) or not np.isfinite(anchor).all() or not math.isfinite(half) or half <= 0:
        raise ValueError('Fixed paper view frame must be finite with positive scale')
    views = [(view['name'], np.asarray(view['rotation'], dtype=float)) for view in frame['views']]
    if not views or any(rotation.shape != (3, 3) or not np.isfinite(rotation).all() or
                        not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-10, rtol=0)
                        for _, rotation in views):
        raise ValueError('Fixed paper cameras must be orthonormal')
    anchored = posed-_material_anchor(source, posed, faces, anchor)
    if any(float(np.max(np.abs(anchored @ rotation[:2].T))) > half+1e-10
           for _, rotation in views):
        raise ValueError('Saved paper exceeds the frozen view; refusing to crop or refit it')
    return anchored, views, (np.zeros(2), half)


def _diagnostic_groups(mesh, diagnostics):
    """Select real facet ownership only; never draw an inferred skeleton."""
    if not isinstance(diagnostics, dict) or not isinstance(diagnostics.get('owners'), list):
        raise ValueError('Diagnostic views require an explicit owners list')
    owners = mesh.get('faces_owner')
    wanted = diagnostics['owners']
    if (not isinstance(owners, list) or len(owners) != len(mesh['faces']) or
            not wanted or any(not isinstance(name, str) for name in wanted) or
            len(set(wanted)) != len(wanted)):
        raise ValueError('Diagnostic views require corresponding actual face owners')
    if set(wanted)-set(owners):
        raise ValueError('Diagnostic view requested an owner absent from actual facets')
    return [(name, [i for i, owner in enumerate(owners) if owner == name]) for name in wanted]


def _draw_owner_overlay(ax, posed, source, faces, rotation, limits, groups):
    """Deliberate x-ray annotation of actual facets, not physical visibility."""
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Patch
    _draw_mesh(ax, posed, source, faces, rotation,
               'Diagnostic ownership overlay · hidden facets shown', limits)
    colors = ('#db3d34', '#1c85aa', '#58a033', '#a65ea7', '#d5951e', '#2b9f94')
    handles = []
    screen = posed @ rotation[:2].T
    for index, (name, ids) in enumerate(groups):
        color = colors[index % len(colors)]
        ax.add_collection(PolyCollection([screen[faces[i]] for i in ids],
            facecolors=color, edgecolors=color, alpha=.42, linewidths=.7,
            antialiaseds=True, zorder=4+index))
        handles.append(Patch(facecolor=color, edgecolor=color, alpha=.65, label=name))
    ax.legend(handles=handles, loc='lower left', fontsize=8, framealpha=.94)


def render_state(mesh: dict, tree: dict, path: Path, *, frame=None, diagnostics=None) -> Path:
    """Save views of the current folded paper for the model.

    Keep the tree argument for the worker API. Omit target drawings, source
    crease patterns and branch legends from the image supplied to the model.
    Defaults retain the two official-camera views. A supplied photo frame uses
    its frozen side, oblique and top cameras, material origin and sheet scale.
    """
    source, posed, faces = _mesh_arrays(mesh)
    plt = _pyplot()
    if frame is None:
        views = _VIEWS
        limits = [_limits([posed], rotation) for _, rotation in views]
        half = max(bound[1] for bound in limits)
    else:
        posed, views, bound = _framed_mesh(source, posed, faces, frame)
        limits = [bound] * len(views)
        half = bound[1]
    groups = _diagnostic_groups(mesh, diagnostics) if diagnostics is not None else None
    rows = 2 if groups else 1
    fig, axes = plt.subplots(rows, len(views), figsize=(7*len(views), 7*rows), squeeze=False)
    for ax, (name, rotation), (center, _) in zip(axes[0], views, limits):
        _draw_mesh(ax, posed, source, faces, rotation, name, (center, half))
    if groups:
        for ax, (_, rotation), (center, _) in zip(axes[1], views, limits):
            _draw_owner_overlay(ax, posed, source, faces, rotation, (center, half), groups)
    if frame is not None or groups:
        note = ('Fixed cameras, source-paper anchor and sheet-unit scale. Geometry only.'
                if frame is not None else 'Geometry only.')
        if groups:
            note += '  Diagnostic colors show actual owned facets through occlusion; no layer order is implied.'
        fig.text(.5, .012, note,
                 ha='center', fontsize=10, color='#47555e')
    fig.tight_layout(pad=1.2, rect=(0, .025 if frame is not None or groups else 0, 1, .98))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor='white'); plt.close(fig)
    return path


def render_comparison(base: dict, selected: dict, tree: dict, path: Path,
                      *, base_label='Signed base · before shaping',
                      selected_label='Selected final · after shaping',
                      frame=None, reference_image=None) -> Path:
    """Save original target/base/final top and oblique views, common framing.

    Both actual meshes retain their saved official camera coordinates, without
    independent rotations, centering, fitting, or display-only geometry changes.
    With a photo frame, compare actual paper in its frozen material frame and
    optionally include the photograph; the original target is not redrawn.
    """
    a_source, a_posed, a_faces = _mesh_arrays(base)
    b_source, b_posed, b_faces = _mesh_arrays(selected)
    scale, common_scale = _scale(base, tree)
    other_scale, other_common = _scale(selected, tree)
    if common_scale != other_common or (common_scale and scale != other_scale):
        raise ValueError('Comparison requires identical semantic-to-sheet scale metadata')
    if frame is not None:
        return _render_photo_comparison(a_source, a_posed, a_faces,
            b_source, b_posed, b_faces, frame, path, base_label, selected_label, reference_image)
    points = target_joints(tree, scale)
    target = np.array(list(points.values()))
    plt = _pyplot(); fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, (name, rotation) in enumerate(_VIEWS):
        limits = _limits([a_posed, b_posed, target] if common_scale else [a_posed, b_posed], rotation)
        _draw_target(axes[row, 0], tree, points, rotation, 'Original target · '+name,
                     limits if common_scale else _limits([target], rotation))
        _draw_mesh(axes[row, 1], a_posed, a_source, a_faces, rotation, base_label+'\n'+name, limits)
        _draw_mesh(axes[row, 2], b_posed, b_source, b_faces, rotation, selected_label+'\n'+name, limits)
    fig.suptitle(str(tree.get('name', 'Semantic target'))+' · base versus selected final', fontsize=15)
    note = 'Target shares sheet units.' if common_scale else 'Target independently scaled.'
    fig.text(.5, .018, 'Base/final share camera, framing and sheet units. '+note+
             '  Geometry only; layer compatibility and physical motion remain separate checks.',
             ha='center', fontsize=9, color='#47555e')
    fig.tight_layout(rect=(0, .04, 1, .95))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor='white'); plt.close(fig)
    return path


def _render_photo_comparison(a_source, a_posed, a_faces, b_source, b_posed, b_faces,
                             frame, path, base_label, selected_label, reference_image):
    a_posed, views, limits = _framed_mesh(a_source, a_posed, a_faces, frame)
    b_posed, _, _ = _framed_mesh(b_source, b_posed, b_faces, frame)
    plt = _pyplot()
    columns = 3 if reference_image is not None else 2
    fig = plt.figure(figsize=(6*columns, 5*len(views)))
    grid = fig.add_gridspec(len(views), columns)
    offset = 0
    if reference_image is not None:
        ax = fig.add_subplot(grid[:, 0])
        ax.imshow(plt.imread(reference_image))
        ax.set_title('Supplied photograph · visual reference only', fontsize=11)
        ax.axis('off')
        offset = 1
    for row, (name, rotation) in enumerate(views):
        _draw_mesh(fig.add_subplot(grid[row, offset]), a_posed, a_source, a_faces,
                   rotation, base_label+'\n'+name, limits)
        _draw_mesh(fig.add_subplot(grid[row, offset+1]), b_posed, b_source, b_faces,
                   rotation, selected_label+'\n'+name, limits)
    fig.text(.5, .012, 'Paper views share frozen cameras, source-paper anchor and sheet-unit scale. '
             'Photograph has its own camera and scale. Geometry only; physical folding remains unproved.',
             ha='center', fontsize=9, color='#47555e')
    fig.tight_layout(rect=(0, .03, 1, 1))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor='white'); plt.close(fig)
    return path


def _render_external(kind, payload, path, *, deadline=None):
    """Render with the bundled plotting environment, retaining JSON geometry.

    Material admission may run in the parent environment with Shapely but no
    matplotlib. This bridge changes only the rendering process, not the mesh.
    Failures remain visible rather than silently leaving an old image in place.
    """
    import json
    import os
    import subprocess
    import tempfile
    import time
    root = Path(__file__).resolve().parents[1]
    python = Path(os.environ.get('P57_ENGINE_PYTHON', root.parent / '.venv-engine/bin/python'))
    path = Path(path).resolve()
    payload = dict(payload, kind=kind, path=str(path))
    with tempfile.TemporaryDirectory(prefix='paper-view-') as temporary:
        request = Path(temporary) / 'request.json'
        request.write_text(json.dumps(payload, allow_nan=False))
        timeout = min(120., deadline-time.monotonic()) if deadline is not None else 120.
        if timeout <= 0:
            raise TimeoutError('The shared deadline expired before paper view rendering')
        result = subprocess.run([str(python), '-m', 'boxpleat.shaper_vlm_views', str(request)],
            cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, timeout=timeout, check=False)
        if result.returncode:
            raise RuntimeError('Paper view rendering failed: ' + result.stderr[-3000:])
    if not path.is_file():
        raise RuntimeError('Paper view renderer did not save its requested image')
    return path


def render_state_external(mesh: dict, tree: dict, path: Path, *, frame=None,
                          diagnostics=None, deadline=None) -> Path:
    """Same state view API using .venv-engine, for material-check workers."""
    return _render_external('state', dict(mesh=mesh, tree=tree, frame=frame,
                                         diagnostics=diagnostics), path, deadline=deadline)


def detail_view_groups(mesh: dict, tree: dict, groups=None) -> list[dict]:
    """Choose named crops from actual ownership, with a generic-name fallback.

    Names affect framing only. They do not supply a skeleton, geometry or hidden
    anatomy. Explicit owner groups support trees with arbitrary semantic names.
    """
    import re
    owners = mesh.get('faces_owner')
    if (not isinstance(owners, list) or len(owners) != len(mesh['faces']) or
            any(not isinstance(name, str) for name in owners)):
        raise ValueError('Detail crops require corresponding actual face owners')
    names = list(dict.fromkeys(owners))
    if groups is None:
        tokens = {name: set(re.findall(r'[a-z]+', name.lower())) for name in names}
        head = [name for name in names if tokens[name] &
                {'head', 'ear', 'ears', 'muzzle', 'snout', 'nose', 'beak', 'eye', 'eyes'}]
        grouped = {}
        for name in names:
            if name in head:
                continue
            words = re.findall(r'[a-z0-9]+', name.lower())
            if set(words) & {'leg', 'limb', 'arm', 'wing', 'front', 'hind', 'rear', 'fore', 'paw', 'foot'}:
                key = ' '.join(word for word in words if word not in
                               {'upper', 'lower', 'proximal', 'distal', 'paw', 'foot', 'knee'}) or name
                grouped.setdefault(key, []).append(name)
        groups = ([dict(label='Head / ears / muzzle', owners=head)] if head else [])
        groups += [dict(label=label.replace('_', ' '), owners=members)
                   for label, members in grouped.items()]
        # Unknown naming remains usable: show actual branches, never guess
        # anatomy from location or substitute synthetic semantic geometry.
        if not groups:
            semantic = [row['name'] for row in tree.get('children', []) if row.get('name') in names]
            groups = [dict(label=name.replace('_', ' '), owners=[name])
                      for name in list(dict.fromkeys(semantic+names))[:6]]
    if not isinstance(groups, list) or not groups:
        raise ValueError('Detail crops require at least one owner group')
    result = []
    for group in groups:
        if not isinstance(group, dict) or not isinstance(group.get('label'), str) or not group['label'].strip():
            raise ValueError('Detail crop groups need a nonempty label')
        selected = _diagnostic_groups(mesh, dict(owners=group.get('owners')))
        result.append(dict(label=group['label'], owners=[name for name, _ in selected]))
    return result


def render_detail_state(mesh: dict, tree: dict, path: Path, *, frame=None, groups=None) -> Path:
    """One compact contact sheet of real paper, retaining foreground occlusion.

    Actual owner facets set each crop, but every full-mesh facet is drawn with
    the normal renderer. No ownership x-ray is added. Crops are fitted per
    region; their apparent widths are not cross-state shape measurements.
    """
    import textwrap
    source, posed, faces = _mesh_arrays(mesh)
    selected = detail_view_groups(mesh, tree, groups)
    if frame is None:
        views = _VIEWS
    else:
        posed, cameras, _ = _framed_mesh(source, posed, faces, frame)
        views = cameras[:2]
    plt = _pyplot()
    fig, axes = plt.subplots(len(selected), len(views),
        figsize=(5*len(views), 3.25*len(selected)), squeeze=False, facecolor='white')
    for row, group in enumerate(selected):
        owner_groups = _diagnostic_groups(mesh, dict(owners=group['owners']))
        ids = sorted({vertex for _, owned in owner_groups for face in owned for vertex in faces[face]})
        label = group['label']+' · '+', '.join(group['owners'])
        for ax, (camera, rotation) in zip(axes[row], views):
            limits = _limits([posed[ids]], rotation)
            title = '\n'.join(textwrap.wrap(label, width=59))+'\n'+camera
            _draw_mesh(ax, posed, source, faces, rotation, title, limits)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle('Actual saved paper · detail crops', fontsize=15, y=.997)
    fig.text(.5, .008, 'Full mesh drawn in every crop; foreground paper can hide the named region. '
             'Each crop has its own zoom. Geometry only; layer order remains unproved.',
             ha='center', fontsize=8, color='#47555e')
    fig.tight_layout(pad=1., h_pad=2., rect=(0, .024, 1, .974))
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, facecolor='white'); plt.close(fig)
    return path


def render_detail_state_external(mesh: dict, tree: dict, path: Path, *, frame=None,
                                 groups=None, deadline=None) -> Path:
    """Render detail crops through the bundled plotting subprocess."""
    return _render_external('detail_state', dict(mesh=mesh, tree=tree, frame=frame,
                                                groups=groups), path, deadline=deadline)


def render_comparison_external(base: dict, selected: dict, tree: dict, path: Path,
        *, base_label='Signed base · before shaping',
        selected_label='Selected final · after shaping', frame=None,
        reference_image=None, deadline=None) -> Path:
    """Same comparison API using .venv-engine, without optional plot imports."""
    return _render_external('comparison', dict(base=base, selected=selected, tree=tree,
        base_label=base_label, selected_label=selected_label, frame=frame,
        reference_image=str(Path(reference_image).resolve()) if reference_image is not None else None),
        path, deadline=deadline)


def render_joint_review(current: dict, accepted: dict, tree: dict, *, frame=None, deadline=None):
    """Matched diagnostic views for one pending actual original-joint bend.

    The selected name and pivot come from the admitted action, never from an
    animal fixture or a visually inferred skeleton. Fixed original neighbors
    are chosen from the original tree's incidence at that same joint. Plain
    views remain in each image; ownership colors deliberately reveal occlusion.
    """
    import json
    from hashlib import sha256
    events = getattr(current['state'], 'movements', ())
    if not events or events[-1].get('method') != 'original_joint_hinge':
        return [], []
    event = events[-1]
    branch, joint = event['branch'], event['joint_name']
    originals = {row['name']: row for row in tree['children']}
    if branch not in originals or joint not in (originals[branch]['start'], originals[branch]['end']):
        raise ValueError('Joint review action differs from original tree incidence')
    moving = set(event['moving_owners'])
    owners = [branch] + sorted(name for name, row in originals.items()
        if name not in moving and joint in (row['start'], row['end']))
    items = [('current pending original-joint bend', current),
             ('accepted paper before original-joint bend', accepted)]
    meshes = [json.loads((Path(item['directory'])/'mesh.json').read_text()) for _, item in items]
    frozen = frame if frame is not None else photo_view_frame(meshes[1], tree)
    images, labels = [], []
    for (label, item), mesh in zip(items, meshes):
        _diagnostic_groups(mesh, dict(owners=owners))
        digest = sha256(json.dumps(dict(mesh=mesh, frame=frozen, owners=owners),
                                  sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
        path = Path(item['directory'])/('joint-review-'+digest+'.png')
        if not path.is_file():
            render_state_external(mesh, tree, path, frame=frozen,
                                  diagnostics=dict(owners=owners), deadline=deadline)
        images.append(path)
        labels.append(label+': plain full-paper views and diagnostic ownership overlay at '+str(joint)+
                      '; colors reveal hidden actual facets, not physical layer visibility; '+
                      'same cameras, material anchor and sheet scale')
    return images, labels


def render_width_comparison(before: dict, after: dict, audit: dict, path: Path) -> Path:
    """Matched close-ups of actual paper at a source-fixed shaft section.

    The camera is derived once from the accepted shaft's material sections.
    Ordinary visibility and deliberately revealed owner facets are separate
    rows. No inferred skeleton, thickness or independent image fitting occurs.
    """
    width = audit['width_comparison']
    branch = width['branch']
    stations = width['stations']
    middle = min(stations, key=lambda row: abs(row['station_fraction']-.5))
    cloud = np.asarray([row['before_xyz_grid'] for row in middle['corresponding_material_points']])
    farthest = max(((a,b) for i,a in enumerate(cloud) for b in cloud[i+1:]),
                   key=lambda pair: np.linalg.norm(pair[1]-pair[0]))
    transverse = farthest[1]-farthest[0]
    measured = next(row for row in audit['material_comparison']['before_measurements']['branches']
                    if row['branch'] == branch)
    longitudinal = np.asarray(measured['distal_direction_samples_xyz'][0], float)
    longitudinal /= np.linalg.norm(longitudinal)
    transverse -= (transverse@longitudinal)*longitudinal
    if np.linalg.norm(transverse) < 1e-10:
        raise ValueError('Cannot form an accepted-shaft section camera')
    transverse /= np.linalg.norm(transverse)
    rotation = np.array([longitudinal, transverse, np.cross(longitudinal, transverse)])
    states = []
    for mesh in (before, after):
        source, posed, faces = _mesh_arrays(mesh)
        groups = _diagnostic_groups(mesh, dict(owners=[branch]))
        ids = sorted({i for _, group in groups for face in group for i in faces[face]})
        states.append((source, posed, faces, groups, ids))
    # One common crop/scale includes the full selected original segment in
    # both states. Other paper is drawn normally wherever it enters that crop.
    limits = _limits([state[1][state[4]] for state in states], rotation)
    plt = _pyplot()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), facecolor='white')
    for col, (label, state) in enumerate(zip(('Accepted pose · before', 'Narrowing candidate · after'), states)):
        source, posed, faces, groups, _ = state
        _draw_mesh(axes[0,col], posed, source, faces, rotation, label+'\nActual paper visibility · crop', limits)
        _draw_owner_overlay(axes[1,col], posed, source, faces, rotation, limits, groups)
        axes[1,col].set_title('Selected segment in red · hidden paper also shown', fontsize=10, pad=9)
        for ax in axes[:,col]:
            ax.set_xticks([]); ax.set_yticks([])
    pairs = ';  '.join(f"{100*row['station_fraction']:g}%: {row['before_width_3d_grid']:.3g} → {row['after_width_3d_grid']:.3g}"
                       for row in stations)
    fig.suptitle('Original shaft taper · '+branch.replace('_',' '), fontsize=15, y=.982)
    fig.text(.5,.935,'Actual 3D section diameters in grid units · '+pairs, ha='center', fontsize=10)
    fig.text(.5,.032,'Same accepted-shaft camera, source material and scale in both columns. Widths are measured in 3D, independent of this projection.',
             ha='center', fontsize=8, color='#47555e')
    fig.text(.5,.012,'Overlay colors reveal occluded paper ownership; they do not establish physical layer order or a continuous folding motion.',
             ha='center', fontsize=8, color='#47555e')
    fig.subplots_adjust(left=.035,right=.98,bottom=.075,top=.865,hspace=.22,wspace=.08)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor='white'); plt.close(fig)
    return path


def render_width_review(current: dict, accepted: dict, tree: dict, *, frame=None, deadline=None):
    """One compact before/after image for review of a pending edge taper."""
    import json
    from hashlib import sha256
    events = getattr(current['state'], 'movements', ())
    if not events or events[-1].get('method') != 'free_edge_taper_fold':
        return [], []
    branch = events[-1]['branch']
    if branch not in {row['name'] for row in tree['children']}:
        raise ValueError('Width review action names no original semantic branch')
    before = json.loads((Path(accepted['directory'])/'mesh.json').read_text())
    after = json.loads((Path(current['directory'])/'mesh.json').read_text())
    audit = json.loads((Path(current['directory'])/'original_width_comparison.json').read_text())
    if not audit.get('valid') or audit.get('branch') != branch:
        raise ValueError('Width review requires the matching saved-paper narrowing audit')
    digest = sha256(json.dumps(dict(before=before,after=after,audit=audit),
                              sort_keys=True,allow_nan=False).encode()).hexdigest()[:16]
    path = Path(current['directory'])/('width-review-'+digest+'.png')
    if not path.is_file():
        _render_external('width_comparison', dict(before=before,after=after,audit=audit), path, deadline=deadline)
    return [path], ['Matched before/after original shaft taper close-up: upper row actual paper visibility; '
                    'lower row diagnostic owner overlay reveals hidden actual facets. '
                    'Camera and scale are fixed from accepted source-material sections; '
                    'printed widths are actual 3D section diameters, not image widths.']


if __name__ == '__main__':
    import json
    import sys
    request = json.loads(Path(sys.argv[1]).read_text())
    kind = request.pop('kind')
    if kind == 'state':
        render_state(**request)
    elif kind == 'comparison':
        render_comparison(**request)
    elif kind == 'width_comparison':
        render_width_comparison(**request)
    elif kind == 'detail_state':
        render_detail_state(**request)
    else:
        raise ValueError('Unknown paper view request')

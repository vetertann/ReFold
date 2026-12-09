"""Optional COrigami tree traversal, never its packing or geometry solver.

The owned engine supplies chain merging, angular joint order and symmetric-half
start selection. Expand its traversal to the original branches before selecting
the native connecting strips. Geometry and placement remain P57 decisions.
"""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .metric_rectangular_packing import MetricPackingError

POLICY = 'corigami_connecting_branch_order_v1'


def _local_traversal(tree):
    from .general_metric_rectangular_packing import _parse
    from .engine.stick_figures.stick_figure import StickFigure
    from .engine.stick_figures.packing_utils import get_half_figure_and_start_stick_for_symmetric_packing
    from .engine.stick_figures.traversal import packing_traversal
    from .engine.packing.types import TraversalMode

    edges, _, _ = _parse(tree)
    lengths = {edge['name']:edge['grid_length'] for edge in edges}
    root_edge = next((row['name'] for row in tree['children'] if row['start'] == tree['root']), None)
    if root_edge is None:
        raise ValueError('tree traversal requires an original branch starting at the root joint')
    prepared = dict(tree, root=root_edge, complexity=tree.get('complexity', 1), children=[])
    for row in tree['children']:
        if any(type(row.get(key)) not in (int, float) or not math.isfinite(row[key])
               for key in ('azimuth_angle', 'elevation_angle')):
            raise ValueError('tree traversal requires finite original azimuth and elevation angles')
        if not -90 <= row['elevation_angle'] <= 90:
            raise ValueError('tree traversal elevation must be between -90 and 90 degrees')
        prepared['children'].append(dict(row, length=lengths[row['name']]))
    original = StickFigure.from_dict(prepared)
    merged, chains = original.merge_linear_chains()
    working, start = get_half_figure_and_start_stick_for_symmetric_packing(merged)
    traversal = list(packing_traversal(working, TraversalMode.RIVER_PRIORITY,
                                     start_stick_name=start))
    # A symmetric half has one representative per reflected orbit. Restore its
    # mate at the same traversal decision; no original branch can disappear.
    merged_order, seen = [], set()
    for stick in traversal:
        names = [stick.name]
        mate = merged[stick.name].symmetric_stick_name
        if merged.is_symmetric_tree and mate is not None:
            names.append(mate)
        for name in names:
            if name not in seen:
                seen.add(name)
                merged_order.append(name)
    if seen != {stick.name for stick in merged.children}:
        raise ValueError('COrigami traversal did not cover every merged branch')
    mapping = {stick.name: chains.get(stick.name, [stick.name]) for stick in merged.children}
    order = [name for merged_name in merged_order for name in mapping[merged_name]]
    if len(order) != len(set(order)) or set(order) != {row['name'] for row in tree['children']}:
        raise ValueError('COrigami traversal did not preserve every original branch')
    return dict(original_branch_order=order, merged_branch_order=merged_order,
                merged_from=mapping, symmetric_half=merged.is_symmetric_tree)


def connecting_strip_order(tree, names, *, deadline=None, spend=lambda: None):
    """Return a complete permutation of eligible native original strip names.

    Native degree-two reduction retains the first original segment's name.
    Looking up that name in the expanded traversal also handles those reduced
    paths without inventing directions on their metric-only tree.
    """
    names = list(names)
    for _ in tree['children']:
        spend()
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('COrigami branch-order deadline expired')
    try:
        if sys.version_info >= (3, 14):
            result = _local_traversal(deepcopy(tree))
        else:
            root = Path(__file__).resolve().parents[1]
            runtime = Path(os.environ.get('P57_ENGINE_PYTHON', root.parent / '.venv-engine/bin/python'))
            if not runtime.is_file():
                raise ValueError('project-owned engine Python runtime is unavailable')
            completed = subprocess.run([str(runtime), '-m', 'boxpleat.native_corigami_order'],
                input=json.dumps(tree), text=True, capture_output=True, cwd=root,
                timeout=max(.001, deadline-time.monotonic()) if deadline is not None else 60,
                check=False)
            if completed.returncode:
                raise ValueError(completed.stderr.strip().splitlines()[-1] if completed.stderr.strip()
                                 else 'project-owned traversal worker failed')
            result = json.loads(completed.stdout)
        rank = {name: i for i, name in enumerate(result['original_branch_order'])}
        if len(names) != len(set(names)) or any(name not in rank for name in names):
            raise ValueError('cannot map every eligible native strip to the original traversal')
        order = sorted(names, key=rank.__getitem__)
        spend()
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('COrigami branch-order deadline expired')
        return dict(result, policy=POLICY, connecting_strip_order=order,
                    scope='native eligible connecting branch selection; native geometry and terminal preferences')
    except subprocess.TimeoutExpired as error:
        raise TimeoutError('COrigami branch-order deadline expired') from error
    except TimeoutError:
        raise
    except (ValueError, TypeError, KeyError, ImportError, OSError) as error:
        if isinstance(error, MetricPackingError):
            raise
        raise MetricPackingError('UNSUPPORTED_BRANCH_ORDER: '+str(error)) from error


if __name__ == '__main__':
    json.dump(_local_traversal(json.load(sys.stdin)), sys.stdout)

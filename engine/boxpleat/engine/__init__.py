# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Local modification: imports and/or facade adapted for the owned boxpleat.engine namespace.

"""Geometry, packing, signing, and 21-tool shaping engine.

Adapted from COrigami (Google DeepMind); see the bundled third-party notices.
"""

import importlib
from typing import Any

SOURCE_REVISION = 'ac6966e0628fec5a627ac6da1d67b655ff167d54'
SOURCE_REPOSITORY = 'https://github.com/google-deepmind/origami-design'

_LAZY_SUBMODULES = frozenset({
    'bps_types', 'folder_3d', 'rectangle', 'render_3d', 'timeout', 'utils_tree',
})
_API_EXPORTS = frozenset({
    'BpsImportResult',
    'Crease',
    'CreasePattern',
    'DEFAULT_SOLVER_CONFIG',
    'DesignTree',
    'Fold',
    'PackedCreasePattern',
    'PackerOptions',
    'PackingConfig',
    'PackingFailedError',
    'PackingTaskConfig',
    'ShapedCreasePattern',
    'ShapingState',
    'ShapingToolConfig',
    'ShapingToolResult',
    'SolveStage',
    'SolvedCreasePattern',
    'SolverConfig',
    'SolvingFailedError',
    'SolvingTaskConfig',
    'StageSnapshot',
    'Stick',
    'StickFigure',
    'apply_shaping_tool',
    'apply_shaping_tools',
    'build_folded_mesh_3d',
    'dumps',
    'from_bp_studio',
    'from_dict',
    'from_fold',
    'import_bps',
    'list_packers',
    'list_shaping_tools',
    'list_solvers',
    'loads',
    'mesh_to_fold_dict',
    'pack',
    'prepare',
    'probe_shaping',
    'register_packer',
    'register_solver',
    'save_bp_studio',
    'save_fold',
    'save_svg',
    'solve',
    'solve_best',
    'to_bp_studio',
    'to_dict',
    'to_fold',
    'to_svg',
})


def __getattr__(name: str) -> Any:
  if name in _LAZY_SUBMODULES:
    value = importlib.import_module(f'.{name}', __name__)
  elif name in _API_EXPORTS:
    value = getattr(importlib.import_module('.api', __name__), name)
  else:
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
  globals()[name] = value
  return value


def __dir__() -> list[str]:
  return sorted(set(globals()) | _LAZY_SUBMODULES | _API_EXPORTS)

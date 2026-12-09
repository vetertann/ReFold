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


"""Facade for packing, signing, codecs, and 21 shaping tools.

Pruned from upstream api.py; source algorithms below retain their definitions.
"""

from collections.abc import Callable, Iterator, Mapping, Sequence
import copy
import dataclasses
import json
from typing import Any
from . import bus
from . import codec
from . import export as export_lib
from . import pipeline
from . import plugins
from . import render_3d
from .crease_pattern import crease as crease_lib
from .crease_pattern import crease_pattern as cp_lib
from .packing import config as packing_config_lib
from .shaping import toolbox as toolbox_lib
from .solving import hinges as hinge_utils
from .solving import level_shifters as level_shifters_lib
from .stick_figures import stick as stick_lib
from .stick_figures import stick_figure as stick_figure_lib


DesignTree = bus.DesignTree


PackedCreasePattern = bus.PackedCreasePattern


SolvedCreasePattern = bus.SolvedCreasePattern


ShapedCreasePattern = bus.ShapedCreasePattern


SolveStage = bus.SolveStage


StageSnapshot = bus.StageSnapshot


Stick = stick_lib.Stick


StickFigure = stick_figure_lib.StickFigure


Crease = crease_lib.Crease


Fold = crease_lib.Fold


CreasePattern = cp_lib.CreasePattern


PackingConfig = packing_config_lib.PackingConfig


SolverConfig = hinge_utils.SolverConfig


PackingTaskConfig = pipeline.PackingTaskConfig


SolvingTaskConfig = pipeline.SolvingTaskConfig


register_packer = plugins.register_packer


register_solver = plugins.register_solver


list_packers = plugins.list_packers


list_solvers = plugins.list_solvers


from_dict = codec.from_dict


to_dict = codec.to_dict


dumps = codec.dumps


loads = codec.loads


to_bp_studio = export_lib.to_bp_studio


save_bp_studio = export_lib.save_bp_studio


from_bp_studio = export_lib.from_bp_studio


import_bps = export_lib.import_bps


BpsImportResult = export_lib.BpsImportResult


to_svg = export_lib.to_svg


save_svg = export_lib.save_svg


to_fold = export_lib.to_fold


save_fold = export_lib.save_fold


from_fold = export_lib.from_fold


ShapingState = toolbox_lib.ShapingState


ShapingToolConfig = toolbox_lib.ToolConfig


ShapingToolResult = toolbox_lib.ToolResult


apply_shaping_tool = toolbox_lib.apply_tool


apply_shaping_tools = toolbox_lib.apply_tools


build_folded_mesh_3d = render_3d.build_folded_mesh_3d


list_shaping_tools = toolbox_lib.list_shaping_tools


probe_shaping = toolbox_lib.probe


mesh_to_fold_dict = render_3d.mesh_to_fold_dict


DEFAULT_SOLVER_CONFIG: hinge_utils.SolverConfig = (
    pipeline.SolvingTaskConfig().to_solver_config()
)


class PackingFailedError(RuntimeError):
  """Raised when packing cannot find a valid crease pattern layout."""

  def __init__(
      self,
      message: str,
      *,
      errors: Sequence[str] = (),
  ):
    super().__init__(message)
    self.errors: tuple[str, ...] = tuple(errors)


class SolvingFailedError(RuntimeError):
  """Raised when hinge solving cannot find a flat-foldable crease pattern."""

  def __init__(
      self,
      message: str,
      *,
      errors: Sequence[str] = (),
  ):
    super().__init__(message)
    self.errors: tuple[str, ...] = tuple(errors)


def prepare(
    source: (
        stick_figure_lib.StickFigure | bus.DesignTree | str | Mapping[str, Any]
    ),
) -> bus.DesignTree:
  """Normalizes a StickFigure, DesignTree, JSON string, or dict."""
  if isinstance(source, bus.DesignTree):
    return source
  if isinstance(source, stick_figure_lib.StickFigure):
    return bus.DesignTree.from_stick_figure(copy.deepcopy(source))
  if isinstance(source, Mapping):
    if 'schema_version' in source and 'type' in source:
      decoded = codec.from_dict(source)
      if isinstance(decoded, bus.DesignTree):
        return decoded
      if isinstance(decoded, stick_figure_lib.StickFigure):
        return bus.DesignTree.from_stick_figure(decoded)
      raise ValueError(
          f'Expected StickFigure or DesignTree dict, got {type(decoded)!r}'
      )
    sf = codec.stick_figure_from_dict(source)
    return bus.DesignTree.from_stick_figure(sf)
  if isinstance(source, str):
    stripped = source.strip()
    if stripped.startswith('{'):
      raw = json.loads(stripped)
      if isinstance(raw, Mapping):
        return prepare(raw)
      raise ValueError('JSON input to prepare() must decode to an object.')
    raise ValueError('Named examples are not bundled; pass a tree or JSON object.')
  raise TypeError(
      'prepare() expected StickFigure, DesignTree, dict, or JSON string;'
      f' got {type(source)!r}'
  )


def _resolve_packing_task_config(
    config: (
        pipeline.PackingTaskConfig | packing_config_lib.PackingConfig | None
    ),
) -> pipeline.PackingTaskConfig:
  """Normalizes a packing configuration into a PackingTaskConfig."""
  if config is None:
    return pipeline.PackingTaskConfig(
        max_cps_per_grid_size=1,
        max_number_of_cps=1,
    )
  if isinstance(config, packing_config_lib.PackingConfig):
    return pipeline.PackingTaskConfig(
        packing_config=config,
        max_cps_per_grid_size=1,
        max_number_of_cps=1,
    )
  if isinstance(config, pipeline.PackingTaskConfig):
    return config
  raise TypeError(
      'Expected PackingTaskConfig, PackingConfig, or None; got'
      f' {type(config)!r}'
  )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class PackerOptions:
  """Generic execution options for packing engines in `bp.pack(...)`.

  Attributes:
    timeout_seconds: Overall packing time budget in seconds.
    per_grid_timeout_seconds: Optional per-grid-size time budget in seconds.
    max_solutions: Maximum candidate packings to collect per grid size.
    grid_size: Explicit target grid size override (or None to search upward from
      the tree's minimum packing grid size).
    num_workers: Optional worker-thread count for parallel packers.
  """

  timeout_seconds: float | None = None
  per_grid_timeout_seconds: float | None = None
  max_solutions: int | None = None
  grid_size: int | None = None
  num_workers: int | None = None


def _resolve_packer_options(
    packer_options: PackerOptions | None,
    *,
    task_cfg: pipeline.PackingTaskConfig,
    design: bus.DesignTree,
) -> PackerOptions:
  """Resolves generic packer execution options against `task_cfg` defaults."""
  opts = packer_options if packer_options is not None else PackerOptions()
  timeout_seconds = opts.timeout_seconds
  if timeout_seconds is None:
    timeout_seconds = (
        task_cfg.timeout_seconds
        if task_cfg.timeout_seconds is not None
        else task_cfg.sweep_timeout_seconds
    )
  if timeout_seconds is None:
    timeout_seconds = 60.0

  max_solutions = (
      opts.max_solutions
      if opts.max_solutions is not None
      else (task_cfg.max_cps_per_grid_size or 1)
  )

  target_grid = opts.grid_size
  # When a caller pins `PackingTaskConfig` to a single non-zero grid offset
  # (`max_retries == 1` and `extra_grid_size != 0`), forward that exact grid
  # size to registered plugins rather than sweeping upward from minimum grid.
  # Symmetric trees increment in steps of 2 around the central symmetry axis.
  if (
      target_grid is None
      and task_cfg.extra_grid_size != 0
      and task_cfg.max_retries == 1
  ):
    base_g = pipeline.get_base_grid_size(
        design.merged, task_cfg, is_symmetric=design.is_symmetric
    )
    extra = task_cfg.extra_grid_size
    target_grid = base_g + (extra * 2 if design.is_symmetric else extra)

  return PackerOptions(
      timeout_seconds=timeout_seconds,
      per_grid_timeout_seconds=opts.per_grid_timeout_seconds,
      max_solutions=max_solutions,
      grid_size=target_grid,
      num_workers=opts.num_workers,
  )


def _apply_packer_options_to_default_config(
    task_cfg: pipeline.PackingTaskConfig,
    opts: PackerOptions,
    *,
    design: bus.DesignTree,
) -> pipeline.PackingTaskConfig:
  """Applies explicit `PackerOptions` fields to a default `PackingTaskConfig`."""
  updates: dict[str, Any] = {}
  if opts.timeout_seconds is not None:
    updates['timeout_seconds'] = opts.timeout_seconds
  if opts.per_grid_timeout_seconds is not None:
    updates['sweep_timeout_seconds'] = opts.per_grid_timeout_seconds
  elif (
      opts.timeout_seconds is not None
      and task_cfg.sweep_timeout_seconds is not None
      and opts.timeout_seconds < task_cfg.sweep_timeout_seconds
  ):
    updates['sweep_timeout_seconds'] = opts.timeout_seconds
  if opts.max_solutions is not None:
    updates['max_cps_per_grid_size'] = opts.max_solutions
    updates['max_number_of_cps'] = max(
        task_cfg.max_number_of_cps, opts.max_solutions
    )
  if opts.grid_size is not None:
    base_g = design.merged.get_packing_gridsize(
        use_level_shifter=task_cfg.packing_config.use_level_shifter,
        is_symmetric=design.is_symmetric,
    )
    delta = opts.grid_size - base_g
    step = 2 if design.is_symmetric else 1
    if delta < 0 or delta % step != 0:
      raise PackingFailedError(
          f'Invalid grid_size={opts.grid_size} for base grid {base_g}'
          f' (step={step}).'
      )
    updates['extra_grid_size'] = delta // step
    updates['max_retries'] = 1
    updates['grid_mode'] = 'v2'
  return dataclasses.replace(task_cfg, **updates) if updates else task_cfg


def pack(
    design: bus.DesignTree,
    config: (
        pipeline.PackingTaskConfig | packing_config_lib.PackingConfig | None
    ) = None,
    *,
    packer: str | None = None,
    packer_options: PackerOptions | None = None,
    packer_config: Any = None,
    solution_callback: (
        Callable[[bus.PackedCreasePattern], bool | None] | None
    ) = None,
) -> bus.PackedCreasePattern:
  """Packs a DesignTree into an immutable PackedCreasePattern.

  Args:
    design: DesignTree to pack (call bp.prepare(...) first).
    config: Optional packing task configuration or PackingConfig preset.
    packer: Optional packing engine name ('default', 'builtin', or a custom
      packer registered via register_packer). Overrides `config.packer` when
      provided.
    packer_options: Optional engine-agnostic `PackerOptions` controlling
      timeout, solution limits, target grid size, and worker count.
    packer_config: Optional opaque plugin-specific configuration passed through
      untouched to the registered packer plugin. Overrides
      `config.packer_config` when provided.
    solution_callback: Optional callback that observes or rejects each candidate
      packing (returning False drops it); cannot transform the solution.

  Returns:
    The winning PackedCreasePattern.

  Raises:
    TypeError: If design is not a DesignTree or packer_options is not a
      PackerOptions instance.
    PackingFailedError: If packing fails or no valid packing is found.
  """
  if not isinstance(design, bus.DesignTree):
    raise TypeError(
        'pack() expected DesignTree (call bp.prepare(...) first), got'
        f' {type(design)!r}'
    )
  if packer_options is not None and not isinstance(
      packer_options, PackerOptions
  ):
    raise TypeError(
        'pack() expected packer_options to be PackerOptions or None, got'
        f' {type(packer_options)!r}'
    )
  task_cfg = _resolve_packing_task_config(config)
  effective_packer = packer if packer is not None else task_cfg.packer
  resolved_packer = plugins.resolve_packer(effective_packer)
  effective_packer_config = (
      packer_config if packer_config is not None else task_cfg.packer_config
  )

  task_cfg = dataclasses.replace(
      task_cfg,
      packer=(
          resolved_packer if resolved_packer != 'builtin' else effective_packer
      ),
      packer_config=effective_packer_config,
  )
  raw_callback = None
  if solution_callback is not None:

    def _raw_callback(output: Any) -> Any:
      packed = bus.PackedCreasePattern.from_packing_output(
          output, design=design
      )
      res = solution_callback(packed)
      if res is not None and not res:
        return None
      return output

    raw_callback = _raw_callback

  if resolved_packer != 'builtin':
    if task_cfg.packing_config.use_level_shifter:
      msg = (
          "PackingConfig(use_level_shifter=True) requires packer='builtin',"
          f' got {resolved_packer!r}.'
      )
      raise PackingFailedError(msg, errors=(msg,))
    opts = _resolve_packer_options(
        packer_options, task_cfg=task_cfg, design=design
    )
    packer_fn = plugins.get_packer(resolved_packer)
    if packer_fn is None:
      raise ValueError(
          f'Unknown or unregistered packer {effective_packer!r}. '
          f'Available: {plugins.list_packers()}'
      )
    try:
      output = packer_fn(
          design,
          config=task_cfg.packing_config,
          grid_size=opts.grid_size,
          max_solutions=opts.max_solutions,
          timeout_seconds=opts.timeout_seconds,
          per_grid_timeout_seconds=opts.per_grid_timeout_seconds,
          num_workers=opts.num_workers,
          packer_config=effective_packer_config,
          solution_callback=raw_callback,
      )
    except Exception as err:
      raise PackingFailedError(str(err), errors=(str(err),)) from err

    if output is None or not getattr(output, 'success', True):
      err_msg = (
          getattr(output, 'error_message', None)
          or f'{resolved_packer} packing failed'
      )
      raise PackingFailedError(err_msg, errors=(err_msg,))
    return bus.PackedCreasePattern.from_packing_output(
        output,
        design=design,
    )

  if packer_options is not None:
    task_cfg = _apply_packer_options_to_default_config(
        task_cfg, packer_options, design=design
    )

  try:
    result = pipeline.pack_crease_pattern(
        design, config=task_cfg, solution_callback=raw_callback
    )
  except ValueError as err:
    raise PackingFailedError(str(err), errors=(str(err),)) from err
  return bus.PackedCreasePattern.from_packing_output(
      result.packing_outputs[0],
      design=design,
  )


def _require_packed_cp(packed: bus.PackedCreasePattern) -> None:
  if not isinstance(packed, bus.PackedCreasePattern):
    raise TypeError(
        'Expected PackedCreasePattern (use'
        ' PackedCreasePattern.from_packing_output(...) or'
        f' PackedCreasePattern.from_crease_pattern(...)), got {type(packed)!r}'
    )


def solve(
    packed: bus.PackedCreasePattern,
    config: hinge_utils.SolverConfig | None = None,
    *,
    scale_factor: int = 1,
    record_stages: bool = False,
    solver: str | None = None,
) -> Iterator[bus.SolvedCreasePattern]:
  """Streams SolvedCreasePattern candidates as the hinge solver discovers them."""
  _require_packed_cp(packed)
  if scale_factor <= 0:
    raise ValueError(f'scale_factor must be positive, got {scale_factor}')
  effective_config = config if config is not None else DEFAULT_SOLVER_CONFIG
  requested_solver = solver if solver is not None else effective_config.solver
  resolved_solver = plugins.resolve_solver(requested_solver)
  if resolved_solver != 'builtin':
    effective_config = dataclasses.replace(
        effective_config, solver=resolved_solver
    )
  elif solver is not None:
    effective_config = dataclasses.replace(effective_config, solver=solver)
  scaled_grid_size = int(packed.grid_size * scale_factor)
  if packed.level_shift_reservations:
    try:
      ls_items = level_shifters_lib.solve_with_pocket_level_shifters(
          packed,
          effective_config,
          scale_factor=scale_factor,
          resolved_solver=resolved_solver,
          record_stages=record_stages,
      )
    except (ValueError, IndexError) as err:
      raise SolvingFailedError(str(err), errors=(str(err),)) from err
    for sol, used_cfg, applied_shifts, stages_out in ls_items:
      yield bus.SolvedCreasePattern.from_solver_result(
          sol,
          packed=packed,
          config=used_cfg,
          scale_factor=scale_factor,
          stages=stages_out,
          applied_level_shifts=applied_shifts,
      )
    return

  try:
    solver_inst = effective_config.make_from_cp(
        packed.creases,
        grid_size=scaled_grid_size,
        packing_information=packed,
        record_stages=record_stages,
    )
  except hinge_utils.NoSolutionError:
    return
  except (ValueError, IndexError) as err:
    raise SolvingFailedError(str(err), errors=(str(err),)) from err

  try:
    for sol in solver_inst.iter_solutions():
      stages: tuple[bus.StageSnapshot, ...] = ()
      if record_stages and solver_inst.initial_stage_snapshots:
        final_cps = (
            solver_inst.borders
            + sol.final_state.ridges
            + sol.final_state.pleats
            + sol.final_state.hinges
        )
        stage7_cp = cp_lib.CreasePattern(final_cps, grid_size=scaled_grid_size)
        stages = tuple(
            bus.StageSnapshot(
                name=name, creases=stage_cp, grid_size=scaled_grid_size
            )
            for name, stage_cp in (
                *solver_inst.initial_stage_snapshots,
                ('(7) Final Solving CP', stage7_cp),
            )
        )
      yield bus.SolvedCreasePattern.from_solver_result(
          sol,
          packed=packed,
          config=solver_inst.config,
          scale_factor=scale_factor,
          stages=stages,
      )
  except hinge_utils.NoSolutionError:
    return
  except (ValueError, IndexError) as err:
    raise SolvingFailedError(str(err), errors=(str(err),)) from err


def _sort_solved_candidates(
    candidates: list[bus.SolvedCreasePattern],
    *,
    sort_solutions: bool,
) -> list[bus.SolvedCreasePattern]:
  if not sort_solutions:
    return candidates
  return sorted(
      candidates,
      key=lambda c: c.config.solution_score(c),
      reverse=True,
  )


def solve_best(
    packed: bus.PackedCreasePattern,
    config: hinge_utils.SolverConfig | None = None,
    *,
    scale_factor: int = 1,
    record_stages: bool = False,
    solver: str | None = None,
) -> bus.SolvedCreasePattern:
  """Solves for flat-foldable crease patterns and returns the highest-scoring one."""
  _require_packed_cp(packed)
  effective_config = config if config is not None else DEFAULT_SOLVER_CONFIG
  if solver is not None:
    effective_config = dataclasses.replace(effective_config, solver=solver)
  candidates = list(
      solve(
          packed,
          effective_config,
          scale_factor=scale_factor,
          record_stages=record_stages,
      )
  )
  if not candidates:
    raise SolvingFailedError(
        'No flat-foldable crease pattern found for the given configuration.'
    )
  sorted_candidates = _sort_solved_candidates(
      candidates, sort_solutions=effective_config.sort_solutions
  )
  return sorted_candidates[0]


__all__ = ['BpsImportResult', 'Crease', 'CreasePattern', 'DEFAULT_SOLVER_CONFIG', 'DesignTree', 'Fold', 'PackedCreasePattern', 'PackerOptions', 'PackingConfig', 'PackingFailedError', 'PackingTaskConfig', 'ShapedCreasePattern', 'ShapingState', 'ShapingToolConfig', 'ShapingToolResult', 'SolveStage', 'SolvedCreasePattern', 'SolverConfig', 'SolvingFailedError', 'SolvingTaskConfig', 'StageSnapshot', 'Stick', 'StickFigure', 'apply_shaping_tool', 'apply_shaping_tools', 'build_folded_mesh_3d', 'dumps', 'from_bp_studio', 'from_dict', 'from_fold', 'import_bps', 'list_packers', 'list_shaping_tools', 'list_solvers', 'loads', 'mesh_to_fold_dict', 'pack', 'prepare', 'probe_shaping', 'register_packer', 'register_solver', 'save_bp_studio', 'save_fold', 'save_svg', 'solve', 'solve_best', 'to_bp_studio', 'to_dict', 'to_fold', 'to_svg']

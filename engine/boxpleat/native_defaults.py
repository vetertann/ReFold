"""Backend-specific defaults for the supported hybrid entrypoints."""

DEFAULT_PACKING_WORK_LIMIT = 10_000_000
CORIGAMI_PACKING_WORK_LIMIT = 2_000_000


def resolve_native_options(base_algorithm, shared_strip_joints, packing_work_limit):
    """Resolve omitted native controls without changing the COrigami route."""
    if shared_strip_joints is None:
        shared_strip_joints = base_algorithm == 'native'
    if packing_work_limit is None:
        packing_work_limit = (DEFAULT_PACKING_WORK_LIMIT if base_algorithm == 'native'
                              else CORIGAMI_PACKING_WORK_LIMIT)
    if type(shared_strip_joints) is not bool:
        raise ValueError('shared_strip_joints must be a boolean')
    if type(packing_work_limit) is not int or packing_work_limit < 1:
        raise ValueError('packing_work_limit must be a positive integer')
    if shared_strip_joints and base_algorithm != 'native':
        raise ValueError('shared_strip_joints requires the native base algorithm')
    if packing_work_limit != CORIGAMI_PACKING_WORK_LIMIT and base_algorithm != 'native':
        raise ValueError('packing_work_limit requires the native base algorithm')
    return shared_strip_joints, packing_work_limit


def validate_fallback_grid(base_algorithm, grid, fallback_grid):
    """The one explicitly requested retry; absent means a fixed square."""
    if fallback_grid is not None and (base_algorithm != 'native' or
            type(grid) is not int or grid != 24 or
            type(fallback_grid) is not int or fallback_grid != 32):
        raise ValueError('fallback_grid requires the native base algorithm with explicit --grid 24 --fallback-grid 32')

"""Native packing with compatible source signing and verified exact/VLM shaping."""
from pathlib import Path


def _arguments(*, grid=None, grid_candidates=None, fallback_grid=None, grid_scale=5,
               base_algorithm='native', square_tips=False, edge_first_body=False, terminal_surplus=False, corigami_branch_order=False, folded_attachments=False, shared_strip_joints=None, packing_work_limit=None, movements=None, wall_seconds=60,
               shaper=None, target=None, max_steps=6, shaper_reference_image=None, tree_prompt=None, photo_guided=None, position_from_tree=False, photo_first_pose=False,
               detail_shaping=False, **unsupported):
    if photo_guided is None:
        photo_guided = shaper_reference_image is not None and (tree_prompt is not None or detail_shaping or photo_first_pose)
    if shaper is None:
        shaper = 'vlm' if photo_guided else 'exact'
    if base_algorithm not in ('native', 'corigami'):
        raise ValueError('base_algorithm must be native or corigami')
    if type(square_tips) is not bool:
        raise ValueError('square_tips must be a boolean')
    if square_tips and base_algorithm != 'native':
        raise ValueError('square_tips requires the native base algorithm')
    if type(edge_first_body) is not bool:
        raise ValueError('edge_first_body must be a boolean')
    if edge_first_body and base_algorithm != 'native':
        raise ValueError('edge_first_body requires the native base algorithm')
    if type(folded_attachments) is not bool:
        raise ValueError('folded_attachments must be a boolean')
    if folded_attachments and base_algorithm != 'native':
        raise ValueError('folded_attachments requires the native base algorithm')
    if type(corigami_branch_order) is not bool:
        raise ValueError('corigami_branch_order must be a boolean')
    if corigami_branch_order and base_algorithm != 'native':
        raise ValueError('corigami_branch_order requires the native base algorithm')
    from .native_defaults import resolve_native_options, validate_fallback_grid
    validate_fallback_grid(base_algorithm, grid, fallback_grid)
    shared_strip_joints, packing_work_limit = resolve_native_options(
        base_algorithm, shared_strip_joints, packing_work_limit)
    if folded_attachments and not shared_strip_joints:
        raise ValueError('folded_attachments requires shared_strip_joints')
    if folded_attachments:
        conflicting = [name for name, enabled in (('square_tips', square_tips),
            ('edge_first_body', edge_first_body), ('terminal_surplus', terminal_surplus),
            ('corigami_branch_order', corigami_branch_order)) if enabled]
        if conflicting:
            raise ValueError('folded_attachments does not support '+', '.join(conflicting))
    if type(terminal_surplus) is not bool:
        raise ValueError('terminal_surplus must be a boolean')
    if terminal_surplus and base_algorithm != 'native':
        raise ValueError('terminal_surplus requires the native base algorithm')
    if unsupported:
        raise ValueError('unsupported hybrid request option: '+next(iter(unsupported)))
    from .corigami_generator import validate_request
    arguments = dict(grid=grid, grid_candidates=grid_candidates, grid_scale=grid_scale,
                     movements=movements, wall_seconds=wall_seconds,
                     shaper=shaper, target=target, max_steps=max_steps, shaper_reference_image=shaper_reference_image,
                     tree_prompt=tree_prompt, photo_guided=photo_guided, position_from_tree=position_from_tree, photo_first_pose=photo_first_pose,
                     detail_shaping=detail_shaping)
    validate_request(**arguments)
    return dict(arguments, fallback_grid=fallback_grid, base_algorithm=base_algorithm, square_tips=square_tips,
                edge_first_body=edge_first_body, terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order, folded_attachments=folded_attachments, shared_strip_joints=shared_strip_joints, packing_work_limit=packing_work_limit)


def generate_native(tree_path=None, output=None, *, grid=None, grid_candidates=None,
                    fallback_grid=None, grid_scale=5, base_algorithm='native', square_tips=False, edge_first_body=False, terminal_surplus=False, corigami_branch_order=False, folded_attachments=False, shared_strip_joints=None, packing_work_limit=None, movements=None,
                    wall_seconds=60, shaper=None, target=None, max_steps=6, shaper_reference_image=None,
                    tree_prompt=None, photo_guided=None, position_from_tree=False, photo_first_pose=False,
                    detail_shaping=False, **unsupported):
    """Reserve fresh output and run the supported complete hybrid request.

    ``movements=[]`` requests every original semantic direction. Signed-base-only
    requests and custom movement lists are unsupported. ``grid_scale`` is grid
    units per semantic length unit; ``grid`` fixes the paper side unless the
    explicit ``fallback_grid=32`` permits one packing retry from ``grid=24``.
    """
    arguments = _arguments(grid=grid, grid_candidates=grid_candidates, fallback_grid=fallback_grid,
        grid_scale=grid_scale, base_algorithm=base_algorithm, square_tips=square_tips,
        edge_first_body=edge_first_body, terminal_surplus=terminal_surplus, corigami_branch_order=corigami_branch_order, folded_attachments=folded_attachments, shared_strip_joints=shared_strip_joints, packing_work_limit=packing_work_limit, movements=movements,
        wall_seconds=wall_seconds, shaper=shaper, target=target, max_steps=max_steps,
        shaper_reference_image=shaper_reference_image, tree_prompt=tree_prompt,
        photo_guided=photo_guided, position_from_tree=position_from_tree, photo_first_pose=photo_first_pose, detail_shaping=detail_shaping,
        **unsupported)
    if (tree_path is None) == (arguments['tree_prompt'] is None):
        raise ValueError('supply exactly one tree_path or tree_prompt')
    if output is None:
        raise ValueError('an output directory is required')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    from .corigami_generator import generate_corigami_reserved
    return generate_corigami_reserved(tree_path, output, **arguments)


def _generate_native_reserved(tree_path, output, **arguments):
    """Supervisor entry: the caller already reserved its fresh directory."""
    arguments = _arguments(**arguments)
    from .corigami_generator import generate_corigami_reserved
    return generate_corigami_reserved(tree_path, Path(output).resolve(), **arguments)

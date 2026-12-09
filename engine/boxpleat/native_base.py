"""Fresh native P57 packing handed to the project-owned signing engine."""
from .corigami_base import _build_signed_base
import sys
from .native_defaults import DEFAULT_PACKING_WORK_LIMIT


def build_signed_base(tree, square, scale, out, *, wall_seconds=60., deadline=None, python=None,
                      square_tips=False, edge_first_body=False, terminal_surplus=False, corigami_branch_order=False, folded_attachments=False, shared_strip_joints=True, packing_work_limit=DEFAULT_PACKING_WORK_LIMIT):
    if type(square_tips) is not bool:
        raise ValueError('square_tips must be a boolean')
    if type(edge_first_body) is not bool:
        raise ValueError('edge_first_body must be a boolean')
    if type(folded_attachments) is not bool:
        raise ValueError('folded_attachments must be a boolean')
    if type(corigami_branch_order) is not bool:
        raise ValueError('corigami_branch_order must be a boolean')
    if type(shared_strip_joints) is not bool:
        raise ValueError('shared_strip_joints must be a boolean')
    if folded_attachments and not shared_strip_joints:
        raise ValueError('folded_attachments requires shared_strip_joints')
    if folded_attachments and any((square_tips, edge_first_body, terminal_surplus, corigami_branch_order)):
        raise ValueError('folded_attachments does not support other experimental packing options')
    if type(packing_work_limit) is not int or packing_work_limit < 1:
        raise ValueError('packing_work_limit must be a positive integer')
    if type(terminal_surplus) is not bool:
        raise ValueError('terminal_surplus must be a boolean')
    return _build_signed_base(tree, square, scale, out, wall_seconds=wall_seconds,
        deadline=deadline, python=python, worker_module='boxpleat.corigami_base_worker',
        request_metadata={'backend': 'boxpleat.engine', 'packer': 'native_p57',
                          'native_tree': tree, 'validation_python': sys.executable,
                          'square_tips': square_tips, 'edge_first_body': edge_first_body,
                          'terminal_surplus': terminal_surplus, 'corigami_branch_order': corigami_branch_order,
                          'folded_attachments': folded_attachments,
                          'shared_strip_joints': shared_strip_joints, 'packing_work_limit': packing_work_limit})

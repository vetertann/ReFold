#!/usr/bin/env python3
"""Run the supported complete hybrid with a parent-enforced wall deadline."""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def worker(arguments):
    os.setsid()
    from boxpleat.native_generator import _generate_native_reserved
    report = _generate_native_reserved(**arguments)
    raise SystemExit(0 if report.get('accepted') is True else 1)


def _write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def main(argv=None):
    parser = argparse.ArgumentParser(allow_abbrev=False,
        description='Construct, shape and verify fresh complete paper from a semantic tree.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--tree', type=Path, help='saved semantic tree')
    source.add_argument('--prompt', help='generate the semantic tree from this text alone')
    parser.add_argument('--output', type=Path, required=True,
        help='fresh output directory; existing requests are never overwritten')
    parser.add_argument('--grid', type=int, required=True, help='explicit initial square side in grid units (fixed without --fallback-grid)')
    parser.add_argument('--fallback-grid', type=int, default=None,
        help='opt in to one native retry at 32 after packing fails at explicit --grid 24')
    parser.add_argument('--grid-scale', type=float, default=5,
        help='grid units per semantic length unit (default 5)')
    parser.add_argument('--base-algorithm', choices=('native', 'corigami'), default='native',
        help='native P57 packing and compatible source signing (default), or explicit COrigami-derived base; exact/VLM shaping')
    parser.add_argument('--square-tips', action='store_true',
        help='opt in to native compact square terminal placement')
    parser.add_argument('--edge-first-body', action='store_true',
        help='opt in to trying feasible native body strips nearest a sheet edge first')
    parser.add_argument('--corigami-branch-order', action='store_true',
        help='opt in to COrigami tree traversal for native connecting branch selection; P57 geometry is retained')
    parser.add_argument('--folded-attachments', action='store_true',
        help='opt in to native layered attachment construction with a signed-face joint proof')
    parser.add_argument('--terminal-surplus', action='store_true',
        help='opt in to native terminal return fronts that fold surplus boundary paper away')
    parser.add_argument('--shared-strip-joints', action=argparse.BooleanOptionalAction, default=None,
        help='validated native shared strips with measurable original chain joints (native default: on)')
    parser.add_argument('--packing-work-limit', type=int, default=None,
        help='native packing search work allowance (default 10000000)')
    parser.add_argument('--shaper', choices=('exact', 'vlm'),
        help='exact regression baseline or opt-in VLM tool selection')
    parser.add_argument('--target', help='natural language shape target for VLM; defaults to the original tree goals')
    parser.add_argument('--shaper-reference-image', type=Path,
        help='optional external PNG/JPEG/WebP visual target for VLM shaping; original tree still governs all branches')
    parser.add_argument('--photo-guided', action='store_true', default=None,
        help='use the photograph to describe and judge the pose (automatic with --prompt and a photo)')
    parser.add_argument('--position-from-tree', action='store_true',
        help='start VLM photo posing and shaping from the verified exact original tree pose')
    parser.add_argument('--photo-first-pose', action='store_true',
        help='select every branch heading and global body posture from the photo before first positioning')
    parser.add_argument('--detail-shaping', action='store_true',
        help='after posing, use the reference photo to refine individual parts with the accepted pose fixed')
    parser.add_argument('--max-steps', type=int, default=6, help='maximum VLM shaping decisions (default 6)')
    parser.add_argument('--shape', action='store_true', required=True,
        help='request every original semantic branch direction')
    parser.add_argument('--wall-seconds', type=float, default=60,
        help='one allowance for construction, admission, shaping and verified export')
    args = parser.parse_args(argv)
    arguments = dict(tree_path=args.tree, tree_prompt=args.prompt, photo_guided=args.photo_guided, position_from_tree=args.position_from_tree, photo_first_pose=args.photo_first_pose, output=args.output.resolve(), grid=args.grid, fallback_grid=args.fallback_grid,
        detail_shaping=args.detail_shaping,
        grid_scale=args.grid_scale, base_algorithm=args.base_algorithm, square_tips=args.square_tips,
        edge_first_body=args.edge_first_body, terminal_surplus=args.terminal_surplus, corigami_branch_order=args.corigami_branch_order, folded_attachments=args.folded_attachments,
        shared_strip_joints=args.shared_strip_joints, packing_work_limit=args.packing_work_limit,
        movements=[], wall_seconds=args.wall_seconds, shaper=args.shaper,
        target=args.target, max_steps=args.max_steps, shaper_reference_image=args.shaper_reference_image)
    from boxpleat.native_generator import _arguments
    try:
        arguments.update(_arguments(**{key: value for key, value in arguments.items()
                                      if key not in ('tree_path', 'output')}))
        if args.tree is not None and not args.tree.is_file():
            raise ValueError('--tree must name an existing file')
        arguments['output'].mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    started = time.monotonic()
    process = multiprocessing.get_context('fork').Process(target=worker, args=(arguments,))
    process.start()
    process.join(max(0, args.wall_seconds-(time.monotonic()-started)))
    timed_out = process.is_alive()
    if timed_out:
        # The group owns any upstream construction subprocess, too.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            process.terminate()
        process.join(1)
        if process.is_alive():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                process.kill()
            process.join(1)

    output = arguments['output']
    path = output/'report.json'
    request_metadata = dict(requested_square_grid=args.grid, square_grid=args.grid,
        fallback_grid=args.fallback_grid, packing_attempts=[])
    try:
        saved_request = json.loads((output/'request.json').read_text())
        request_metadata.update({key: saved_request[key] for key in request_metadata if key in saved_request})
    except (OSError, ValueError, TypeError):
        pass
    if timed_out:
        report = dict(schema='p57.hybrid_supervisor.v1', accepted=False,
            status='RESOURCE_UNKNOWN', stage='parent_wall_deadline',
            reason='parent enforced the whole-request wall deadline',
            elapsed_seconds=time.monotonic()-started, wall_seconds=args.wall_seconds,
            child_exitcode=process.exitcode, physical_validity='UNVERIFIED',
            completed_stage_artifacts_retained=True, completed_report_present=path.exists(),
            **request_metadata)
        if path.exists():
            # The child is stopped. Retain any completed or partial inner
            # evidence while report.json becomes the authoritative outcome.
            path.rename(output/'worker_report.json')
            report['worker_report'] = 'worker_report.json'
        temporary = output/'supervisor_report.tmp'
        _write(temporary, report)
        temporary.replace(path)
    elif path.is_file():
        try:
            report = json.loads(path.read_text())
            if not isinstance(report, dict) or type(report.get('accepted')) is not bool:
                raise ValueError('invalid worker report')
        except (OSError, ValueError):
            report = dict(accepted=False, status='WORKER_FAILED', reason='worker report is unreadable',
                **request_metadata)
            path.rename(output/'worker_report.json')
            report['worker_report'] = 'worker_report.json'
            temporary = output/'supervisor_report.tmp'
            _write(temporary, report)
            temporary.replace(path)
        # A previously written success cannot override a crashed worker.
        if process.exitcode != 0 and report.get('accepted') is True:
            report = dict(accepted=False, status='WORKER_FAILED',
                reason='worker exited unsuccessfully after writing a report', child_exitcode=process.exitcode,
                **request_metadata)
            path.rename(output/'worker_report.json')
            report['worker_report'] = 'worker_report.json'
            temporary = output/'supervisor_report.tmp'
            _write(temporary, report)
            temporary.replace(path)
    else:
        report = dict(accepted=False, status='WORKER_FAILED',
            reason='worker exited without a completed report', child_exitcode=process.exitcode,
            **request_metadata)
        _write(path, report)
    print(json.dumps(report, sort_keys=True))
    return 0 if report.get('accepted') is True and process.exitcode == 0 and not timed_out else 1


if __name__ == '__main__':
    raise SystemExit(main())

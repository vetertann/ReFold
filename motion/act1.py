"""COrigami's Act I fold motion for a demo: flat square -> folded base, solved offline.

    python motion/act1.py demo/gecko --layers out/studio/gecko/data.json

Runs the bundled COrigami Act I solver (engine/vendor/origami-design/scripts/optimize_act1_lm.py,
Apache-2.0) unmodified on a run's signed crease pattern (<run>/base/base.fold). With --layers,
Relate's solved layer order is its per-face layer ranks; without, the solver estimates them itself,
as it does when no exact order is at hand (a live run starts this before Relate has solved the order).
The strategies given (default: all five) are tried and the solver's own ranking picks one, as its
command line does; its 15 degree end-error gate is recorded, not enforced. The keyframes are written
in COrigami's own schedule encoding (act1Bounds, act1DeltaQ) to <run>/motion/act1.json (or --out),
which the studio page plays between the flat sheet and the folded base.

Set REFOLD_CORIGAMI_ROOT to use an external checkout instead. This needs NumPy and SciPy in the
executing Python environment. The frames are the page's illustration of the fold; they are not
computed by Relate.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
VENDOR = None
act1 = None
np = None


def load_solver():
    """Load the bundled or configured solver only when a motion is requested."""
    global VENDOR, act1, np
    configured = os.environ.get("REFOLD_CORIGAMI_ROOT")
    VENDOR = Path(configured).expanduser().resolve() if configured else HERE / "engine" / "vendor" / "origami-design"
    if not (VENDOR / "scripts" / "optimize_act1_lm.py").is_file():
        raise SystemExit("The bundled COrigami solver is missing; restore engine/vendor/origami-design "
                         "or set REFOLD_CORIGAMI_ROOT to a checkout containing scripts/optimize_act1_lm.py. "
                         "The studio can use its fallback animation.")
    sys.path.insert(0, str(VENDOR / "scripts"))
    try:
        import numpy as np
        import optimize_act1_lm
    except ImportError as error:
        raise SystemExit(f"COrigami motion dependencies are missing ({error}); install NumPy, SciPy and "
                         "the solver's dependencies in the Python running motion/act1.py.") from error
    act1 = optimize_act1_lm

STRATEGIES = ("rev_unif", "rev_mf", "rev_nest", "fwd_unif", "fwd_nest")
GATE_DEG = 15.0   # the solver's default --max-end-err-deg


def solver_input(base, ranks):
    """The solver's input dictionary, as its load_fold_input builds it, from our signed CP."""
    flat = np.asarray([v[:2] for v in base["vertices_coords"]], dtype=np.float64)
    edges = [tuple(map(int, e)) for e in base["edges_vertices"]]
    faces = [list(map(int, f)) for f in base["faces_vertices"]]
    angles = [float(a) for a in base["edges_foldAngle"]]
    pos_base = act1.fold_base_by_bfs(flat, edges, faces, angles, 0)
    if ranks is None:   # the solver's own estimate (extract_base_only)
        good = None
        return {"slug": "run", "gridSize": int(base.get("grid_size", 40)), "rootFace": 0, "baseCompleteT": 0.37,
                "includesBaseFrame": False, "nV": len(flat), "flat": flat.reshape(-1).tolist(), "edges": edges,
                "faces": faces, "baseFoldAngles": angles, "faceLayerRanks": None,
                "posBase": pos_base.reshape(-1).tolist()}, good
    # orient Relate's order bottom-to-top with the solver's own polarity check
    good, bad = act1.check_face_order_polarity(flat, pos_base, edges, faces, angles, ranks)
    if bad > good:
        ranks = [max(ranks) - r for r in ranks]
        good, bad = act1.check_face_order_polarity(flat, pos_base, edges, faces, angles, ranks)
    if bad:
        raise SystemExit(f"Relate's layer order disagrees with the base on {bad} creases")
    return {"slug": "demo", "gridSize": int(base.get("grid_size", 40)), "rootFace": 0, "baseCompleteT": 0.37,
            "includesBaseFrame": False, "nV": len(flat), "flat": flat.reshape(-1).tolist(), "edges": edges,
            "faces": faces, "baseFoldAngles": angles, "faceLayerRanks": ranks,
            "posBase": pos_base.reshape(-1).tolist()}, good


def stretch(frames, flat, edges):
    """Independent readback: each edge's length change from the flat sheet, per frame."""
    e = np.asarray(edges)
    rest = np.linalg.norm(flat[e[:, 0]] - flat[e[:, 1]], axis=1)
    rows = [np.abs(np.linalg.norm(f[e[:, 0]] - f[e[:, 1]], axis=1) / rest - 1) for f in frames]
    return max(float(r.max()) for r in rows), max(float(r.mean()) for r in rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("demo", type=Path, help="demo or run folder with base/base.fold")
    ap.add_argument("--layers", type=Path,
                    help="a studio build's data.json for this demo: Relate's solved face_layers "
                         "(default: the solver estimates the layer ranks itself)")
    ap.add_argument("--strategies", default=",".join(STRATEGIES), help="comma-separated (default: all five)")
    ap.add_argument("--out", type=Path, help="output file (default: <demo>/motion/act1.json)")
    args = ap.parse_args(argv)
    strategies = [s for s in args.strategies.split(",") if s]
    if not strategies or set(strategies) - set(STRATEGIES):
        raise SystemExit(f"strategies must come from {', '.join(STRATEGIES)}")
    load_solver()
    fold_path = args.demo / "base" / "base.fold"
    base = json.loads(fold_path.read_text())
    ranks = None
    if args.layers:
        layers = json.loads(args.layers.read_text())["face_layers"]
        ranks = [int(layers[str(i)]) for i in range(len(base["faces_vertices"]))]
    inp, agreeing = solver_input(base, ranks)

    sd = act1.extract_base_only(inp)
    best, candidates = None, {}
    for strategy in strategies:   # the solver's own loop (optimize_act1_lm.main), default settings
        frames, info = act1.solve_act1_lm(sd, strategy=strategy, grounding="pca", verbose=False)
        frames, info["pruned_detours"] = act1.prune_backtracks(frames, ratio_thresh=0.45)
        area, warp, p95 = act1.post_strain_stats(frames, sd)
        score = act1.rank_candidate_score(area, warp, float(info.get("end_err_deg", 0.0)))
        candidates[strategy] = {"max_area_dev_pct": round(area, 3), "max_warp_pct": round(warp, 3),
                                "end_err_deg": round(float(info.get("end_err_deg", 0.0)), 3), "rank": round(score, 3)}
        print(f"{strategy:9s} {candidates[strategy]}", flush=True)
        if best is None or score < best[0]:
            best = (score, strategy, frames, info)
    _, strategy, frames, info = best

    flat3 = np.c_[np.asarray(inp["flat"]).reshape(-1, 2), np.zeros(inp["nV"])]
    pos_base = np.asarray(inp["posBase"]).reshape(-1, 3)
    if np.abs(frames[0] - flat3).max() > 1e-6 or np.abs(frames[-1] - pos_base).max() > 1e-6:
        raise SystemExit("the solver's end frames are not the flat sheet and the folded base")
    worst, worst_mean = stretch(frames, flat3, inp["edges"])
    bounds, delta_q = act1.quantize_act1_delta_q(frames, includes_base_frame=False)
    commit_path = VENDOR / "UPSTREAM_COMMIT"
    commit = commit_path.read_text().strip() if commit_path.is_file() else None
    if commit is None and (VENDOR / ".git").exists():
        commit = subprocess.run(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    end_err = float(info.get("end_err_deg", 0.0))
    out = {
        "what": "COrigami's Act I fold motion (flat square to folded base), solved offline. The page's "
                "illustration, not computed by Relate.",
        "solver": {"source": "google-deepmind/origami-design", "commit": commit, "script": "scripts/optimize_act1_lm.py",
                   "license": "Apache-2.0", "strategies_tried": strategies, "chosen_by": "the solver's own rank_candidate_score"},
        "inputs": {"base.fold": hashlib.sha256(fold_path.read_bytes()).hexdigest(),
                   "layer_order": "the solver's own estimate" if ranks is None else
                                  "Relate's solved face_layers, oriented by the solver's polarity check "
                                  f"({agreeing} creases agree, none disagree)"},
        "strategy": strategy, "candidates": candidates,
        "end_err_deg": round(end_err, 3), "gate_deg": GATE_DEG, "within_gate": end_err <= GATE_DEG,
        "note": None if end_err <= GATE_DEG else
                f"The solve stopped {end_err:.1f} degrees short of the flat-folded base, outside the solver's "
                f"{GATE_DEG:.0f} degree gate; its last frames are pulled onto the base.",
        "readback": {"frames": len(frames), "max_edge_stretch_pct": round(100 * worst, 2),
                     "worst_frame_mean_stretch_pct": round(100 * worst_mean, 3)},
        "rootFace": 0, "includesBaseFrame": False, "nV": inp["nV"], "act1Bounds": bounds, "act1DeltaQ": delta_q,
    }
    target = args.out or args.demo / "motion" / "act1.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, separators=(",", ":")) + "\n")
    tmp.replace(target)
    print(f"{target}: {strategy}, {len(frames)} frames, end error {end_err:.2f} deg, "
          f"max edge stretch {100 * worst:.1f}%, {target.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()

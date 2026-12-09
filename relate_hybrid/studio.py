"""ReFold studio: one animated page for the whole pipeline, from a prompt to the shaped paper.

Every shape the page animates after the crease pattern comes from the Relate graph (faces, hinge
tree, layer order, pieces and the folds Relate recorded). The tree, packing and crease pattern are
the hybrid's inputs, and the VLM shaping at the end is recorded from the hybrid run; the page
labels each of them.

The page's data is built in parts, one per stage, so the live server can send each stage as soon
as it is done. A saved demo is all parts at once.

    python -m relate_hybrid.studio --open            # write the page with every bundled demo
"""

import base64
import hashlib
import json
from fractions import Fraction
from pathlib import Path

from . import layers, pose, solver
from . import queries as Q
from .ingest import binding_from_material, load

TEMPLATE = Path(__file__).with_name("studio_template.html")
DEMOS = Path(__file__).resolve().parents[1] / "demo"
LIFT = 0.003  # display only: height per layer, so stacked faces do not flicker

# The hinge tree Relate folds along: each face's parent and the crease between them.
HINGE_TREE = """
MATCH (root:Face {id:0}), (f:Face)
MATCH p = shortestPath((root)-[:HINGE*0..]-(f))
WITH f, length(p) AS depth, CASE WHEN length(p) = 0 THEN null ELSE nodes(p)[length(p) - 1] END AS up,
     CASE WHEN length(p) = 0 THEN null ELSE relationships(p)[length(p) - 1] END AS h
OPTIONAL MATCH (a:Vertex)-[c:CREASE]->(b:Vertex) WHERE h IS NOT NULL AND c.id = h.crease
RETURN f.id AS id, depth, up.id AS parent, c.assignment AS m, [a.x, a.y, b.x, b.y] AS line,
       f.corners AS corners, f.layer AS layer ORDER BY id
"""

QUERIES = {"HINGE_TREE": HINGE_TREE, "FOLD_BASE": Q.FOLD_BASE, "CLOSURE": Q.CLOSURE,
           "VERTEX_RULES": Q.VERTEX_RULES, "OVERLAPS": layers.OVERLAPS, "FIXED_ORDERS": layers.FIXED_ORDERS,
           "TACO_TORTILLA": layers.TACO_TORTILLA, "TACO_TACO": layers.TACO_TACO,
           "CONSTRAINT_PASS": solver.CONSTRAINT_PASS, "TURN": pose.TURN, "SPLIT": pose.SPLIT,
           "ROTATE": pose.ROTATE, "SEAMS": pose.SEAMS}


def _r(v, n=4):
    return [round(x, n) for x in v]


def _inside(p, poly, tol=1e-7):
    n, s = len(poly), set()
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        c = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if abs(c) > tol:
            s.add(c > 0)
    return len(s) <= 1


def _fit(src, dst):
    """Least-squares rigid map src -> dst (3D rotation and translation), as rows [a, b, c, t].

    Horn's quaternion method: the best rotation is the top eigenvector of a 4 x 4 matrix, found here
    by power iteration. Rigid, so the shaped paper is never sheared, and it holds for flat paper too.
    """
    n = len(src)
    cs = [sum(p[k] for p in src) / n for k in range(3)]
    cd = [sum(q[k] for q in dst) / n for k in range(3)]
    S = [[sum((p[i] - cs[i]) * (q[j] - cd[j]) for p, q in zip(src, dst)) for j in range(3)] for i in range(3)]
    (xx, xy, xz), (yx, yy, yz), (zx, zy, zz) = S
    N = [[xx + yy + zz, yz - zy, zx - xz, xy - yx],
         [yz - zy, xx - yy - zz, xy + yx, zx + xz],
         [zx - xz, xy + yx, -xx + yy - zz, yz + zy],
         [xy - yx, zx + xz, yz + zy, -xx - yy + zz]]
    shift = sum(abs(v) for row in N for v in row) + 1.0      # makes the top eigenvalue the largest in size
    q = [1.0, 0.0, 0.0, 0.0]
    for _ in range(500):
        q2 = [sum(N[i][j] * q[j] for j in range(4)) + shift * q[i] for i in range(4)]
        norm = sum(v * v for v in q2) ** 0.5
        q2 = [v / norm for v in q2]
        if sum((a - b) ** 2 for a, b in zip(q, q2)) < 1e-24:
            q = q2
            break
        q = q2
    w, x, y, z = q
    R = [[w*w + x*x - y*y - z*z, 2 * (x*y - w*z), 2 * (x*z + w*y)],
         [2 * (x*y + w*z), w*w - x*x + y*y - z*z, 2 * (y*z - w*x)],
         [2 * (x*z - w*y), 2 * (y*z + w*x), w*w - x*x - y*y + z*z]]
    return [R[k] + [cd[k] - sum(R[k][j] * cs[j] for j in range(3))] for k in range(3)]


def _apply(M, p):
    return [M[k][0] * p[0] + M[k][1] * p[1] + M[k][2] * p[2] + M[k][3] for k in range(3)]


def _dist(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def shaping_in_relate_frame(pieces, shaping, keep=0.6, rounds=3):
    """Place the hybrid's shaped paper in Relate's frame, and find where each of its points sits in Relate's pose.

    A point's place on the square locates the Relate piece holding it; that piece's rigid map gives its
    position in Relate's posed paper (the start of the shaping morph). The hybrid's frame is aligned to
    Relate's by a rigid least-squares fit, trimmed to the points both poses agree on best, so branches the two
    poses fold differently do not pull the alignment.
    """
    start, corners = [], {}
    for uv in shaping["paper"]:
        hit = next((p for p in pieces if _inside(uv, p["paper"])), None)
        if hit is None:
            start.append(None)
            continue
        # Paper -> this piece's 3D: three of the piece's corners give an affine map on the plane. A
        # piece's corners can be collinear in runs, so take the widest triangle they make.
        key = id(hit)
        if key not in corners:
            P = hit["paper"]
            corners[key] = max(((0, j, k) for j in range(1, len(P)) for k in range(j + 1, len(P))),
                               key=lambda t: abs((P[t[1]][0] - P[0][0]) * (P[t[2]][1] - P[0][1])
                                                 - (P[t[2]][0] - P[0][0]) * (P[t[1]][1] - P[0][1])))
        i0, i1, i2 = corners[key]
        (u0, v0), (u1, v1), (u2, v2) = hit["paper"][i0], hit["paper"][i1], hit["paper"][i2]
        x0, x1, x2 = hit["xyz"][i0], hit["xyz"][i1], hit["xyz"][i2]
        det = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
        a = ((uv[0] - u0) * (v2 - v0) - (u2 - u0) * (uv[1] - v0)) / det
        b = ((u1 - u0) * (uv[1] - v0) - (uv[0] - u0) * (v1 - v0)) / det
        start.append([x0[k] + a * (x1[k] - x0[k]) + b * (x2[k] - x0[k]) for k in range(3)])
    pairs = [(shaping["xyz"][i], s) for i, s in enumerate(start) if s is not None]
    if shaping.get("preserve_photo_frame"):
        # Photo-first export already contains the chosen whole-body attitude in
        # z-up world coordinates. Fitting that endpoint to Relate's tree pose
        # would erase the very posture the photo pass selected. The camera may
        # recenter it; the paper itself keeps its emitted coordinates.
        end = [list(p) for p in shaping["xyz"]]
        return [s if s is not None else e for s, e in zip(start, end)], end, {
            "mode": "emitted_photo_world_frame", "placed": len(pairs),
            "unplaced": sum(s is None for s in start), "endpoint_rotation_fitted": False}
    used = pairs
    M = _fit([p for p, _ in used], [q for _, q in used])
    for _ in range(rounds):
        ranked = sorted(pairs, key=lambda pq: _dist(_apply(M, pq[0]), pq[1]))
        used = ranked[:max(12, int(len(ranked) * keep))]
        M = _fit([p for p, _ in used], [q for _, q in used])
    end = [_apply(M, p) for p in shaping["xyz"]]
    resid = max(_dist(_apply(M, p), q) for p, q in used)
    unplaced = sum(s is None for s in start)
    start = [s if s is not None else e for s, e in zip(start, end)]
    return start, end, {"fit_vertices": len(used), "placed": len(pairs), "max_fit_residual": resid,
                        "unplaced": unplaced}


SQUARE_SYMMETRIES = [lambda x, y: (x, y), lambda x, y: (1 - x, y), lambda x, y: (x, 1 - y),
                     lambda x, y: (1 - x, 1 - y), lambda x, y: (y, x), lambda x, y: (1 - y, x),
                     lambda x, y: (y, 1 - x), lambda x, y: (1 - y, 1 - x)]


def _older_shaped_paper(s, base, n):
    """Paper positions and owners from an older shaped FOLD (crease-pattern frame, bp regions).

    That format keeps the flat sheet in its first frame on the unit square, possibly turned or
    mirrored against the signed base. The one symmetry of the square that puts every base vertex
    onto the shaped sheet is used, so the paper lines up with Relate's; if none does, it fails.
    """
    flat = s["file_frames"][0]["vertices_coords"]
    want = {(round(float(x), 6), round(float(y), 6)) for x, y in base["vertices_coords"]}
    for sym in SQUARE_SYMMETRIES:
        moved = [sym(float(x), float(y)) for x, y in flat]
        if want <= {(round(x, 6), round(y, 6)) for x, y in moved}:
            break
    else:
        raise ValueError("the shaped paper does not line up with the signed base under any symmetry of the square")
    regions = s["file_bp:regions"]
    if any(len(r["sticks"]) != 1 for r in regions):
        raise ValueError("a shaped region has no single owning branch")
    return ([[round(x * n, 6), round(y * n, 6)] for x, y in moved],
            [regions[i]["sticks"][0] for i in s["faces_bp:region"]])


def reduce_shaping(run_dir):
    """The hybrid's retained VLM paper; run/target acceptance is reported separately."""
    run = Path(run_dir)
    src, trace = run / "vlm" / "shaped.fold", run / "vlm" / "trace.json"
    s, t = load(src), load(trace)
    worker = load(run / "vlm" / "report.json") if (run / "vlm" / "report.json").exists() else {}
    pose_state_path = run / "vlm" / "original_branch_pose_state.json"
    pose_state = load(pose_state_path) if pose_state_path.exists() else {}
    preserve_photo_frame = worker.get("photo_first_pose") is True or bool(pose_state.get("photo_world_orientation"))
    # The emitted FOLD uses the camera frame (X lateral, Y up, Z anterior).
    # Parts use Relate's z-up convention; the viewer's up() reverses this map.
    xyz = [[v[0], -v[2], v[1]] if preserve_photo_frame else v for v in s["vertices_coords"]]
    n = float(load(run / "request.json")["square_grid"])
    if "material_vertices_coords_exact" in s:
        paper = [[round(float(Fraction(a)), 6), round(float(Fraction(b)), 6)]
                 for a, b in s["material_vertices_coords_exact"]]
        owner = s["faces_owner"]
    else:
        paper, owner = _older_shaped_paper(s, load(run / "pose" / "signed_base.fold"), n)
    return {"what": "The hybrid's retained VLM paper, reduced for display. Acceptance is separate from retention.",
            "source": str(src),
            "preserve_photo_frame": preserve_photo_frame,
            "photo_world_orientation": pose_state.get("photo_world_orientation"),
            "initial_pose_source": worker.get("initial_pose_source"),
            "source_sha256": {"shaped.fold": hashlib.sha256(src.read_bytes()).hexdigest(),
                              "trace.json": hashlib.sha256(trace.read_bytes()).hexdigest()},
            "paper": paper,
            "xyz": [[round(c * n, 6) for c in v] for v in xyz],
            "faces": s["faces_vertices"], "owner": owner,
            "added_shaping_creases": (sum(1 for e in s["edges_lineage"] if e.get("added_shaping_crease"))
                                      if "edges_lineage" in s else sum(map(bool, s.get("edges_bp:shaping", [])))),
            "steps": [{k: st.get(k) for k in ("phase", "tool", "arguments", "pose_score", "disposition", "reason")}
                      for st in t if st.get("stage") == "model"]}


# ---------------------------------------------------------------- parts, one per stage

def part_prompt(run_dir, tree_generation=None):
    gen_dir = Path(tree_generation) if tree_generation else Path(run_dir) / "tree-generation"
    if not (gen_dir / "generation.json").exists():
        return {}
    gj = load(gen_dir / "generation.json")
    text = load(gen_dir / "input.json").get("prompt") if (gen_dir / "input.json").exists() else None
    return {"prompt": {"text": text, "model": gj.get("model")},
            "generation": {"model": gj.get("model"), "seconds": gj.get("elapsed_seconds"),
                           "tokens": (gj.get("usage") or {}).get("total_tokens")}}


def part_tree(run_dir):
    tree = load(Path(run_dir) / "tree.json")
    return {**part_square(run_dir), "tree": {"root": tree["root"],
                     "branches": [{k: c.get(k, 0) for k in ("name", "start", "end", "length", "azimuth_angle",
                                                             "elevation_angle")} for c in tree["children"]]}}


def part_square(run_dir, request=None):
    """Current paper size and durable retry history, independent of tree arrival."""
    path = Path(run_dir) / "request.json"
    if request is None:
        request = load(path) if path.exists() else {}
    if "square_grid" not in request:
        return {}
    return {"grid": request["square_grid"], "square_grid": request["square_grid"],
            "requested_square_grid": request.get("requested_square_grid", request["square_grid"]),
            "packing_attempts": request.get("packing_attempts", [])}


def binding_of(run_dir):
    run = Path(run_dir)
    if (run / "material-binding.json").exists():
        return load(run / "material-binding.json")
    return binding_from_material(load(run / "material.json"), load(run / "tree.json"))


def part_packing(run_dir):
    """P57's packing, and the frame Relate will start its pose in (the anchor branch along +x)."""
    run = Path(run_dir)
    packing = load(run / "base" / "native_packing.json")
    binding = binding_of(run)
    b = binding["branches"][binding["anchor"]]
    o = [x if b["tip"] > b["root"] else -x for x in b["axis"]]
    return {**part_square(run), "lift": LIFT,
            "anchor": binding["anchor"], "frame": [o[0], o[1], -o[1], o[0]],
            # where the anchor's root joint lands on the posed x axis (the anchor runs along +x from it)
            "root_x": b["root"] if b["tip"] > b["root"] else -b["root"],
            "packing": [{"branch": a["branch"], "kind": a["kind"], "rects": a["owned_rectangles"],
                         "roots": [[float(s["p1"][0]), float(s["p1"][1]), float(s["p2"][0]), float(s["p2"][1])]
                                   for s in a.get("root_sides", [])]} for a in packing["allocations"]],
            "packing_method": packing.get("method")}


def _report(report, *keys):
    return {"report": {k: report[k] for k in keys if k in report}}


def part(stage, g, report):
    """The page's data for one finished Relate stage."""
    out = {"timing": {q["query"]: q["ms"] for q in g.log}}
    if stage == "creases":
        verts = {r["id"]: [r["x"], r["y"]] for r in g.run("MATCH (v:Vertex) RETURN v.id AS id, v.x AS x, v.y AS y")}
        creases = g.run("""MATCH (a:Vertex)-[c:CREASE]->(b:Vertex) WHERE c.assignment IN ['M','V']
                           RETURN a.id AS a, b.id AS b, c.assignment AS m""")
        out.update({"vertices": {str(k): v for k, v in verts.items()},
                    "creases": [[c["a"], c["b"], c["m"]] for c in creases], "queries": QUERIES,
                    **_report(report, "graph_loaded", "load_seconds", "tree_name")})
    elif stage == "fold":
        faces = g.run(HINGE_TREE)
        owner = {r["id"]: r["b"] for r in g.run("""
            MATCH (f:Face) OPTIONAL MATCH (p:Piece)-[:CUT_FROM]->(f) WHERE NOT (p)-[:SPLIT_FROM]->()
            OPTIONAL MATCH (p)-[:OWNED_BY]->(b:Branch)
            WITH f, b.name AS b, sum(p.area) AS a ORDER BY a DESC RETURN f.id AS id, collect(b)[0] AS b""")}
        out["faces"] = [{"id": f["id"], "depth": f["depth"], "parent": f["parent"], "m": f["m"],
                         "line": f["line"] if f["parent"] is not None else None, "corners": f["corners"],
                         "layer": None, "owner": owner.get(f["id"])} for f in faces]
        out.update(_report(report, "fold", "checks"))
    elif stage == "layers":
        out.update(_report(report, "derived"))
    elif stage == "order":
        out["face_layers"] = {str(r["id"]): r["layer"] for r in g.run("MATCH (f:Face) RETURN f.id AS id, f.layer AS layer")}
        out.update(_report(report, "solver", "checks", "order_found"))
    elif stage == "pose":
        pieces = g.run(pose.PIECES_3D)
        for p in pieces:  # Relate's posed piece, exactly (the page orders coincident layers by depth, not by lifting them)
            R, t = p["R"], p["t"]
            p["xyz"] = [[R[0] * x + R[1] * y + t[0], R[3] * x + R[4] * y + t[1], R[6] * x + R[7] * y + t[2]]
                        for x, y in p["base"]]
        folds = g.run("""MATCH (f:Fold) RETURN f.k AS k, f.branch AS b, f.how AS how, f.turn_degrees AS turn,
                                f.axis AS axis, f.axis_point AS apt, f.pieces_split AS split, f.pieces_turned AS turned
                         ORDER BY k""")
        out["pieces"] = [{"b": p["b"], "f": p["face"], "base": [_r(v, 5) for v in p["base"]],
                          "paper": [_r(v, 5) for v in p["paper"]], "folds": p["folds"],
                          "xyz": [_r(v, 5) for v in p["xyz"]]} for p in pieces]
        out["folds"] = [{"k": f["k"], "b": f["b"], "how": f["how"], "turn": f["turn"], "split": f["split"],
                         "turned": f["turned"], "axis": _r(f["axis"], 9), "apt": _r(f["apt"], 9)} for f in folds]
        # Refused transactions leave no Fold node. Carry their report evidence
        # separately so the replay never animates a rolled-back candidate.
        refusals = {}
        attempts = report.get("folds")
        if isinstance(attempts, list):
            for row in attempts:
                if row.get("accepted") is not False:
                    continue
                branch = row.get("branch")
                previous = refusals.get(branch, {})
                refusals[branch] = {key: row.get(key) for key in (
                    "branch", "refusal", "rolled_back", "seams", "turned")}
                refusals[branch]["fold_attempts"] = previous.get("fold_attempts", 0) + 1
            out["pose_attempts"] = report.get("pose_attempts") or {
                "accepted_folds": len(folds),
                "refused_fold_attempts": sum(row.get("accepted") is False for row in attempts),
                "total_fold_attempts": len(attempts)}
        out["pose_refusals"] = list(refusals.values())
        out.update(_report(report, "checks", "pose_seconds", "graph"))
    elif stage == "reference":
        comparison = report.get("p57")
        # The filesystem location is for the loader. The page only needs the results.
        out["p57"] = ({k: v for k, v in comparison.items() if k != "reference"}
                      if comparison is not None else None)
    return out


def part_shaping(shaping, pieces):
    start, end, fit = shaping_in_relate_frame(pieces, shaping)
    return {"shaping": {"paper": shaping["paper"], "start": [_r(v, 5) for v in start],
                        "end": [_r(v, 5) for v in end], "faces": shaping["faces"], "owner": shaping["owner"],
                        "steps": shaping["steps"], "added_creases": shaping["added_shaping_creases"], "fit": fit,
                        "initial_pose_source": shaping.get("initial_pose_source"),
                        "photo_world_orientation": shaping.get("photo_world_orientation")}}


def part_outcome(report, worker=None, *, photo=False, retained=False):
    """Keep geometry evidence, completion and the model's photo judgment distinct."""
    worker = worker or {}
    result = {key: report.get(key) for key in (
        "accepted", "run_completed", "geometric_pose_accepted", "target_accepted", "status", "stage", "reason")}
    result.update(photo=bool(photo), retained_candidate=bool(retained),
                  geometry_verified=report.get("verification", {}).get("valid") is True,
                  worker_status=worker.get("status"), pose_finished=worker.get("pose_finished"),
                  initial_pose_source=worker.get("initial_pose_source"),
                  model_assessed_visual_outcome=worker.get("model_assessed_visual_outcome",
                                                          report.get("model_assessed_visual_outcome")),
                  unresolved_issues=worker.get("stop_judgment", {}).get("unresolved_issues", []))
    return {"outcome": result}


def part_photo(path):
    path = Path(path)
    kind = "png" if path.suffix.lower() == ".png" else "webp" if path.suffix.lower() == ".webp" else "jpeg"
    return {"photo": f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode()}


def part_motion(run_dir):
    """COrigami's Act I fold motion, solved offline for this demo (motion/act1.py), if present."""
    path = Path(run_dir) / "motion" / "act1.json"
    if not path.exists():
        return {}
    m = load(path)
    return {"act1": {k: m[k] for k in ("nV", "act1Bounds", "act1DeltaQ", "includesBaseFrame", "strategy",
                                        "end_err_deg", "within_gate", "readback")} | {"commit": m["solver"]["commit"]}}


def merge(a, b):
    """Merge a part into the page data: dictionaries merge, everything else is replaced."""
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def collect(g, report, run_dir, tree_generation=None):
    """All parts of a finished run: what a saved demo carries."""
    run_dir = Path(run_dir)
    ref = Path(report["p57"]["reference"]) if report.get("p57") else None
    out = {}
    for p in (part_prompt(run_dir, tree_generation), part_tree(run_dir), part_packing(run_dir)):
        merge(out, p)
    for stage in ("creases", "fold", "layers", "order", "pose", "reference"):
        merge(out, part(stage, g, report))
    shaping = (load(ref / "shaping.json") if ref and (ref / "shaping.json").exists()
               else reduce_shaping(run_dir) if (run_dir / "vlm" / "shaped.fold").exists() else None)
    if shaping:
        merge(out, part_shaping(shaping, out["pieces"]))
    merge(out, part_motion(run_dir))
    photo = ref / "photo.jpg" if ref else None
    if photo and photo.exists():
        merge(out, part_photo(photo))
    return out


def page(demos, live=False):
    """The studio page carrying the given demos (name -> data); live=True when a server can fold new prompts."""
    data = json.dumps({"demos": demos, "live": live}, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text().replace("/*DATA*/null", data)


def demo_dirs():
    return sorted(p for p in DEMOS.iterdir() if (p / "tree.json").exists())


def build_demos(out, names=None):
    """Fold every bundled demo in its own new graph under out/<name>; returns name -> page data."""
    from .run import build
    demos = {}
    for d in demo_dirs():
        if names and d.name not in names:
            continue
        build(d, Path(out) / d.name)
        demos[d.name] = json.loads((Path(out) / d.name / "data.json").read_text())
    return demos


if __name__ == "__main__":
    import argparse
    import webbrowser

    ap = argparse.ArgumentParser(description="Fold the bundled demos in Relate and write the studio page.")
    ap.add_argument("--out", type=Path, default=Path("out/studio"))
    ap.add_argument("--open", action="store_true")
    args = ap.parse_args()
    demos = build_demos(args.out)
    page_path = (args.out / "index.html").resolve()
    page_path.write_text(page(demos))
    print(f"studio: {page_path} ({', '.join(demos)})")
    if args.open:
        webbrowser.open(page_path.as_uri())

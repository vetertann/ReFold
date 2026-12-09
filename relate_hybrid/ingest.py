"""Write the hybrid's inputs to the fold into the graph: nothing it computed after the crease pattern.

What goes in: the prompt and tree, P57's packing, its signed crease pattern, and its
material binding (which branch owns each piece of every folded face). Everything
after that is computed by Cypher: the fold (queries.py), the layer constraints
(layers.py), the layer order (solver.py) and the 3D pose (pose.py).
"""

import hashlib
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text())


def reflection(p, q):
    """Reflection across the line through p and q, as (a, b, c, d, x, y)."""
    dx, dy = q[0] - p[0], q[1] - p[1]
    n = dx * dx + dy * dy
    a, b, d = (dx * dx - dy * dy) / n, 2 * dx * dy / n, (dy * dy - dx * dx) / n
    c = b
    return [a, b, c, d, p[0] - a * p[0] - b * p[1], p[1] - c * p[0] - d * p[1]]


def binding_from_material(material, tree):
    """Reduce P57's material.json to the owner pieces and branch levels Relate needs (grid units)."""
    n = float(material["square_grid"])
    start = {c["name"]: c["start"] for c in tree["children"]}
    branches = {}
    for b, v in material["branches"].items():
        axis = material["joint_contours"][start[b]]["normal_xy"]
        branches[b] = {"root": round(v["root_longitudinal_level_sheet"] * n, 9),
                       "tip": round(v["tip_or_child_joint_level_sheet"] * n, 9), "axis": [a + 0.0 for a in axis]}
    return {"units": "grid", "square_grid": material["square_grid"], "anchor": material["root_edge"],
            "branches": branches,
            "pieces": [{"owner": b, "face": p["face"],
                        "polygon": [[round(x * n, 9) + 0.0, round(y * n, 9) + 0.0] for x, y in p["folded_polygon_sheet"]]}
                       for b, ps in material["owner_pieces"].items() for p in ps]}


def ingest_run(g, run_dir, tree_generation=None):
    run = Path(run_dir)
    request = load(run / "request.json")
    tree = load(run / "tree.json")
    packing = load(run / "base" / "native_packing.json")
    cp = load(run / "pose" / "signed_base.fold")
    binding = (load(run / "material-binding.json") if (run / "material-binding.json").exists()
               else binding_from_material(load(run / "material.json"), tree))

    g.run("""CREATE (:Run {source:$s, square_grid:$n, requested_square_grid:$requested,
              packing_attempts:$attempts, shaper:$sh, prompt:$t})""",
          {"s": str(run), "n": request.get("square_grid"), "sh": request.get("shaper"),
           "requested": request.get("requested_square_grid", request.get("square_grid")),
           "attempts": json.dumps(request.get("packing_attempts", []), sort_keys=True),
           "t": request.get("target", "")})

    # Stage 0: the prompt that produced the tree, if that record is supplied.
    # It is linked only when its tree is byte-identical to the run's tree.
    tree_sha = hashlib.sha256((run / "tree.json").read_bytes()).hexdigest()
    g.run("MATCH (run:Run) SET run.tree_sha256 = $h", {"h": tree_sha})
    if tree_generation:
        gen_dir = Path(tree_generation)
        gen = load(gen_dir / "generation.json")
        assert gen["tree_sha256"] == tree_sha, "tree generation record is for a different tree"
        g.run("""MATCH (run:Run) CREATE (:Prompt {text:$text, model:$model, seconds:$sec,
                  tokens:$tok, source:$src})-[:GENERATED {tree_sha256:$h}]->(run)""",
              {"text": load(gen_dir / "input.json")["prompt"], "model": gen.get("model"),
               "sec": gen.get("elapsed_seconds"), "tok": (gen.get("usage") or {}).get("total_tokens"),
               "src": str(gen_dir), "h": tree_sha})

    # Stage 1: the semantic tree.
    joints = sorted({c["start"] for c in tree["children"]} | {c["end"] for c in tree["children"]})
    g.bulk("UNWIND $rows AS r CREATE (:Joint {name:r})", joints)
    g.run("MATCH (run:Run), (j:Joint {name:$root}) CREATE (run)-[:ROOT]->(j)", {"root": tree["root"]})
    g.bulk("""UNWIND $rows AS r MATCH (a:Joint {name:r.start}), (b:Joint {name:r.end})
              CREATE (a)-[:BRANCH]->(br:Branch {name:r.name, length:r.length,
                      azimuth:r.azimuth_angle, elevation:r.elevation_angle})-[:BRANCH]->(b)""",
           tree["children"])

    # Stage 2: packing. Each allocation is a strip of the square owned by a branch.
    allocations = [{"branch": a["branch"], "kind": a.get("kind"), "start": a.get("start"), "end": a.get("end"),
                    "grid_length": a.get("grid_length"), "requested": a.get("requested_length"),
                    # Rectangles flattened to [x0, y0, x1, y1, x0, y0, ...] in grid units.
                    "rects": [float(Fraction(str(v))) for rect in a.get("owned_rectangles", []) for v in rect]}
                   for a in packing["allocations"]]
    g.bulk("""UNWIND $rows AS r CREATE (:Allocation {branch:r.branch, kind:r.kind, start:r.start, end:r.end,
              grid_length:r.grid_length, requested:r.requested, rects:r.rects})""", allocations)
    # A shared strip carries every branch on the tree path from its start joint to its end joint.
    g.run("""MATCH (al:Allocation)
             MATCH p = (:Joint {name:al.start})-[:BRANCH*]->(:Joint {name:al.end})
             UNWIND [n IN nodes(p) WHERE n:Branch] AS b
             MERGE (al)-[:ALLOCATES]->(b)""")

    # Stage 3: the signed crease pattern, as vertices, creases and faces.
    # Grid units: the unsigned base carries the same vertices as integers, so they are exact.
    pts = load(run / "base" / "base.fold")["vertices_coords"]
    exact = [tuple(Fraction(str(v)) for v in p) for p in pts]
    assert all(abs(p[0] - request["square_grid"] * q[0]) + abs(p[1] - request["square_grid"] * q[1]) < 1e-12
               for p, q in zip(pts, cp["vertices_coords"])), "base and signed fold vertices differ"
    g.bulk("UNWIND $rows AS r CREATE (:Vertex {id:r.id, x:r.x, y:r.y})",
           [{"id": i, "x": p[0], "y": p[1]} for i, p in enumerate(pts)])
    g.bulk("""UNWIND $rows AS r MATCH (a:Vertex {id:r.a}), (b:Vertex {id:r.b})
              CREATE (a)-[:CREASE {id:r.id, assignment:r.asg}]->(b)""",
           [{"id": i, "a": e[0], "b": e[1], "asg": s}
            for i, (e, s) in enumerate(zip(cp["edges_vertices"], cp["edges_assignment"]))])
    g.bulk("UNWIND $rows AS r CREATE (:Face {id:r.id, corners:r.corners})",
           [{"id": i, "corners": f} for i, f in enumerate(cp["faces_vertices"])])
    incidence = defaultdict(list)
    for fid, face in enumerate(cp["faces_vertices"]):
        for a, b in zip(face, face[1:] + face[:1]):
            incidence[frozenset((a, b))].append(fid)
    hinges = []
    for eid, (e, s) in enumerate(zip(cp["edges_vertices"], cp["edges_assignment"])):
        if s == "B":
            continue
        f, h = incidence[frozenset(e)]
        R = [float(v) for v in reflection(exact[e[0]], exact[e[1]])] if s in "MV" else [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        hinges.append({"f": f, "g": h, "id": eid, "asg": s, "R": R})
    g.bulk("""UNWIND $rows AS r MATCH (f:Face {id:r.f}), (h:Face {id:r.g})
              CREATE (f)-[:HINGE {crease:r.id, assignment:r.asg, R:r.R}]->(h)""", hinges)

    # Stage 4: which branch owns each piece of every folded face.
    from .pose import load_binding
    load_binding(g, binding)
    g.commit()
    return {"tree": tree, "cp": cp, "exact": exact, "binding": binding}

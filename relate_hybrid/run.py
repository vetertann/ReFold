"""Hackathon version of the P57 hybrid: Relate folds the cat.

    python -m relate_hybrid.run --out out/cat            # the bundled cat fixture

The hybrid supplies the tree (generated from a prompt), its packing, the signed
crease pattern and the material binding. Relate does the rest in Cypher:

  1. fold the base: every face placed by composing reflections along hinge paths,
     then Kawasaki and Maekawa at every vertex;
  2. derive the layer structure: overlapping faces, the order at every crease,
     taco-tortilla and taco-taco constraints;
  3. solve the layer order (propagation and backtracking over the graph);
  4. pose the cat: walk the tree and fold each branch's flap to its direction.

P57's own results for the same run (p57-reference/) are read only afterwards, to compare.
Nothing here calls a model.
"""

import argparse
import json
import time
from pathlib import Path

from . import layers, pose, solver
from . import queries as Q
from .ingest import ingest_run
from .store import GraphStore

from engine.boxpleat.layer_certificate import PAIR_MAPS, VALID_STATES

DEMO_RUN = Path(__file__).resolve().parents[1] / "demo" / "cat"

SET_ORDER = "UNWIND range(0, size($order) - 1) AS i MATCH (f:Face {id:$order[i]}) SET f.layer = i"


def build(run_dir, out, tree_generation=None, reference=None, on_stage=None, page=True, name=None):
    """Fold one run inside a new Relate graph and write the report, picture and studio page.

    on_stage(stage, g, report) is called as each step finishes: creases (the graph is loaded), fold,
    layers, order, pose and reference. The live server uses it to send each stage to the page.
    """
    run_dir, out = Path(run_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    emit = on_stage or (lambda stage, g, report: None)
    if tree_generation is None and (run_dir / "tree-generation").exists():
        tree_generation = run_dir / "tree-generation"
    if reference is None and (run_dir / "p57-reference").exists():
        reference = run_dir / "p57-reference"
    name = name or out.name   # the store and picture are named after the run: out/gecko/gecko.relate
    g = GraphStore(out / f"{name}.relate")
    t0 = time.perf_counter()
    data = ingest_run(g, run_dir, tree_generation)
    report = {"run_dir": str(run_dir), "database": str(g.path), "tree_name": data["tree"]["name"],
              "load_seconds": round(time.perf_counter() - t0, 3)}
    report["prompt"] = g.one("MATCH (p:Prompt)-[:GENERATED]->(:Run) RETURN p.text AS text, p.model AS model")
    report["graph"] = report["graph_loaded"] = _counts(g)
    emit("creases", g, report)

    # 1. Fold the base.
    report["fold"] = g.one(Q.FOLD_BASE, name="fold_base")
    report["closure"] = g.one(Q.CLOSURE, name="closure")
    report["vertices"] = g.one(Q.FOLD_VERTICES, name="fold_vertices")
    report["vertex_rules"] = g.one(Q.VERTEX_RULES, name="kawasaki_maekawa")
    cl, rules = report["closure"], report["vertex_rules"]
    report["checks"] = {"hinges": cl["hinges"], "hinges_ok": cl["hinges"] - cl["disagreeing"],
                        "vertices": rules["vertices"], "vertex_ok": min(rules["kawasaki_ok"], rules["maekawa_ok"])}
    emit("fold", g, report)

    # 2. Derive the layer structure.
    report["derived"] = layers.derive(g)
    emit("layers", g, report)

    # 3. Solve the layer order, then check it against everything derived.
    order, report["solver"] = solver.solve(g, report["fold"]["faces"])
    report["order_found"] = order is not None
    if not order:
        sv = report["solver"]
        if sv.get("timeout"):   # unresolved, not proved impossible
            raise RuntimeError(f"Relate's layer-order search did not finish within {sv['seconds']:.0f} s "
                               f"({sv['decisions']} guesses, {sv['backtracks']} backtracks); unresolved")
        raise RuntimeError("Relate's search exhausted every choice: no layer order meets every constraint")
    g.run(SET_ORDER, {"order": order})
    kinds = [r["k"] for r in g.run("MATCH (c:Constraint) RETURN DISTINCT c.kind AS k ORDER BY k")]
    report["layers"] = {k: g.one(Q.LAYER_CONSTRAINTS, {"kind": k, "pairs": [list(p) for p in PAIR_MAPS[k]],
                                                       "valid": sorted(VALID_STATES[k])}, name="layers_" + k)
                        for k in kinds}
    report["pair_orders"] = g.one(Q.PAIR_ORDERS, name="pair_orders")
    lay, po = report["layers"], report["pair_orders"]
    report["checks"].update(layer_constraints=sum(v["constraints"] for v in lay.values()) + po["pairs"],
                            layer_ok=sum(v["satisfied"] for v in lay.values()) + po["satisfied"])
    emit("order", g, report)

    # 4. Pose the paper.
    t1 = time.perf_counter()
    report["folds"] = pose.pose(g)
    report["pose_seconds"] = round(time.perf_counter() - t1, 3)
    report["pose"] = pose.check(g)
    report["centres"] = g.run(pose.CENTRES, name="pose_centres")
    report["paper_by_branch"] = g.run(Q.PAPER_BY_BRANCH, name="paper_by_branch")
    report["paper_total"] = sum(r["paper"] for r in report["paper_by_branch"])
    report["graph"] = _counts(g)
    report["pose_attempts"] = _pose_attempts(report)
    g.commit()
    ps = report["pose"]
    dirs = ps["directions"]
    report["checks"].update(
        branches=len(dirs), branches_on_target=sum(d["best_error_degrees"] < 0.05 for d in dirs),
        paper_on_target=round(sum(d["on_target"] for d in dirs), 3), paper=round(report["paper_total"], 3),
        pieces=ps["isometry"]["pieces"], max_frame_error=ps["isometry"]["max_frame_error"],
        shared_points=ps["seams"]["shared_points"], torn=ps["seams"]["torn"])
    emit("pose", g, report)
    if reference and (Path(reference) / "base-layer-certificate.json").exists():
        from .reference import compare
        report["p57"] = compare(g, data, reference, order)
        emit("reference", g, report)
    report["query_log"] = g.log

    from .render import render
    from .studio import collect, page as studio_page
    c = report["checks"]
    attempts = report["pose_attempts"]
    lines = [
        f"fold: {report['fold']['faces']} faces, {c['hinges_ok']}/{c['hinges']} hinges agree",
        f"Kawasaki and Maekawa: {c['vertex_ok']}/{c['vertices']} vertices",
        f"derived {report['derived']['overlaps']['pairs']} overlaps, "
        f"{report['derived']['taco_tortilla']['constraints'] + report['derived']['taco_taco']['constraints']} tacos",
        f"solved order: {c['layer_ok']}/{c['layer_constraints']} constraints, "
        f"{report['solver']['decisions']} guesses, {report['solver']['backtracks']} backtracks",
        f"posed: {c['branches_on_target']}/{c['branches']} branches on target",
        f"pose folds: {attempts['accepted_folds']} kept; {attempts['refused_fold_attempts']} refused attempts",
        f"paper kept: {c['paper']:.0f} squares, {c['torn']} torn of {c['shared_points']} shared points"]
    render(g, out / f"{name}.svg", data["tree"]["name"], lines)
    if page:
        bundle = collect(g, report, run_dir, tree_generation)
        (out / "data.json").write_text(json.dumps(bundle, separators=(",", ":")))
        (out / "index.html").write_text(studio_page({run_dir.name: bundle}))
    g.close()
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def _counts(g):
    return {r["label"]: r["n"] for r in g.run("MATCH (n) RETURN labels(n)[0] AS label, count(n) AS n ORDER BY label")}


def _pose_attempts(report):
    """The graph counts retained creases; the log also contains rolled-back attempts."""
    return {"accepted_folds": report["graph"].get("Fold", 0),
            "refused_fold_attempts": sum(not row.get("accepted", True) for row in report["folds"]),
            "total_fold_attempts": len(report["folds"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, default=DEMO_RUN, help="a hybrid run (default: the cat fixture)")
    ap.add_argument("--tree-generation", type=Path,
                    help="tree-generation folder of the prompt run that produced the same tree "
                         "(default: <run-dir>/tree-generation if present)")
    ap.add_argument("--reference", type=Path,
                    help="P57's results to compare with (default: <run-dir>/p57-reference if present)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    summary(build(args.run_dir, args.out, args.tree_generation, args.reference))


def summary(r):
    c = r["checks"]
    attempts = r.get("pose_attempts") or _pose_attempts(r)
    if r["prompt"]:
        print(f"tree: {r['prompt']['model']} from the prompt '{r['prompt']['text']}'")
    print(f"graph: {r['graph']}")
    print(f"1 fold: {r['fold']['faces']} faces, hinges {c['hinges_ok']}/{c['hinges']} agree, "
          f"Kawasaki/Maekawa {c['vertex_ok']}/{c['vertices']}")
    d = r["derived"]
    print(f"2 layers derived: {d['overlaps']['pairs']} overlapping pairs, {d['fixed']['fixed']} crease orders, "
          f"{d['taco_tortilla']['constraints']} taco-tortilla, {d['taco_taco']['constraints']} taco-taco")
    s = r["solver"]
    print(f"3 order solved: {c['layer_ok']}/{c['layer_constraints']} satisfied "
          f"({s['passes']} passes, {s['decisions']} guesses, {s['backtracks']} backtracks, {s['seconds']} s)")
    print(f"4 posed: {attempts['accepted_folds']} accepted folds, "
          f"{attempts['refused_fold_attempts']} refused fold attempts in {r['pose_seconds']} s; "
          f"{c['branches_on_target']}/{c['branches']} "
          f"branches reach their direction; {c['paper_on_target']:.1f} of {c['paper']:.0f} squares point on target; "
          f"{c['torn']} torn of {c['shared_points']} shared points; frame error {c['max_frame_error']:.0e}")
    p = r.get("p57")
    if p:
        L = p["layers"]
        print(f"vs P57: fold differs by {p['fold_max_difference']:.0e}; overlaps "
              f"{L['overlaps']['only_relate']}/{L['overlaps']['only_p57']} unmatched; taco-tortilla "
              f"{L['taco_tortilla']['only_relate']}/{L['taco_tortilla']['only_p57']}; taco-taco "
              f"{L['taco_taco']['only_relate']}/{L['taco_taco']['only_p57']}; crease orders "
              f"{L['crease_orders']['same']}/{L['crease_orders']['p57']} same")
        if "order" in p:
            o = p["order"]
            print(f"vs P57: P57's checker on Relate's order: valid={o['p57_checker_valid']}, "
                  f"{o['errors']} errors; same order as P57: {o['same_as_p57_order']}")
        if "pose" in p:
            print(f"vs P57: same fold plan on {p['pose']['same_plan']}/{len(p['pose']['branches'])} branches; "
                  f"branch centres within {p['pose']['max_centre_distance']:.2f} grid")


if __name__ == "__main__":
    main()

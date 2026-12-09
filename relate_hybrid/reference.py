"""Compare what Relate computed with P57's own results for the same run.

Nothing here feeds back into the graph. P57's files are read only after Relate has
finished, to report where the two agree and where they differ.
"""

import math
from pathlib import Path

from .ingest import load
from .pose import CENTRES

from engine.boxpleat.layer_certificate import check_layer_order_certificate
from engine.boxpleat.signed_terminal_audit import label_closure


def _canon(kind, f):
    if kind == "taco_tortilla":
        return (kind, frozenset((f[0], f[2])), f[1])
    return (kind, frozenset([frozenset((f[0], f[2])), frozenset((f[1], f[3]))]))


def compare(g, data, ref_dir, order):
    ref_dir = Path(ref_dir)
    cert = load(ref_dir / "base-layer-certificate.json")
    out = {"reference": str(ref_dir)}

    # The fold: P57's exact Fraction readback with face 0 fixed, against Relate's float fold.
    exact_maps, _, _ = label_closure(data["cp"], data["exact"])
    db = {r["id"]: r["T"] for r in g.run("MATCH (f:Face) RETURN f.id AS id, f.T AS T")}
    out["fold_max_difference"] = max(abs(float(e) - d) for f, m in enumerate(exact_maps) for e, d in zip(m, db[f]))

    # The layer structure Relate derived, against P57's certificate.
    ov = {tuple(r["p"]) for r in g.run("MATCH (a:Face)-[:OVERLAPS]->(b:Face) RETURN [a.id, b.id] AS p")}
    cov = {tuple(sorted(p)) for p in cert["overlap_pairs"]}
    fixed = {}
    for r in g.run("MATCH (u:Face)-[:ABOVE]->(d:Face) RETURN u.id AS u, d.id AS d"):
        a, b = r["u"], r["d"]
        fixed[(min(a, b), max(a, b))] = 1 if a < b else 2
    cfixed = {(a, b): v for a, b, v in cert["fixed_orders"]}
    mine = {_canon(r["k"], r["f"]) for r in g.run("MATCH (c:Constraint) RETURN c.kind AS k, c.faces AS f")}
    theirs = {_canon(c["type"], c["faces"]) for c in cert["constraints"]}
    out["layers"] = {
        "overlaps": {"relate": len(ov), "p57": len(cov), "only_relate": len(ov - cov), "only_p57": len(cov - ov)},
        "crease_orders": {"relate": len(fixed), "p57": len(cfixed),
                          "same": sum(fixed.get(k) == v for k, v in cfixed.items())},
        **{k: {"relate": sum(x[0] == k for x in mine), "p57": sum(x[0] == k for x in theirs),
               "only_relate": sum(x[0] == k for x in mine - theirs),
               "only_p57": sum(x[0] == k for x in theirs - mine)}
           for k in ("taco_tortilla", "taco_taco")}}

    # Relate's solved order, checked by P57's own checker against P57's constraints.
    if order:
        res = check_layer_order_certificate(
            data["cp"], order, pair_orders=[{"faces": [a, b], "assignment": v} for a, b, v in cert["fixed_orders"]],
            constraints=cert["constraints"])
        out["order"] = {"p57_checker_valid": res["valid"], "errors": res["error_count"],
                        "checked_pairs": res["checked_pair_order_count"], "constraints": res["constraint_counts"],
                        "same_as_p57_order": order == cert["order"]}
    adm = ref_dir / "base_admission.json"
    if adm.exists():
        out["p57_admission_valid"] = load(adm)["base_global_proof"]["valid"]

    # The pose: Relate's fold plan and branch centres against P57's tree-positioned cat.
    pose_ref = ref_dir / "positioned-pose.json"
    if pose_ref.exists():
        ref = load(pose_ref)["branches"]
        turns = {}
        for r in g.run("MATCH (f:Fold) RETURN f.branch AS b, f.turn_degrees AS t ORDER BY f.k"):
            turns.setdefault(r["b"], []).append(round(r["t"], 6))
        centres = {r["branch"]: r["centre"] for r in g.run(CENTRES)}
        rows = []
        for b in sorted(ref):
            mine_t = turns.get(b, [0.0])
            rows.append({"branch": b, "relate_turns": mine_t, "p57_turns": ref[b]["turns_degrees"],
                         "same_plan": len(mine_t) == len(ref[b]["turns_degrees"]) and all(
                             abs(abs(x) - abs(y)) < 1e-4 for x, y in zip(mine_t, ref[b]["turns_degrees"])),
                         "centre_distance": math.dist(centres[b], ref[b]["centre"])})
        out["pose"] = {"branches": rows, "same_plan": sum(r["same_plan"] for r in rows),
                       "max_centre_distance": max(r["centre_distance"] for r in rows)}
    return out

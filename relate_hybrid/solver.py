"""Relate solves the layer order of the folded base.

State lives on the faces: f.rel[j] is 1 when face f is above face j, 2 when below,
0 while undecided. Cypher does the reasoning:
  - CONSTRAINT_PASS checks every taco constraint against the current state, reports
    conflicts and returns the pair orders it forces;
  - TRANSITIVE_PASS closes "above" under transitivity and reports cycles;
  - snapshots for backtracking are Snapshot nodes in the same graph.
A short Python loop only repeats these passes, picks the next undecided overlapping
pair when nothing is forced, and backtracks on a conflict (plain DPLL).
"""

import time

from engine.boxpleat.layer_certificate import PAIR_MAPS, VALID_STATES

INIT = """
MATCH (f:Face) WITH f, [k IN range(0, $n - 1) | 0] AS zeros
SET f.rel = zeros
"""

APPLY = """
UNWIND $rows AS u
MATCH (f:Face {id:u[0]})
WITH f, collect(u) AS us
SET f.rel = [k IN range(0, size(f.rel) - 1) |
             CASE WHEN f.rel[k] <> 0 THEN f.rel[k] ELSE coalesce(head([x IN us WHERE x[1] = k | x[2]]), 0) END]
"""

FROM_CREASES = "MATCH (u:Face)-[:ABOVE]->(d:Face) RETURN u.id AS a, d.id AS b"

CONSTRAINT_PASS = """
MATCH (c:Constraint {kind:$kind})
MATCH (x:Face) WHERE x.id IN c.faces
WITH c, collect(x) AS xs
WITH c, [fid IN c.faces | head([x IN xs WHERE x.id = fid])] AS F
WITH c, F, [p IN $pm | F[p[0]].rel[F[p[1]].id]] AS cur
WITH c, F, cur, [s IN $valid WHERE all(i IN range(0, size(cur) - 1)
                 WHERE cur[i] = 0 OR toInteger(substring(s, i, 1)) = cur[i])] AS ok
WITH F, cur, ok, size(ok) = 0 AS conflict,
     [i IN range(0, size(cur) - 1) WHERE cur[i] = 0 AND size(ok) > 0 AND
        all(s IN ok WHERE substring(s, i, 1) = substring(ok[0], i, 1)) |
        [F[$pm[i][0]].id, F[$pm[i][1]].id, toInteger(substring(ok[0], i, 1))]] AS forced
RETURN sum(CASE WHEN conflict THEN 1 ELSE 0 END) AS conflicts,
       reduce(acc = [], f IN collect(forced) | acc + f) AS forced
"""

TRANSITIVE_PASS = """
MATCH (a:Face)
WITH a, [j IN range(0, size(a.rel) - 1) WHERE a.rel[j] = 1] AS below
MATCH (b:Face) WHERE b.id IN below
WITH a, collect(b.rel) AS rels
WITH a, [k IN range(0, size(a.rel) - 1) WHERE a.rel[k] <> 1 AND any(r IN rels WHERE r[k] = 1)] AS more
WHERE size(more) > 0
RETURN sum(size([k IN more WHERE k = a.id OR a.rel[k] = 2])) AS conflicts,
       reduce(acc = [], k IN collect([k IN more WHERE k <> a.id AND a.rel[k] = 0 | [a.id, k, 1]]) | acc + k) AS forced
"""

NEXT_OPEN = """
MATCH (a:Face)-[:OVERLAPS]->(b:Face) WHERE a.rel[b.id] = 0
RETURN a.id AS a, b.id AS b ORDER BY a, b LIMIT 1
"""

SAVE = "MATCH (f:Face) CREATE (:Snapshot {level:$level, face:f.id, rel:f.rel})"
RESTORE = """
MATCH (s:Snapshot {level:$level}) MATCH (f:Face {id:s.face}) SET f.rel = s.rel
WITH count(*) AS n MATCH (s:Snapshot) WHERE s.level >= $level DETACH DELETE s
"""

# A linear extension of the closed order: a face is above every face it covers.
ORDER = """
MATCH (f:Face)
RETURN f.id AS id ORDER BY size([x IN f.rel WHERE x = 1]), f.id
"""


def _mirror(rows):
    return rows + [[b, a, 3 - v] for a, b, v in rows]


BUDGET_SECONDS = 600   # a 168-face base needs about 170 s of search; past this the result is unresolved


def solve(g, n_faces, budget_seconds=BUDGET_SECONDS):
    t0 = time.perf_counter()
    stats = {"passes": 0, "decisions": 0, "backtracks": 0}
    g.run(INIT, {"n": n_faces})
    seed = [[r["a"], r["b"], 1] for r in g.run(FROM_CREASES)]
    g.run(APPLY, {"rows": _mirror(seed)})
    kinds = [r["k"] for r in g.run("MATCH (c:Constraint) RETURN DISTINCT c.kind AS k")]
    tables = {k: {"pm": [list(p) for p in PAIR_MAPS[k]], "valid": sorted(VALID_STATES[k])} for k in kinds}
    trail = []  # (level, pair, value tried)

    def propagate():
        while True:
            stats["passes"] += 1
            forced, conflicts = [], 0
            for k in kinds:
                r = g.one(CONSTRAINT_PASS, {"kind": k, **tables[k]})
                conflicts += r["conflicts"] or 0
                forced += r["forced"] or []
            r = g.one(TRANSITIVE_PASS) or {}
            conflicts += r.get("conflicts") or 0
            forced += r.get("forced") or []
            if conflicts:
                return False
            if not forced:
                return True
            g.run(APPLY, {"rows": _mirror([list(f) for f in forced])})

    ok = propagate()
    while time.perf_counter() - t0 < budget_seconds:
        if ok:
            nxt = g.one(NEXT_OPEN)
            if not nxt:
                order = [r["id"] for r in g.run(ORDER)]
                g.run("MATCH (s:Snapshot) DETACH DELETE s")
                stats["seconds"] = round(time.perf_counter() - t0, 2)
                return order, stats
            level = len(trail)
            g.run(SAVE, {"level": level})
            trail.append((level, (nxt["a"], nxt["b"]), 1))
            stats["decisions"] += 1
            g.run(APPLY, {"rows": _mirror([[nxt["a"], nxt["b"], 1]])})
            ok = propagate()
            continue
        # Conflict: undo the latest decision that still has its other value untried.
        while trail and trail[-1][2] == 2:
            level, _, _ = trail.pop()
            g.run(RESTORE, {"level": level})
        if not trail:
            stats["seconds"] = round(time.perf_counter() - t0, 2)
            return None, stats
        level, (a, b), _ = trail.pop()
        g.run(RESTORE, {"level": level})
        g.run(SAVE, {"level": level})
        trail.append((level, (a, b), 2))
        stats["backtracks"] += 1
        g.run(APPLY, {"rows": _mirror([[a, b, 2]])})
        ok = propagate()
    stats["seconds"] = round(time.perf_counter() - t0, 2)
    stats["timeout"] = True
    return None, stats

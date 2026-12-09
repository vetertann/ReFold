"""Relate works out the layer structure of the folded base itself, in Cypher.

From the folded faces (FOLD_BASE in queries.py) it derives:
  - which faces overlap (positive area),
  - the order of the two faces at every mountain or valley crease,
  - taco-tortilla constraints: a folded crease runs through the inside of a third face,
  - taco-taco constraints: two folded creases lie on one another and open to the same side.
The order itself is solved in solver.py.
"""

import time

TOL = 1e-9

# Each face's folded polygon as a flat list, its bounding box and winding.
FACE_POLYGONS = """
MATCH (f:Face)
UNWIND range(0, size(f.corners) - 1) AS k
MATCH (v:Vertex {id:f.corners[k]})
WITH f, k, v ORDER BY f.id, k
WITH f, collect(v.fx) AS xs, collect(v.fy) AS ys
WITH f, xs, ys, size(xs) AS n,
     reduce(a = 0.0, i IN range(0, size(xs) - 1) |
       a + xs[i] * ys[(i + 1) % size(xs)] - xs[(i + 1) % size(xs)] * ys[i]) / 2 AS area
SET f.px = xs, f.py = ys, f.wind = CASE WHEN area > 0 THEN 1 ELSE -1 END,
    f.cx = reduce(s = 0.0, x IN xs | s + x) / n, f.cy = reduce(s = 0.0, y IN ys | s + y) / n,
    f.bb = [reduce(m = xs[0], x IN xs | CASE WHEN x < m THEN x ELSE m END),
            reduce(m = ys[0], y IN ys | CASE WHEN y < m THEN y ELSE m END),
            reduce(m = xs[0], x IN xs | CASE WHEN x > m THEN x ELSE m END),
            reduce(m = ys[0], y IN ys | CASE WHEN y > m THEN y ELSE m END)]
RETURN count(f) AS faces, sum(CASE WHEN f.wind < 0 THEN 1 ELSE 0 END) AS flipped
"""

# Two convex faces overlap with positive area exactly when no edge normal of
# either separates them (separating axis test with a strict margin).
OVERLAPS = """
MATCH (a:Face) WHERE a.id IN $ids
MATCH (b:Face) WHERE a.id < b.id
  AND NOT (a.bb[2] <= b.bb[0] + $tol OR b.bb[2] <= a.bb[0] + $tol
           OR a.bb[3] <= b.bb[1] + $tol OR b.bb[3] <= a.bb[1] + $tol)
WITH a, b,
     [i IN range(0, size(a.px) - 1) |
        [a.py[i] - a.py[(i + 1) % size(a.px)], a.px[(i + 1) % size(a.px)] - a.px[i]]] +
     [i IN range(0, size(b.px) - 1) |
        [b.py[i] - b.py[(i + 1) % size(b.px)], b.px[(i + 1) % size(b.px)] - b.px[i]]] AS axes
WITH a, b, [ax IN axes | [ax[0] / sqrt(ax[0]^2 + ax[1]^2), ax[1] / sqrt(ax[0]^2 + ax[1]^2)]] AS axes
WITH a, b, [ax IN axes |
     [[i IN range(0, size(a.px) - 1) | a.px[i] * ax[0] + a.py[i] * ax[1]],
      [i IN range(0, size(b.px) - 1) | b.px[i] * ax[0] + b.py[i] * ax[1]]]] AS proj
WHERE all(p IN proj WHERE
      reduce(m = p[0][0], x IN p[0] | CASE WHEN x > m THEN x ELSE m END) - $tol >
      reduce(m = p[1][0], x IN p[1] | CASE WHEN x < m THEN x ELSE m END)
  AND reduce(m = p[1][0], x IN p[1] | CASE WHEN x > m THEN x ELSE m END) - $tol >
      reduce(m = p[0][0], x IN p[0] | CASE WHEN x < m THEN x ELSE m END))
CREATE (a)-[:OVERLAPS]->(b)
RETURN count(*) AS pairs
"""

# Folded image of every crease, and which side of it each of its two faces lies on.
CREASE_IMAGES = """
MATCH (f:Face)-[h:HINGE]->(g:Face)
MATCH (p:Vertex)-[c:CREASE {id:h.crease}]->(q:Vertex)
WITH f, g, h, [p.fx, p.fy, q.fx, q.fy] AS s
WITH f, g, h, s,
     (s[2] - s[0]) * (f.cy - s[1]) - (s[3] - s[1]) * (f.cx - s[0]) AS sf,
     (s[2] - s[0]) * (g.cy - s[1]) - (s[3] - s[1]) * (g.cx - s[0]) AS sg
SET h.seg = s, h.bb = [CASE WHEN s[0] < s[2] THEN s[0] ELSE s[2] END, CASE WHEN s[1] < s[3] THEN s[1] ELSE s[3] END,
                       CASE WHEN s[0] > s[2] THEN s[0] ELSE s[2] END, CASE WHEN s[1] > s[3] THEN s[1] ELSE s[3] END],
    h.sides = [CASE WHEN sf > 0 THEN 1 ELSE -1 END, CASE WHEN sg > 0 THEN 1 ELSE -1 END]
RETURN count(h) AS creases, sum(CASE WHEN h.sides[0] = h.sides[1] THEN 1 ELSE 0 END) AS tacos
"""

# The two faces at a mountain or valley crease: which one is above follows from the
# assignment and whether the left face is flipped in the folded state.
FIXED_ORDERS = """
MATCH (f:Face)-[h:HINGE]->(g:Face) WHERE h.assignment IN ['M', 'V']
WITH f, g, h, (h.assignment = 'M') <> (f.wind < 0) AS left_above
WITH CASE WHEN left_above THEN f ELSE g END AS up, CASE WHEN left_above THEN g ELSE f END AS down
CREATE (up)-[:ABOVE {why:'crease'}]->(down)
RETURN count(*) AS fixed
"""

# A folded crease passing through the inside of a third face: that face cannot sit
# between the crease's two faces (Cyrus-Beck clip against the face's inward normals).
TACO_TORTILLA = """
MATCH (f:Face)-[h:HINGE]->(g:Face) WHERE f.id IN $ids
MATCH (x:Face) WHERE h.sides[0] = h.sides[1] AND x <> f AND x <> g
  AND NOT (h.bb[2] < x.bb[0] - $tol OR x.bb[2] < h.bb[0] - $tol
           OR h.bb[3] < x.bb[1] - $tol OR x.bb[3] < h.bb[1] - $tol)
WITH f, g, x, h.seg AS s, size(x.px) AS n
UNWIND range(0, n - 1) AS i
WITH f, g, x, s, x.px[i] AS qx, x.py[i] AS qy,
     x.px[(i + 1) % n] - x.px[i] AS ex, x.py[(i + 1) % n] - x.py[i] AS ey
WITH f, g, x, s, x.wind * (ex * (s[1] - qy) - ey * (s[0] - qx)) AS c0,
     x.wind * (ex * (s[3] - s[1]) - ey * (s[2] - s[0])) AS dc
WITH f, g, x, s,
     CASE WHEN abs(dc) < $tol THEN (CASE WHEN c0 > $tol THEN -1.0e18 ELSE 1.0e18 END)
          WHEN dc > 0 THEN -c0 / dc ELSE -1.0e18 END AS lo,
     CASE WHEN abs(dc) < $tol THEN (CASE WHEN c0 > $tol THEN 1.0e18 ELSE -1.0e18 END)
          WHEN dc < 0 THEN -c0 / dc ELSE 1.0e18 END AS hi
WITH f, g, x, s, max(lo) AS lo, min(hi) AS hi
WITH f, g, x, s, CASE WHEN lo > 0 THEN lo ELSE 0.0 END AS t0, CASE WHEN hi < 1 THEN hi ELSE 1.0 END AS t1
WHERE (t1 - t0) * sqrt((s[2] - s[0])^2 + (s[3] - s[1])^2) > $tol
CREATE (:Constraint {kind:'taco_tortilla', faces:[f.id, x.id, g.id]})
RETURN count(*) AS constraints
"""

# Two folded creases on one line with a positive-length overlap, no shared face,
# both opening to the same side: their tacos must nest or stay apart.
TACO_TACO = """
MATCH (a:Face)-[h1:HINGE]->(b:Face) WHERE a.id IN $ids
MATCH (c:Face)-[h2:HINGE]->(d:Face) WHERE h1.crease < h2.crease AND NOT c IN [a, b] AND NOT d IN [a, b]
  AND h1.sides[0] = h1.sides[1] AND h2.sides[0] = h2.sides[1]
  AND NOT (h1.bb[2] < h2.bb[0] - $tol OR h2.bb[2] < h1.bb[0] - $tol
           OR h1.bb[3] < h2.bb[1] - $tol OR h2.bb[3] < h1.bb[1] - $tol)
WITH a, b, c, d, h1, h2, h1.seg AS s, h2.seg AS r,
     sqrt((h1.seg[2]-h1.seg[0])^2 + (h1.seg[3]-h1.seg[1])^2) AS L
WITH a, b, c, d, h1, s, r, L, [(s[2]-s[0]) / L, (s[3]-s[1]) / L] AS u
WHERE abs(u[0] * (r[1]-s[1]) - u[1] * (r[0]-s[0])) < $tol AND abs(u[0] * (r[3]-s[1]) - u[1] * (r[2]-s[0])) < $tol
WITH a, b, c, d, h1, s, L, u,
     u[0] * (r[0]-s[0]) + u[1] * (r[1]-s[1]) AS r0, u[0] * (r[2]-s[0]) + u[1] * (r[3]-s[1]) AS r1
WHERE (CASE WHEN r0 < r1 THEN r1 ELSE r0 END) - $tol > 0 AND L - $tol > (CASE WHEN r0 < r1 THEN r0 ELSE r1 END)
  AND (CASE WHEN r0 < r1 THEN r1 ELSE r0 END) > (CASE WHEN r0 < r1 THEN r0 ELSE r1 END) + $tol
WITH a, b, c, d, h1, (s[2]-s[0]) * (c.cy-s[1]) - (s[3]-s[1]) * (c.cx-s[0]) AS side_c
WHERE (CASE WHEN side_c > 0 THEN 1 ELSE -1 END) = h1.sides[0]
CREATE (:Constraint {kind:'taco_taco', faces:[a.id, c.id, b.id, d.id]})
RETURN count(*) AS constraints
"""


# The pairwise queries run a few starting faces at a time: on a large base (the 40 x 40 gecko has
# 248 faces) one statement over every pair would build a value past Relate's 256 MB safety limit.
# Each batch is the same query restricted to its starting faces, so the results are the same.
BATCH_FACES = 8


def by_faces(g, cypher, key, name):
    """Run a pairwise query batch by batch over the starting faces; one log entry for the total."""
    ids = [r["id"] for r in g.run("MATCH (f:Face) RETURN f.id AS id ORDER BY id")]
    start, total = time.perf_counter(), 0
    for i in range(0, len(ids), BATCH_FACES):
        total += g.one(cypher, {"ids": ids[i:i + BATCH_FACES], "tol": TOL}).get(key, 0)
    g.log.append({"query": name, "rows": 1, "ms": round(1000 * (time.perf_counter() - start), 2)})
    return {key: total}


def derive(g):
    """Run the layer derivation in order; returns a summary of what Relate found."""
    out = {}
    out["polygons"] = g.one(FACE_POLYGONS, name="face_polygons")
    out["overlaps"] = by_faces(g, OVERLAPS, "pairs", "overlaps")
    out["creases"] = g.one(CREASE_IMAGES, name="crease_images")
    out["fixed"] = g.one(FIXED_ORDERS, name="fixed_orders")
    out["taco_tortilla"] = by_faces(g, TACO_TORTILLA, "constraints", "taco_tortilla")
    out["taco_taco"] = by_faces(g, TACO_TACO, "constraints", "taco_taco")
    return out

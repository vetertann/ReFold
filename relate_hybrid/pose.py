"""Relate poses the folded base into a 3D cat, in Cypher.

Input: which branch owns each piece of every folded face (P57's material binding)
and the tree's requested direction for every branch. Relate walks the tree from the
root and, for each branch, folds its flap at the joint:

  PLAN     splits the turn into folds whose creases run across the flap;
  TURN     reads the flap's current frame and the next target direction, and finds
           the fold axis in the paper plane that turns the flap onto the target
           (axis = plane normal x (target - current), angle by Rodrigues);
  SUPPORT  places that crease just past the joint (root + inset) so that the whole
           flap beyond the inset lies on the moving side;
  SPLIT    cuts every moving piece the crease crosses into a near and a far part
           (Sutherland-Hodgman clipping written in Cypher);
  ROTATE   turns every far piece rigidly about the crease line.

Each piece keeps a rigid frame (R, t): 3D point = R [x, y, 0] + t. Pieces are never
deleted: a cut piece is marked alive = false and its parts link to it by SPLIT_FROM.

This is a simplified version of P57's inset_oriented_branch_fold: the same fold
plan (swing with two flat folds, then tilt), no collision handling and no layer
check of the 3D pose.
"""

import math
from collections import defaultdict

INSET = 0.1     # grid units past the joint, as P57's default
TOL = 1e-9
EPS_AREA = 1e-9
MAX_FOLDS = 4   # plans per branch; each adds one or two folds
SEAM_TOL = 1e-6   # grid units, the existing no-tear requirement


def _d(px, py, nx, ny, c, k):
    return f"({nx} * {px}[{k}] + {ny} * {py}[{k}] - ({c}))"


def clip(px, py, nx, ny, c):
    """Cypher expression: polygon (px, py) cut to the half-plane nx*x + ny*y >= c."""
    n = f"size({px})"
    j = f"((i + 1) % {n})"
    di, dj = _d(px, py, nx, ny, c, "i"), _d(px, py, nx, ny, c, j)
    return (f"reduce(o = [], i IN range(0, {n} - 1) | o"
            f" + CASE WHEN {di} >= -{TOL} THEN [[{px}[i], {py}[i]]] ELSE [] END"
            f" + CASE WHEN ({di} > {TOL} AND {dj} < -{TOL}) OR ({di} < -{TOL} AND {dj} > {TOL})"
            f" THEN [[{px}[i] + ({px}[{j}] - {px}[i]) * {di} / ({di} - {dj}),"
            f" {py}[i] + ({py}[{j}] - {py}[i]) * {di} / ({di} - {dj})]] ELSE [] END)")


def area(poly):
    """Cypher expression: absolute area of a list of [x, y] points."""
    n = f"size({poly})"
    return (f"abs(reduce(a = 0.0, i IN range(0, {n} - 1) | a + {poly}[i][0] * {poly}[(i + 1) % {n}][1]"
            f" - {poly}[(i + 1) % {n}][0] * {poly}[i][1])) / 2")


SAME_FRAME = (f"all(i IN range(0, 8) WHERE abs(p.R[i] - b.R0[i]) < {TOL})"
              f" AND all(i IN range(0, 2) WHERE abs(p.t[i] - b.t0[i]) < {TOL})")

MOVING = f"""
MATCH (b:Branch {{name:$b}})
MATCH (b)-[:BRANCH*0..]->(d:Branch)<-[:OWNED_BY]-(p:Piece {{alive:true}})
WHERE {SAME_FRAME}
"""

LOAD_PIECES = """
UNWIND $rows AS r
MATCH (b:Branch {name:r.owner}), (f:Face {id:r.face})
CREATE (p:Piece {id:r.id, px:r.px, py:r.py, area:r.area, R:$R, t:[0.0, 0.0, 0.0], alive:true, moved:[], folds:[]})
CREATE (p)-[:OWNED_BY]->(b), (p)-[:CUT_FROM]->(f)
"""

BRANCH_LEVELS = """
UNWIND $rows AS r
MATCH (b:Branch {name:r.name})
SET b.root = r.root, b.tip = r.tip, b.axis = r.axis,
    b.outward = [x IN r.axis | CASE WHEN r.tip > r.root THEN x ELSE -x END], b.creases = []
"""

# Parents before children: breadth-first from the tree's root joint.
ORDER = """
MATCH (:Run)-[:ROOT]->(r:Joint)
MATCH p = (r)-[:BRANCH*]->(b:Branch)
RETURN b.name AS name, min(length(p)) AS depth ORDER BY depth, name
"""

# The flap's current frame: its largest piece (R, t), the flap direction d0 = R o and
# the paper normal n.
FRAME = """
MATCH (b:Branch {name:$b})<-[:OWNED_BY]-(p:Piece {alive:true})
WITH b, p ORDER BY p.area DESC LIMIT 1
WITH b, p.R AS R, p.t AS t, b.outward AS o, pi() / 180 AS deg
WITH b, R, t, o,
     [R[0] * o[0] + R[1] * o[1], R[3] * o[0] + R[4] * o[1], R[6] * o[0] + R[7] * o[1]] AS d0,
     [R[2], R[5], R[8]] AS n,
     [cos(b.elevation * deg) * cos(b.azimuth * deg), cos(b.elevation * deg) * sin(b.azimuth * deg),
      sin(b.elevation * deg)] AS goal
"""

# How to reach the tree's direction with creases, which always lie in the paper.
# One fold reaches any direction, but its crease runs obliquely across the flap when
# the goal leans sideways, and the paper behind an oblique crease stays put. The
# alternative is to swing the flap in its own plane with two flat folds (back, then
# forward along a line turned by half the swing) and then tilt it straight. PLAN
# measures both: the swing, and how oblique the single fold's crease would be.
PLAN = FRAME + """
WITH R, o, d0, n, goal, goal[0] * n[0] + goal[1] * n[1] + goal[2] * n[2] AS up
WITH R, o, d0, n, goal, [i IN range(0, 2) | goal[i] - up * n[i]] AS g,
     [n[1] * d0[2] - n[2] * d0[1], n[2] * d0[0] - n[0] * d0[2], n[0] * d0[1] - n[1] * d0[0]] AS e2,
     [i IN range(0, 2) | goal[i] - d0[i]] AS w
WITH R, o, d0, goal, e2, g, [n[1] * w[2] - n[2] * w[1], n[2] * w[0] - n[0] * w[2], n[0] * w[1] - n[1] * w[0]] AS k
WITH d0, goal, e2, sqrt(g[0]^2 + g[1]^2 + g[2]^2) AS gl,
     atan2(g[0] * e2[0] + g[1] * e2[1] + g[2] * e2[2], g[0] * d0[0] + g[1] * d0[1] + g[2] * d0[2]) AS swing,
     [R[0] * k[0] + R[3] * k[1] + R[6] * k[2], R[1] * k[0] + R[4] * k[1] + R[7] * k[2]] AS kp, o
WITH d0, goal, e2, gl, swing, sqrt(kp[0]^2 + kp[1]^2) AS kl, abs(kp[1] * o[0] - kp[0] * o[1]) AS across
RETURN d0, goal, swing * 180 / pi() AS swing_degrees,
       CASE WHEN kl < 1e-12 THEN 0.0 ELSE acos(CASE WHEN across / kl > 1 THEN 1.0 ELSE across / kl END) * 180 / pi() END
         AS single_crease_slant_degrees,
       CASE WHEN gl < 1e-9 THEN 0.0 ELSE 1.0 END AS leans,
       [-d0[0], -d0[1], -d0[2]] AS back,
       [i IN range(0, 2) | cos(swing) * d0[i] + sin(swing) * e2[i]] AS swung
"""

# One fold: the axis in the paper plane that turns the flap from d0 onto the target
# (axis = n x (target - d0)), the turn angle, and the crease direction m in the base.
TURN = FRAME + """
WITH b, R, t, o, d0, n, $target AS d1
WITH b, R, t, o, d0, d1, [d1[0] - d0[0], d1[1] - d0[1], d1[2] - d0[2]] AS w, n
WITH b, R, t, o, d0, d1, [n[1] * w[2] - n[2] * w[1], n[2] * w[0] - n[0] * w[2], n[0] * w[1] - n[1] * w[0]] AS k
WITH b, R, t, o, d0, d1, k, sqrt(k[0]^2 + k[1]^2 + k[2]^2) AS kl
WITH b, R, t, o, d0, d1, CASE WHEN kl < 1e-12 THEN [0.0, 0.0, 0.0] ELSE [k[0] / kl, k[1] / kl, k[2] / kl] END AS k
WITH b, R, t, o, d0, d1, k, d0[0] * k[0] + d0[1] * k[1] + d0[2] * k[2] AS h
WITH b, R, t, o, d0, d1, k, [i IN range(0, 2) | d0[i] - h * k[i]] AS a0, [i IN range(0, 2) | d1[i] - h * k[i]] AS a1
WITH b, R, t, o, d0, d1, k,
     atan2(k[0] * (a0[1] * a1[2] - a0[2] * a1[1]) + k[1] * (a0[2] * a1[0] - a0[0] * a1[2])
           + k[2] * (a0[0] * a1[1] - a0[1] * a1[0]),
           a0[0] * a1[0] + a0[1] * a1[1] + a0[2] * a1[2]) AS turn,
     [R[0] * k[0] + R[3] * k[1] + R[6] * k[2], R[1] * k[0] + R[4] * k[1] + R[7] * k[2]] AS kp
WITH b, R, t, o, d0, d1, k, turn, [-kp[1], kp[0]] AS m
WITH b, R, t, d0, d1, k, turn, CASE WHEN m[0] * o[0] + m[1] * o[1] < 0 THEN [-m[0], -m[1]] ELSE m END AS m
WITH b, R, t, d0, d1, k, turn, m, cos(turn) AS c, sin(turn) AS s
SET b.R0 = R, b.t0 = t, b.d0 = d0, b.d1 = d1, b.k = k, b.turn = turn, b.m = m,
    b.rot = [c + k[0] * k[0] * (1 - c), k[0] * k[1] * (1 - c) - k[2] * s, k[0] * k[2] * (1 - c) + k[1] * s,
             k[1] * k[0] * (1 - c) + k[2] * s, c + k[1] * k[1] * (1 - c), k[1] * k[2] * (1 - c) - k[0] * s,
             k[2] * k[0] * (1 - c) - k[1] * s, k[2] * k[1] * (1 - c) + k[0] * s, c + k[2] * k[2] * (1 - c)]
RETURN turn * 180 / pi() AS turn_degrees, d0, d1
"""

# The crease: the line along the axis that clears the whole joint (and this branch's
# earlier creases) by the inset, so the joint stays put and the flap beyond it turns. A flap with no paper left at its
# joint (all cut away earlier) gets the line that touches its paper past the inset.
SUPPORT = MOVING + f"""
WITH b, p, (CASE WHEN b.tip > b.root THEN 1 ELSE -1 END) * b.root AS r
WITH b, p, r, {clip('p.px', 'p.py', 'b.outward[0]', 'b.outward[1]', 'r + $inset')} AS far,
     [i IN range(0, size(p.px) - 1) WHERE b.outward[0] * p.px[i] + b.outward[1] * p.py[i] <= r + {TOL}
        OR any(j IN range(0, size(b.creases) / 3 - 1) WHERE abs(b.creases[3 * j] * p.px[i]
               + b.creases[3 * j + 1] * p.py[i] - b.creases[3 * j + 2]) < 1e-7)
      | b.m[0] * p.px[i] + b.m[1] * p.py[i]] AS joint
WITH b, collect(far) AS fars, reduce(a = [], j IN collect(joint) | a + j) AS joint, count(p) AS pieces
WITH b, pieces, joint, [f IN fars | [v IN f | b.m[0] * v[0] + b.m[1] * v[1]]] AS fs
WITH b, pieces, CASE WHEN size(joint) > 0
       THEN reduce(m = joint[0], x IN joint | CASE WHEN x > m THEN x ELSE m END) + $inset
       ELSE reduce(m = 1.0e18, f IN fs | reduce(n = m, x IN f | CASE WHEN x < n THEN x ELSE n END)) END AS c,
     size(joint) > 0 AS clears_joint
WITH b, pieces, c, clears_joint, [c * b.m[0], c * b.m[1]] AS q
SET b.c = c, b.creases = b.creases + [b.m[0], b.m[1], c], b.apt = [b.R0[0] * q[0] + b.R0[1] * q[1] + b.t0[0],
                      b.R0[3] * q[0] + b.R0[4] * q[1] + b.t0[1],
                      b.R0[6] * q[0] + b.R0[7] * q[1] + b.t0[2]]
RETURN c AS crease_offset, pieces, clears_joint
"""

# Moving pieces that the crease crosses become a near part and a far part.
SPLIT = MOVING + f"""
WITH b, p, {clip('p.px', 'p.py', 'b.m[0]', 'b.m[1]', 'b.c')} AS far,
     {clip('p.px', 'p.py', '-b.m[0]', '-b.m[1]', '-b.c')} AS near
WITH b, p, far, near, {area('far')} AS af, {area('near')} AS an
WHERE af > $eps AND an > $eps
WITH collect([p.id, far, near, af, an]) AS rows
MATCH (x:Piece) WITH rows, max(x.id) AS top
UNWIND range(0, size(rows) - 1) AS i
WITH rows[i] AS r, top + 2 * i + 1 AS id
MATCH (p:Piece {{id:r[0]}})-[:OWNED_BY]->(own:Branch), (p)-[:CUT_FROM]->(f:Face)
SET p.alive = false
CREATE (a:Piece {{id:id, px:[v IN r[1] | v[0]], py:[v IN r[1] | v[1]], area:r[3], R:p.R, t:p.t,
                  alive:true, moved:p.moved, folds:p.folds}})-[:SPLIT_FROM]->(p)
CREATE (z:Piece {{id:id + 1, px:[v IN r[2] | v[0]], py:[v IN r[2] | v[1]], area:r[4], R:p.R, t:p.t,
                  alive:true, moved:p.moved, folds:p.folds}})-[:SPLIT_FROM]->(p)
CREATE (a)-[:OWNED_BY]->(own), (a)-[:CUT_FROM]->(f), (z)-[:OWNED_BY]->(own), (z)-[:CUT_FROM]->(f)
RETURN count(*) AS split
"""

# Every piece of the flap and its descendants beyond the crease turns rigidly about
# the crease line: R' = Rot R, t' = Rot (t - a) + a. That includes paper an earlier
# fold left in another frame (an ear tip creased back by the neck fold goes with the ear).
ROTATE = f"""
MATCH (b:Branch {{name:$b}})
MATCH (b)-[:BRANCH*0..]->(d:Branch)<-[:OWNED_BY]-(p:Piece {{alive:true}})
WHERE all(i IN range(0, size(p.px) - 1) WHERE b.m[0] * p.px[i] + b.m[1] * p.py[i] >= b.c - {TOL})
WITH b, p, b.rot AS Q, b.apt AS a, [p.t[0] - b.apt[0], p.t[1] - b.apt[1], p.t[2] - b.apt[2]] AS u
SET p.R = [i IN range(0, 8) | reduce(s = 0.0, j IN range(0, 2) | s + Q[(i / 3) * 3 + j] * p.R[j * 3 + i % 3])],
    p.t = [i IN range(0, 2) | Q[i * 3] * u[0] + Q[i * 3 + 1] * u[1] + Q[i * 3 + 2] * u[2] + a[i]],
    p.moved = p.moved + [b.name], p.folds = p.folds + [$k]
RETURN count(p) AS turned
"""

# The fold, kept in the graph: one Fold node per crease, chained per branch.
RECORD = """
MATCH (b:Branch {name:$b})
OPTIONAL MATCH (b)<-[:OF]-(prev:Fold) WHERE NOT (prev)-[:THEN]->(:Fold)
CREATE (f:Fold {k:$k, branch:$b, how:$how, turn_degrees:b.turn * 180 / pi(), crease:[b.m[0], b.m[1], b.c],
                axis:b.k, axis_point:b.apt, pieces_split:$split, pieces_turned:$turned})-[:OF]->(b)
FOREACH (x IN CASE WHEN prev IS NULL THEN [] ELSE [prev] END | CREATE (x)-[:THEN]->(f))
"""

# Each branch's centre of paper in 3D (area-weighted), for comparing poses.
CENTRES = """
MATCH (p:Piece {alive:true})-[:OWNED_BY]->(b:Branch)
WITH b, p, size(p.px) AS n
WITH b, p, [i IN range(0, n - 1) | p.px[i] * p.py[(i + 1) % n] - p.px[(i + 1) % n] * p.py[i]] AS cr
WITH b, p, reduce(a = 0.0, x IN cr | a + x) / 2 AS sa, cr, size(p.px) AS n
WITH b, p, sa,
     reduce(a = 0.0, i IN range(0, n - 1) | a + (p.px[i] + p.px[(i + 1) % n]) * cr[i]) / (6 * sa) AS cx,
     reduce(a = 0.0, i IN range(0, n - 1) | a + (p.py[i] + p.py[(i + 1) % n]) * cr[i]) / (6 * sa) AS cy
WITH b, abs(sa) AS w, [p.R[0] * cx + p.R[1] * cy + p.t[0], p.R[3] * cx + p.R[4] * cy + p.t[1],
                       p.R[6] * cx + p.R[7] * cy + p.t[2]] AS c
WITH b, sum(w) AS a, sum(w * c[0]) AS x, sum(w * c[1]) AS y, sum(w * c[2]) AS z
RETURN b.name AS branch, [x / a, y / a, z / a] AS centre ORDER BY branch
"""

# Every piece of the posed cat: its 3D corners, where it sits on the square, and in the base.
PIECES_3D = """
MATCH (p:Piece {alive:true})-[:OWNED_BY]->(b:Branch), (p)-[:CUT_FROM]->(f:Face)
WITH p, b, f, f.T AS T, range(0, size(p.px) - 1) AS ks
RETURN p.id AS id, b.name AS b, f.id AS face, p.folds AS folds, p.R AS R, p.t AS t,
       [i IN ks | [p.R[0] * p.px[i] + p.R[1] * p.py[i] + p.t[0], p.R[3] * p.px[i] + p.R[4] * p.py[i] + p.t[1],
                   p.R[6] * p.px[i] + p.R[7] * p.py[i] + p.t[2]]] AS xyz,
       [i IN ks | [T[0] * (p.px[i] - T[4]) + T[2] * (p.py[i] - T[5]),
                   T[1] * (p.px[i] - T[4]) + T[3] * (p.py[i] - T[5])]] AS paper,
       [i IN ks | [p.px[i], p.py[i]]] AS base
ORDER BY id
"""

# --- checks on the posed paper -------------------------------------------------

# Where each branch's paper points now, by area, against the tree's request.
DIRECTIONS = """
MATCH (b:Branch)<-[:OWNED_BY]-(p:Piece {alive:true})
WITH b, p, b.outward AS o, pi() / 180 AS deg
WITH b, p, [p.R[0] * o[0] + p.R[1] * o[1], p.R[3] * o[0] + p.R[4] * o[1], p.R[6] * o[0] + p.R[7] * o[1]] AS d,
     [cos(b.elevation * deg) * cos(b.azimuth * deg), cos(b.elevation * deg) * sin(b.azimuth * deg),
      sin(b.elevation * deg)] AS want
WITH b, p, d, want, d[0] * want[0] + d[1] * want[1] + d[2] * want[2] AS dot
WITH b, p, acos(CASE WHEN dot > 1 THEN 1.0 WHEN dot < -1 THEN -1.0 ELSE dot END) * 180 / pi() AS err
WITH b, sum(p.area) AS paper, sum(CASE WHEN err < 0.05 THEN p.area ELSE 0.0 END) AS on_target,
     min(err) AS best_error_degrees
RETURN b.name AS branch, b.azimuth AS azimuth, b.elevation AS elevation, paper, on_target,
       best_error_degrees ORDER BY branch
"""

# Rigid motions only: every frame is a rotation (orthonormal, determinant +1).
ISOMETRY = """
MATCH (p:Piece {alive:true})
WITH p, p.R AS R
WITH p, [i IN range(0, 8) | reduce(s = 0.0, j IN range(0, 2) | s + R[j * 3 + i / 3] * R[j * 3 + i % 3])
                           - CASE WHEN i % 4 = 0 THEN 1 ELSE 0 END] AS e,
     R[0] * (R[4] * R[8] - R[5] * R[7]) - R[1] * (R[3] * R[8] - R[5] * R[6]) + R[2] * (R[3] * R[7] - R[4] * R[6]) AS det
WITH p, reduce(m = 0.0, x IN e | CASE WHEN abs(x) > m THEN abs(x) ELSE m END) AS err, det
RETURN count(p) AS pieces, sum(p.area) AS paper, max(err) AS max_frame_error, min(det) AS min_det,
       sum(CASE WHEN p.moved = [] THEN 0 ELSE 1 END) AS moved_pieces
"""

# No tears: a point of the square shared by several pieces lands at one 3D point.
# Folded -> paper uses the inverse of the face's fold map (orthogonal, so its transpose).
SEAMS = """
MATCH (p:Piece {alive:true})-[:CUT_FROM]->(f:Face)
UNWIND range(0, size(p.px) - 1) AS i
WITH p, f.T AS T, p.px[i] AS X, p.py[i] AS Y
WITH p, X, Y, T[0] * (X - T[4]) + T[2] * (Y - T[5]) AS sx, T[1] * (X - T[4]) + T[3] * (Y - T[5]) AS sy
WITH round(sx * 1e6) AS kx, round(sy * 1e6) AS ky,
     [p.R[0] * X + p.R[1] * Y + p.t[0], p.R[3] * X + p.R[4] * Y + p.t[1], p.R[6] * X + p.R[7] * Y + p.t[2]] AS xyz
WITH kx, ky, collect(xyz) AS pts
WHERE size(pts) > 1
WITH kx, ky, reduce(m = 0.0, q IN pts | CASE
       WHEN sqrt((q[0] - pts[0][0])^2 + (q[1] - pts[0][1])^2 + (q[2] - pts[0][2])^2) > m
       THEN sqrt((q[0] - pts[0][0])^2 + (q[1] - pts[0][1])^2 + (q[2] - pts[0][2])^2) ELSE m END) AS gap
RETURN count(*) AS shared_points, max(gap) AS max_gap, sum(CASE WHEN gap > 1e-6 THEN 1 ELSE 0 END) AS torn
"""

# Every piece lies on the folded face it was cut from (checks the binding against Relate's fold).
PIECES_ON_FACES = """
MATCH (p:Piece)-[:CUT_FROM]->(f:Face) WHERE NOT (p)-[:SPLIT_FROM]->()
WITH p, f, size(f.px) AS n
WITH p, all(k IN range(0, size(p.px) - 1) WHERE
       all(i IN range(0, n - 1) WHERE f.wind * ((f.px[(i + 1) % n] - f.px[i]) * (p.py[k] - f.py[i])
                                               - (f.py[(i + 1) % n] - f.py[i]) * (p.px[k] - f.px[i])) >= -1e-9)) AS inside
RETURN count(p) AS pieces, sum(CASE WHEN inside THEN 1 ELSE 0 END) AS on_face
"""


def _area(poly):
    return abs(sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                   for i in range(len(poly)))) / 2


def load_binding(g, binding):
    """Write the branch levels and owner pieces; the starting frame turns the anchor branch to +x."""
    o = binding["branches"][binding["anchor"]]["axis"]
    b = binding["branches"][binding["anchor"]]
    o = [x if b["tip"] > b["root"] else -x for x in o]
    R = [o[0], o[1], 0.0, -o[1], o[0], 0.0, 0.0, 0.0, 1.0]
    g.run("MATCH (r:Run) SET r.pose_frame = $R", {"R": R})
    g.bulk(BRANCH_LEVELS, [{"name": k, **v} for k, v in binding["branches"].items()])
    rows = [{"id": i, "owner": p["owner"], "face": p["face"], "px": [v[0] for v in p["polygon"]],
             "py": [v[1] for v in p["polygon"]], "area": _area(p["polygon"])}
            for i, p in enumerate(binding["pieces"])]
    for k in range(0, len(rows), 500):
        g.run(LOAD_PIECES, {"rows": rows[k:k + 500], "R": R})


def seams(g):
    """Check shared material boundary points, including a vertex inside another edge.

    Splitting one piece need not split its neighbour. Comparing only polygon
    vertices therefore misses a tear at the new vertex. Along any shared straight
    edge the difference between the two rigid maps is affine, so checking the
    endpoints of every overlap also bounds its interior. Read the actual emitted
    paper/3D polygons, rather than the candidate's intended crease or frame.
    """
    pieces = g.run(PIECES_3D)
    # One-grid-unit spatial buckets bound the local boundary comparisons without
    # quantising source points or accepting merely nearby material as identical.
    edges = defaultdict(list)
    points = []
    for p in pieces:
        for i, source in enumerate(p["paper"]):
            points.append((p["id"], source, p["xyz"][i]))
            j = (i + 1) % len(p["paper"])
            end = p["paper"][j]
            edge = (p["id"], source, end, p["xyz"][i], p["xyz"][j])
            for x in range(math.floor(min(source[0], end[0]) - TOL),
                           math.floor(max(source[0], end[0]) + TOL) + 1):
                for y in range(math.floor(min(source[1], end[1]) - TOL),
                               math.floor(max(source[1], end[1]) + TOL) + 1):
                    edges[x, y].append(edge)
    shared = {}
    edge_contacts = 0
    max_gap = 0.0
    for owner, source, xyz in points:
        gaps = []
        for other, a, b, pa, pb in edges[math.floor(source[0]), math.floor(source[1])]:
            if owner == other:
                continue
            dx, dy = b[0] - a[0], b[1] - a[1]
            length2 = dx * dx + dy * dy
            if length2 <= TOL * TOL:
                continue
            u = ((source[0] - a[0]) * dx + (source[1] - a[1]) * dy) / length2
            if u < -TOL or u > 1 + TOL:
                continue
            u = min(1.0, max(0.0, u))
            if math.hypot(source[0] - a[0] - u * dx, source[1] - a[1] - u * dy) > TOL:
                continue
            gap = math.dist(xyz, [pa[k] + u * (pb[k] - pa[k]) for k in range(3)])
            gaps.append(gap)
            if TOL < u < 1 - TOL:
                edge_contacts += 1
        if gaps:
            # The rounding here merges report counts only; each geometric
            # comparison above uses the original source coordinates.
            key = tuple(round(v, 9) for v in source)
            shared[key] = max(shared.get(key, 0.0), max(gaps))
            max_gap = max(max_gap, max(gaps))
    return {"shared_points": len(shared), "max_gap": max_gap,
            "torn": sum(gap > SEAM_TOL for gap in shared.values()),
            "vertex_edge_contacts": edge_contacts}


def pose(g, inset=INSET):
    """Attempt branch folds atomically; refuse and undo a candidate that tears paper.

    A two-fold swing is one candidate. Refusal ends this branch's attempts, since
    retrying on the identical accepted graph would propose the same failed fold.
    The returned log includes refused candidates, explicitly marked accepted=False;
    only accepted folds are stored as Fold nodes.
    """
    if not g.conn.autocommit:
        raise ValueError("pose needs an autocommit connection to own candidate transactions")
    initial = seams(g)
    if initial["torn"]:
        raise ValueError("cannot pose paper with broken material seams")
    steps = []
    next_fold = g.one("MATCH (f:Fold) RETURN max(f.k) AS k").get("k")
    next_fold = 0 if next_fold is None else next_fold + 1
    for row in g.run(ORDER):
        name = row["name"]
        for _ in range(MAX_FOLDS):
            plan = g.one(PLAN, {"b": name})
            if sum((x - y) ** 2 for x, y in zip(plan["d0"], plan["goal"])) < 1e-18:
                break
            swing, slant = abs(plan["swing_degrees"]), plan["single_crease_slant_degrees"]
            if not plan["leans"] or swing < 1e-7 or slant <= swing / 2 + 1e-7:
                targets, how = [plan["goal"]], "tilt" if slant < 1e-6 else "slanted fold"
            elif swing > 90:
                targets, how = [plan["back"]], "flat fold back"
            else:
                targets, how = [plan["back"], plan["swung"]], "swing"
            candidate = []
            g.conn.autocommit = False
            try:
                for target in targets:
                    k = next_fold + len(candidate)
                    turn = g.one(TURN, {"b": name, "target": target})
                    step = {"branch": name, "how": how, "swing_degrees": plan["swing_degrees"],
                            "single_crease_slant_degrees": slant, "turn_degrees": turn["turn_degrees"]}
                    step.update(g.one(SUPPORT, {"b": name, "inset": inset}))
                    step["split"] = (g.one(SPLIT, {"b": name, "eps": EPS_AREA}) or {}).get("split", 0)
                    step["turned"] = g.one(ROTATE, {"b": name, "k": k})["turned"]
                    g.run(RECORD, {"b": name, "k": k, "how": how, "split": step["split"],
                                   "turned": step["turned"]})
                    candidate.append(step)
                    boundary = seams(g)
                    refusal = ("material seam would separate" if boundary["torn"] else
                               "no paper moved" if not step["turned"] else None)
                    if refusal:
                        break
                accepted = refusal is None
                if accepted:
                    g.conn.commit()
                    next_fold += len(candidate)
                else:
                    # Restores original Piece IDs/alive flags, R/t, moved/folds,
                    # branch planning properties/creases, and Fold/THEN history.
                    g.conn.rollback()
            except BaseException:
                g.conn.rollback()
                raise
            finally:
                g.conn.autocommit = True
            for step in candidate:
                step.update(accepted=accepted, seams=boundary)
                if not accepted:
                    step.update(refusal=refusal, rolled_back=True)
            steps.extend(candidate)
            if not accepted:
                break
    return steps


def check(g):
    return {"pieces_on_faces": g.one(PIECES_ON_FACES, name="pieces_on_faces"),
            "directions": g.run(DIRECTIONS, name="pose_directions"),
            "isometry": g.one(ISOMETRY, name="pose_isometry"),
            "seams": seams(g)}

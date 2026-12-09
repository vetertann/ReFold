"""The parts of the pipeline that run inside Relate, written as Cypher.

Affine maps are lists [a, b, c, d, x, y] meaning
    x' = a*px + b*py + x,   y' = c*px + d*py + y.
"""

# t ∘ s for two affine maps held in Cypher variables `m` and `R`.
def _compose(m, r):
    return (f"[{m}[0]*{r}[0]+{m}[1]*{r}[2], {m}[0]*{r}[1]+{m}[1]*{r}[3], "
            f"{m}[2]*{r}[0]+{m}[3]*{r}[2], {m}[2]*{r}[1]+{m}[3]*{r}[3], "
            f"{m}[0]*{r}[4]+{m}[1]*{r}[5]+{m}[4], {m}[2]*{r}[4]+{m}[3]*{r}[5]+{m}[5]]")


# Fold the base: each face's position is the product of the crease reflections
# along the shortest hinge path from face 0.
FOLD_BASE = f"""
MATCH (root:Face {{id:0}}), (f:Face)
MATCH p = shortestPath((root)-[:HINGE*0..]-(f))
WITH f, length(p) AS depth,
     reduce(m = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0], h IN relationships(p) | {_compose('m', 'h.R')}) AS T
SET f.T = T, f.depth = depth
RETURN count(f) AS faces, max(depth) AS deepest_path
"""

# Every hinge, not only the ones on the shortest paths, must agree:
# T(g) must equal T(f) composed with that crease's reflection.
CLOSURE = f"""
MATCH (f:Face)-[h:HINGE]->(g:Face)
WITH g.T AS t, {_compose('f.T', 'h.R')} AS want
WITH reduce(e = 0.0, i IN range(0, 5) |
            CASE WHEN abs(want[i] - t[i]) > e THEN abs(want[i] - t[i]) ELSE e END) AS err
RETURN count(*) AS hinges, max(err) AS max_error,
       sum(CASE WHEN err > 1e-9 THEN 1 ELSE 0 END) AS disagreeing
"""

# Place every corner of every face; a vertex shared by several faces must land
# in the same folded spot from each of them.
FOLD_VERTICES = """
MATCH (f:Face)
UNWIND f.corners AS vid
MATCH (v:Vertex {id:vid})
WITH v, f.T[0]*v.x + f.T[1]*v.y + f.T[4] AS fx, f.T[2]*v.x + f.T[3]*v.y + f.T[5] AS fy
WITH v, collect(fx) AS xs, collect(fy) AS ys
SET v.fx = xs[0], v.fy = ys[0]
WITH v, reduce(e = 0.0, i IN range(0, size(xs) - 1) |
       CASE WHEN abs(xs[i] - xs[0]) + abs(ys[i] - ys[0]) > e
            THEN abs(xs[i] - xs[0]) + abs(ys[i] - ys[0]) ELSE e END) AS spread
RETURN count(v) AS vertices, max(spread) AS max_spread
"""

# Local flat-folding rules at each interior vertex: alternate sector angles sum
# to 180 degrees (Kawasaki) and mountains minus valleys is +-2 (Maekawa).
# Two collinear creases meeting at a vertex just continue one line, so skip them.
VERTEX_RULES = """
MATCH (v:Vertex) WHERE NOT (v)-[:CREASE {assignment:'B'}]-()
MATCH (v)-[c:CREASE]-(w:Vertex) WHERE c.assignment IN ['M', 'V']
WITH v, c.assignment AS asg, atan2(w.y - v.y, w.x - v.x) AS ang ORDER BY ang
WITH v, collect(ang) AS angs, collect(asg) AS asgs
WITH v, asgs, size(angs) AS n,
     [i IN range(0, size(angs) - 1) |
        CASE WHEN i = size(angs) - 1 THEN angs[0] + 2 * pi() - angs[i] ELSE angs[i + 1] - angs[i] END] AS sectors
WITH v, n, sectors,
     size([a IN asgs WHERE a = 'M']) - size([a IN asgs WHERE a = 'V']) AS mv,
     reduce(s = 0.0, i IN range(0, n - 1) | s + CASE WHEN i % 2 = 0 THEN sectors[i] ELSE -sectors[i] END) AS alternating
WITH v, n, mv, alternating, n = 2 AND abs(sectors[0] - pi()) < 1e-9 AS straight
WHERE NOT straight
RETURN count(v) AS vertices,
       sum(CASE WHEN n % 2 = 0 AND abs(alternating) < 1e-9 THEN 1 ELSE 0 END) AS kawasaki_ok,
       sum(CASE WHEN abs(mv) = 2 THEN 1 ELSE 0 END) AS maekawa_ok,
       [x IN collect(CASE WHEN abs(alternating) >= 1e-9 OR abs(mv) <> 2 THEN v.id END) WHERE x IS NOT NULL] AS failing
"""

# The solved layer order (f.layer, higher is above) must satisfy every taco constraint
# Relate derived. $pairs and $valid are the per-kind tables from the bundled layer checker.
LAYER_CONSTRAINTS = """
MATCH (f:Face) WITH f ORDER BY f.id
WITH collect(f.layer) AS rank
MATCH (c:Constraint {kind:$kind})
WITH c, reduce(s = '', p IN $pairs | s +
       CASE WHEN c.faces[p[0]] = c.faces[p[1]] THEN '0'
            WHEN rank[c.faces[p[0]]] > rank[c.faces[p[1]]] THEN '1' ELSE '2' END) AS state
RETURN count(c) AS constraints, sum(CASE WHEN state IN $valid THEN 1 ELSE 0 END) AS satisfied
"""

# ... and put the right face on top at every mountain and valley crease.
PAIR_ORDERS = """
MATCH (a:Face)-[o:ABOVE]->(b:Face)
RETURN count(o) AS pairs, sum(CASE WHEN a.layer > b.layer THEN 1 ELSE 0 END) AS satisfied
"""

# How much of the square each branch owns in the posed cat (shoelace on the pieces).
PAPER_BY_BRANCH = """
MATCH (p:Piece {alive:true})-[:OWNED_BY]->(b:Branch)
MATCH (p)-[:CUT_FROM]->(f:Face)
WITH b, count(DISTINCT p) AS pieces, count(DISTINCT f) AS base_faces, sum(p.area) AS paper,
     reduce(m = 0, x IN collect(size(p.moved)) | CASE WHEN x > m THEN x ELSE m END) AS folds_deep
OPTIONAL MATCH (al:Allocation)-[:ALLOCATES]->(b)
RETURN b.name AS branch, b.length AS length, pieces, base_faces, paper, folds_deep,
       al.branch AS strip ORDER BY paper DESC
"""

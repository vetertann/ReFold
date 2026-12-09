"""Draw the run straight from the graph: every shape in the picture comes from a Cypher query."""

from .pose import PIECES_3D

import math

PALETTE = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
           "#9c755f", "#bab0ac", "#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#17becf"]
PANEL = 360
PAD = 24


def _fit(points, box):
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    w, h = max(xs) - min(xs) or 1, max(ys) - min(ys) or 1
    s = (box - 2 * PAD) / max(w, h)
    ox = PAD + (box - 2 * PAD - s * w) / 2 - s * min(xs)
    oy = PAD + (box - 2 * PAD - s * h) / 2 + s * max(ys)
    return lambda p: (ox + s * p[0], oy - s * p[1])


def _poly(pts, fill, opacity=1.0, stroke="#333", width=0.4):
    d = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
    return (f'<polygon points="{d}" fill="{fill}" fill-opacity="{opacity}" '
            f'stroke="{stroke}" stroke-width="{width}"/>')


def _panel(i, title, body, subtitle):
    x, y = 20 + (i % 2) * (PANEL + 40), 70 + (i // 2) * (PANEL + 80)
    return (f'<g transform="translate({x},{y})"><rect width="{PANEL}" height="{PANEL}" fill="#f6f7f9" '
            f'stroke="#d0d4da"/>{body}<text x="{PANEL/2}" y="-14" text-anchor="middle" '
            f'font-size="15" font-weight="600">{title}</text><text x="{PANEL/2}" y="{PANEL+18}" '
            f'text-anchor="middle" font-size="11" fill="#555">{subtitle}</text></g>')


def render(g, path, name, checks=()):
    branches = [r["b"] for r in g.run("MATCH (b:Branch) RETURN b.name AS b ORDER BY b")]
    color = {b: PALETTE[i % len(PALETTE)] for i, b in enumerate(branches)}

    pieces = g.run(PIECES_3D)

    # 1. The square: which branch owns each piece of paper, with the signed creases on top.
    creases = g.run("""MATCH (a:Vertex)-[c:CREASE]->(b:Vertex) WHERE c.assignment IN ['M','V']
                       RETURN a.x AS x1, a.y AS y1, b.x AS x2, b.y AS y2, c.assignment AS asg""")
    grid = g.one("MATCH (r:Run) RETURN r.square_grid AS n")["n"] or 1
    T = _fit([(0, 0), (grid, grid)], PANEL)
    body = "".join(_poly([T(q) for q in r["paper"]], color[r["b"]], 0.85, "none") for r in pieces)
    for c in creases:
        (x1, y1), (x2, y2) = T((c["x1"], c["y1"])), T((c["x2"], c["y2"]))
        col = "#c0392b" if c["asg"] == "M" else "#2b59c3"
        dash = "" if c["asg"] == "M" else ' stroke-dasharray="3,2"'
        body += f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{col}" stroke-width="0.9"{dash}/>'
    out = [_panel(0, "1 · Square, packed and creased (input)", body,
                  f"{len(branches)} branches own the paper · red mountain, blue valley")]

    # 2. The flat base, folded by Cypher and stacked in the order Relate solved.
    faces = g.run("""MATCH (f:Face) UNWIND f.corners AS vid MATCH (v:Vertex {id:vid})
                     WITH f, collect([v.fx, v.fy]) AS pts
                     OPTIONAL MATCH (p:Piece)-[:CUT_FROM]->(f) WHERE NOT (p)-[:SPLIT_FROM]->()
                     OPTIONAL MATCH (p)-[:OWNED_BY]->(b:Branch)
                     WITH f, pts, b.name AS b, sum(p.area) AS a ORDER BY a DESC
                     WITH f, pts, collect(b)[0] AS owner
                     RETURN f.id AS id, f.layer AS layer, pts, owner ORDER BY layer""")
    T = _fit([p for f in faces for p in f["pts"]], PANEL)
    body = "".join(_poly([T(p) for p in f["pts"]], color.get(f["owner"], "#999"), 0.35) for f in faces)
    out.append(_panel(1, "2 · Base folded and stacked by Relate", body,
                      f"{len(faces)} faces placed by path queries, layer order solved in the graph"))

    # 3. The cat posed by Relate, painter-sorted.
    yaw, pitch = math.radians(-35), math.radians(18)

    def project(x, y, z):
        x2, z2 = x * math.cos(yaw) + z * math.sin(yaw), -x * math.sin(yaw) + z * math.cos(yaw)
        y2, d = y * math.cos(pitch) - z2 * math.sin(pitch), y * math.sin(pitch) + z2 * math.cos(pitch)
        return (x2, y2, d)

    polys = []
    for r in pieces:
        p = [project(x, z, y) for x, y, z in r["xyz"]]
        polys.append((sum(q[2] for q in p) / len(p), [(q[0], q[1]) for q in p], r["b"]))
    T = _fit([q for _, pts, _ in polys for q in pts], PANEL)
    body = "".join(_poly([T(q) for q in pts], color[b], 0.95) for _, pts, b in sorted(polys, key=lambda t: -t[0]))
    folds = g.one("MATCH (f:Fold) RETURN count(f) AS n")["n"]
    out.append(_panel(2, "3 · Cat posed by Relate", body,
                      f"{len(pieces)} pieces, {folds} folds, each turned about its crease"))

    # 4. The steps and the database's own checks.
    lines = [("Relate did", True)] + [(c, False) for c in checks]
    prompt = g.one("MATCH (p:Prompt)-[:GENERATED]->(:Run) RETURN p.text AS text, p.model AS model")
    lines += [("", False), ("From the hybrid (P57)", True)]
    if prompt:
        lines.append((f"tree: {prompt['model']} from the prompt '{prompt['text']}'", False))
    lines += [("packing and signed crease pattern,", False), ("which branch owns each piece", False)]
    body = "".join(f'<text x="16" y="{30 + 21 * k}" font-size="{13 if bold else 12}" '
                   f'font-weight="{600 if bold else 400}">{t.replace("&", "and")}</text>'
                   for k, (t, bold) in enumerate(lines))
    out.append(_panel(3, "4 · What ran where", body, "every number is a Cypher query result"))

    legend = "".join(f'<g transform="translate({20 + (i % 5) * 150},{2 * PANEL + 190 + (i // 5) * 18})">'
                     f'<rect width="12" height="12" fill="{color[b]}"/><text x="18" y="10" font-size="11">{b}</text></g>'
                     for i, b in enumerate(branches))
    w, h = 2 * PANEL + 80, 2 * PANEL + 260
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'font-family="Helvetica, Arial, sans-serif"><rect width="100%" height="100%" fill="white"/>'
           f'<text x="{w/2}" y="26" text-anchor="middle" font-size="18" font-weight="700">'
           f'{name}: folded inside a Relate graph</text>{"".join(out)}{legend}</svg>')
    path.write_text(svg)

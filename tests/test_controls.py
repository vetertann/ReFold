"""Relate's checks pass on the cat and reject deliberately broken copies.

Uses the bundled cat fixture in demo/cat. Needs relate-db; skipped otherwise.
"""

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
RUN = HERE / "demo" / "cat"

try:
    from relate_hybrid import layers, pose, solver
    from relate_hybrid import queries as Q
    from relate_hybrid.ingest import ingest_run
    from relate_hybrid.run import PAIR_MAPS, SET_ORDER, VALID_STATES
    from relate_hybrid.store import GraphStore
except ModuleNotFoundError as exc:  # relate-db missing
    if exc.name != "relate":
        raise
    Q = None


@unittest.skipIf(Q is None or not RUN.exists(), "needs relate-db and the cat fixture")
class Controls(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.g = GraphStore(Path(self.tmp.name) / "t.relate")
        ingest_run(self.g, RUN)
        self.g.run(Q.FOLD_BASE)
        self.g.run(Q.FOLD_VERTICES)

    def tearDown(self):
        self.g.conn.close()
        self.tmp.cleanup()

    def layer_failures(self):
        kind = "taco_tortilla"
        r = self.g.one(Q.LAYER_CONSTRAINTS, {"kind": kind, "pairs": [list(p) for p in PAIR_MAPS[kind]],
                                             "valid": sorted(VALID_STATES[kind])})
        return r["constraints"] - r["satisfied"]

    def test_cat_passes_fold_rules(self):
        self.assertEqual(self.g.one(Q.CLOSURE)["disagreeing"], 0)
        self.assertEqual(self.g.one(Q.VERTEX_RULES)["failing"], [])

    def test_crease_left_unfolded_breaks_closure(self):
        self.g.run("MATCH ()-[h:HINGE {crease:$c}]->() SET h.R = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]",
                   {"c": self.g.one("MATCH ()-[h:HINGE]->() RETURN h.crease AS c LIMIT 1")["c"]})
        self.g.run(Q.FOLD_BASE)
        self.assertGreater(self.g.one(Q.CLOSURE)["disagreeing"], 0)

    def test_flipped_crease_breaks_maekawa(self):
        cid = self.g.one("""MATCH (v:Vertex)-[c:CREASE]-() WHERE NOT (v)-[:CREASE {assignment:'B'}]-()
                            AND c.assignment = 'M' RETURN c.id AS c LIMIT 1""")["c"]
        self.g.run("MATCH ()-[c:CREASE {id:$c}]->() SET c.assignment = 'V'", {"c": cid})
        self.assertNotEqual(self.g.one(Q.VERTEX_RULES)["failing"], [])

    def test_solved_order_holds_and_a_swap_breaks_it(self):
        layers.derive(self.g)
        order, _ = solver.solve(self.g, 100)
        self.assertIsNotNone(order)
        self.g.run(SET_ORDER, {"order": order})
        self.assertEqual(self.layer_failures(), 0)
        faces = self.g.one("MATCH (c:Constraint {kind:'taco_tortilla'}) RETURN c.faces AS f LIMIT 1")["f"]
        self.g.run("""MATCH (a:Face {id:$a}), (b:Face {id:$b})
                      WITH a, b, a.layer AS la, b.layer AS lb SET a.layer = lb, b.layer = la""",
                   {"a": faces[0], "b": faces[2]})
        self.assertGreater(self.layer_failures(), 0)

    def test_pose_has_no_tears_and_a_shifted_piece_is_caught(self):
        self.g.one("""MATCH (f:Face) UNWIND range(0, size(f.corners) - 1) AS k MATCH (v:Vertex {id:f.corners[k]})
                      WITH f, k, v ORDER BY f.id, k WITH f, collect(v.fx) AS xs, collect(v.fy) AS ys
                      SET f.px = xs, f.py = ys RETURN count(f) AS n""")
        pose.pose(self.g)
        self.assertEqual(self.g.one(pose.SEAMS)["torn"], 0)
        self.g.run("""MATCH (p:Piece {alive:true}) WHERE size(p.moved) > 0
                      WITH p ORDER BY p.id LIMIT 1 SET p.t = [p.t[0] + 0.5, p.t[1], p.t[2]]""")
        self.assertGreater(self.g.one(pose.SEAMS)["torn"], 0)


if __name__ == "__main__":
    unittest.main()

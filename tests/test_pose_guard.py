"""Offline material-continuity and atomic candidate regressions (real Relate)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from relate_hybrid import pose
    from relate_hybrid.run import _counts, _pose_attempts
    from relate_hybrid.store import GraphStore
except ImportError:
    GraphStore = None


@unittest.skipIf(GraphStore is None, "needs relate-db")
class PoseGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.g = GraphStore(Path(self.tmp.name) / "paper.relate")

    def tearDown(self):
        self.g.close()
        self.tmp.cleanup()

    def sheet(self, fixed_neighbour=False):
        g = self.g
        g.run("CREATE (r:Run)-[:ROOT]->(j:Joint {name:'root'}) "
              "CREATE (j)-[:BRANCH]->(:Branch {name:'a', azimuth:0.0, elevation:30.0})")
        g.run("CREATE (:Face {id:0, T:[1.0,0.0,0.0,1.0,0.0,0.0]})")
        branches = {"a": {"root": 0.0, "tip": 2.0, "axis": [1.0, 0.0]}}
        pieces = [{"owner": "a", "face": 0, "polygon": [[0., 0.], [2., 0.], [2., 1.], [0., 1.]]}]
        if fixed_neighbour:
            g.run("MATCH (:Run)-[:ROOT]->(j) CREATE (j)-[:BRANCH]->"
                  "(:Branch {name:'z', azimuth:0.0, elevation:0.0})")
            branches["z"] = branches["a"]
            pieces.append({"owner": "z", "face": 0,
                           "polygon": [[0., 1.], [2., 1.], [2., 2.], [0., 2.]]})
        pose.load_binding(g, {"anchor": "a", "branches": branches, "pieces": pieces})

    def snapshot(self):
        return json.dumps({
            "nodes": self.g.run("MATCH (n) RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props ORDER BY id"),
            "edges": self.g.run("MATCH (a)-[r]->(b) RETURN id(a) AS a, id(b) AS b, type(r) AS type, "
                                "properties(r) AS props ORDER BY a,b,type")}, sort_keys=True)

    def test_valid_fold_is_retained_with_full_area_and_hinge(self):
        self.sheet()
        steps = pose.pose(self.g)
        self.assertEqual(len(steps), 1)
        self.assertTrue(steps[0]["accepted"])
        self.assertEqual(self.g.one("MATCH (f:Fold) RETURN count(f) AS n")["n"], 1)
        check = pose.seams(self.g)
        self.assertEqual(check["torn"], 0)
        self.assertGreater(check["shared_points"], 0)
        self.assertAlmostEqual(self.g.one(pose.ISOMETRY)["paper"], 2.0)
        self.assertLess(self.g.run(pose.DIRECTIONS)[0]["best_error_degrees"], 0.05)

    def test_tear_refusal_restores_entire_graph_and_stops_retry(self):
        self.sheet(fixed_neighbour=True)
        before = self.snapshot()
        steps = pose.pose(self.g)
        self.assertEqual(len(steps), 1)  # no MAX_FOLDS retries on unchanged paper
        self.assertFalse(steps[0]["accepted"])
        self.assertTrue(steps[0]["rolled_back"])
        self.assertGreater(steps[0]["split"], 0)
        self.assertGreater(steps[0]["seams"]["torn"], 0)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(pose.seams(self.g)["torn"], 0)
        self.assertTrue(self.g.conn.autocommit)
        self.assertEqual(_pose_attempts({"graph": _counts(self.g), "folds": steps}),
                         {"accepted_folds": 0, "refused_fold_attempts": 1, "total_fold_attempts": 1})

    def test_exception_after_history_write_also_restores_everything(self):
        self.sheet()
        before = self.snapshot()
        run = self.g.run

        def fail_record(query, *args, **kwargs):
            rows = run(query, *args, **kwargs)
            if query == pose.RECORD:
                raise RuntimeError("interrupted after recording")
            return rows

        with patch.object(self.g, "run", side_effect=fail_record):
            with self.assertRaisesRegex(RuntimeError, "after recording"):
                pose.pose(self.g)
        self.assertEqual(self.snapshot(), before)
        self.assertTrue(self.g.conn.autocommit)

    def test_second_swing_fold_refusal_rolls_back_first_fold_too(self):
        self.sheet()
        self.g.run("MATCH (b:Branch) SET b.azimuth=40.0, b.elevation=20.0")
        before = self.snapshot()
        check = pose.seams
        calls = 0

        def refuse_second(g):
            nonlocal calls
            calls += 1
            result = check(g)
            if calls == 3:  # initial sheet, first fold, then second fold
                result.update(torn=1, max_gap=1.0)
            return result

        with patch.object(pose, "seams", side_effect=refuse_second):
            steps = pose.pose(self.g)
        self.assertEqual(len(steps), 2)
        self.assertTrue(all(not s["accepted"] for s in steps))
        self.assertEqual(self.snapshot(), before)
        # The next accepted split reuses the original public Piece and Fold IDs.
        self.g.run("MATCH (b:Branch) SET b.azimuth=0.0")
        pose.pose(self.g)
        self.assertEqual(self.g.run("MATCH (p:Piece) RETURN p.id AS id ORDER BY id"),
                         [{"id": 0}, {"id": 1}, {"id": 2}])
        self.assertEqual(self.g.run("MATCH (f:Fold) RETURN f.k AS k"), [{"k": 0}])

    def test_noop_is_refused_once_without_adding_crease_or_history(self):
        self.sheet()
        self.g.run("MATCH (b:Branch) SET b.root=3.0, b.tip=4.0")
        before = self.snapshot()
        steps = pose.pose(self.g)
        self.assertEqual(len(steps), 1)
        self.assertEqual(steps[0]["refusal"], "no paper moved")
        self.assertFalse(steps[0]["accepted"])
        self.assertEqual(self.snapshot(), before)

    def test_split_vertex_on_unsplit_edge_cannot_escape_guard(self):
        self.sheet()
        # Its sole contact with the rectangle is at (1,1), inside the top edge.
        self.g.run("MATCH (b:Branch), (f:Face) CREATE (p:Piece {id:1, alive:true, "
                   "px:[1.0,2.0,2.0], py:[1.0,1.5,2.0], area:0.25, "
                   "R:[1.0,0.0,0.0,0.0,1.0,0.0,0.0,0.0,1.0], t:[0.0,0.0,1.0], "
                   "folds:[], moved:[]})-[:OWNED_BY]->(b) CREATE (p)-[:CUT_FROM]->(f)")
        self.assertEqual(self.g.one(pose.SEAMS)["torn"], 0)
        result = pose.seams(self.g)
        self.assertGreater(result["vertex_edge_contacts"], 0)
        self.assertGreater(result["torn"], 0)
        self.assertAlmostEqual(result["max_gap"], 1.0)


if __name__ == "__main__":
    unittest.main()

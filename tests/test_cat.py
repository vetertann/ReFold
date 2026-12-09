"""Acceptance test: Relate folds the bundled cat end to end.

The hybrid's inputs go in (tree, packing, signed crease pattern, owner pieces);
Relate folds, derives the layers, solves their order and poses the cat. P57's own
results are compared afterwards. Needs relate-db; skipped otherwise.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

try:
    from relate_hybrid.run import DEMO_RUN, build
except ModuleNotFoundError as exc:
    if exc.name != "relate":
        raise
    build = None


@unittest.skipIf(build is None, "needs relate-db")
class CatEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.r = build(DEMO_RUN, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_only_inputs_were_loaded(self):
        self.assertEqual(self.r["prompt"], {"text": "cat", "model": "zai-org/GLM-5.4"})
        g = self.r["graph"]
        self.assertEqual((g["Branch"], g["Face"], g["Vertex"]), (15, 100, 118))
        for loaded_before in ("ShapedFace", "LayerConstraint", "Decision", "Snapshot"):
            self.assertNotIn(loaded_before, g)

    def test_fold_is_p57s_fold(self):
        self.assertEqual(self.r["closure"]["disagreeing"], 0)
        self.assertEqual(self.r["vertices"]["max_spread"], 0)
        self.assertEqual((self.r["checks"]["vertex_ok"], self.r["checks"]["vertices"]), (72, 72))
        self.assertEqual(self.r["p57"]["fold_max_difference"], 0)
        self.assertTrue(self.r["p57"]["p57_admission_valid"])

    def test_derived_layers_are_p57s(self):
        L = self.r["p57"]["layers"]
        self.assertEqual((L["overlaps"]["relate"], L["taco_tortilla"]["relate"], L["taco_taco"]["relate"]),
                         (3362, 2274, 1535))
        for k in ("overlaps", "taco_tortilla", "taco_taco"):
            self.assertEqual((L[k]["only_relate"], L[k]["only_p57"]), (0, 0), k)
        self.assertEqual(L["crease_orders"]["same"], L["crease_orders"]["p57"])

    def test_solved_order_passes_both_checks(self):
        c = self.r["checks"]
        self.assertTrue(self.r["order_found"])
        self.assertEqual(c["layer_ok"], c["layer_constraints"])
        o = self.r["p57"]["order"]
        self.assertTrue(o["p57_checker_valid"])
        self.assertEqual(o["errors"], 0)

    def test_pose_reaches_every_direction_without_tearing(self):
        c = self.r["checks"]
        self.assertEqual(c["branches_on_target"], 15)
        self.assertEqual(c["torn"], 0)
        self.assertGreater(c["shared_points"], 600)
        self.assertLess(c["max_frame_error"], 1e-12)
        self.assertAlmostEqual(self.r["paper_total"], 576.0, places=6)
        on = self.r["pose"]["pieces_on_faces"]
        self.assertEqual(on["on_face"], on["pieces"])
        self.assertGreaterEqual(self.r["p57"]["pose"]["same_plan"], 14)

    def test_studio_page_carries_graph_data(self):
        html = (self.out / "index.html").read_text()
        self.assertNotIn("/*DATA*/null", html)
        data = json.loads((self.out / "data.json").read_text())
        self.assertIn('{"demos":{"cat":{', html)
        self.assertEqual(len(data["faces"]), 100)
        self.assertEqual(len(data["folds"]), self.r["graph"]["Fold"])
        self.assertEqual(len(data["pieces"]), self.r["checks"]["pieces"])
        self.assertEqual(sorted(data["face_layers"].values()), list(range(100)))
        fit = data["shaping"]["fit"]  # the recorded VLM shaping, placed on Relate's pose
        self.assertEqual(fit["unplaced"], 0)
        self.assertLess(fit["max_fit_residual"], 0.25)

    def test_page_carries_corigamis_fold_motion(self):
        data = json.loads((self.out / "data.json").read_text())
        motion = data["act1"]  # COrigami's Act I frames, between the flat sheet and the folded base
        vertices = len(json.loads((DEMO_RUN / "base" / "base.fold").read_text())["vertices_coords"])
        self.assertEqual(motion["nV"], vertices)
        frames, rest = divmod(len(motion["act1DeltaQ"]), 2 * 3 * vertices)
        self.assertEqual((frames, rest), (motion["readback"]["frames"] - 2, 0))
        self.assertTrue(motion["within_gate"])
        from relate_hybrid.studio import part_motion
        self.assertEqual(part_motion(self.out), {})  # a run without frames: the page simulates instead


if __name__ == "__main__":
    unittest.main()

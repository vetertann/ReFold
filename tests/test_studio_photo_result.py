"""Offline checks for the emitted photo endpoint and honest live outcome labels."""

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from relate_hybrid import studio


class PhotoResult(unittest.TestCase):
    def test_photo_endpoint_retains_emitted_body_attitude(self):
        # A vertical emitted torso must remain vertical even though Relate's
        # corresponding tree pose is horizontal. No model or constructor runs.
        paper = [[0, 0], [1, 0], [1, 1], [0, 1]]
        emitted_camera = [[0, 0, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1]]
        pieces = [{"paper": paper, "xyz": [[u * 10, v * 10, 0] for u, v in paper]}]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "vlm").mkdir()
            for name, data in {
                "request.json": {"square_grid": 10},
                "vlm/report.json": {"photo_first_pose": True, "initial_pose_source": "photo"},
                "vlm/original_branch_pose_state.json": {"photo_world_orientation": {"az": 0, "el": 90}},
                "vlm/trace.json": [],
                "vlm/shaped.fold": {"material_vertices_coords_exact": paper, "faces_owner": ["torso"],
                    "vertices_coords": emitted_camera, "faces_vertices": [[0, 1, 2, 3]], "edges_lineage": []},
            }.items():
                (run / name).write_text(json.dumps(data))
            reduced = studio.reduce_shaping(run)
            shown = studio.part_shaping(reduced, pieces)["shaping"]
        # The browser's up() changes coordinate convention only.
        endpoint = [[x, z, -y] for x, y, z in shown["end"]]
        self.assertEqual(endpoint, [[c * 10 for c in v] for v in emitted_camera])
        self.assertEqual(shown["start"], pieces[0]["xyz"])
        self.assertFalse(shown["fit"]["endpoint_rotation_fitted"])
        self.assertEqual(shown["initial_pose_source"], "photo")

    def test_incomplete_candidate_keeps_geometry_and_photo_evidence_separate(self):
        report = {"accepted": False, "run_completed": False, "geometric_pose_accepted": False,
                  "verification": {"valid": True}, "status": "REJECTED", "reason": "Provider failed"}
        worker = {"status": "PROVIDER_FAILED", "pose_finished": False,
                  "model_assessed_visual_outcome": "unresolved"}
        result = studio.part_outcome(report, worker, photo=True, retained=True)["outcome"]
        self.assertTrue(result["geometry_verified"])
        self.assertTrue(result["retained_candidate"])
        self.assertFalse(result["accepted"])
        self.assertFalse(result["pose_finished"])
        self.assertEqual(result["worker_status"], "PROVIDER_FAILED")

    @unittest.skipUnless(shutil.which("node"), "needs Node.js for result captions")
    def test_page_distinguishes_completion_from_photo_acceptance(self):
        html = studio.TEMPLATE.read_text()
        helper = html.split("function outcomeSummary(o) {", 1)[1].split("\n}", 1)[0]
        script = "function outcomeSummary(o) {" + helper + "\n}\n" + '''
const incomplete = outcomeSummary({accepted:false, run_completed:false, retained_candidate:true,
  geometry_verified:true, photo:true, pose_finished:false, worker_status:"PROVIDER_FAILED"});
if (!incomplete.title.includes("incomplete") || !incomplete.text.includes("geometry verified")
    || !incomplete.text.includes("posing did not reach") || !incomplete.text.includes("PROVIDER_FAILED")) throw Error(JSON.stringify(incomplete));
const unresolved = outcomeSummary({accepted:true, run_completed:true, geometry_verified:true, photo:true,
  target_accepted:false, model_assessed_visual_outcome:"unresolved"});
if (unresolved.title !== "Photo match unresolved") throw Error(JSON.stringify(unresolved));
const met = outcomeSummary({accepted:true, run_completed:true, geometry_verified:true, photo:true,
  pose_finished:true, target_accepted:true, model_assessed_visual_outcome:"met"});
if (!met.title.includes("accepted by model review") || !met.text.includes("separate tree pose")) throw Error(JSON.stringify(met));
const missingHandoff = outcomeSummary({accepted:true, run_completed:true, geometry_verified:true, photo:true,
  pose_finished:false, target_accepted:true, model_assessed_visual_outcome:"met"});
if (missingHandoff.title !== "Photo match unresolved") throw Error(JSON.stringify(missingHandoff));
'''
        result = subprocess.run(["node"], input=script, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_done_event_carries_incomplete_retained_candidate(self):
        spec = importlib.util.spec_from_file_location("relate_hybrid._live_outcome_test", HERE / "relate_hybrid/live.py")
        live = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, {"relate_hybrid.run": Mock()}):
            spec.loader.exec_module(live)
        with tempfile.TemporaryDirectory() as tmp:
            job = live.Job(tmp, "a shape")
            (job.hybrid / "vlm").mkdir(parents=True)
            (job.hybrid / "report.json").write_text(json.dumps({"accepted": False,
                "run_completed": False, "verification": {"valid": True}, "reason": "Provider failed"}))
            (job.hybrid / "vlm" / "shaped.fold").write_text("{}")
            (job.hybrid / "vlm" / "report.json").write_text(json.dumps({"status": "PROVIDER_FAILED"}))
            job.relate, job.motion, job.pieces = Mock(), Mock(), [Mock()]
            proc = Mock()
            proc.poll.return_value = 1
            with patch.object(live, "command", return_value=(["unused"], {})), \
                    patch.object(live.subprocess, "Popen", return_value=proc) as launch, \
                    patch.object(live.studio, "reduce_shaping", return_value={}), \
                    patch.object(live.studio, "part_shaping", return_value={"shaping": {"end": []}}):
                job._drive()
                launch.call_args.kwargs["stdout"].close()
            done = job.events[-1]
            self.assertEqual(done["type"], "done")
            self.assertFalse(done["accepted"])
            self.assertTrue(done["retained_candidate"])
            self.assertTrue(done["geometry_verified"])
            self.assertEqual(done["worker_status"], "PROVIDER_FAILED")


if __name__ == "__main__":
    unittest.main()

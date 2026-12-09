"""A live run solves its fold animation alongside Relate, and reports a failure instead of hanging the page.

Runs the optional COrigami Act I solver in the configured generator environment, as the live server
does; skipped when that checkout is missing. Configuration and fallback checks call no model.
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from relate_hybrid import live

spec = importlib.util.spec_from_file_location("_act1_config_test", HERE / "motion" / "act1.py")
motion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(motion)


class MotionConfiguration(unittest.TestCase):
    def test_missing_checkout_reports_configuration(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"REFOLD_CORIGAMI_ROOT": tmp}):
            with self.assertRaisesRegex(SystemExit, "REFOLD_CORIGAMI_ROOT"):
                motion.load_solver()

    def test_explicit_checkout_overrides_enclosing_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "scripts" / "optimize_act1_lm.py").write_text("# configured solver\n")
            with patch.dict(os.environ, {"REFOLD_CORIGAMI_ROOT": str(root)}), patch.dict(
                    sys.modules, {"optimize_act1_lm": type(sys)("optimize_act1_lm"), "numpy": type(sys)("numpy")}):
                motion.load_solver()
            self.assertEqual(motion.VENDOR, root.resolve())
            sys.path.remove(str(root.resolve() / "scripts"))

    def test_missing_motion_python_reports_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = live.Job(tmp, "branching shape")
            with patch.object(live, "PYTHON", Path(tmp) / "missing-python"):
                job._solve_motion()
            parts = [e["data"] for e in job.events if e["type"] == "part" and e["stage"] == "motion"]
            self.assertEqual(len(parts), 1)
            self.assertIn("motion_error", parts[0])


CORIGAMI = Path(os.environ.get("REFOLD_CORIGAMI_ROOT", HERE / "engine" / "vendor" / "origami-design"))


@unittest.skipUnless(live.PYTHON.exists() and (CORIGAMI / "scripts" / "optimize_act1_lm.py").is_file(),
                     "needs the configured generator Python and COrigami checkout")
class LiveMotion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.job = live.Job(self.tmp.name, "cat")

    def tearDown(self):
        self.tmp.cleanup()

    def motion_part(self):
        parts = [e for e in self.job.events if e["type"] == "part" and e["stage"] == "motion"]
        self.assertEqual(len(parts), 1)
        return parts[0]["data"]

    def test_signed_pattern_gets_forward_frames(self):
        shutil.copytree(HERE / "demo" / "cat" / "base", self.job.hybrid / "base")
        self.job._solve_motion()
        motion = self.motion_part()["act1"]
        self.assertIn(motion["strategy"], live.MOTION_STRATEGIES.split(","))
        self.assertTrue(motion["within_gate"])
        self.assertEqual(len(motion["act1DeltaQ"]) % (2 * 3 * motion["nV"]), 0)

    def test_missing_pattern_reports_an_error(self):
        self.job.hybrid.mkdir()
        self.job._solve_motion()
        self.assertIn("motion_error", self.motion_part())  # the page falls back to its own simulation

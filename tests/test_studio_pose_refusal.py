"""The pose part displays refusals without turning them into replayable folds."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relate_hybrid import studio


class PoseRefusalDisplay(unittest.TestCase):
    def test_retained_fold_and_refused_branch_are_separate_and_historical_rows_work(self):
        retained = dict(k=0, b="leg", how="tilt", turn=30, split=1, turned=2,
                        axis=[0, 1, 0], apt=[0, 0, 0])
        graph = Mock(log=[])
        graph.run.side_effect = [[], [retained], [], [retained]]
        refusal = dict(branch="left_foot", accepted=False, rolled_back=True,
                       refusal="material seam would separate", turned=3,
                       seams={"torn": 2, "shared_points": 5, "max_gap": 0.25})
        report = {"folds": [{"branch": "leg", "accepted": True}, refusal, refusal]}
        part = studio.part("pose", graph, report)
        self.assertEqual([f["b"] for f in part["folds"]], ["leg"])
        self.assertEqual(part["pose_attempts"], {"accepted_folds": 1, "refused_fold_attempts": 2,
                                                "total_fold_attempts": 3})
        self.assertEqual(part["pose_refusals"], [dict(branch="left_foot", rolled_back=True,
            refusal="material seam would separate", turned=3, fold_attempts=2,
            seams={"torn": 2, "shared_points": 5, "max_gap": 0.25})])
        historical = studio.part("pose", graph, {"folds": [{"branch": "leg"}]})
        self.assertEqual(historical["pose_refusals"], [])
        self.assertEqual(historical["pose_attempts"]["refused_fold_attempts"], 0)
        if shutil.which("node"):
            html = studio.TEMPLATE.read_text()
            body = html.split("function poseRefusalText(row) {", 1)[1].split("\n}", 1)[0]
            script = 'const nice = s => s.replaceAll("_", " ");\nfunction poseRefusalText(row) {' + body + '\n}\n'
            script += 'const text = poseRefusalText(' + json.dumps(part["pose_refusals"][0]) + ');\n'
            script += '''for (const expected of ["left foot", "rolled back", "2 shared material points", "0.25 grid units"]) {
if (!text.includes(expected)) throw Error(text);
}
if (!poseRefusalText({branch:"foot", refusal:"no paper moved", turned:0}).includes("no paper moved")) throw Error("missing no-op refusal");
'''
            checked = subprocess.run(["node"], input=script, text=True, capture_output=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)


if __name__ == "__main__":
    unittest.main()

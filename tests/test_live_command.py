"""Check live launcher arguments without starting a generator or calling a model."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

# Command assembly needs no database. Load a private copy with the run backend
# mocked, so this test also works in the main environment without relate-db.
spec = importlib.util.spec_from_file_location("relate_hybrid._live_command_test", HERE / "relate_hybrid/live.py")
live = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"relate_hybrid.run": Mock()}):
    spec.loader.exec_module(live)


class LiveCommand(unittest.TestCase):
    def test_external_generator_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "generator"
            (root / "scripts").mkdir(parents=True)
            (root / "scripts" / "run_native_generator.py").write_text("# external generator\n")
            python = Path(tmp) / "custom-python"
            python.symlink_to(sys.executable)
            env = {"REFOLD_GENERATOR_ROOT": str(root), "REFOLD_GENERATOR_PYTHON": str(python)}
            configured = importlib.util.module_from_spec(spec)
            with patch.dict(os.environ, env), patch.dict(sys.modules, {"relate_hybrid.run": Mock()}):
                spec.loader.exec_module(configured)
            cmd, _ = configured.command("branching shape", Path(tmp) / "output")
            self.assertEqual(cmd[:2], [str(python), str(root.resolve() / "scripts" / "run_native_generator.py")])
            self.assertEqual(configured.REPO, root.resolve())

    def test_missing_external_generator_is_clear_and_replay_needs_neither_dependency(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(live, "HERE", root), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(live.generator_root(), root / "engine")
            with patch.object(live, "GENERATOR", root / "missing.py"), patch.object(live, "PYTHON", root / "missing-python"):
                with self.assertRaisesRegex(RuntimeError, "REFOLD_GENERATOR_ROOT"):
                    live.command("branching shape", root / "out")
                with patch.object(live, "REPLAY", (root / "saved", root / "generation")):
                    cmd, env = live.command("branching shape", root / "out")
                    self.assertEqual(cmd[0], sys.executable)
                    self.assertEqual(env["PYTHONPATH"], str(HERE))

    def test_default_uses_bundled_engine_even_inside_parent_checkout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            (root / "scripts" / "run_native_generator.py").write_text("# generator\n")
            with patch.object(live, "HERE", root / "nested" / "studio"), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(live.generator_root(), root / "nested" / "studio" / "engine")

    @unittest.skipUnless(shutil.which("node"), "needs Node.js for the page request helper")
    def test_page_omits_auto_grid_and_sends_numeric_fixed_grid(self):
        html = (HERE / "relate_hybrid" / "studio_template.html").read_text()
        helper = next(line for line in html.splitlines() if line.startswith("const paperRequest ="))
        script = 'let selected = ""; const $ = () => ({value: selected});\n' + helper + '''
for (const [value, expected] of [["", {}], ["24", {grid:24}], ["32", {grid:32}]]) {
  selected = value;
  if (JSON.stringify(paperRequest()) !== JSON.stringify(expected)) throw Error("wrong paper request: " + value);
}
'''
        checked = subprocess.run(["node"], input=script, text=True, capture_output=True)
        self.assertEqual(checked.returncode, 0, checked.stderr)

    def test_ingest_and_studio_use_artifact_square_and_preserve_requested_square(self):
        from relate_hybrid.ingest import ingest_run
        # Reuse emitted 24-grid cat artifacts; only add original-size provenance.
        source = HERE / "demo" / "cat"
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("tree.json", "base", "pose", "material-binding.json"):
                (run / name).symlink_to(source / name)
            request = json.loads((source / "request.json").read_text())
            request["requested_square_grid"] = 16
            request["packing_attempts"] = [{"square_grid": 16, "status": "REJECTED"},
                                           {"square_grid": 24, "status": "SIGNED_CANDIDATE"}]
            (run / "request.json").write_text(json.dumps(request))
            graph = Mock()
            ingest_run(graph, run)
            params = graph.run.call_args_list[0].args[1]
            self.assertEqual((params["requested"], params["n"]), (16, 24))
            self.assertEqual(json.loads(params["attempts"]), request["packing_attempts"])
            packed = live.studio.part_packing(run)
            self.assertEqual((packed["requested_square_grid"], packed["square_grid"], packed["grid"]), (16, 24, 24))

    def test_prompt_and_photo_opt_in_to_folded_attachments(self):
        output = Path("unused-output")
        with patch.object(live, "REPLAY", None), patch.object(live.subprocess, "Popen") as launch:
            for photo in (None, Path("reference.jpg")):
                with self.subTest(photo=photo):
                    cmd, _ = live.command("a branching shape", output, photo=photo)
                    self.assertEqual(cmd[:2], [str(live.PYTHON), str(live.GENERATOR)])
                    self.assertEqual(cmd.count("--folded-attachments"), 1)
                    self.assertEqual(cmd[cmd.index("--base-algorithm") + 1], "native")
                    self.assertEqual(cmd[cmd.index("--prompt") + 1], "a branching shape")
                    self.assertEqual(cmd[cmd.index("--output") + 1], str(output))
                    self.assertEqual(cmd[cmd.index("--grid") + 1], "24")
                    self.assertEqual(cmd[cmd.index("--fallback-grid") + 1], "32")
                    if photo:
                        self.assertEqual(cmd[cmd.index("--shaper-reference-image") + 1], str(photo))
                        self.assertIn("--photo-first-pose", cmd)
                        self.assertNotIn("--position-from-tree", cmd)
                        self.assertIn("--detail-shaping", cmd)
                    else:
                        self.assertNotIn("--shaper-reference-image", cmd)
            launch.assert_not_called()

    def test_explicit_grid_stays_fixed_including_24(self):
        with patch.object(live, "REPLAY", None):
            for grid in (24, 32):
                with self.subTest(grid=grid):
                    cmd, _ = live.command("branching shape", Path("unused"), grid=grid)
                    self.assertEqual(cmd[cmd.index("--grid") + 1], str(grid))
                    self.assertNotIn("--fallback-grid", cmd)
        self.assertIsNone(live.read_grid({}))
        self.assertEqual(live.read_grid({"grid": 24}), 24)
        for grid in (None, True, 1, 24.0, "24"):
            with self.subTest(invalid=grid), self.assertRaises(ValueError):
                live.read_grid({"grid": grid})

    def test_replay_bypasses_generator_and_grid_fallback(self):
        with patch.object(live, "REPLAY", (Path("saved-run"), Path("generation"))):
            cmd, _ = live.command("branching shape", Path("unused"))
        self.assertIn("--replay-copy", cmd)
        self.assertNotIn("--fallback-grid", cmd)
        self.assertNotIn(str(live.GENERATOR), cmd)

    def test_replay_subprocess_copies_saved_artifacts_outside_generator(self):
        source = HERE / "demo" / "cat"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(live, "REPLAY", (source, source / "tree-generation")):
                cmd, env = live.command("branching shape", root / "copied")
            # The worker uses the same public copy function, with waits disabled for this check.
            cmd = [cmd[0], "-c", "from relate_hybrid.live import replay_copy; import sys; "
                   "replay_copy(*sys.argv[1:], pace=0)", *cmd[-3:]]
            done = subprocess.run(cmd, cwd=root, env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual((root / "copied" / "base" / "base.fold").read_bytes(),
                             (source / "base" / "base.fold").read_bytes())

    def test_fast_fallback_updates_size_after_tree_without_progress_event(self):
        """The retry finishes between polls; its saved request still reaches the page."""
        with tempfile.TemporaryDirectory() as tmp:
            job = live.Job(tmp, "branching shape")
            h = job.hybrid
            (h / "tree-generation").mkdir(parents=True)
            (h / "tree-generation" / "generation.json").write_text('{"model":"mock"}')
            (h / "tree.json").write_text(json.dumps({"root": "root", "children": []}))
            (h / "request.json").write_text(json.dumps({"square_grid": 24, "requested_square_grid": 24}))
            attempts = [{"square_grid": 24, "status": "RESOURCE_UNKNOWN", "reason": "work limit"},
                        {"square_grid": 32, "status": "SIGNED_CANDIDATE"}]
            calls = 0

            def poll():
                nonlocal calls
                calls += 1
                if calls == 1:
                    return None
                (h / "request.json").write_text(json.dumps({"square_grid": 32, "requested_square_grid": 24,
                                                           "packing_attempts": attempts}))
                return 0

            proc = Mock()
            proc.poll.side_effect = poll
            with patch.object(live.subprocess, "Popen", return_value=proc) as launch, patch.object(live.time, "sleep"):
                job._drive()
                launch.call_args.kwargs["stdout"].close()
            parts = [e for e in job.events if e["type"] == "part"]
            self.assertEqual([e["data"]["square_grid"] for e in parts if e["stage"] == "square"], [24, 32])
            self.assertEqual([e["data"]["square_grid"] for e in parts if e["stage"] == "tree"], [24])
            self.assertEqual(parts[-1]["data"]["requested_square_grid"], 24)
            self.assertEqual(parts[-1]["data"]["packing_attempts"], attempts)


if __name__ == "__main__":
    unittest.main()

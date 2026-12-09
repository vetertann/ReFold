"""ReFold live: serve the studio and fold new prompts while the page watches.

    python -m relate_hybrid.live            # then open http://127.0.0.1:8757

The page offers the bundled demos, and a prompt with an optional photo. A new prompt runs the
bundled hybrid generator (engine/scripts/run_native_generator.py): the VLM writes the tree,
P57 packs, creases and signs the square, and with a photo the VLM
poses and shapes it. As soon as the signed crease pattern exists, Relate folds, layers, solves and
poses it in a new graph, alongside the hybrid's VLM shaping. Each finished stage is sent to the page
as an event, and the page animates it.

A live run calls a VLM provider: Nebius (the default), OpenRouter or OpenAI. Its token and model
come from the environment or the project's .env (NEBIUS_API_KEY, OPENROUTER_API_KEY,
OPENAI_API_KEY and their _MODEL), read by the hybrid's own client, never by this server. The page's
settings can name a provider, model and token for its runs: the server passes them to that run's
environment, where they win over .env, and never writes them anywhere. Runs are kept under
out/serve/<start time>/live/ for inspection; they are not added to the demos. The server listens on
127.0.0.1 only and runs one fold at a time. Packing gets a work allowance of WORK_LIMIT steps.

REFOLD_GENERATOR_ROOT can select an external generator checkout; REFOLD_GENERATOR_PYTHON selects
its Python executable. This folder's .venv is preferred when present, otherwise the current
interpreter is used. Bundled demos and saved replays need no generator. REFOLD_CORIGAMI_ROOT can
select an external COrigami motion checkout.
"""

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import studio

HERE = Path(__file__).resolve().parents[1]


def generator_root():
    """The bundled engine, unless an external checkout is explicitly configured."""
    configured = os.environ.get("REFOLD_GENERATOR_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return HERE / "engine"


REPO = generator_root()
GENERATOR = REPO / "scripts" / "run_native_generator.py"
MOTION = HERE / "motion" / "act1.py"   # COrigami's Act I solver, for the fold animation
MOTION_STRATEGIES = "fwd_unif,fwd_nest"   # its forward strategies: the ones that reach the base
PYTHON = Path(os.environ.get("REFOLD_GENERATOR_PYTHON") or
              (HERE / ".venv" / "bin" / "python" if (HERE / ".venv" / "bin" / "python").is_file()
               else sys.executable)).expanduser().absolute()
PHOTO_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
MAX_PHOTO = 12 * 1024 * 1024
WALL_SECONDS = 3600
WORK_LIMIT = 30_000_000
# The generator client's provider token variables.
PROVIDER_KEYS = {"nebius": "NEBIUS_API_KEY", "openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY"}


REPLAY = None  # (run dir, tree-generation dir): replay a saved run instead of calling the model; for checks


def command(prompt, hybrid_dir, photo=None, grid=None, vlm=None):
    """The hybrid's complete run from a prompt, or a saved replay."""
    if REPLAY:
        return [sys.executable, "-m", "relate_hybrid.live", "--replay-copy", str(REPLAY[0]), str(REPLAY[1]),
                str(hybrid_dir)], dict(os.environ, PYTHONPATH=str(HERE))
    if not GENERATOR.is_file():
        raise RuntimeError("The bundled generator is missing from engine/scripts/run_native_generator.py. "
                           "Restore the engine folder or set REFOLD_GENERATOR_ROOT to an external checkout "
                           "containing scripts/run_native_generator.py. "
                           "Bundled demos and --replay work without it.")
    if not PYTHON.is_file():
        raise RuntimeError("The generator Python executable is missing; set REFOLD_GENERATOR_PYTHON "
                           "to a Python executable with the generator's dependencies installed.")
    cmd = [str(PYTHON), str(GENERATOR), "--prompt", prompt, "--grid", str(24 if grid is None else grid), "--grid-scale", "1",
           "--base-algorithm", "native", "--folded-attachments", "--shape", "--packing-work-limit", str(WORK_LIMIT),
           "--wall-seconds", str(WALL_SECONDS), "--output", str(hybrid_dir)]
    if grid is None:
        cmd += ["--fallback-grid", "32"]
    if photo:
        cmd += ["--shaper-reference-image", str(photo), "--photo-first-pose", "--detail-shaping", "--max-steps", "6"]
    # Apply the same call settings to tree generation and VLM shaping.
    # SHAPER_BRANCH_BEND lets photo posing bend a branch partway along it (P57's bend_along_branch)
    env = dict(os.environ, PYTHONHASHSEED="0", SHAPER_VLM_REASONING_EFFORT="low",
               SHAPER_VLM_MAX_TOKENS="30000", SHAPER_VLM_TIMEOUT_SECONDS="660", SHAPER_BRANCH_BEND="1")
    vlm = vlm or {}
    if vlm.get("provider"):
        # The page's choice. The environment wins over .env; the generic model and base URL are set
        # (empty unless given) so that .env's generic ones cannot steer this provider.
        env.update(SHAPER_VLM_PROVIDER=vlm["provider"], SHAPER_VLM_MODEL=vlm.get("model") or "", SHAPER_VLM_BASE_URL="")
        if vlm.get("api_key"):
            env[PROVIDER_KEYS[vlm["provider"]]] = vlm["api_key"]
    elif vlm.get("model"):
        env["SHAPER_VLM_MODEL"] = vlm["model"]
    return cmd, env


def read_vlm(raw):
    """The page's VLM settings, checked: provider, model and token, each optional (a token needs a provider)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("the VLM settings must be an object")
    provider = str(raw.get("provider") or "").strip().lower()
    model = str(raw.get("model") or "").strip()
    key = str(raw.get("api_key") or "").strip()
    if provider and provider not in PROVIDER_KEYS:
        raise ValueError("the VLM provider must be Nebius, OpenRouter or OpenAI")
    if model and not re.fullmatch(r"[\w.:/@+-]{1,200}", model):
        raise ValueError("the model name has characters a model name does not use")
    if key and not provider:
        raise ValueError("choose a provider for the API token")
    if key and not re.fullmatch(r"[\x21-\x7e]{8,512}", key):
        raise ValueError("the API token does not look like a token")
    return {k: v for k, v in (("provider", provider), ("model", model), ("api_key", key)) if v}


def _json(path):
    """A finished JSON file, or None while it is missing or still being written."""
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def read_grid(body):
    """An omitted grid permits the default retry; an explicit grid is fixed."""
    if "grid" not in body:
        return None
    grid = body["grid"]
    if isinstance(grid, bool) or not isinstance(grid, int) or grid < 2:
        raise ValueError("the grid must be an integer of at least 2")
    return grid


class Job:
    def __init__(self, root, prompt, photo=None, vlm=None, grid=None):
        self.id = time.strftime("%Y%m%d-%H%M%S")
        self.dir = Path(root) / self.id
        self.dir.mkdir(parents=True)
        self.hybrid = self.dir / "hybrid"
        self.prompt, self.photo = prompt, photo
        self.grid = grid
        self.vlm = vlm or {}   # in memory only: its token is never written or sent back
        self.events, self.cond = [], threading.Condition()
        self.finished, self.cancelled = False, False
        self.started = time.monotonic()
        self.proc = None
        self.pieces = None
        self.relate = None
        self.relate_error = None
        self.motion = None

    # -- events
    def emit(self, kind, **body):
        with self.cond:
            self.events.append({"type": kind, "t": round(time.monotonic() - self.started, 1), **body})
            self.cond.notify_all()

    def part(self, stage, data):
        self.emit("part", stage=stage, data=data)

    def end(self, kind, **body):
        self.emit(kind, **body)
        with self.cond:
            self.finished = True
            self.cond.notify_all()

    # -- the run
    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def cancel(self):
        self.cancelled = True
        self._kill()

    def _kill(self):
        # The generator forks a worker in its own session; both carry the run's unique folder in argv.
        subprocess.run(["pkill", "-TERM", "-f", str(self.hybrid)], check=False)

    def _run(self):
        try:
            self._drive()
        except Exception as error:  # report every failure on the page, never hang it
            traceback.print_exc()
            self.end("failed", where="server", reason=f"{type(error).__name__}: {error}")
        finally:
            if self.proc and self.proc.poll() is None:
                self._kill()

    def _drive(self):
        if self.photo:
            self.part("photo", studio.part_photo(self.photo))
        cmd, env = command(self.prompt, self.hybrid, self.photo, grid=self.grid, vlm=self.vlm)
        log = (self.dir / "hybrid.log").open("w")
        self.proc = subprocess.Popen(cmd, cwd=HERE if REPLAY else REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.emit("status", who="model", text="Prompt sent: the VLM writes the tree")
        sent, stage, square = set(), None, None
        while True:
            done = self.proc.poll() is not None
            h = self.hybrid
            prog = _json(h / "progress.json")
            if prog and prog.get("stage") != stage:
                stage = prog["stage"]
                self.emit("status", who="p57", stage=stage, text=STAGE_TEXT.get(stage, stage.replace("_", " ")))
            # Request metadata survives a fallback even if its short progress stage passed
            # between polls. Resend it separately from the tree, which was already shown.
            request = _json(h / "request.json")
            if request:
                current_square = studio.part_square(h, request)
                if current_square != square:
                    self.part("square", current_square)
                    square = current_square
            if "tree" not in sent and _json(h / "tree.json") and _json(h / "tree-generation" / "generation.json"):
                self.part("prompt", studio.part_prompt(h))
                self.part("tree", studio.part_tree(h))
                sent.add("tree")
            if ("packing" not in sent and _json(h / "base" / "native_packing.json") and
                    (_json(h / "material.json") or _json(h / "material-binding.json"))):
                self.part("packing", studio.part_packing(h))
                sent.add("packing")
            if (self.relate is None and "packing" in sent and _json(h / "pose" / "signed_base.fold")
                    and _json(h / "request.json")):
                self.relate = threading.Thread(target=self._fold_in_relate, daemon=True)
                self.relate.start()
                self.motion = threading.Thread(target=self._solve_motion, daemon=True)
                self.motion.start()
            if done or self.cancelled:
                break
            time.sleep(0.4)
        if self.cancelled:
            self.end("failed", where="user", reason="stopped")
            return
        report = _json(self.hybrid / "report.json") or {}
        retained = (self.hybrid / "vlm" / "shaped.fold").exists()
        outcome = studio.part_outcome(report, _json(self.hybrid / "vlm" / "report.json"),
                                      photo=bool(self.photo), retained=retained)["outcome"]
        if self.relate is None:
            self.end("failed", where="hybrid", stage=report.get("stage"),
                     reason=report.get("reason") or "the hybrid stopped before a signed crease pattern")
            return
        self.part("outcome", {"outcome": outcome})
        self.relate.join()
        self.motion.join()
        if self.relate_error:
            self.end("failed", where="relate", reason=self.relate_error)
            return
        if retained and self.pieces:
            self.part("shaping", studio.part_shaping(studio.reduce_shaping(self.hybrid), self.pieces))
        self.end("done", **outcome)

    def _solve_motion(self):
        """COrigami's Act I solver on the signed crease pattern, alongside Relate, for the fold animation."""
        self.emit("status", who="anim", text="Computing the fold animation")
        target = self.dir / "motion" / "act1.json"
        # the run folder is in argv, so cancelling the run (_kill) stops this too
        try:
            done = subprocess.run([str(PYTHON), str(MOTION), str(self.hybrid), "--strategies", MOTION_STRATEGIES,
                                   "--out", str(target)], cwd=HERE, capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONHASHSEED="0"))
        except OSError as error:
            done = subprocess.CompletedProcess([], 1, "", f"The motion Python could not start: {error}")
        (self.dir / "motion.log").write_text(done.stdout + done.stderr)
        if done.returncode or not target.exists():
            reason = (done.stderr.strip().splitlines() or ["no frames"])[-1]
            self.part("motion", {"motion_error": reason})   # the page falls back to its own simulation
            self.emit("status", who="anim", text="No fold animation from the solver: the page simulates the fold")
        else:
            data = studio.part_motion(self.dir)
            self.part("motion", data)
            a = data["act1"]
            self.emit("status", who="anim", text=f"Fold animation ready: {len(a['act1DeltaQ']) // (6 * a['nV'])} frames, "
                                                 f"edges stretch up to {a['readback']['max_edge_stretch_pct']}%")

    def _fold_in_relate(self):
        self.emit("status", who="relate", text="Signed crease pattern ready: Relate computes its base, layers and tree pose alongside P57")

        def on_stage(stage, g, report):
            data = studio.part(stage, g, report)
            if stage == "pose":
                self.pieces = data["pieces"]
            self.part(stage, data)
        try:
            from .run import build

            ref = self.hybrid / "pose"
            build(self.hybrid, self.dir / "relate", reference=ref if (ref / "base-layer-certificate.json").exists()
                  else None, on_stage=on_stage, page=False, name="fold")
        except Exception as error:
            traceback.print_exc()
            self.relate_error = f"{type(error).__name__}: {error}"


STAGE_TEXT = {
    "tree_generation": "The VLM is writing the tree",
    "construct_signed_base": "P57 packs the square and signs the crease pattern",
    "packing_grid_fallback": "P57 retries the same tree on a 32 × 32 square after 24 × 24 packing did not succeed",
    "material_readback": "P57 reads back which branch owns each piece of paper",
    "native_base_proof_and_replay": "P57 proves the base's layers",
    "vlm_shape": "The VLM poses and shapes the paper against the photo",
    "independent_vlm_mesh_readback": "P57 measures the shaped paper",
    "shape_and_verify": "P57 poses the paper itself and verifies it",
}


class Studio:
    def __init__(self, out, demos):
        self.out = Path(out)
        self.page = studio.page(demos, live=True).encode()
        self.jobs, self.lock = {}, threading.Lock()

    def busy(self):
        return any(not j.finished for j in self.jobs.values())


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, kind="application/json"):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, app.page, "text/html; charset=utf-8")
            m = re.fullmatch(r"/api/runs/([\w-]+)/events", self.path)
            if m and m.group(1) in app.jobs:
                return self._events(app.jobs[m.group(1)])
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/api/runs":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > MAX_PHOTO * 2:
                    raise ValueError("request too large")
                body = json.loads(self.rfile.read(n))
                prompt = " ".join(str(body.get("prompt", "")).split())
                if not 1 <= len(prompt) <= 120:
                    raise ValueError("the prompt must be 1 to 120 characters")
                vlm = read_vlm(body.get("vlm"))
                grid = read_grid(body)
                photo = body.get("photo")
                if photo:
                    head, _, b64 = photo.partition(",")
                    kind = head.removeprefix("data:").removesuffix(";base64")
                    if kind not in PHOTO_TYPES or not head.endswith(";base64"):
                        raise ValueError("the photo must be a PNG, JPEG or WebP image")
                    raw = base64.b64decode(b64, validate=True)
                    if len(raw) > MAX_PHOTO:
                        raise ValueError("the photo is larger than 12 MB")
            except (ValueError, TypeError) as error:
                return self._send(400, {"error": str(error)})
            with app.lock:
                if app.busy():
                    return self._send(409, {"error": "a fold is already running; one at a time"})
                job = Job(app.out / "live", prompt, vlm=vlm, grid=grid)
                if photo:
                    job.photo = job.dir / ("photo" + PHOTO_TYPES[kind])
                    job.photo.write_bytes(raw)
                app.jobs[job.id] = job
            job.start()
            self._send(201, {"id": job.id})

        def do_DELETE(self):
            m = re.fullmatch(r"/api/runs/([\w-]+)", self.path)
            if not m or m.group(1) not in app.jobs:
                return self._send(404, {"error": "not found"})
            app.jobs[m.group(1)].cancel()
            self._send(200, {"ok": True})

        def _events(self, job):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            i = 0
            try:
                while True:
                    with job.cond:
                        if i >= len(job.events) and not job.finished:
                            job.cond.wait(15)
                        new, finished = job.events[i:], job.finished
                    for e in new:
                        self.wfile.write(f"data: {json.dumps(e, separators=(',', ':'))}\n\n".encode())
                    i += len(new)
                    if not new:
                        self.wfile.write(b": still working\n\n")
                    self.wfile.flush()
                    if finished and i >= len(job.events):
                        return
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def replay_copy(src, generation, out, pace=1.0):
    """Write a saved run's files into out in the order and rough rhythm a live run writes them."""
    import shutil
    src, out = Path(src), Path(out)
    out.mkdir(parents=True)

    def stage(name):
        tmp = out / "progress.json.tmp"
        tmp.write_text(json.dumps({"stage": name, "accepted": False}))
        tmp.replace(out / "progress.json")

    def copy(rel, wait):
        time.sleep(wait * pace)
        a, b = src / rel, out / rel
        (shutil.copytree if a.is_dir() else shutil.copy2)(a, b)

    stage("tree_generation")
    time.sleep(4 * pace)
    shutil.copytree(generation, out / "tree-generation")
    copy("tree.json", 0.2)
    copy("request.json", 0)
    stage("construct_signed_base")
    copy("base", 5)
    stage("material_readback")
    copy("material.json" if (src / "material.json").exists() else "material-binding.json", 1.5)
    vlm = (src / "vlm" / "shaped.fold").exists()
    stage("native_base_proof_and_replay" if vlm else "shape_and_verify")
    copy("pose", 2)
    if vlm:
        stage("vlm_shape")
        copy("vlm", 20)
        stage("independent_vlm_mesh_readback")
    time.sleep(2 * pace)
    if (src / "report.json").exists():
        shutil.copy2(src / "report.json", out / "report.json")
    else:  # some saved runs keep only their artifacts
        (out / "report.json").write_text(json.dumps({"accepted": True, "status": "REPLAYED", "stage": "complete"}))


def main(argv=None):
    global REPLAY
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8757)
    ap.add_argument("--out", type=Path, default=HERE / "out" / "serve")
    ap.add_argument("--replay", nargs=2, type=Path, metavar=("RUN", "TREE_GENERATION"),
                    help="for checks: replay a saved hybrid run (and its tree-generation folder) instead of "
                         "calling the model; Relate still folds it live")
    ap.add_argument("--replay-copy", nargs=3, type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.replay_copy:
        return replay_copy(*args.replay_copy)
    REPLAY = args.replay
    out = args.out / time.strftime("%Y%m%d-%H%M%S")
    print("folding the bundled demos in Relate ...", flush=True)
    app = Studio(out, studio.build_demos(out / "demos"))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(app))
    server.daemon_threads = True

    def stop(*_):
        for j in app.jobs.values():
            if not j.finished:
                j.cancel()
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    print(f"ReFold: http://127.0.0.1:{args.port}  (live runs under {out / 'live'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        stop()


if __name__ == "__main__":
    main()

"""
VLM Worker — runs the VLM in its own OS process so GPU inference never
blocks the Webots control loop (the cause of the ~2 FPS in MARK1).

Main process (Webots controller)            Worker process (GPU)
  every step: poll results (non-blocking)  <-  ("status", "ready"|"error", info)
  when idle:  send latest frame request    ->  infer on cuda:0
                                           <-  ("result", tag, response_dict)

Only one request is in flight at a time; the controller always sends its
freshest frame, so the VLM never works on a stale backlog.
"""

import os
import sys
import time
import queue
import logging
import multiprocessing as mp

logger = logging.getLogger("VLMWorker")


def _detector_main(req_q, res_q, latency):
    """GPU process for the `yolo` baseline: a classic person detector, no VLM."""
    try:
        from detector import PersonDetector
        det = PersonDetector()
        res_q.put(("status", "ready", {"backend": det.name}))
    except Exception as e:
        res_q.put(("status", "error", f"{type(e).__name__}: {e}"))
        return
    parent = mp.parent_process()
    while True:
        try:
            req = req_q.get(timeout=1.0)
        except queue.Empty:
            if parent is not None and not parent.is_alive():
                break
            continue
        if req is None:
            break
        tag, frame_rgb, mode, command = req
        if latency > 0:
            time.sleep(latency)
        t0 = time.time()
        try:
            boxes = det.detect(frame_rgb)
            res = {"boxes": [list(b[:4]) for b in boxes], "scores": [b[4] for b in boxes]}
        except Exception as e:
            res = {"boxes": [], "scores": [], "_err": f"{type(e).__name__}: {e}"}
        res["_meta"] = {"latency": round(time.time() - t0, 3), "model": det.name, "mode": mode,
                        "raw_response": f"{len(res['boxes'])} people"}
        res_q.put(("result", tag, res))


def _worker_main(config_path: str, req_q, res_q, controller_dir: str, latency: float = 0.0,
                 backend: str = "vlm"):
    """Entry point of the GPU process."""
    sys.path.insert(0, controller_dir)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | VLM-proc | %(message)s")
    if backend == "detector":
        return _detector_main(req_q, res_q, latency)
    try:
        from vlm_engine import VLMEngine
        engine = VLMEngine(config_path)
        info = engine.load_model()
        info["warmup_s"] = round(engine.warmup(), 2)
        try:
            engine.contextual_calibration()
        except Exception as e:
            logging.error(f"Contextual calibration failed: {e}")
        try:
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(config_path)))
            t0 = time.time()
            out = engine.calibrate(project_root)
            if out:
                logging.info(f"Calibration written to {out} in {time.time() - t0:.1f}s")
        except Exception as e:
            logging.error(f"Calibration failed: {e}")
        res_q.put(("status", "ready", info))
    except Exception as e:  # GPU missing, wrong torch build, OOM, download error...
        res_q.put(("status", "error", f"{type(e).__name__}: {e}"))
        return

    from PIL import Image
    parent = mp.parent_process()
    while True:
        try:
            req = req_q.get(timeout=1.0)
        except queue.Empty:
            # Webots kills the controller on stop/reload; don't orphan VRAM.
            if parent is not None and not parent.is_alive():
                break
            continue
        if req is None:
            break
        tag, frame_rgb, mode, command = req
        if latency > 0:                 # simulated off-board link (proposal's dual-stream setup)
            time.sleep(latency)
        try:
            result = engine.infer(Image.fromarray(frame_rgb), mode=mode, command=command)
        except Exception as e:
            result = {"confidence": 0.0, "action": "hover",
                      "_meta": {"error": f"{type(e).__name__}: {e}", "mode": mode,
                                "latency": 0.0, "model": engine.model_name}}
        res_q.put(("result", tag, result))
    engine.unload()


class AsyncVLMWorker:
    """Non-blocking front-end used by the controller."""

    def __init__(self, config_path: str, latency: float = 0.0, backend: str = "vlm",
                 mode_map: dict = None):
        self.config_path = os.path.abspath(config_path)
        self.latency = float(latency)
        self.backend = backend
        self.mode_map = mode_map or {}        # e.g. vlm_text baseline: "pyes" -> "pyes_text"
        ctx = mp.get_context("spawn")       # required for CUDA in a child process
        self._req_q = ctx.Queue(maxsize=2)
        self._res_q = ctx.Queue()
        self._proc = ctx.Process(
            target=_worker_main,
            args=(self.config_path, self._req_q, self._res_q,
                  os.path.dirname(os.path.abspath(__file__)), self.latency, self.backend),
            daemon=True,
            name="vlm-gpu-worker",
        )
        self.state = "not_started"     # not_started | loading | ready | error
        self.info: dict = {}
        self.error: str = ""
        self.busy = False
        self._sent_at = 0.0
        self.last_latency = 0.0

    def start(self):
        self._proc.start()
        self.state = "loading"
        logger.info(f"VLM worker process started (pid {self._proc.pid}); loading model on GPU...")

    def submit(self, tag: str, frame_rgb, mode: str, command: str = "") -> bool:
        """Send a request if the worker is idle. Never blocks."""
        if self.state != "ready" or self.busy:
            return False
        mode = self.mode_map.get(mode, mode)
        try:
            self._req_q.put_nowait((tag, frame_rgb, mode, command))
        except queue.Full:
            return False
        self.busy = True
        self._sent_at = time.time()
        return True

    def poll(self) -> list:
        """Return finished results as [(tag, result_dict)]. Never blocks."""
        out = []
        while True:
            try:
                kind, a, b = self._res_q.get_nowait()
            except queue.Empty:
                break
            if kind == "status":
                if a == "ready":
                    self.state, self.info = "ready", b
                    logger.info(f"VLM READY on GPU: {b}")
                else:
                    self.state, self.error = "error", b
                    logger.error(f"VLM FAILED TO START: {b}")
            elif kind == "result":
                self.busy = False
                self.last_latency = time.time() - self._sent_at
                out.append((a, b))
        if self.state == "loading" and not self._proc.is_alive():
            self.state = "error"
            self.error = self.error or f"worker process exited (code {self._proc.exitcode})"
        return out

    def stop(self):
        try:
            self._req_q.put_nowait(None)
        except Exception:
            pass
        self._proc.join(timeout=3)
        if self._proc.is_alive():
            self._proc.terminate()

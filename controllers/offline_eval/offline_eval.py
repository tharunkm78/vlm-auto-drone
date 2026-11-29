"""
Offline GPU job runner (Phases 3-4).

Webots is the only way to run Python on the user's GPU, so this "robot" has no body: it reads
evaluation/offline/jobs.json, runs each pending job with the VLM / detector, writes results to
evaluation/offline/, marks the job done and pauses the simulation.

Job types
  words_vs_probs   labelled frames -> P(yes) for 3 phrasings + generated answers with/without escape clause
  quant            same frames with the model re-loaded in 8-bit (AUC + latency vs 4-bit)
  features         dataset/*/labels.csv frames -> hidden-state features + P(yes) (for linear probes)
  sard_tiles       SARD crops with / without people -> VLM P(yes) and detector score
"""

import csv
import glob
import json
import os
import random
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "controllers", "drone_vlm_controller"))

from controller import Supervisor                       # noqa: E402

JOBS = os.path.join(ROOT, "evaluation", "offline", "jobs.json")
OUT = os.path.join(ROOT, "evaluation", "offline")
CFG = os.path.join(ROOT, "config", "model_config.yaml")
QUESTIONS = {
    "q1": "Is there a person in this image? Answer yes or no.",
    "q2": ("This is a top-down drone photo of a street. Is a human body visible in it "
           "(standing, lying down or partly buried)? Answer yes or no."),
    "q1_escape": ("Is there a person in this image? If you are not sure or see none, answer no. "
                  "Answer yes or no."),
}


def log(msg):
    print(f"[offline_eval] {msg}", flush=True)


class Runner:
    def __init__(self):
        self.engine = None
        self.detector = None
        self.bits = None

    def vlm(self, bits=4):
        import yaml
        from vlm_engine import VLMEngine
        if self.engine is not None and self.bits == bits:
            return self.engine
        if self.engine is not None:
            self.engine.unload()
        eng = VLMEngine(CFG)
        eng.vlm_config["quantization"]["bits"] = bits
        info = eng.load_model()
        eng.warmup()
        log(f"VLM loaded ({bits}-bit): {info}")
        self.engine, self.bits = eng, bits
        return eng

    def det(self):
        if self.detector is None:
            from detector import PersonDetector
            self.detector = PersonDetector(min_conf=0.01)
            log(f"detector: {self.detector.name}")
        return self.detector

    # ── jobs ────────────────────────────────────────────────────────────────
    def labelled_frames(self, job):
        rows = list(csv.DictReader(open(os.path.join(ROOT, job.get("labels", "evaluation/calibration/labels.csv")))))
        return [(os.path.join(ROOT, r["path"]), int(r["person"])) for r in rows
                if os.path.exists(os.path.join(ROOT, r["path"]))]

    def job_words_vs_probs(self, job, bits=4):
        from PIL import Image
        eng = self.vlm(bits)
        out = os.path.join(OUT, f"{job['name']}.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "person"] + [f"p_{k}" for k in QUESTIONS] + [f"gen_{k}" for k in QUESTIONS] + ["latency_p_s"])
            for path, lab in self.labelled_frames(job):
                img = Image.open(path).convert("RGB")
                t0 = time.time()
                ps = [eng.p_yes(img, q) for q in QUESTIONS.values()]
                lat = (time.time() - t0) / len(QUESTIONS)
                gens = [eng.generate_short(img, q) for q in QUESTIONS.values()]
                w.writerow([os.path.relpath(path, ROOT), lab] + [round(p, 4) for p in ps] + gens + [round(lat, 3)])
        return out

    def job_quant(self, job):
        return self.job_words_vs_probs(dict(job, name=job["name"]), bits=int(job.get("bits", 8)))

    def job_features(self, job):
        import numpy as np
        from PIL import Image
        eng = self.vlm(4)
        from vlm_engine import CHOICES
        q = QUESTIONS["q1"]
        hq, letters = CHOICES["hazard"]
        done = 0
        for lab in sorted(glob.glob(os.path.join(ROOT, "dataset", "*", "labels.csv"))):
            d = os.path.dirname(lab)
            target = os.path.join(d, "features_down.npz")
            if os.path.exists(target):
                continue
            rows = list(csv.DictReader(open(lab)))
            feats = {L: [] for L in (-1, -8, 18)}
            pys, names = [], []
            for r in rows:
                img = Image.open(os.path.join(d, "down", r["frame"] + ".jpg")).convert("RGB")
                fe, py = eng.features(img, q)
                for L in feats:
                    feats[L].append(fe[L])
                pys.append(py); names.append(r["frame"])
            np.savez_compressed(target, names=np.array(names), p_yes=np.array(pys, dtype="float32"),
                                **{f"layer{L}": np.stack(v) for L, v in feats.items()})
            # forward camera: hazard question -> hidden states + zero-shot letter probabilities
            ftarget = os.path.join(d, "features_fwd.npz")
            if job.get("fwd", True) and not os.path.exists(ftarget):
                ff = {L: [] for L in (-1, -8, 18)}
                probs, fnames = [], []
                for r in rows:
                    p = os.path.join(d, "fwd", r["frame"] + ".jpg")
                    if not os.path.exists(p):
                        continue
                    img = Image.open(p).convert("RGB")
                    fe, _ = eng.features(img, hq)
                    for L in ff:
                        ff[L].append(fe[L])
                    pr = eng.choice_probs(img, "hazard")
                    probs.append([pr[k] for k in letters]); fnames.append(r["frame"])
                np.savez_compressed(ftarget, names=np.array(fnames), letters=np.array(letters),
                                    probs=np.array(probs, dtype="float32"),
                                    **{f"layer{L}": np.stack(v) for L, v in ff.items()})
            done += len(rows)
            log(f"features: {d} ({len(rows)} frames)")
        return f"{done} frames"

    def job_heridal_tiles(self, job):
        """
        Real drone photos (HERIDAL, 4000x3000, people ~60 px). Positive tiles centred (with jitter)
        on each annotated person, negative tiles sampled away from every box. Each tile goes to
        the VLM (P(yes), q1 and q2) and the COCO detector, so the sim-trained thresholds can be
        checked on real imagery.
        """
        import xml.etree.ElementTree as ET
        from PIL import Image
        base = os.path.join(ROOT, job.get("dir", "dataset/HERIDAL/heridal_keras_retinanet_voc"))
        ids = open(os.path.join(base, "ImageSets", "Main", job.get("split", "test") + ".txt")).read().split()
        tile = int(job.get("tile", 448))
        rng = random.Random(0)
        eng, det = self.vlm(4), self.det()
        out = os.path.join(OUT, f"{job['name']}.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "x1", "y1", "person", "box_px", "p_q1", "p_q2", "det_max"])
            for iid in ids:
                root = ET.parse(os.path.join(base, "Annotations", iid + ".xml")).getroot()
                boxes = [[float(o.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
                         for o in root.findall("object")]
                img = Image.open(os.path.join(base, "JPEGImages", iid + ".jpg")).convert("RGB")
                W, H = img.size
                tiles = []
                for b in boxes:
                    cx, cy = (b[0] + b[2]) / 2 + rng.uniform(-tile / 4, tile / 4), (b[1] + b[3]) / 2 + rng.uniform(-tile / 4, tile / 4)
                    x1, y1 = int(min(max(cx - tile / 2, 0), W - tile)), int(min(max(cy - tile / 2, 0), H - tile))
                    tiles.append((x1, y1, 1, max(b[2] - b[0], b[3] - b[1])))
                negs, tries = 0, 0
                while negs < max(1, len(boxes)) and tries < 200:
                    tries += 1
                    x1, y1 = rng.randint(0, W - tile), rng.randint(0, H - tile)
                    if any(b[2] > x1 - 20 and b[0] < x1 + tile + 20 and b[3] > y1 - 20 and b[1] < y1 + tile + 20 for b in boxes):
                        continue
                    tiles.append((x1, y1, 0, 0)); negs += 1
                for x1, y1, lab, bpx in tiles:
                    crop = img.crop((x1, y1, x1 + tile, y1 + tile))
                    import numpy as np
                    dets = det.detect(np.asarray(crop))
                    w.writerow([iid, x1, y1, lab, round(bpx, 1), round(eng.p_yes(crop, QUESTIONS["q1"]), 4),
                                round(eng.p_yes(crop, QUESTIONS["q2"]), 4),
                                round(max([d[4] for d in dets], default=0.0), 4)])
        return out

    def job_tile_features(self, job):
        """
        Sim-to-real check for the Phase 3 person probe: re-create exactly the HERIDAL / SARD tiles
        scored earlier (from their CSVs) and store the person-question hidden state (layer -1),
        so the probe trained on simulator frames can be applied to real drone photos.
        """
        import cv2
        import numpy as np
        from PIL import Image
        eng = self.vlm(4)
        q = QUESTIONS["q1"]
        done = []
        hp = os.path.join(OUT, "heridal_test_tiles.csv")
        if os.path.exists(hp):
            base = os.path.join(ROOT, "dataset/HERIDAL/heridal_keras_retinanet_voc/JPEGImages")
            rows = list(csv.DictReader(open(hp)))
            feats, pys, ys, cache = [], [], [], {}
            for r in rows:
                if r["image"] not in cache:
                    cache.clear()
                    cache[r["image"]] = Image.open(os.path.join(base, r["image"] + ".jpg")).convert("RGB")
                x1, y1 = int(r["x1"]), int(r["y1"])
                crop = cache[r["image"]].crop((x1, y1, x1 + 448, y1 + 448))
                fe, py = eng.features(crop, q, layers=(-1,))
                feats.append(fe[-1]); pys.append(py); ys.append(int(r["person"]))
            np.savez_compressed(os.path.join(OUT, "tile_features_heridal.npz"), layer_1=np.stack(feats),
                                p_yes=np.array(pys, "float32"), y=np.array(ys), image=np.array([r["image"] for r in rows]))
            done.append(f"heridal {len(rows)}")
        sp = os.path.join(OUT, "sard_gray_tiles.csv")
        if os.path.exists(sp):
            base = os.path.join(ROOT, "datasets/SARD/test/images")
            rows = list(csv.DictReader(open(sp)))
            feats, pys, ys = [], [], []
            for r in rows:
                im = cv2.imread(os.path.join(base, r["image"]))
                x, y = int(r["x"]), int(r["y"])
                crop = cv2.resize(im[y:y + 60, x:x + 80], (320, 240), interpolation=cv2.INTER_CUBIC)
                fe, py = eng.features(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), q, layers=(-1,))
                feats.append(fe[-1]); pys.append(py); ys.append(1 if r["kind"] == "person" else 0)
            np.savez_compressed(os.path.join(OUT, "tile_features_sard.npz"), layer_1=np.stack(feats),
                                p_yes=np.array(pys, "float32"), y=np.array(ys), image=np.array([r["image"] for r in rows]))
            done.append(f"sard {len(rows)}")
        return ", ".join(done)

    def job_train_yolo(self, job):
        """Phase 4a: fine-tune YOLOv8n on real aerial people (dataset/yolo_aerial, tools/make_yolo_aerial.py)."""
        from ultralytics import YOLO
        data = os.path.join(ROOT, "dataset", "yolo_aerial")
        yaml_path = os.path.join(OUT, "yolo_aerial_windows.yaml")
        open(yaml_path, "w").write(f"path: {data.replace(os.sep, '/')}\ntrain: train/images\nval: val/images\n"
                                   f"nc: 1\nnames: ['person']\n")
        model = YOLO(os.path.join(HERE, "yolov8n.pt"))
        model.train(data=yaml_path, epochs=int(job.get("epochs", 30)), imgsz=int(job.get("imgsz", 640)),
                    batch=int(job.get("batch", 16)), device=0, workers=0, patience=10, seed=0,
                    project=os.path.join(OUT, "yolo_ft"), name=job.get("run", "aerial"), exist_ok=True, verbose=False)
        best = os.path.join(OUT, "yolo_ft", job.get("run", "aerial"), "weights", "best.pt")
        return best if os.path.exists(best) else "training finished but best.pt missing"

    def job_tile_detector(self, job):
        """Score the HERIDAL / SARD evaluation tiles with a detector (COCO or fine-tuned), BGR-correct."""
        import cv2
        import numpy as np
        from PIL import Image
        from detector import PersonDetector
        w = job.get("weights")
        det = PersonDetector(min_conf=0.01, weights=os.path.join(ROOT, w) if w and not os.path.isabs(w) else w)
        log(f"tile_detector: {det.name}")
        out = os.path.join(OUT, f"{job['name']}.csv")
        with open(out, "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["dataset", "image", "x", "y", "person", "det_max"])
            hp = os.path.join(OUT, "heridal_test_tiles.csv")
            base = os.path.join(ROOT, "dataset/HERIDAL/heridal_keras_retinanet_voc/JPEGImages")
            cache = {}
            for r in csv.DictReader(open(hp)):
                if r["image"] not in cache:
                    cache.clear(); cache[r["image"]] = Image.open(os.path.join(base, r["image"] + ".jpg")).convert("RGB")
                x1, y1 = int(r["x1"]), int(r["y1"])
                crop = np.asarray(cache[r["image"]].crop((x1, y1, x1 + 448, y1 + 448)))
                d = det.detect(crop)
                wr.writerow(["heridal", r["image"], x1, y1, r["person"], round(max([b[4] for b in d], default=0.0), 4)])
            sp = os.path.join(OUT, "sard_gray_tiles.csv")
            base = os.path.join(ROOT, "datasets/SARD/test/images")
            for r in csv.DictReader(open(sp)):
                im = cv2.imread(os.path.join(base, r["image"]))
                x, y = int(r["x"]), int(r["y"])
                crop = cv2.cvtColor(cv2.resize(im[y:y + 60, x:x + 80], (320, 240), interpolation=cv2.INTER_CUBIC),
                                    cv2.COLOR_BGR2RGB)
                d = det.detect(crop)
                wr.writerow(["sard", r["image"], x, y, 1 if r["kind"] == "person" else 0,
                             round(max([b[4] for b in d], default=0.0), 4)])
        return out

    def job_sard_tiles(self, job):
        import cv2
        from PIL import Image
        eng = self.vlm(4)
        det = self.det()
        root = os.path.join(ROOT, job.get("dir", "datasets/SARD"))
        split = job.get("split", "test")
        tw, th = job.get("tile", [80, 60])
        rng = random.Random(0)
        out = os.path.join(OUT, f"{job['name']}.csv")
        with open(out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "kind", "x", "y", "person_px", "p_yes_q1", "det_max_conf"])
            imgs = sorted(glob.glob(os.path.join(root, split, "images", "*")))[: job.get("max_images", 200)]
            for ip in imgs:
                im = cv2.imread(ip); H, W = im.shape[:2]
                lp = os.path.join(root, split, "labels", os.path.splitext(os.path.basename(ip))[0] + ".txt")
                boxes = []
                for l in open(lp):
                    p = l.split()
                    if len(p) >= 5:
                        cx, cy, bw, bh = (float(v) for v in p[1:5])
                        boxes.append((cx * W, cy * H, bw * W, bh * H))
                tiles = []
                for (cx, cy, bw, bh) in boxes[:2]:                           # positives
                    x = int(min(max(cx - tw / 2 + rng.uniform(-tw / 4, tw / 4), 0), W - tw))
                    y = int(min(max(cy - th / 2 + rng.uniform(-th / 4, th / 4), 0), H - th))
                    tiles.append(("person", x, y, max(bw, bh)))
                for _ in range(40):                                           # negatives
                    if sum(1 for t in tiles if t[0] == "empty") >= 2:
                        break
                    x, y = rng.randint(0, W - tw), rng.randint(0, H - th)
                    if all(not (x - bw < cx < x + tw + bw and y - bh < cy < y + th + bh) for cx, cy, bw, bh in boxes):
                        tiles.append(("empty", x, y, 0))
                for kind, x, y, ppx in tiles:
                    crop = cv2.resize(im[y:y + th, x:x + tw], (320, 240), interpolation=cv2.INTER_CUBIC)
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    p = eng.p_yes(Image.fromarray(rgb), QUESTIONS["q1"])
                    dets = det.detect(rgb)
                    w.writerow([os.path.basename(ip), kind, x, y, round(ppx, 1), round(p, 4),
                                round(max([d[4] for d in dets], default=0.0), 4)])
        return out


def main():
    sup = Supervisor()
    ts = int(sup.getBasicTimeStep())
    sup.step(ts)
    r = Runner()
    data = json.load(open(JOBS))
    for job in list(data.get("jobs", [])):
        log(f"running {job['name']} ({job['type']})")
        t0 = time.time()
        try:
            res = getattr(r, "job_" + job["type"])(job)
            status = "ok"
        except Exception as e:
            res, status = f"{type(e).__name__}: {e}", "error"
            traceback.print_exc()
        data["jobs"].remove(job)
        data.setdefault("done", []).append(dict(job, status=status, result=str(res),
                                                seconds=round(time.time() - t0, 1)))
        json.dump(data, open(JOBS, "w"), indent=2)
        log(f"{job['name']}: {status} -> {res}")
    nq = data.get("then_queue")
    if nq:
        # hand control back to the flight benchmark: build the world for the queue's next run
        data.pop("then_queue")
        json.dump(data, open(JOBS, "w"), indent=2)
        qpath = os.path.join(ROOT, nq)
        q = json.load(open(qpath))
        if q.get("runs"):
            r = q["runs"][0]
            sys.path.insert(0, os.path.join(ROOT, "tools"))
            import generate_city_world as gen
            wbt, _, _ = gen.generate(int(r["seed"]), os.path.join(ROOT, "worlds"), r.get("mode", "full"),
                                     r.get("tag", ""), nq, float(r.get("latency", 0)), bool(r.get("collect", False)),
                                     r.get("flags", ""), r.get("env", ""))
            log(f"all jobs finished; back to the queue: {wbt}")
            sup.worldLoad(wbt)
            return
    nxt = data.get("then_world")
    if nxt:
        # chain into the next experiment (e.g. a flight benchmark queue) without anyone at the PC
        data.pop("then_world")
        json.dump(data, open(JOBS, "w"), indent=2)
        log(f"all jobs finished; loading {nxt}")
        sup.worldLoad(os.path.join(ROOT, nxt))
        return
    log("all jobs finished; pausing")
    sup.simulationSetMode(sup.SIMULATION_MODE_PAUSE)
    while sup.step(ts) != -1:
        pass


if __name__ == "__main__":
    main()

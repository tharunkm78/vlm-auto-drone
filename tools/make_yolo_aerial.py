"""
Phase 4a: real aerial person dataset for fine-tuning YOLOv8n (the fair "trained detector" baseline).

HERIDAL (4000x3000, people ~60 px, VOC boxes) is tiled into 640x640 crops: every tile that holds a
person (box centre inside, box clipped to the tile) plus one random person-free tile per image as a
negative. SARD (480x270 greyscale, YOLO format) is linked in unchanged.

Splits: HERIDAL train -> train, HERIDAL val -> val; HERIDAL test and SARD test are never used for
training (they are the held-out real-image evaluation). Resumable, time-boxed:
    python tools/make_yolo_aerial.py [--budget 150]
"""
import argparse
import glob
import os
import random
import shutil
import time
import xml.etree.ElementTree as ET

from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
HER = os.path.join(ROOT, "dataset", "HERIDAL", "heridal_keras_retinanet_voc")
SARD = os.path.join(ROOT, "datasets", "SARD")
OUT = os.path.join(ROOT, "dataset", "yolo_aerial")
TILE, STRIDE = 640, 560


def boxes_of(iid):
    r = ET.parse(os.path.join(HER, "Annotations", iid + ".xml")).getroot()
    return [[float(o.find("bndbox").find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")] for o in r.findall("object")]


def tile_image(iid, split, rng):
    img = Image.open(os.path.join(HER, "JPEGImages", iid + ".jpg")).convert("RGB")
    W, H = img.size
    bx = boxes_of(iid)
    xs = list(range(0, max(W - TILE, 0) + 1, STRIDE)) + ([W - TILE] if (W - TILE) % STRIDE else [])
    ys = list(range(0, max(H - TILE, 0) + 1, STRIDE)) + ([H - TILE] if (H - TILE) % STRIDE else [])
    empty, n = [], 0
    for x0 in xs:
        for y0 in ys:
            lab = []
            for b in bx:
                cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if x0 <= cx < x0 + TILE and y0 <= cy < y0 + TILE:
                    x1, y1 = max(b[0], x0) - x0, max(b[1], y0) - y0
                    x2, y2 = min(b[2], x0 + TILE) - x0, min(b[3], y0 + TILE) - y0
                    lab.append(f"0 {(x1 + x2) / 2 / TILE:.6f} {(y1 + y2) / 2 / TILE:.6f} {(x2 - x1) / TILE:.6f} {(y2 - y1) / TILE:.6f}")
            far = all(b[2] < x0 - 20 or b[0] > x0 + TILE + 20 or b[3] < y0 - 20 or b[1] > y0 + TILE + 20 for b in bx)
            if lab:
                save(img, x0, y0, f"her_{iid}_{x0}_{y0}", split, lab); n += 1
            elif far:
                empty.append((x0, y0))
    if empty:
        x0, y0 = rng.choice(empty)
        save(img, x0, y0, f"her_{iid}_{x0}_{y0}_neg", split, []); n += 1
    return n


def save(img, x0, y0, name, split, lab):
    img.crop((x0, y0, x0 + TILE, y0 + TILE)).save(os.path.join(OUT, split, "images", name + ".jpg"), quality=90)
    open(os.path.join(OUT, split, "labels", name + ".txt"), "w").write("\n".join(lab) + ("\n" if lab else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=150.0)
    a = ap.parse_args()
    t0 = time.time()
    for split in ("train", "val"):
        os.makedirs(os.path.join(OUT, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(OUT, split, "labels"), exist_ok=True)
    done_path = os.path.join(OUT, "done_heridal.txt")
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    rng = random.Random(0)
    todo = [(i, "train") for i in open(os.path.join(HER, "ImageSets", "Main", "train.txt")).read().split()] + \
           [(i, "val") for i in open(os.path.join(HER, "ImageSets", "Main", "val.txt")).read().split()]
    with open(done_path, "a") as dl:
        for iid, split in todo:
            if iid in done:
                continue
            if time.time() - t0 > a.budget:
                print(f"budget reached: {len(done)}/{len(todo)} HERIDAL images tiled"); return
            tile_image(iid, split, rng)
            dl.write(iid + "\n"); dl.flush(); done.add(iid)
    # SARD: copy train/valid (already YOLO format) once
    if not os.path.exists(os.path.join(OUT, "done_sard.txt")):
        for src, split in (("train", "train"), ("valid", "val")):
            for p in glob.glob(os.path.join(SARD, src, "images", "*")):
                base = os.path.splitext(os.path.basename(p))[0]
                dst = os.path.join(OUT, split, "images", "sard_" + os.path.basename(p))
                if os.path.exists(dst) and os.path.exists(os.path.join(OUT, split, "labels", "sard_" + base + ".txt")):
                    continue
                if time.time() - t0 > a.budget:
                    print("budget reached during SARD copy (rerun)"); return
                shutil.copy(p, dst)
                lp = os.path.join(SARD, src, "labels", base + ".txt")
                shutil.copy(lp, os.path.join(OUT, split, "labels", "sard_" + base + ".txt")) if os.path.exists(lp) else \
                    open(os.path.join(OUT, split, "labels", "sard_" + base + ".txt"), "w").close()
            if time.time() - t0 > a.budget:
                print("budget reached during SARD copy (rerun)"); return
        open(os.path.join(OUT, "done_sard.txt"), "w").write("ok")
    yaml = os.path.join(OUT, "data.yaml")
    open(yaml, "w").write(f"path: {OUT.replace(os.sep, '/')}\ntrain: train/images\nval: val/images\nnc: 1\nnames: ['person']\n")
    for split in ("train", "val"):
        n = len(os.listdir(os.path.join(OUT, split, "images")))
        print(split, n, "images")
    print("complete ->", yaml)


if __name__ == "__main__":
    main()

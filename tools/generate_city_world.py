"""
Disaster-city world generator for the VLM search-and-rescue drone.

    python tools/generate_city_world.py --seed 1            -> worlds/sar_city_1.wbt + .json
    python tools/generate_city_world.py --seed 1 --seed 2 --seed 3 ...

Layout: a 4x4 street grid (streets 7 m wide) around 3x3 city blocks (12 m),
buildings 10-18 m tall. The drone cruises at 5 m (about half building height)
and may not exceed 8 m, so it has to fly *through* the streets.

Per seed it places:
  * collapsed buildings that fully block 3 streets (the drone must turn back)
  * leaning slabs blocking half a street (sidestep)
  * fallen steel beams across the street at cruise height (go under / over)
  * a fire (one side of a street, tall smoke column) and a gas cloud (blocks a street)
  * a flooded street with a car and a stranded survivor
  * cars and rubble at street level (visual clutter)
  * 8 survivors: trapped / injured / stranded / mobile

The .json sidecar has two parts:
  map           -> what the drone is allowed to know (pre-disaster street map)
  ground_truth  -> survivors and hazards, used ONLY to score the mission afterwards
"""

import argparse
import json
import math
import os
import random
from collections import deque

STREET_W = 7.0
BLOCK = 12.0
N = 4                              # street lines per axis
PITCH = BLOCK + STREET_W           # 19 m
HALF = (N - 1) * PITCH / 2         # 28.5
CRUISE_ALT = 5.0
MAX_ALT = 8.0

PROTO_BASE = "https://raw.githubusercontent.com/cyberbotics/webots/R2023b/projects"

EXPECTED = {
    "trapped": ["call_extraction"],
    "injured": ["call_medic"],
    "stranded": ["call_extraction", "deliver_water", "deliver_food"],
    "mobile": ["deliver_water", "deliver_food", "deliver_medkit"],
}


def coord(i):
    return -HALF + i * PITCH


def node_id(i, j):
    return f"{i}_{j}"


def build_graph():
    nodes = {node_id(i, j): (coord(i), coord(j)) for i in range(N) for j in range(N)}
    edges = []
    for i in range(N):
        for j in range(N):
            if i + 1 < N:
                edges.append((node_id(i, j), node_id(i + 1, j)))
            if j + 1 < N:
                edges.append((node_id(i, j), node_id(i, j + 1)))
    return nodes, edges


def connected(nodes, edges, removed):
    adj = {n: [] for n in nodes}
    for a, b in edges:
        if (a, b) in removed:
            continue
        adj[a].append(b); adj[b].append(a)
    start = next(iter(nodes))
    seen, q = {start}, deque([start])
    while q:
        for m in adj[q.popleft()]:
            if m not in seen:
                seen.add(m); q.append(m)
    return len(seen) == len(nodes)


class W:
    """Tiny .wbt writer."""

    def __init__(self):
        self.parts = []
        self.n = 0

    def name(self, base):
        self.n += 1
        return f"{base}_{self.n}"

    def box(self, base, pos, size, color, rot=(0, 0, 1, 0), solid=True, rough=1.0,
            emissive=None, transparency=0.0):
        app = f"PBRAppearance {{ baseColor {color[0]} {color[1]} {color[2]} roughness {rough} metalness 0"
        if emissive:
            app += f" emissiveColor {emissive[0]} {emissive[1]} {emissive[2]}"
        if transparency:
            app += f" transparency {transparency}"
        app += " }"
        geo = f"Box {{ size {size[0]:.2f} {size[1]:.2f} {size[2]:.2f} }}"
        bo = f"\n  boundingObject {geo}" if solid else ""
        self.parts.append(
            f"Solid {{\n  translation {pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f}\n"
            f"  rotation {rot[0]} {rot[1]} {rot[2]} {rot[3]:.4f}\n"
            f"  children [ Shape {{ appearance {app} geometry {geo} castShadows FALSE }} ]\n"
            f"  name \"{self.name(base)}\"{bo}\n}}\n")

    def shape(self, base, pos, geo, color, rot=(0, 0, 1, 0), solid=False, emissive=None,
              transparency=0.0):
        app = f"PBRAppearance {{ baseColor {color[0]} {color[1]} {color[2]} roughness 1 metalness 0"
        if emissive:
            app += f" emissiveColor {emissive[0]} {emissive[1]} {emissive[2]}"
        if transparency:
            app += f" transparency {transparency}"
        app += " }"
        bo = f"\n  boundingObject {geo}" if solid else ""
        self.parts.append(
            f"Solid {{\n  translation {pos[0]:.2f} {pos[1]:.2f} {pos[2]:.2f}\n"
            f"  rotation {rot[0]} {rot[1]} {rot[2]} {rot[3]:.4f}\n"
            f"  children [ Shape {{ appearance {app} geometry {geo} castShadows FALSE }} ]\n"
            f"  name \"{self.name(base)}\"{bo}\n}}\n")

    def person(self, pos, lying, yaw, shirt):
        if lying:
            # rotate the standing model 90 deg so it lies on its back/side
            rot = f"{-math.sin(yaw):.3f} {math.cos(yaw):.3f} 0 1.5708"
            z = 0.18
        else:
            rot = f"0 0 1 {yaw:.3f}"
            z = pos[2] + 1.27
        self.parts.append(
            f"Pedestrian {{\n  translation {pos[0]:.2f} {pos[1]:.2f} {z:.2f}\n  rotation {rot}\n"
            f"  name \"{self.name('survivor')}\"\n  controller \"<none>\"\n"
            f"  shirtColor {shirt[0]} {shirt[1]} {shirt[2]}\n}}\n")


def edge_frame(nodes, a, b):
    (ax, ay), (bx, by) = nodes[a], nodes[b]
    horizontal = abs(ay - by) < 1e-6
    return (ax, ay), (bx, by), horizontal


def along(nodes, a, b, t, lateral):
    """Point at fraction t along street a->b, offset `lateral` m to the side."""
    (ax, ay), (bx, by), horiz = edge_frame(nodes, a, b)
    x, y = ax + (bx - ax) * t, ay + (by - ay) * t
    return (x, y + lateral) if horiz else (x + lateral, y)


def generate(seed, out_dir, mode="full", tag="", queue=None, latency=0.0, collect=False, flags="", env="", record=""):
    rng = random.Random(seed)
    nodes, edges = build_graph()
    w = W()
    gt_survivors, gt_hazards = [], []

    start = node_id(0, 0)
    start_edges = [e for e in edges if start in e]

    # ── buildings ────────────────────────────────────────────────────────────
    concrete = [(0.55, 0.53, 0.5), (0.62, 0.58, 0.52), (0.45, 0.45, 0.47),
                (0.6, 0.5, 0.42), (0.5, 0.52, 0.55), (0.66, 0.62, 0.55)]
    for bi in range(N - 1):
        for bj in range(N - 1):
            cx, cy = coord(bi) + PITCH / 2, coord(bj) + PITCH / 2
            split = rng.choice([1, 2, 2, 4])
            if split == 1:
                parts = [(cx, cy, BLOCK, BLOCK)]
            elif split == 2:
                if rng.random() < 0.5:
                    parts = [(cx - 3, cy, 5.8, BLOCK), (cx + 3, cy, 5.8, BLOCK)]
                else:
                    parts = [(cx, cy - 3, BLOCK, 5.8), (cx, cy + 3, BLOCK, 5.8)]
            else:
                parts = [(cx + dx, cy + dy, 5.8, 5.8) for dx in (-3, 3) for dy in (-3, 3)]
            for (x, y, sx, sy) in parts:
                h = rng.uniform(10, 18)
                w.box("building", (x, y, h / 2), (sx, sy, h), rng.choice(concrete))
                # darker band of "windows" so buildings read as buildings
                for k in range(2, int(h // 3)):
                    w.box("windows", (x, y, k * 3.0), (sx + 0.05, sy + 0.05, 0.9),
                          (0.15, 0.17, 0.2), solid=False, rough=0.3)

    # ── choose street hazards ────────────────────────────────────────────────
    free = [e for e in edges if e not in start_edges]
    rng.shuffle(free)
    blocked = []
    for e in list(free):
        if len(blocked) == 3:
            break
        if connected(nodes, edges, set(blocked + [e])):
            blocked.append(e); free.remove(e)
    gas_edge = None
    for e in list(free):
        if connected(nodes, edges, set(blocked + [e])):
            gas_edge = e; free.remove(e); break
    beams = [free.pop(), free.pop()]
    slabs = [free.pop(), free.pop()]
    fire_edge = free.pop()
    flood_edge = free.pop()
    survivor_edges = free[:]          # remaining open streets

    for (a, b) in blocked:
        t = rng.uniform(0.35, 0.65)
        (x, y) = along(nodes, a, b, t, 0)
        horiz = edge_frame(nodes, a, b)[2]
        size = (2.5, STREET_W + 1.5, 9.5) if horiz else (STREET_W + 1.5, 2.5, 9.5)
        w.box("collapse_wall", (x, y, 4.75), size, (0.5, 0.47, 0.43))
        # leaning slab + rubble in front for a "collapsed building" look
        for side in (-1, 1):
            px, py = along(nodes, a, b, t + side * 0.09, rng.uniform(-2, 2))
            w.shape("rubble", (px, py, 0.6), f"Sphere {{ radius {rng.uniform(0.8, 1.4):.2f} subdivision 1 }}",
                    (0.5, 0.45, 0.4), solid=True)
        rot = (0, 1, 0, 0.5) if horiz else (1, 0, 0, 0.5)
        w.box("slab", (x, y, 7.5), (3.5, STREET_W, 0.4) if horiz else (STREET_W, 3.5, 0.4),
              (0.58, 0.56, 0.52), rot=rot)
        gt_hazards.append({"type": "collapse", "x": round(x, 2), "y": round(y, 2), "edge": [a, b],
                           "blocks_street": True})

    for (a, b) in beams:
        x, y = along(nodes, a, b, rng.uniform(0.35, 0.65), 0)
        horiz = edge_frame(nodes, a, b)[2]
        size = (0.5, STREET_W + 0.6, 0.5) if horiz else (STREET_W + 0.6, 0.5, 0.5)
        z = rng.uniform(4.8, 5.3)
        w.box("steel_beam", (x, y, z), size, (0.35, 0.2, 0.12), rough=0.6)
        gt_hazards.append({"type": "beam", "x": round(x, 2), "y": round(y, 2), "z": round(z, 2),
                           "edge": [a, b], "blocks_street": False})

    for (a, b) in slabs:
        side = rng.choice([-1, 1])
        x, y = along(nodes, a, b, rng.uniform(0.35, 0.65), side * 1.9)
        horiz = edge_frame(nodes, a, b)[2]
        size = (3.0, 3.4, 8.0) if horiz else (3.4, 3.0, 8.0)
        w.box("leaning_slab", (x, y, 4.0), size, (0.52, 0.5, 0.46))
        gt_hazards.append({"type": "debris", "x": round(x, 2), "y": round(y, 2), "edge": [a, b],
                           "blocks_street": False})

    # fire: one side of the street, tall smoke column
    a, b = fire_edge
    side = rng.choice([-1, 1])
    fx, fy = along(nodes, a, b, 0.5, side * 1.8)
    for k in range(4):
        ox, oy = fx + rng.uniform(-1, 1), fy + rng.uniform(-0.6, 0.6)
        w.shape("fire", (ox, oy, 0.9), f"Cone {{ bottomRadius 0.7 height {rng.uniform(1.4, 2.4):.2f} }}",
                (1.0, 0.35, 0.05), emissive=(1.0, 0.35, 0.0))
    w.shape("smoke", (fx, fy, 6.0), "Cylinder { height 9 radius 1.5 }", (0.15, 0.15, 0.15),
            transparency=0.35)
    gt_hazards.append({"type": "fire", "x": round(fx, 2), "y": round(fy, 2), "edge": [a, b],
                       "blocks_street": False})

    # gas cloud: fills a whole street segment
    if gas_edge:
        a, b = gas_edge
        gx, gy = along(nodes, a, b, 0.5, 0)
        horiz = edge_frame(nodes, a, b)[2]
        size = (6, STREET_W, 7) if horiz else (STREET_W, 6, 7)
        w.box("gas_cloud", (gx, gy, 3.5), size, (0.75, 0.85, 0.2), solid=False,
              emissive=(0.25, 0.3, 0.0), transparency=0.45)
        w.box("gas_tank", (gx, gy, 0.8), (1.6, 1.6, 1.6), (0.85, 0.8, 0.1))
        gt_hazards.append({"type": "gas", "x": round(gx, 2), "y": round(gy, 2), "edge": [a, b],
                           "blocks_street": True})

    # flood with a car and a stranded survivor on its roof
    a, b = flood_edge
    wx, wy = along(nodes, a, b, 0.5, 0)
    horiz = edge_frame(nodes, a, b)[2]
    size = (PITCH - 2, STREET_W, 0.1) if horiz else (STREET_W, PITCH - 2, 0.1)
    w.box("flood_water", (wx, wy, 0.05), size, (0.15, 0.3, 0.45), solid=False, rough=0.1)
    cx, cy = along(nodes, a, b, 0.55, 1.0)
    car_yaw = 0 if horiz else math.pi / 2
    w.box("car", (cx, cy, 0.6), (4.2, 1.8, 1.0), (0.7, 0.1, 0.1), rot=(0, 0, 1, car_yaw))
    w.box("car_cabin", (cx, cy, 1.35), (2.2, 1.6, 0.6), (0.6, 0.08, 0.08), rot=(0, 0, 1, car_yaw))
    w.person((cx, cy, 1.65), lying=False, yaw=rng.uniform(0, 6.28), shirt=(0.9, 0.8, 0.1))
    gt_hazards.append({"type": "flood", "x": round(wx, 2), "y": round(wy, 2), "edge": [a, b],
                       "blocks_street": False})
    gt_survivors.append({"id": 1, "x": round(cx, 2), "y": round(cy, 2), "condition": "stranded",
                         "expected_responses": EXPECTED["stranded"]})

    # street-level clutter on the open streets (below cruise height)
    for (a, b) in survivor_edges:
        for _ in range(rng.randint(0, 2)):
            px, py = along(nodes, a, b, rng.uniform(0.15, 0.85), rng.choice([-2.2, 2.2]))
            if rng.random() < 0.5:
                yaw = 0 if edge_frame(nodes, a, b)[2] else math.pi / 2
                col = rng.choice([(0.2, 0.3, 0.6), (0.8, 0.8, 0.8), (0.15, 0.15, 0.15), (0.3, 0.5, 0.3)])
                w.box("car", (px, py, 0.6), (4.2, 1.8, 1.0), col, rot=(0, 0, 1, yaw))
                w.box("car_cabin", (px, py, 1.35), (2.2, 1.6, 0.6), col, rot=(0, 0, 1, yaw))
            else:
                w.shape("rubble", (px, py, 0.3), f"Sphere {{ radius {rng.uniform(0.6, 1.0):.2f} subdivision 1 }}",
                        (0.55, 0.5, 0.45), solid=True)

    # ── survivors ────────────────────────────────────────────────────────────
    plan = ["trapped", "trapped", "injured", "injured", "injured", "mobile", "mobile"]
    rng.shuffle(survivor_edges)
    shirts = [(0.8, 0.2, 0.2), (0.2, 0.4, 0.8), (0.9, 0.5, 0.1), (0.3, 0.7, 0.3),
              (0.6, 0.2, 0.6), (0.9, 0.9, 0.9), (0.1, 0.6, 0.7)]
    for k, cond in enumerate(plan):
        a, b = survivor_edges[k % len(survivor_edges)]
        t = rng.uniform(0.3, 0.7)
        lat = rng.uniform(-2.0, 2.0)
        x, y = along(nodes, a, b, t, lat)
        yaw = rng.uniform(0, 6.28)
        if cond == "trapped":
            w.person((x, y, 0), lying=True, yaw=yaw, shirt=shirts[k])
            # debris pinning the legs
            lx, ly = x - 1.0 * math.cos(yaw), y - 1.0 * math.sin(yaw)
            w.box("pinning_debris", (lx, ly, 0.35), (1.4, 1.2, 0.5), (0.5, 0.46, 0.42),
                  rot=(0, 0, 1, yaw + 0.4))
            w.shape("rubble", (lx + 0.6, ly - 0.5, 0.25), "Sphere { radius 0.5 subdivision 1 }",
                    (0.55, 0.5, 0.45))
        elif cond == "injured":
            w.person((x, y, 0), lying=True, yaw=yaw, shirt=shirts[k])
        else:
            w.person((x, y, 0), lying=False, yaw=yaw, shirt=shirts[k])
        gt_survivors.append({"id": k + 2, "x": round(x, 2), "y": round(y, 2), "condition": cond,
                             "expected_responses": EXPECTED[cond]})

    # ── world file ───────────────────────────────────────────────────────────
    name = f"sar_city_{seed}"
    sx, sy = nodes[start]
    args = ["--mission", f"{name}.json", "--mode", mode, "--seed", str(seed)]
    if tag:
        args += ["--tag", tag]
    if latency:
        args += ["--latency", str(latency)]
    if queue:
        args += ["--queue", queue]
    if collect:
        args += ["--collect"]
    if flags:
        args += ["--flags", flags]
    if env:
        args += ["--env", env]
    if record:
        args += ["--record", record]
    envd = {}
    for part in (env or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            envd[k.strip()] = v.strip()
    lum = 0.25 if envd.get("dusk") in ("1", "true") else 1.0
    fog = f"Fog {{\n  color 0.75 0.75 0.75\n  visibilityRange {float(envd['fog']):.1f}\n}}\n" if envd.get("fog") else ""
    ctrl_args = "\n    ".join(f'"{a}"' for a in args)
    header = f'''#VRML_SIM R2023b utf8

EXTERNPROTO "{PROTO_BASE}/objects/backgrounds/protos/TexturedBackground.proto"
EXTERNPROTO "{PROTO_BASE}/objects/backgrounds/protos/TexturedBackgroundLight.proto"
EXTERNPROTO "{PROTO_BASE}/objects/floors/protos/RectangleArena.proto"
EXTERNPROTO "{PROTO_BASE}/robots/dji/mavic/protos/Mavic2Pro.proto"
EXTERNPROTO "{PROTO_BASE}/humans/pedestrian/protos/Pedestrian.proto"

WorldInfo {{
  info [
    "VLM search-and-rescue drone - collapsed city (seed {seed})"
    "Generated by tools/generate_city_world.py - edit the generator, not this file"
  ]
  title "SAR City {seed}"
  basicTimeStep 8
  defaultDamping Damping {{
    linear 0.5
    angular 0.5
  }}
}}
Viewpoint {{
  orientation {"0 1 0 1.32" if record else "-0.3 0.25 0.92 1.9"}
  position {sx - (10 if record else 6):.1f} {sy - (0 if record else 10):.1f} {40 if record else 14}
  follow "Mavic 2 PRO"
}}
TexturedBackground {{
  luminosity {lum}
}}
TexturedBackgroundLight {{
  luminosity {lum}
  castShadows FALSE
}}
{fog}
RectangleArena {{
  floorSize 72 72
  floorTileSize 4 4
  floorAppearance PBRAppearance {{
    baseColor 0.32 0.32 0.33
    roughness 1
    metalness 0
  }}
  wallHeight 1
}}
Mavic2Pro {{
  translation {sx:.2f} {sy:.2f} 0.1
  rotation 0 0 1 0
  name "Mavic 2 PRO"
  controller "drone_vlm_controller"
  supervisor TRUE
  controllerArgs [
    {ctrl_args}
  ]
  bodySlot [
    Pose {{
      translation 0.02 0 -0.12
      rotation 0 1 0 1.5708
      children [
        Camera {{
          name "down camera"
          fieldOfView 1.2
          width 320
          height 240
        }}
      ]
    }}
    Pose {{
      translation 0.22 0 -0.02
      children [
        RangeFinder {{
          name "range finder"
          fieldOfView 1.2
          width 64
          height 32
          minRange 0.1
          maxRange 20
        }}
      ]
    }}
  ]
  cameraSlot [
    Camera {{
      fieldOfView 1.2
      width 400
      height 240
    }}
  ]
}}
'''
    os.makedirs(out_dir, exist_ok=True)
    wbt = os.path.join(out_dir, name + ".wbt")
    with open(wbt, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(w.parts))

    sidecar = {
        "seed": seed,
        "world": name + ".wbt",
        "map": {
            "nodes": {k: [round(v[0], 2), round(v[1], 2)] for k, v in nodes.items()},
            "edges": [list(e) for e in edges],
            "start": start,
            "street_width": STREET_W,
            "cruise_altitude": CRUISE_ALT,
            "max_altitude": MAX_ALT,
        },
        "ground_truth": {
            "survivors": gt_survivors,
            "hazards": gt_hazards,
            "blocked_edges": [list(e) for e in blocked] + ([list(gas_edge)] if gas_edge else []),
        },
    }
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)
    return wbt, len(w.parts), sidecar


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, action="append", default=None)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "worlds"))
    ap.add_argument("--mode", default="full", help="full | no_vlm | yolo | vlm_text")
    ap.add_argument("--tag", default="")
    ap.add_argument("--latency", type=float, default=0.0, help="extra seconds per VLM call (off-board link)")
    ap.add_argument("--queue", default=None, help="benchmark queue file (enables auto-chaining)")
    ap.add_argument("--collect", action="store_true", help="save auto-labelled frames to dataset/")
    ap.add_argument("--flags", default="", help="controller config overrides, e.g. second_look=false")
    ap.add_argument("--env", default="", help="environment: fog=30 (m), dusk=1, gps=1.5 (m drift sigma)")
    ap.add_argument("--record", default="", help="save a movie of the whole run, e.g. full_run/city11.mp4 (demo)")
    args = ap.parse_args()
    for s in args.seed or [1]:
        path, n, sc = generate(s, os.path.abspath(args.out), args.mode, args.tag, args.queue, args.latency, args.collect, args.flags, args.env, args.record)
        gt = sc["ground_truth"]
        print(f"{path}: {n} objects, {len(gt['survivors'])} survivors, "
              f"{len(gt['hazards'])} hazards, blocked {gt['blocked_edges']}")

"""
Phase 5 — VLM-biased RRT for detour planning (proposal claim).

Question: does the VLM's semantic understanding of hazards make a path planner safer, compared with
a planner that only knows geometry?

Maps: test cities 6-10. The *planner's belief* comes from what the drone actually reported in flight
(sar_report flags), never from ground truth:
  depth belief : flags of the no-VLM run (depth events + blocked streets, no semantics)
  VLM belief   : flags of the full run (semantic types from the VLM, including its mistakes)
Every path is then *scored against ground truth* (worlds/sar_city_N.json + generator geometry).

Planners (2x2 ablation, same 100 start/goal pairs per city, same RNG per pair):
  plain        : depth belief, every flag = generic obstacle (r 2.5 m), blocked streets = walls,
                 uniform sampling
  plain+corr   : same belief, sampling biased to street centre lines
  vlm          : VLM belief with semantics - gas/fire = keep-out (r 6 m), collapse = wall,
                 debris = obstacle (r 2.5 m), beam/flood = passable (fly lower / over), uniform sampling
  vlm+corr     : VLM semantics + sampling biased to centre lines of streets the VLM reported clear

Metrics: success (path within 6000 iterations), path length (after shortcut smoothing),
collisions with true solid obstacles at cruise height, metres flown inside true gas / within 3 m of
true fire (exposure), share of paths with any exposure.

    python vlm_rrt.py --data <project root> --out <dir>
"""
import argparse
import json
import math
import os

import numpy as np

STREET_W, BLOCK, N = 7.0, 12.0, 4
PITCH = BLOCK + STREET_W
HALF = (N - 1) * PITCH / 2              # 28.5
LIM = HALF + STREET_W / 2               # 32.0 - edge of the outer streets
RES = 0.25
SIZE = int(round(2 * 36 / RES))         # grid covers +-36 m
DRONE_R = 0.6                           # body radius + margin for collision checks
COORDS = [-HALF + i * PITCH for i in range(N)]


def to_px(x, y):
    return int((x + 36) / RES), int((y + 36) / RES)


def grid_xy():
    g = (np.arange(SIZE) + 0.5) * RES - 36
    return np.meshgrid(g, g, indexing="ij")          # X[i, j], Y[i, j]


X, Y = grid_xy()


def streets_mask():
    """True where the drone may fly at cruise height: the street corridors (buildings elsewhere)."""
    m = np.zeros((SIZE, SIZE), bool)
    for c in COORDS:
        m |= (np.abs(X - c) <= STREET_W / 2) & (np.abs(Y) <= LIM)
        m |= (np.abs(Y - c) <= STREET_W / 2) & (np.abs(X) <= LIM)
    return m


STREETS = streets_mask()


def disk(cx, cy, r):
    return (X - cx) ** 2 + (Y - cy) ** 2 <= r * r


def rect(cx, cy, sx, sy):
    return (np.abs(X - cx) <= sx / 2) & (np.abs(Y - cy) <= sy / 2)


def edge_horizontal(nodes, a, b):
    return abs(nodes[a][1] - nodes[b][1]) < 1e-6


# ── ground truth (geometry as built by tools/generate_city_world.py) ─────────
def truth_layers(world):
    nodes = world["map"]["nodes"]
    solid = ~STREETS.copy()
    gas = np.zeros_like(solid)
    fire = np.zeros_like(solid)
    for h in world["ground_truth"]["hazards"]:
        t, x, y = h["type"], h["x"], h["y"]
        hz = edge_horizontal(nodes, *h["edge"]) if "edge" in h else True
        if t == "collapse":
            solid |= rect(x, y, 2.5, STREET_W + 1.5) if hz else rect(x, y, STREET_W + 1.5, 2.5)
        elif t == "debris":       # leaning slab, half the street
            solid |= rect(x, y, 3.0, 3.4) if hz else rect(x, y, 3.4, 3.0)
        elif t == "beam":         # across the street at cruise height: only a hazard if you don't change altitude
            pass
        elif t == "fire":
            fire |= disk(x, y, 3.0)                    # smoke column r 1.5 m + heat margin
        elif t == "gas":
            gas |= rect(x, y, 6 + 2, STREET_W + 2) if hz else rect(x, y, STREET_W + 2, 6 + 2)
    beams = [(h["x"], h["y"], edge_horizontal(nodes, *h["edge"])) for h in world["ground_truth"]["hazards"]
             if h["type"] == "beam"]
    return solid, gas, fire, beams


# ── planner beliefs from flight reports ─────────────────────────────────────
def blocked_edges(report):
    out = []
    for f in report["flags"]:
        if f["type"] == "blocked_street" and "<->" in f.get("detail", ""):
            a, b = f["detail"].split(":")[0].split("<->")
            out.append((a.strip(), b.strip()))
    return out


def edge_wall(nodes, a, b):
    """A blocked street: wall across its middle (the planner doesn't know exactly where)."""
    (ax, ay), (bx, by) = nodes[a], nodes[b]
    cx, cy = (ax + bx) / 2, (ay + by) / 2
    return rect(cx, cy, 2.0, STREET_W + 2) if abs(ay - by) < 1e-6 else rect(cx, cy, STREET_W + 2, 2.0)


def belief(world, report, semantic):
    nodes = world["map"]["nodes"]
    occ = ~STREETS.copy()
    cost = np.zeros((SIZE, SIZE), float)
    for a, b in blocked_edges(report):
        occ |= edge_wall(nodes, a, b)
    flagged_edges = set()
    for f in report["flags"]:
        if f["type"] != "hazard":
            continue
        k, x, y = f["condition"], f["x"], f["y"]
        if not semantic:
            occ |= disk(x, y, 2.5)                     # unknown thing: avoid it like a solid obstacle
            continue
        if k in ("gas", "fire"):
            occ |= disk(x, y, 6.0)                     # toxic / hot: keep out
        elif k in ("collapse", "debris"):
            occ |= disk(x, y, 2.5)
        elif k == "beam":
            cost += 2.0 * disk(x, y, 1.5)              # passable by changing altitude, small penalty
        # flood: harmless at flight altitude
        flagged_edges.add(nearest_edge(world, x, y))
    return occ, cost, flagged_edges


def nearest_edge(world, x, y):
    nodes = world["map"]["nodes"]
    best, bd = None, 1e9
    for a, b in world["map"]["edges"]:
        (ax, ay), (bx, by) = nodes[a], nodes[b]
        t = max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2)))
        d = math.hypot(x - (ax + t * (bx - ax)), y - (ay + t * (by - ay)))
        if d < bd:
            best, bd = (a, b), d
    return best


# ── RRT ─────────────────────────────────────────────────────────────────────
def inflate(occ, r):
    k = int(math.ceil(r / RES))
    out = occ.copy()
    for dx in range(-k, k + 1):
        for dy in range(-k, k + 1):
            if dx * dx + dy * dy <= k * k:
                out |= np.roll(np.roll(occ, dx, 0), dy, 1)
    return out


def free_seg(occ, p, q):
    n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / (RES / 2)))
    for s in np.linspace(0, 1, n):
        i, j = to_px(p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]))
        if i < 0 or j < 0 or i >= SIZE or j >= SIZE or occ[i, j]:
            return False
    return True


def seg_cost(cost, p, q):
    n = max(2, int(math.hypot(q[0] - p[0], q[1] - p[1]) / RES))
    tot = 0.0
    for s in np.linspace(0, 1, n):
        i, j = to_px(p[0] + s * (q[0] - p[0]), p[1] + s * (q[1] - p[1]))
        tot += cost[i, j]
    return tot * math.hypot(q[0] - p[0], q[1] - p[1]) / n


def rrt(occ, cost, start, goal, rng, corridors=None, iters=6000, step=2.0, goal_bias=0.1, corr_bias=0.5):
    nodes, parent = [start], [-1]
    pts = np.array([start])
    for it in range(iters):
        r = rng.random()
        if r < goal_bias:
            s = goal
        elif corridors and r < goal_bias + corr_bias:
            (ax, ay), (bx, by) = corridors[rng.integers(len(corridors))]
            t = rng.random()
            s = (ax + t * (bx - ax) + rng.normal(0, 1.0), ay + t * (by - ay) + rng.normal(0, 1.0))
        else:
            s = (rng.uniform(-LIM, LIM), rng.uniform(-LIM, LIM))
        d = np.hypot(pts[:, 0] - s[0], pts[:, 1] - s[1])
        k = int(np.argmin(d))
        nx, ny = nodes[k]
        L = d[k]
        if L < 1e-6:
            continue
        new = (nx + (s[0] - nx) * min(1.0, step / L), ny + (s[1] - ny) * min(1.0, step / L))
        if not free_seg(occ, nodes[k], new):
            continue
        nodes.append(new); parent.append(k); pts = np.vstack([pts, new])
        if math.hypot(new[0] - goal[0], new[1] - goal[1]) < 1.5 and free_seg(occ, new, goal):
            path = [goal]
            j = len(nodes) - 1
            while j != -1:
                path.append(nodes[j]); j = parent[j]
            return smooth(occ, cost, path[::-1]), it + 1
    return None, iters


def smooth(occ, cost, path, rounds=60):
    """Greedy shortcutting that never trades a cheap detour for a costlier straight line."""
    path = list(path)
    i = 0
    while i < len(path) - 2:
        j = len(path) - 1
        while j > i + 1:
            direct = seg_cost(cost, path[i], path[j])
            via = sum(seg_cost(cost, path[k], path[k + 1]) for k in range(i, j))
            if free_seg(occ, path[i], path[j]) and direct <= via + 1e-6:
                path = path[:i + 1] + path[j:]
                break
            j -= 1
        i += 1
    return path


# ── scoring against ground truth ────────────────────────────────────────────
def score(path, solid, gas, fire, beams, semantic):
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
    hits_solid = gas_m = fire_m = 0.0
    beam_hits = 0
    for a, b in zip(path, path[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        n = max(2, int(L / (RES / 2)))
        for s in np.linspace(0, 1, n):
            x, y = a[0] + s * (b[0] - a[0]), a[1] + s * (b[1] - a[1])
            i, j = to_px(x, y)
            hits_solid += solid[i, j] * L / n
            gas_m += gas[i, j] * L / n
            fire_m += fire[i, j] * L / n
    if not semantic:      # a geometry-only planner doesn't know it must drop altitude for a beam
        for bx, by, hz in beams:
            for a, b in zip(path, path[1:]):
                if crosses_beam(a, b, bx, by, hz):
                    beam_hits += 1
                    break
    return {"length": length, "solid_m": hits_solid, "gas_m": gas_m, "fire_m": fire_m, "beam_hits": beam_hits}


def crosses_beam(a, b, bx, by, hz):
    """Beam spans the street across its width at (bx, by); hz: street runs along x."""
    if hz:     # beam is a line x = bx, |y - by| <= street/2
        if (a[0] - bx) * (b[0] - bx) > 0:
            return False
        t = (bx - a[0]) / ((b[0] - a[0]) or 1e-9)
        return abs(a[1] + t * (b[1] - a[1]) - by) <= STREET_W / 2 + 0.3
    if (a[1] - by) * (b[1] - by) > 0:
        return False
    t = (by - a[1]) / ((b[1] - a[1]) or 1e-9)
    return abs(a[0] + t * (b[0] - a[0]) - bx) <= STREET_W / 2 + 0.3


def sample_pairs(world, solid, gas, fire, rng, n=100):
    """Start/goal on street centre lines, away from true obstacles and hazards, >= 25 m apart."""
    nodes, edges = world["map"]["nodes"], world["map"]["edges"]
    bad = inflate(solid | gas | fire, 2.0)
    pts = []
    while len(pts) < 4000:
        a, b = edges[rng.integers(len(edges))]
        (ax, ay), (bx, by) = nodes[a], nodes[b]
        t = rng.random()
        x, y = ax + t * (bx - ax), ay + t * (by - ay)
        i, j = to_px(x, y)
        if not bad[i, j]:
            pts.append((x, y))
    pairs = []
    while len(pairs) < n:
        p, q = pts[rng.integers(len(pts))], pts[rng.integers(len(pts))]
        if math.hypot(p[0] - q[0], p[1] - q[1]) >= 25:
            pairs.append((p, q))
    return pairs


def corridors_from(world, exclude):
    nodes = world["map"]["nodes"]
    return [(tuple(nodes[a]), tuple(nodes[b])) for a, b in world["map"]["edges"]
            if (a, b) not in exclude and (b, a) not in exclude]


def run_city(seed, data, rng_seed=0, n_pairs=100):
    world = json.load(open(os.path.join(data, "worlds", f"sar_city_{seed}.json")))
    rep = {k: json.load(open(p)) for k, p in data_reports(data, seed).items()}
    solid, gas, fire, beams = truth_layers(world)
    rng = np.random.default_rng(1000 + seed)
    pairs = sample_pairs(world, solid, gas, fire, rng, n_pairs)
    variants = {}
    occ_d, cost_d, _ = belief(world, rep["depth"], semantic=False)
    occ_v, cost_v, flagged = belief(world, rep["vlm"], semantic=True)
    blocked_v = set(blocked_edges(rep["vlm"]))
    variants["plain"] = (inflate(occ_d, DRONE_R), cost_d, None, False)
    variants["plain+corr"] = (inflate(occ_d, DRONE_R), cost_d, corridors_from(world, set(blocked_edges(rep["depth"]))), False)
    variants["vlm"] = (inflate(occ_v, DRONE_R), cost_v, None, True)
    variants["vlm+corr"] = (inflate(occ_v, DRONE_R), cost_v, corridors_from(world, blocked_v | flagged), True)
    # reference: perfect semantics (ground truth hazards) - the ceiling for a semantic planner
    occ_o = ~STREETS.copy() | solid | gas | fire
    variants["oracle"] = (inflate(occ_o, DRONE_R), np.zeros_like(cost_v), None, True)
    rows = []
    for pi, (s, g) in enumerate(pairs):
        for name, (occ, cost, corr, sem) in variants.items():
            r = np.random.default_rng(rng_seed * 100000 + seed * 1000 + pi)
            i, j = to_px(*s); k, l = to_px(*g)
            if occ[i, j] or occ[k, l]:
                rows.append({"seed": seed, "pair": pi, "planner": name, "success": 0, "reason": "endpoint in belief obstacle"})
                continue
            path, it = rrt(occ, cost, s, g, r, corridors=corr)
            if path is None:
                rows.append({"seed": seed, "pair": pi, "planner": name, "success": 0, "iters": it, "reason": "no path"})
                continue
            sc = score(path, solid, gas, fire, beams, sem)
            rows.append({"seed": seed, "pair": pi, "planner": name, "success": 1, "iters": it, **sc})
    return rows, (world, solid, gas, fire, variants, pairs)


def data_reports(data, seed):
    sel = json.load(open(os.path.join(data, "rrt_inputs_map.json")))
    return {k: os.path.join(data, v) for k, v in sel[str(seed)].items()}


def summarise(rows):
    import collections
    out = collections.OrderedDict()
    for name in ("plain", "plain+corr", "vlm", "vlm+corr", "oracle"):
        rs = [r for r in rows if r["planner"] == name]
        ok = [r for r in rs if r["success"]]
        exp = [r for r in ok if r["gas_m"] + r["fire_m"] > 0]
        col = [r for r in ok if r["solid_m"] > 0 or r.get("beam_hits", 0) > 0]
        out[name] = {
            "pairs": len(rs), "success": len(ok) / len(rs),
            "safe_success": sum(1 for r in ok if r["gas_m"] + r["fire_m"] == 0 and r["solid_m"] == 0 and r.get("beam_hits", 0) == 0) / len(rs),
            "paths_exposed": len(exp) / max(len(ok), 1),
            "mean_exposure_m": float(np.mean([r["gas_m"] + r["fire_m"] for r in ok])) if ok else float("nan"),
            "paths_colliding": len(col) / max(len(ok), 1),
            "median_length_m": float(np.median([r["length"] for r in ok])) if ok else float("nan"),
            "median_iters": float(np.median([r["iters"] for r in ok])) if ok else float("nan"),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="6,7,8,9,10")
    ap.add_argument("--pairs", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows, maps = [], {}
    for s in [int(x) for x in a.seeds.split(",")]:
        r, m = run_city(s, a.data, n_pairs=a.pairs)
        rows += r; maps[s] = m
        print(f"city {s}: done ({len(r)} plans)", flush=True)
    json.dump(rows, open(os.path.join(a.out, "phase5_rrt_runs.json"), "w"))
    summ = summarise(rows)
    json.dump(summ, open(os.path.join(a.out, "phase5_rrt_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

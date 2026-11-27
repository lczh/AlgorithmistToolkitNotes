#!/usr/bin/env python3
"""Data for figures/L11-reff-examples.tex: a graph drawn with edge widths
proportional to effective resistance (Chapter 11, sampling by effective
resistance).

The graph is built by hand from random pieces, in the shape of the classic
"effective resistance examples" picture, and laid out in cluster-separated
coordinates (each piece gets its own region of the page):
  * three dense random blobs G(40, 0.8) at the top-left, bottom-left and
    bottom-right corners; six parallel edges join the top-left and
    bottom-left blobs;
  * two circular dense graphs (40 rim vertices, circulant chords at offsets
    1, 2, 4, 7, 11, 15, 19, plus a center vertex joined to every rim vertex)
    at the middle left and middle right, joined by a horizontal path with
    three inner vertices;
  * four cliques K_8 near the corners, each with "hub" vertices joined to all
    of its vertices;
  * a top vertex T and a bottom vertex B, both joined to a row of 14 middle
    vertices (and to one rim vertex of the left circular graph), to the hubs
    of the top and bottom cliques, and to each other by a long arc;
  * the left and right sides of the rectangle (the right side passes through
    the leftmost rim vertex of the right circular graph), fans from the blobs
    to nearby hubs, and one long diagonal edge from a hub of the top-left
    clique to a vertex beside the bottom-right blob.

Effective resistances are exact: R(u,v) = (e_u - e_v)^T L^+ (e_u - e_v) with
L^+ from numpy.linalg.pinv (about 300 vertices).  Every edge is drawn, with
line width proportional to R(e); there is no downsampling.

Run from the repository root:  python3 figures/gen/L11-reff-examples.py
Writes figures/data/L11-reff-examples-{edges,vertices}.dat.
Only numpy and the standard library are used.
"""
import math
from pathlib import Path

import numpy as np

SEED = 11
PX = 0.0113          # cm per unit of the layout grid (grid is 1380 x 1000)
GRID_H = 1000.0


class Graph:
    def __init__(self):
        self.pos, self.kind, self.edges = [], [], set()

    def vertex(self, x, y, kind):
        self.pos.append((x, y))
        self.kind.append(kind)
        return len(self.pos) - 1

    def edge(self, u, v):
        if u != v:
            self.edges.add((min(u, v), max(u, v)))


def main():
    rng = np.random.default_rng(SEED)
    G = Graph()

    def blob(cx, cy, r, n=40, p=0.8):
        """Dense random graph G(n, p), vertices on a circle (so it draws as a
        solid disk of chords)."""
        ang = np.sort(rng.uniform(0, 2 * math.pi, n))
        vs = [G.vertex(cx + r * math.cos(a), cy + r * math.sin(a), "blob") for a in ang]
        while True:
            M = np.triu(rng.random((n, n)) < p, 1)
            deg = (M | M.T).sum(0)
            if deg.min() >= 5:
                break
        for i, j in zip(*np.nonzero(M)):
            G.edge(vs[i], vs[j])
        return vs, ang

    def clique(cx, cy, r, n=8):
        """K_n with vertices jittered around a small circle."""
        vs = []
        for k in range(n):
            a = 2 * math.pi * k / n + rng.uniform(-0.25, 0.25)
            rr = r * rng.uniform(0.55, 1.0)
            vs.append(G.vertex(cx + rr * math.cos(a), cy + rr * math.sin(a), "clique"))
        for i in range(n):
            for j in range(i + 1, n):
                G.edge(vs[i], vs[j])
        return vs

    def hub(x, y, members):
        h = G.vertex(x, y, "hub")
        for m in members:
            G.edge(h, m)
        return h

    def circular(cx, cy, r, n=40, offsets=(1, 2, 4, 7, 11, 15, 19)):
        rim = [G.vertex(cx + r * math.cos(2 * math.pi * k / n),
                        cy + r * math.sin(2 * math.pi * k / n), "rim") for k in range(n)]
        for k in range(n):
            for o in offsets:
                G.edge(rim[k], rim[(k + o) % n])
        c = G.vertex(cx, cy, "center")
        for v in rim:
            G.edge(c, v)
        return rim, c

    def nearest(vs, x, y, k):
        d = [(math.hypot(G.pos[v][0] - x, G.pos[v][1] - y), v) for v in vs]
        return [v for _, v in sorted(d)[:k]]

    # Layout grid: x in [0, 1380] to the right, y in [0, 1000] downward.
    # --- dense blobs
    tlb, _ = blob(140, 125, 68)
    blb, _ = blob(195, 885, 72)
    brb, _ = blob(1215, 885, 60)
    # --- circular graphs
    lc, lc_c = circular(190, 400, 160)
    rc, rc_c = circular(1160, 400, 160)
    # --- cliques
    tlc = clique(262, 128, 50)
    trc = clique(1028, 130, 52)
    blc = clique(282, 885, 50)
    brc = clique(1010, 892, 52)
    # --- hubs of the cliques
    h_tl_r = hub(425, 128, tlc)        # top-left clique, right hub
    h_tl_b = hub(258, 262, tlc)        # top-left clique, bottom hub (left side)
    h_tr_l = hub(872, 128, trc)
    h_tr_t = hub(1020, 35, trc)
    h_tr_b = hub(1015, 290, trc)       # right side, top
    h_bl_t = hub(255, 725, blc)        # left side, bottom
    h_bl_r = hub(400, 888, blc)
    h_bl_b = hub(250, 980, blc)
    h_br_t = hub(1010, 740, brc)       # right side, bottom
    h_br_l = hub(848, 888, brc)
    h_br_b = hub(1012, 952, brc)
    h_brb = hub(1080, 795, nearest(brc, 1080, 795, 3))   # vertex beside the BR blob
    # --- top, bottom and the middle row
    T = G.vertex(610, 35, "hub")
    B = G.vertex(610, 965, "hub")
    mids = [G.vertex(333 + 46.4 * i, 500, "mid") for i in range(14)]
    lc_att = nearest(lc, 300, 515, 1)[0]
    for m in mids + [lc_att]:
        G.edge(T, m)
        G.edge(B, m)
    # --- the rectangle: T and B to the corner hubs, and the two sides
    for u, v in [(T, h_tl_r), (T, h_tr_l), (B, h_bl_r), (B, h_br_l)]:
        G.edge(u, v)
    G.edge(h_tl_b, h_bl_t)                       # left side
    rc_left = nearest(rc, 1000, 400, 1)[0]
    G.edge(h_tr_b, rc_left)                      # right side, through the
    G.edge(rc_left, h_br_t)                      # right circular graph
    # --- horizontal path between the circular graphs
    lc_right = nearest(lc, 350, 400, 1)[0]
    path = [lc_right] + [G.vertex(x, 400, "path") for x in (515, 675, 838)] + [rc_left]
    for u, v in zip(path, path[1:]):
        G.edge(u, v)
    # --- fans from the blobs to nearby hubs
    for v in nearest(tlb, 258, 262, 14):
        G.edge(v, h_tl_b)
    for v in nearest(blb, 250, 980, 12):
        G.edge(v, h_bl_b)
    for v in nearest(blb, 282, 885, 4):          # blob touching its clique
        G.edge(v, nearest(blc, G.pos[v][0], G.pos[v][1], 1)[0])
    for v in nearest(brb, 1080, 795, 16):
        G.edge(v, h_brb)
    # --- six parallel edges between the top-left and bottom-left blobs
    tl_low = sorted(nearest(tlb, 140, 260, 6), key=lambda v: G.pos[v][0])
    bl_high = sorted(nearest(blb, 175, 760, 6), key=lambda v: G.pos[v][0])
    for u, v in zip(tl_low, bl_high):
        G.edge(u, v)
    # --- the long diagonal
    G.edge(h_tl_b, h_brb)
    # --- the long arc from T to B (drawn as a curve)
    arc = (T, B)
    G.edge(*arc)

    # ---------------- effective resistances
    n = len(G.pos)
    E = sorted(G.edges)
    L = np.zeros((n, n))
    for u, v in E:
        L[u, u] += 1; L[v, v] += 1; L[u, v] -= 1; L[v, u] -= 1
    assert np.sum(np.abs(np.linalg.eigvalsh(L)) < 1e-9) == 1, "graph must be connected"
    Lp = np.linalg.pinv(L)
    R = {(u, v): Lp[u, u] + Lp[v, v] - 2 * Lp[u, v] for u, v in E}
    total = sum(R.values())
    assert abs(total - (n - 1)) < 1e-6, total     # Foster's theorem

    # ---------------- output (cm; y up)
    root = Path(__file__).resolve().parents[2]
    data = root / "figures" / "data"
    data.mkdir(parents=True, exist_ok=True)
    cm = lambda p: (p[0] * PX, (GRID_H - p[1]) * PX)

    segs = []
    for e in E:
        if e == arc:
            # half-ellipse bulging to the right, centered between T and B
            x0, y0 = 610, 500
            pts = [(x0 + 355 * math.sin(t), y0 - 465 * math.cos(t))
                   for t in np.linspace(0, math.pi, 41)]
            for a, b in zip(pts, pts[1:]):
                segs.append((R[e], cm(a), cm(b)))
        else:
            segs.append((R[e], cm(G.pos[e[0]]), cm(G.pos[e[1]])))
    segs.sort(key=lambda s: s[0])          # thick edges are drawn last
    with open(data / "L11-reff-examples-edges.dat", "w") as f:
        f.write("# one segment per row: start (x, y) in cm, displacement (u, v), "
                "effective resistance r of its edge (the arc T-B is split into 40 segments)\n")
        f.write("x y u v r\n")
        for r, a, b in segs:
            f.write(f"{a[0]:.4f} {a[1]:.4f} {b[0]-a[0]:.4f} {b[1]-a[1]:.4f} {r:.5f}\n")

    size = {"blob": 0.9, "rim": 0.9, "path": 1.3, "clique": 1.6,
            "hub": 2.0, "mid": 2.3, "center": 2.3}
    with open(data / "L11-reff-examples-vertices.dat", "w") as f:
        f.write("# x y in cm; s = marker radius in pt\n")
        f.write("x y s\n")
        for p, k in zip(G.pos, G.kind):
            x, y = cm(p)
            f.write(f"{x:.4f} {y:.4f} {size[k]}\n")

    # ---------------- report
    def rep(name, es):
        rs = [R[e] for e in es]
        print(f"{name:34s} n={len(rs):4d}  R in [{min(rs):.3f}, {max(rs):.3f}]  mean {np.mean(rs):.3f}")
    ed = lambda u, v: (min(u, v), max(u, v))
    inside = lambda vs: [e for e in E if e[0] in vs and e[1] in vs]
    print(f"{n} vertices, {len(E)} edges; sum of R = {total:.3f} = n - 1")
    rep("top-left blob (inside)", inside(set(tlb)))
    rep("bottom-left blob (inside)", inside(set(blb)))
    rep("bottom-right blob (inside)", inside(set(brb)))
    rep("left circular graph (inside)", inside(set(lc + [lc_c])))
    rep("right circular graph (inside)", inside(set(rc + [rc_c])))
    rep("cliques (inside)", inside(set(tlc)) + inside(set(trc)) + inside(set(blc)) + inside(set(brc)))
    rep("spokes T/B to middle row", [ed(T, m) for m in mids] + [ed(B, m) for m in mids])
    rep("T/B to left circular graph", [ed(T, lc_att), ed(B, lc_att)])
    rep("rectangle: T/B to corner hubs", [ed(T, h_tl_r), ed(T, h_tr_l), ed(B, h_bl_r), ed(B, h_br_l)])
    rep("left side", [ed(h_tl_b, h_bl_t)])
    rep("right side", [ed(h_tr_b, rc_left), ed(rc_left, h_br_t)])
    rep("horizontal path", [ed(u, v) for u, v in zip(path, path[1:])])
    rep("diagonal", [ed(h_tl_b, h_brb)])
    rep("parallel blob edges", [ed(u, v) for u, v in zip(tl_low, bl_high)])
    rep("arc T-B", [arc])
    allr = np.array([R[e] for e in E])
    print(f"all edges: max R {allr.max():.3f}; edges with R > 0.3: {np.sum(allr > 0.3)}")


if __name__ == "__main__":
    main()

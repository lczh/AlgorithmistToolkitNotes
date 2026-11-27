#!/usr/bin/env python3
"""Data for figures/L06-cut-mixing.tex: a random walk on two dense clusters
joined by a sparse cut (Chapter 6, "Conductance controls mixing").

Graph: two random graphs G(15, 0.45) (each redrawn until connected), the
left one on vertices 0..14 and the right one on 15..29, joined by the path
0 - 30 - 31 - 15, so vertices 30 and 31 have degree 2 and the cut is one
edge.  The seed was picked by `--search` among seeds whose degrees match the
original picture (2m = 194, cluster degrees from 3 to 10), so that the
numbers at t = 90 come out close to the original's.

Walk: the simple (non-lazy) walk p_t = W^t p_0 with W = A D^{-1}, started at
vertex 7 (the far side of the left cluster).  The graph has odd cycles, so
this walk converges.  The lazy walk W' = (I + W)/2 gives almost the same
pictures at twice the times (printed below as a check).

Run from the repository root:  python3 figures/gen/L06-cut-mixing.py
Writes figures/data/L06-cut-mixing-{edges,vertices}.dat.
Only numpy and the standard library are used.
"""
import math
import sys
from pathlib import Path

import numpy as np

N_CLUSTER = 15
P_EDGE = 0.45
SEED = 2870
START = 7
T_EARLY, T_LATE = 20, 90

# Layout, in cm (panel (a) and (c) scale; panel (b) is drawn at half size).
CENTER_X = 4.2      # cluster centers at (-CENTER_X, 0) and (+CENTER_X, 0)
RADIUS = 2.2        # vertices on a circle of this radius
DOT_PT_PER_SQRT_P = 10.6   # dot radius in pt = this * sqrt(probability)


def build(seed, n=N_CLUSTER, p=P_EDGE):
    """Adjacency matrix of the two-cluster graph."""
    rng = np.random.default_rng(seed)
    A = np.zeros((2 * n + 2, 2 * n + 2))
    for c in range(2):
        off = c * n
        while True:
            M = np.triu(rng.random((n, n)) < p, 1)
            M = (M | M.T).astype(float)
            reach = np.linalg.matrix_power(M + np.eye(n), n)
            if (reach > 0).all():
                break
        A[off:off + n, off:off + n] = M
    for u, v in [(0, 2 * n), (2 * n, 2 * n + 1), (2 * n + 1, n)]:
        A[u, v] = A[v, u] = 1
    return A


def walk(A, start, times, lazy=False):
    d = A.sum(axis=0)
    W = A / d                       # column j is the distribution after one step from j
    if lazy:
        W = 0.5 * (np.eye(len(d)) + W)
    p = np.zeros(len(d))
    p[start] = 1.0
    out = {}
    for t in range(1, max(times) + 1):
        p = W @ p
        if t in times:
            out[t] = p.copy()
    return out, d / d.sum()


def search(n_seeds=40000):
    """Rank seeds by closeness of the t = 90 ratios to the original picture's."""
    n = N_CLUSTER
    rows = []
    for seed in range(n_seeds):
        A = build(seed)
        d = A.sum(axis=0)
        if d.sum() != 194 or d[:2 * n].min() != 3 or d.max() != 10:
            continue
        out, pi = walk(A, START, {T_LATE})
        r = out[T_LATE] / pi
        left, right = r[1:n], r[n:2 * n]
        score = (abs(left.min() - 1.48) + abs(left.max() - 1.50) + abs(r[0] - 1.45)
                 + abs(r[2 * n] - 1.14) + abs(r[2 * n + 1] - 0.83)
                 + abs(right.min() - 0.46) + abs(right.max() - 0.52))
        rows.append((score, seed))
    rows.sort()
    print(rows[:10])


def layout(n=N_CLUSTER):
    """Vertex positions (cm) and outward label directions."""
    pos, out = [], []
    for c, (cx, phase) in enumerate([(-CENTER_X, 0.0), (CENTER_X, math.pi)]):
        for k in range(n):
            a = phase + 2 * math.pi * k / n
            pos.append((cx + RADIUS * math.cos(a), RADIUS * math.sin(a)))
            out.append((math.cos(a), math.sin(a)))
    # The two vertices on the path at the cut sit between the circles.
    gap_l, gap_r = -CENTER_X + RADIUS, CENTER_X - RADIUS
    pos.append((gap_l + (gap_r - gap_l) / 3, 0.0))
    pos.append((gap_l + 2 * (gap_r - gap_l) / 3, 0.0))
    out += [(0.0, 1.0), (0.0, 1.0)]
    # The attachment vertices face the path; put their labels below it.
    out[0] = (0.5, -1.0)
    out[n] = (-0.5, -1.0)
    return np.array(pos), np.array([np.array(u) / np.linalg.norm(u) for u in out])


def label_center(v, u, dot_cm, w_cm, h_cm, gap_cm=0.07):
    """Center of a w x h label box placed just outside the dot, along u."""
    ux, uy = u
    t = min(w_cm / 2 / abs(ux) if abs(ux) > 1e-9 else 1e9,
            h_cm / 2 / abs(uy) if abs(uy) > 1e-9 else 1e9)
    return v + u * (dot_cm + gap_cm + t)


def main():
    if "--search" in sys.argv:
        search()
        return
    root = Path(__file__).resolve().parents[2]
    data = root / "figures" / "data"
    data.mkdir(parents=True, exist_ok=True)
    n = N_CLUSTER

    A = build(SEED)
    d = A.sum(axis=0)
    out, pi = walk(A, START, {T_EARLY, T_LATE})
    p20, p90 = out[T_EARLY], out[T_LATE]
    r90 = p90 / pi
    pos, udir = layout()

    pt = 2.54 / 72.27   # cm per pt
    rad = lambda p: DOT_PT_PER_SQRT_P * math.sqrt(max(p, 0.0))
    # Label boxes in \tiny with 0.8pt inner sep: "0.04124" and "1.497".
    w_pi, w_r, h_lab = 0.91, 0.65, 0.25  # \tiny is 6pt at 11pt: measured box widths

    with open(data / "L06-cut-mixing-vertices.dat", "w") as f:
        f.write("# x y (cm, full-size panels); rpi r20 r90 = dot radii in pt "
                "(radius = %.1f*sqrt(prob)); pix piy rx ry = label centers (cm)\n"
                % DOT_PT_PER_SQRT_P)
        f.write("x y pi p20 p90 ratio90 rpi r20 r90 pix piy rx ry labpi labr\n")
        for v in range(len(d)):
            x, y = pos[v]
            lp = label_center(pos[v], udir[v], rad(pi[v]) * pt, w_pi, h_lab)
            lr = label_center(pos[v], udir[v], rad(p90[v]) * pt, w_r, h_lab)
            f.write(f"{x:.4f} {y:.4f} {pi[v]:.6f} {p20[v]:.6f} {p90[v]:.6f} "
                    f"{r90[v]:.4f} {rad(pi[v]):.3f} {rad(p20[v]):.3f} {rad(p90[v]):.3f} "
                    f"{lp[0]:.4f} {lp[1]:.4f} {lr[0]:.4f} {lr[1]:.4f} "
                    f"{pi[v]:.5f} {r90[v]:.3f}\n")

    with open(data / "L06-cut-mixing-edges.dat", "w") as f:
        f.write("# one edge per block: two rows x y (cm), blocks separated by a 'nan nan' row\n")
        f.write("x y\n")
        iu, ju = np.nonzero(np.triu(A, 1))
        for u, v in zip(iu, ju):
            f.write(f"{pos[u][0]:.4f} {pos[u][1]:.4f}\n{pos[v][0]:.4f} {pos[v][1]:.4f}\nnan nan\n")

    # Numbers quoted in the caption.
    L, R = slice(1, n), slice(n, 2 * n)
    print(f"2m = {d.sum():.0f}; cluster degrees {d[:2*n].min():.0f}..{d[:2*n].max():.0f}; "
          f"pi range {pi[:2*n].min():.4f}..{pi[:2*n].max():.4f}; path pi {pi[2*n]:.5f}")
    print(f"edges: left {A[:n,:n].sum()/2:.0f}, right {A[n:2*n,n:2*n].sum()/2:.0f}, total {A.sum()/2:.0f}")
    print(f"t={T_EARLY}: mass in left cluster {p20[:n].sum():.3f}, right {p20[n:2*n].sum():.4f}; "
          f"ratio left {(p20/pi)[:n].min():.2f}..{(p20/pi)[:n].max():.2f}")
    print(f"t={T_LATE}: ratio left (excl. attach) {r90[L].min():.3f}..{r90[L].max():.3f}, "
          f"attach {r90[0]:.3f}, path {r90[2*n]:.3f} {r90[2*n+1]:.3f}, "
          f"right {r90[R].min():.3f}..{r90[R].max():.3f} (right attach {r90[n]:.3f})")
    lz, _ = walk(A, START, {2 * T_EARLY, 2 * T_LATE}, lazy=True)
    print(f"check, lazy walk at t={2*T_EARLY}: left mass {lz[2*T_EARLY][:n].sum():.3f}; "
          f"at t={2*T_LATE}: ratio left {(lz[2*T_LATE]/pi)[L].min():.3f}..{(lz[2*T_LATE]/pi)[L].max():.3f}, "
          f"path {(lz[2*T_LATE]/pi)[2*n]:.3f} {(lz[2*T_LATE]/pi)[2*n+1]:.3f}, "
          f"right {(lz[2*T_LATE]/pi)[R].min():.3f}..{(lz[2*T_LATE]/pi)[R].max():.3f}")


if __name__ == "__main__":
    main()

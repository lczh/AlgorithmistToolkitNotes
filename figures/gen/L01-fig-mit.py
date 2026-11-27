"""Figure L01:fig:mit: a graph with 9821 vertices and 14131 edges (its
adjacency matrix has 28262 nonzeros), shown three ways: the sparsity pattern
of its adjacency matrix with the vertices in random order, a drawing at random
coordinates, and the spectral drawing (v2, v3).

The graph of the original slide is not available, so this script builds a
graph of the same kind with exactly the same vertex and edge counts: a planar
quadrilateral mesh in which the letters M, I, T are meshed three times as
finely as the rest.
  * Coarse grid: 54 x 32 nodes (53 x 31 cells). Every coarse edge is
    subdivided into 3 (two degree-2 vertices on it); one edge of the bottom
    boundary is subdivided into 4 instead, to make the vertex count exact.
  * Letter cells (332 coarse cells forming blocky letters M, I, T): each is
    refined into 3 x 3 fine cells.
  * Transition: below the tip of the M's V, the middle of the I and the middle
    of the T's stem, two fine lines continue one coarse cell further down
    (12 short paths of 3 edges each).
Counts (checked below): n = 9821 vertices, m = 14131 edges. The vertices are
then put in random order (fixed seed).

Writes (all in figures/data/):
  L01-fig-mit-spy.png       sparsity pattern of all 28262 nonzeros, as a
                            1-bit raster: pixel (p, q) of the 400 x 400 image
                            is black iff some nonzero (i, j) has
                            floor(400 (i-1)/n) = p and floor(400 (j-1)/n) = q
                            (28262 vector marks exceed pdflatex's memory)
  L01-fig-mit-random.dat    random-coordinate drawing; DOWNSAMPLED: a uniform
                            random sample of 3000 of the 14131 edges (already a
                            solid gray square at the printed size)
  L01-fig-mit-spectral.dat  spectral drawing; DOWNSAMPLED for the plot file:
                            each run u - x1 - ... - xk - w of subdivision
                            vertices (degree 2, evenly spaced in the mesh) is
                            drawn as the single segment u - w. For a degree-2
                            vertex, L v = lambda v gives
                            v(x) = (v(left) + v(right)) / (2 - lambda), so the
                            dropped vertices lie on the segment up to a relative
                            error of order lambda ~ 1e-3 (the script prints the
                            largest distance, far below a printed line width).
                            All other edges are drawn.
Run: python3 figures/gen/L01-fig-mit.py
"""
import os
import struct
import zlib

import numpy as np

from L01_common import DATA, fiedler_pair, fmt, trails

SEED = 18408
rng = np.random.default_rng(SEED)

K = 3                        # refinement factor of the letters
a, b = 54, 32                # coarse grid nodes
CW, CH = a - 1, b - 1        # coarse cells
X, Y = np.meshgrid(np.arange(CW) + 0.5, np.arange(CH) + 0.5, indexing="ij")


def box(x0, x1, y0, y1):
    return (X > x0) & (X < x1) & (Y > y0) & (Y < y1)


def near_segment(x0, y0, x1, y1, r):
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((X - x0) * dx + (Y - y0) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(X - x0 - t * dx, Y - y0 - t * dy) < r


# --- blocky letters on the coarse cells (cell (i, j) is [i, i+1] x [j, j+1])
Y0, Y1 = 7, 24               # letter rows
mask = np.zeros((CW, CH), bool)
# M: two stems of width 3 and two diagonals meeting in a V
MX0, MX1, WM = 9, 23, 3
mask |= box(MX0, MX0 + WM, Y0, Y1) | box(MX1 - WM, MX1, Y0, Y1)
vy = Y0 + 0.3 * (Y1 - Y0)
mask |= near_segment(MX0 + WM / 2, Y1 - 0.5, (MX0 + MX1) / 2, vy, 1.5) & (Y < Y1)
mask |= near_segment(MX1 - WM / 2, Y1 - 0.5, (MX0 + MX1) / 2, vy, 1.5) & (Y < Y1)
# I: width 4
mask |= box(26, 30, Y0, Y1)
# T: bar of height 4, stem of width 4
mask |= box(32, 46, Y1 - 4, Y1) | box(37, 41, Y0, Y1)
assert mask.sum() == 332, mask.sum()

# transition paths: (cell column, fine offset) below the lowest letter cell
# of the V tip of the M (columns 15, 16), the I (27, 28), the T's stem (38, 39)
tip = int(np.nonzero(mask[15])[0].min())
assert np.nonzero(mask[16])[0].min() == tip and not mask[14, tip] and not mask[17, tip]
trans = [(ci, Y0 - 1, s) for ci in (27, 28, 38, 39) for s in (1, 2)]
trans += [(ci, tip - 1, s) for ci in (15, 16) for s in (1, 2)]
for ci, cj, s in trans:
    assert not mask[ci, cj] and mask[ci, cj + 1]

# --- the mesh on the fine grid: (i, j), 0 <= i <= K CW, 0 <= j <= K CH
I, J = np.meshgrid(np.arange(K * CW + 1), np.arange(K * CH + 1), indexing="ij")
cell_of = np.zeros(I.shape, bool)               # fine point inside a letter cell
cell_of[: K * CW, : K * CH] = np.repeat(np.repeat(mask, K, 0), K, 1)
present = (I % K == 0) | (J % K == 0) | cell_of
for ci, cj, s in trans:
    present[K * ci + s, K * cj + 1: K * cj + K] = True
idx = -np.ones(present.shape, int)
idx[present] = np.arange(present.sum())
coords = np.column_stack([I[present], J[present]]).astype(float)


def in_letter(i, j):
    return mask[min(i // K, CW - 1), min(j // K, CH - 1)]


edges = []
for i in range(K * CW):                         # horizontal fine edges
    for j in range(K * CH + 1):
        if (j % K == 0 or in_letter(i, j)) and present[i, j] and present[i + 1, j]:
            edges.append((idx[i, j], idx[i + 1, j]))
for i in range(K * CW + 1):                     # vertical fine edges
    for j in range(K * CH):
        if (i % K == 0 or in_letter(i, j)) and present[i, j] and present[i, j + 1]:
            edges.append((idx[i, j], idx[i, j + 1]))
for ci, cj, s in trans:                         # transition paths
    for j in range(K * cj, K * cj + K):
        e = (idx[K * ci + s, j], idx[K * ci + s, j + 1])
        if e not in edges:
            edges.append(e)
# one bottom-boundary coarse edge subdivided into 4: u - p - q - w becomes
# u - p - new - q - w, evenly spaced
c0 = K * (CW // 2)
p, q = idx[c0 + 1, 0], idx[c0 + 2, 0]
edges.remove((p, q))
new = len(coords)
coords = np.vstack([coords, [c0 + 1.5, 0]])
coords[p], coords[q] = (c0 + 0.75, 0), (c0 + 2.25, 0)
edges += [(p, new), (new, q)]
edges = np.array(edges)
n, m = len(coords), len(edges)
assert n == 9821 and m == 14131, (n, m)
assert len(np.unique(np.sort(edges, axis=1), axis=0)) == m   # simple graph

# --- random vertex order
perm = rng.permutation(n)                       # new label of each vertex
E = perm[edges]
coords = coords[np.argsort(perm)]

lam, v2, v3 = fiedler_pair(n, E)
# signs are arbitrary: put the M on the left and the top of the mesh on top
if v2[perm[idx[0, K * CH // 2]]] > 0:
    v2 = -v2
if v3[perm[idx[K * CW // 2, K * CH]]] < 0:
    v3 = -v3
print("n %d, m %d, nonzeros %d" % (n, m, 2 * m))
print("lambda2 %.3e lambda3 %.3e" % (lam[1], lam[2]))
print("v2 range [%.4f, %.4f], v3 range [%.4f, %.4f]" % (v2.min(), v2.max(), v3.min(), v3.max()))

# --- panel 1: sparsity pattern as a 1-bit PNG (row 1 at the top)
R = 400
img = np.zeros((R, R), bool)
rows = np.concatenate([E[:, 0], E[:, 1]])
cols = np.concatenate([E[:, 1], E[:, 0]])
img[rows * R // n, cols * R // n] = True
print("spy raster: %.1f%% of pixels black" % (100 * img.mean()))
packed = np.packbits(~img, axis=1)              # 1 = white
raw = b"".join(b"\x00" + packed[r].tobytes() for r in range(R))


def chunk(tag, data):
    return (struct.pack(">I", len(data)) + tag + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))


with open(os.path.join(DATA, "L01-fig-mit-spy.png"), "wb") as f:
    f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", R, R, 1, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

# --- panel 2: random coordinates in [0,1]^2; a random sample of 3000 edges
Rc = rng.uniform(size=(n, 2))
sample = E[rng.choice(m, 3000, replace=False)]
with open(os.path.join(DATA, "L01-fig-mit-random.dat"), "w") as f:
    f.write("x y\n")
    for t in trails(n, sample):
        for v in t:
            f.write("%s %s\n" % (fmt(Rc[v, 0]), fmt(Rc[v, 1])))
        f.write("nan nan\n")

# --- panel 3: spectral drawing with runs of subdivision vertices contracted.
# A vertex is contracted if it has degree 2 and sits halfway between its two
# neighbors in the mesh (so the four corner vertices are kept).
nbrs = [[] for _ in range(n)]
for u, w in E:
    nbrs[u].append(w)
    nbrs[w].append(u)
sub = np.array([len(nb) == 2 and np.allclose(2 * coords[v], coords[nb[0]] + coords[nb[1]])
                for v, nb in enumerate(nbrs)])
S = np.column_stack([v2, v3])


def run_end(prev, cur):
    """Walk from prev through cur along subdivision vertices; return the
    first vertex that is not one, and the subdivision vertices passed."""
    passed = []
    while sub[cur]:
        passed.append(cur)
        nxt = nbrs[cur][0] if nbrs[cur][0] != prev else nbrs[cur][1]
        prev, cur = cur, nxt
    return cur, passed


draw_edges = set()
maxdev = 0.0
for u, w in E:
    if sub[u] and sub[w]:
        continue                                # handled from a run's end
    if sub[u]:
        u, w = w, u
    end, passed = run_end(u, w)
    draw_edges.add((min(u, end), max(u, end)))
    if passed:
        d = S[end] - S[u]
        for x in passed:
            t = np.clip(np.dot(S[x] - S[u], d) / np.dot(d, d), 0, 1)
            maxdev = max(maxdev, np.linalg.norm(S[x] - S[u] - t * d))
draw_edges = np.array(sorted(draw_edges))
span = (S.max(0) - S.min(0)).max()
print("spectral panel: %d segments drawn for %d edges; largest distance of a "
      "dropped vertex from its segment %.2e (%.1e of the drawing's width)"
      % (len(draw_edges), m, maxdev, maxdev / span))
T = trails(n, draw_edges)
with open(os.path.join(DATA, "L01-fig-mit-spectral.dat"), "w") as f:
    f.write("x y\n")
    for t in T:
        for v in t:
            f.write("%s %s\n" % (fmt(v2[v]), fmt(v3[v])))
        f.write("nan nan\n")

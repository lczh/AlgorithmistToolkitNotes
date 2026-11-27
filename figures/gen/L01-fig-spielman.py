"""Figure L01:fig:spielman: a shield-shaped geometric mesh, drawn with its
own ("handmade") coordinates and with the Laplacian eigenvectors (v2, v3).

After Dan Spielman's example graph: a planar triangulation of a few hundred
points in [50,300] x [0,300], shaped like a shield (flat top, vertical sides,
rounded bottom), with a dense regular triangular patch in the middle. The
original point set is not available, so a similar mesh is generated here
(fixed seed): the patch is a piece of the triangular lattice, and the other
points are placed by a small DistMesh-style relaxation (Persson and Strang)
with a target spacing that grows away from the patch. The graph is the
Delaunay triangulation of all the points, which is planar and, since the
shield is convex, fills the shield exactly.

Writes figures/data/L01-fig-spielman-{edges,verts}.dat with columns
gx gy (handmade coordinates) and sx sy (= v2, v3).
Run: python3 figures/gen/L01-fig-spielman.py
"""
import os

import numpy as np
from scipy.spatial import Delaunay

from L01_common import DATA, fiedler_pair, segments_cross, trails, unique_edges, \
    write_points, write_trails

SEED = 2
rng = np.random.default_rng(SEED)

# --- shield = rectangle [70,300] x [100,280] united with the ellipse centered
#     at (185,100) with semi-axes 115, 75 (its lower half is the rounded bottom)
X0, X1, YT, YS = 70.0, 300.0, 280.0, 100.0
CX, A, B = (X0 + X1) / 2, (X1 - X0) / 2, 75.0


def sdist(p):
    """Signed distance to the shield boundary (negative inside; the ellipse
    part is a standard first-order approximation)."""
    x, y = p[:, 0], p[:, 1]
    d_rect = np.maximum.reduce([X0 - x, x - X1, YS - y, y - YT])
    r = np.sqrt(((x - CX) / A) ** 2 + ((y - YS) / B) ** 2)
    d_ell = (r - 1) * B
    return np.minimum(d_rect, d_ell)


# --- dense regular triangular patch in the middle (spacing h)
h = 9.6
patch = []
for j in range(13):
    y = 102 + j * h * np.sqrt(3) / 2
    for i in range(19 - (j % 2)):
        patch.append((100 + i * h + (j % 2) * h / 2, y))
patch = np.array(patch)
PATCH_LO, PATCH_HI = patch.min(0), patch.max(0)


def size(p):
    """Target edge length: h at the patch, growing to RMAX away from it."""
    q = np.maximum(np.maximum(PATCH_LO - p, p - PATCH_HI), 0)
    d = np.linalg.norm(q, axis=1)
    return np.minimum(RMAX, h * 1.15 + 0.25 * d)


RMAX = 22.0
NFREE = 170
corners = np.array([(X0, YT), (X1, YT), (X0, YS), (X1, YS)])
pfix = np.vstack([corners, patch])

# initial free points: rejection sampling with density ~ 1/size^2,
# outside the patch (with a margin)
cand = np.column_stack([rng.uniform(X0, X1, 20000), rng.uniform(YS - B, YT, 20000)])
cand = cand[sdist(cand) < -1.0]
inpatch = np.all((cand > PATCH_LO - 0.6 * h) & (cand < PATCH_HI + 0.6 * h), axis=1)
cand = cand[~inpatch]
keep = rng.uniform(size=len(cand)) < (h / size(cand)) ** 2
free = cand[keep]
free = free[rng.permutation(len(free))[:NFREE]]

# --- DistMesh-style relaxation of the free points (fixed points stay put)
nfix = len(pfix)
P = np.vstack([pfix, free])
dt, geps = 0.2, 1e-3
for _ in range(400):
    t = Delaunay(P).simplices
    cen = P[t].mean(axis=1)
    t = t[sdist(cen) < -geps * h]
    bars = unique_edges(t)
    vec = P[bars[:, 0]] - P[bars[:, 1]]
    L = np.linalg.norm(vec, axis=1)
    hb = size((P[bars[:, 0]] + P[bars[:, 1]]) / 2)
    L0 = hb * 1.2 * np.sqrt(np.sum(L ** 2) / np.sum(hb ** 2))
    F = np.maximum(L0 - L, 0)
    Fv = (F / L)[:, None] * vec
    Ftot = np.zeros_like(P)
    np.add.at(Ftot, bars[:, 0], Fv)
    np.add.at(Ftot, bars[:, 1], -Fv)
    Ftot[:nfix] = 0
    P = P + dt * Ftot
    # project points that left the shield back onto its boundary
    d = sdist(P)
    out = d > 0
    if out.any():
        e = 1e-4 * h
        gx = (sdist(P[out] + [e, 0]) - d[out]) / e
        gy = (sdist(P[out] + [0, e]) - d[out]) / e
        P[out] -= d[out, None] * np.column_stack([gx, gy])

pts = P
# final mesh: Delaunay triangles whose centroid is inside the shield (this
# drops the slivers Delaunay adds between nearly collinear boundary points)
t = Delaunay(pts).simplices
t = t[sdist(pts[t].mean(axis=1)) < -geps * h]
used = np.unique(t)
assert len(used) == len(pts)
edges = unique_edges(t)
n = len(pts)
lam, v2, v3 = fiedler_pair(n, edges)
# Signs of v2 and v3 are arbitrary; fix them so that the top edge of the
# shield ends up on top and its left side on the left, as in the original.
top = pts[:, 1] > YT - 1
if v3[top].mean() < 0:
    v3 = -v3
left = pts[:, 0] < X0 + 1
if v2[left].mean() > 0:
    v2 = -v2

print("vertices %d, edges %d, lambda2 %.5f, lambda3 %.5f" % (n, len(edges), lam[1], lam[2]))
print("v2 range [%.3f, %.3f], v3 range [%.3f, %.3f]" % (v2.min(), v2.max(), v3.min(), v3.max()))
S = np.column_stack([v2, v3])
print("edge crossings: handmade %d, spectral %d"
      % (segments_cross(pts, edges), segments_cross(S, edges)))

T = trails(n, edges)
cols = [pts[:, 0], pts[:, 1], v2, v3]
write_trails(os.path.join(DATA, "L01-fig-spielman-edges.dat"), cols, T, "gx gy sx sy")
write_points(os.path.join(DATA, "L01-fig-spielman-verts.dat"), cols, "gx gy sx sy")

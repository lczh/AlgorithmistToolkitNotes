"""Figure L01:fig:airfoil: a finite-element mesh around a two-element airfoil
(a long thin main wing and a small flap behind it, lower right), drawn with
its own ("handmade") coordinates and with the Laplacian eigenvectors (v2, v3).

The mesh of the original slide (the classic airfoil test graph) is not used:
this script generates a similar one. Both airfoil sections are NACA-style
profiles (cambered main wing, flap deflected downward). The mesh points are
placed by a small DistMesh-style relaxation (Persson and Strang) with a target
spacing that is small at the airfoil surfaces and grows linearly with the
distance from them, so the mesh is very fine near the surfaces and coarse far
away. The graph is the Delaunay triangulation of the points, minus the
triangles inside the two airfoils (the two holes); Delaunay is made to conform
to the airfoil outlines by splitting outline segments, and the script checks
that no edge crosses an airfoil and that both outlines are cycles of the mesh.
Coordinates are scaled to the order of 10^9, as on the slide's axes.

What the computed drawing shows: the outer (box) boundary of the mesh becomes
the inner loop of a thick band, the main wing's outline becomes the band's
outer edge, and the flap's outline becomes a long thin loop at the bottom.

Writes figures/data/L01-fig-airfoil-edges.dat (the edges, as trails separated
by nan rows) with columns gx gy (own coordinates) and sx sy (= v2, v3).
Run: python3 figures/gen/L01-fig-airfoil.py
"""
import os

import numpy as np
from scipy.spatial import Delaunay, cKDTree

from L01_common import DATA, fiedler_pair, segments_cross, trails, unique_edges, \
    write_trails

SEED = 1
rng = np.random.default_rng(SEED)

H0 = 0.018     # spacing at the airfoil surfaces
GROW = 0.3     # growth of the spacing per unit distance from the airfoils
HMAX = 0.45    # far-field spacing
BOX = (0.05, 4.25, 0.05, 4.25)


def naca(chord, t, m, p, ns):
    """Closed NACA 4-digit-style profile with a slightly thickened (blunt)
    trailing edge, sampled at ~uniform arclength; counterclockwise, LE at the
    origin, chord along +x."""
    x = (1 - np.cos(np.linspace(0, np.pi, 2000))) / 2
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2
                  + 0.2843 * x ** 3 - 0.1036 * x ** 4) + 0.012 * x
    yc = np.where(x < p, m / p ** 2 * (2 * p * x - x ** 2),
                  m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x ** 2))
    upper = np.column_stack([x, yc + yt])[::-1]       # TE -> LE
    lower = np.column_stack([x, yc - yt])[1:]         # LE -> TE
    te = np.column_stack([np.ones(5), np.linspace(lower[-1, 1], upper[0, 1], 7)[1:-1]])
    curve = np.vstack([upper, lower, te]) * chord
    seg = np.linalg.norm(np.diff(np.vstack([curve, curve[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    k = max(8, int(round(s[-1] / ns)))
    u = np.linspace(0, s[-1], k, endpoint=False)
    closed = np.vstack([curve, curve[:1]])
    return np.column_stack([np.interp(u, s, closed[:, 0]), np.interp(u, s, closed[:, 1])])


def place(poly, angle_deg, origin):
    a = np.radians(angle_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return poly @ R.T + np.asarray(origin)


main = place(naca(2.1, 0.10, 0.04, 0.4, H0), 5.6, (0.60, 2.25))
flap = place(naca(0.81, 0.12, 0.02, 0.4, H0), -47.5, (2.78, 2.33))
polys = [main, flap]


def dense_outline(poly, step):
    """Points every `step` along the closed polygon, with outward normals
    (the polygons are counterclockwise)."""
    pts, nrm = [], []
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        k = max(1, int(np.ceil(np.linalg.norm(q - p) / step)))
        s = np.arange(k)[:, None] / k
        pts.append(p + s * (q - p))
        d = (q - p) / np.linalg.norm(q - p)
        nrm.append(np.repeat([[d[1], -d[0]]], k, axis=0))
    return np.vstack(pts), np.vstack(nrm)


_outline = [dense_outline(poly, H0 / 20) for poly in polys]
OUT_P = np.vstack([o[0] for o in _outline])
OUT_N = np.vstack([o[1] for o in _outline])
OUT_TREE = cKDTree(OUT_P)


def d_air(p):
    """Signed distance to the union of the airfoils (negative inside them),
    from the nearest point of a dense sampling of the outlines (error at most
    H0/40) and the outward normal there."""
    d, k = OUT_TREE.query(p)
    sign = np.sign(np.sum((p - OUT_P[k]) * OUT_N[k], axis=1))
    sign[sign == 0] = 1
    return sign * d


def inside_poly(p, poly):
    """Exact even-odd point-in-polygon test (vectorized ray casting)."""
    a, b = poly, np.roll(poly, -1, axis=0)
    x, y = p[:, 0][:, None], p[:, 1][:, None]
    cross = (a[None, :, 1] > y) != (b[None, :, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = a[None, :, 0] + (y - a[None, :, 1]) * (b[None, :, 0] - a[None, :, 0]) / (
            b[None, :, 1] - a[None, :, 1])
    return np.sum(cross & (x < xint), axis=1) % 2 == 1


def in_airfoil(p):
    return np.logical_or.reduce([inside_poly(p, poly) for poly in polys])


def sdist(p):
    """Signed distance to the mesh domain (box minus airfoils), negative inside."""
    x, y = p[:, 0], p[:, 1]
    x0, x1, y0, y1 = BOX
    d_box = np.maximum.reduce([x0 - x, x - x1, y0 - y, y - y1])
    return np.maximum(d_box, -d_air(p))


def size(p):
    """Target spacing: H0 at the surfaces, growing by GROW per unit distance
    from them, capped at HMAX."""
    return np.minimum(HMAX, H0 + GROW * np.abs(d_air(p)))


# fixed points: the two airfoil surfaces and the box corners
x0, x1, y0, y1 = BOX
pfix = np.vstack([main, flap, [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]])
nfix = len(pfix)

# initial free points: rejection sampling with density 1/(0.87 size^2)
# (one point per equilateral triangle of side `size`)
area = (x1 - x0) * (y1 - y0)
ncand = int(area / (0.87 * H0 ** 2))
cand = np.column_stack([rng.uniform(x0, x1, ncand), rng.uniform(y0, y1, ncand)])
cand = np.vstack([c[sdist(c) < -0.5 * H0] for c in np.array_split(cand, 20)])
keep = rng.uniform(size=len(cand)) < (H0 / size(cand)) ** 2
P = np.vstack([pfix, cand[keep]])

dt, geps = 0.2, 1e-3
for it in range(300):
    t = Delaunay(P).simplices
    t = t[sdist(P[t].mean(axis=1)) < -geps * H0]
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
    # free points that left the box are projected back onto it; free points
    # that came within 0.6 H0 of an airfoil are pushed back out to that
    # distance (the airfoil outlines consist of the fixed points only, and no
    # free point sits inside the circle on an outline segment as diameter)
    e = 1e-6
    x, y = P[:, 0], P[:, 1]
    P[:, 0] = np.clip(x, x0, x1)
    P[:, 1] = np.clip(y, y0, y1)
    da = d_air(P)
    near = (da < 0.6 * H0)
    near[:nfix] = False
    if near.any():
        q = P[near]
        gx = (d_air(q + [e, 0]) - da[near]) / e
        gy = (d_air(q + [0, e]) - da[near]) / e
        g = np.column_stack([gx, gy])
        g /= np.linalg.norm(g, axis=1)[:, None]
        P[near] = q + (0.6 * H0 - da[near])[:, None] * g
    # drop free points that ended up (almost) on top of another point
    if it % 50 == 49:
        t = Delaunay(P).simplices
        bars = unique_edges(t)
        L = np.linalg.norm(P[bars[:, 0]] - P[bars[:, 1]], axis=1)
        bad = bars[L < 0.2 * size((P[bars[:, 0]] + P[bars[:, 1]]) / 2)].max(axis=1)
        bad = np.unique(bad[bad >= nfix])
        P = np.delete(P, bad, axis=0)

# final mesh. Delaunay triangulation is not constrained to the outlines, so
# first make it conforming: split any outline segment that is not a Delaunay
# edge at its midpoint, and repeat (a few rounds suffice).
free = P[nfix:]
corners = pfix[len(main) + len(flap):]
for _ in range(20):
    P = np.vstack(polys + [corners, free])
    eset = set(map(tuple, unique_edges(Delaunay(P).simplices)))
    off, split, newpolys = 0, 0, []
    for poly in polys:
        k = len(poly)
        out = []
        for i in range(k):
            out.append(poly[i])
            a, b = off + i, off + (i + 1) % k
            if (min(a, b), max(a, b)) not in eset:
                out.append((poly[i] + poly[(i + 1) % k]) / 2)
                split += 1
        newpolys.append(np.array(out))
        off += k
    polys = newpolys
    if split == 0:
        break
assert split == 0, "could not make the triangulation conforming"
main, flap = polys
nsurf = len(main) + len(flap)

# keep a triangle only if its centroid and points along its three sides are
# outside both airfoils (exact test; the side points are nudged 5% toward the
# centroid, so that sides lying on an outline are not tested on the outline)
t = Delaunay(P).simplices
cen = P[t].mean(axis=1)
bad = in_airfoil(cen)
for i, j in ((0, 1), (1, 2), (2, 0)):
    for f in (0.25, 0.5, 0.75):
        q = (1 - f) * P[t[:, i]] + f * P[t[:, j]]
        bad |= in_airfoil(q + 0.05 * (cen - q))
t = t[~bad]
used = np.unique(t)
remap = -np.ones(len(P), int)
remap[used] = np.arange(len(used))
assert (remap[:nsurf] >= 0).all()
pts = P[used]
t = remap[t]
edges = unique_edges(t)
n = len(pts)

# checks: no edge passes through an airfoil, and each airfoil outline is a
# cycle of mesh edges (so the two holes are really there)
eset = set(map(tuple, edges))
outline = set()
off = 0
for poly in polys:
    k = len(poly)
    for i in range(k):
        a, b = remap[off + i], remap[off + (i + 1) % k]
        outline.add((min(a, b), max(a, b)))
    off += k
inner = np.array([e for e in map(tuple, edges) if e not in outline])
for f in (0.25, 0.5, 0.75):
    q = (1 - f) * pts[inner[:, 0]] + f * pts[inner[:, 1]]
    assert not in_airfoil(q).any(), "an edge passes through an airfoil"
off = 0
for poly in polys:
    k = len(poly)
    for i in range(k):
        a, b = remap[off + i], remap[off + (i + 1) % k]
        assert (min(a, b), max(a, b)) in eset, "airfoil outline not conforming"
    off += k

lam, v2, v3 = fiedler_pair(n, edges)
# fix the arbitrary signs so the picture is oriented as on the slide: the
# flap's outline (a thin loop) at the bottom, the main wing's leading edge on
# the left
fl = remap[len(main):nsurf]
if v3[fl].mean() > np.median(v3):
    v3 = -v3
le = remap[np.argmin(main[:, 0])]
if v2[le] > np.median(v2):
    v2 = -v2

print("vertices %d, edges %d (airfoil surface points %d)" % (n, len(edges), nsurf))
print("lambda2 %.6f lambda3 %.6f" % (lam[1], lam[2]))
print("v2 range [%.4f, %.4f], v3 range [%.4f, %.4f]" % (v2.min(), v2.max(), v3.min(), v3.max()))
print("edge crossings: own coordinates %d" % segments_cross(pts, edges))
ms = remap[:len(main)]
print("main-wing surface spans %.0f%% of the v2 range and %.0f%% of the v3 range"
      % (100 * np.ptp(v2[ms]) / np.ptp(v2), 100 * np.ptp(v3[ms]) / np.ptp(v3)))

SCALE = 1e9  # the slide's axes are of order 10^9
T = trails(n, edges)
cols = [pts[:, 0] * SCALE, pts[:, 1] * SCALE, v2, v3]
write_trails(os.path.join(DATA, "L01-fig-airfoil-edges.dat"), cols, T, "gx gy sx sy")

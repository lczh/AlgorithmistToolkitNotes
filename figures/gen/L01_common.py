"""Shared helpers for the Lecture 1 spectral-drawing figures.

Used by L01-fig-spielman.py, L01-fig-airfoil.py and L01-fig-mit.py.
Only numpy and scipy are needed.
"""
import os

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "data")


def laplacian(n, edges):
    """Combinatorial Laplacian L = D - A of the simple graph on n vertices."""
    i, j = edges[:, 0], edges[:, 1]
    A = sp.coo_matrix((np.ones(len(edges)), (i, j)), shape=(n, n))
    A = (A + A.T).tocsr()
    A.data[:] = 1.0  # simple graph: no multi-edges
    deg = np.asarray(A.sum(axis=1)).ravel()
    return sp.diags(deg) - A, A


def fiedler_pair(n, edges):
    """Return (lambdas, v2, v3) for the graph Laplacian, with unit-norm v2, v3.

    Shift-invert around a small negative sigma finds the smallest eigenvalues
    reliably; the graph must be connected (checked), so lambda_1 = 0 is simple.
    """
    L, A = laplacian(n, edges)
    ncomp, _ = connected_components(A, directed=False)
    assert ncomp == 1, "graph is not connected"
    vals, vecs = eigsh(L.tocsc(), k=4, sigma=-1e-3, which="LM", tol=1e-12)
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order]
    assert abs(vals[0]) < 1e-8, vals
    # residual check: these really are eigenvectors of L
    for k in (1, 2):
        r = np.linalg.norm(L @ vecs[:, k] - vals[k] * vecs[:, k])
        assert r < 1e-8, (k, r)
    return vals, vecs[:, 1], vecs[:, 2]


def unique_edges(tris):
    """Undirected edge list (sorted pairs, unique) of a triangle list."""
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e.sort(axis=1)
    return np.unique(e, axis=0)


def trails(n, edges):
    """Split the edge set into trails (walks that never reuse an edge).

    Drawing trails instead of separate segments shrinks the plot files about
    threefold: a trail of k edges needs k+1 points, a separate segment 3 rows.
    Every edge appears in exactly one trail (checked).
    """
    adj = [[] for _ in range(n)]
    for k, (a, b) in enumerate(edges):
        adj[a].append((b, k))
        adj[b].append((a, k))
    used = np.zeros(len(edges), bool)
    ptr = [0] * n
    deg_left = np.array([len(x) for x in adj])
    out = []

    def walk(s):
        path = [s]
        v = s
        while True:
            while ptr[v] < len(adj[v]) and used[adj[v][ptr[v]][1]]:
                ptr[v] += 1
            if ptr[v] == len(adj[v]):
                return path
            w, k = adj[v][ptr[v]]
            used[k] = True
            deg_left[v] -= 1
            deg_left[w] -= 1
            path.append(w)
            v = w

    # start at odd-degree vertices first, which keeps the trail count low
    for s in [v for v in range(n) if len(adj[v]) % 2] + list(range(n)):
        while deg_left[s] > 0:
            out.append(walk(s))
    assert used.all() and sum(len(t) - 1 for t in out) == len(edges)
    return out


def write_trails(path, cols, trail_list, header):
    """Write trails as rows of `cols` (one array per column), with a row of
    'nan' between trails (pgfplots: unbounded coords=jump)."""
    with open(path, "w") as f:
        f.write(header + "\n")
        for t in trail_list:
            for v in t:
                f.write(" ".join(fmt(c[v]) for c in cols) + "\n")
            f.write(" ".join(["nan"] * len(cols)) + "\n")


def write_points(path, cols, header, idx=None):
    idx = range(len(cols[0])) if idx is None else idx
    with open(path, "w") as f:
        f.write(header + "\n")
        for v in idx:
            f.write(" ".join(fmt(c[v]) for c in cols) + "\n")


def fmt(x):
    return "%.5g" % x


def segments_cross(P, edges):
    """Number of pairs of edges that cross at an interior point (planarity
    check for a straight-line drawing). O(m log m)-ish via a uniform grid."""
    a, b = P[edges[:, 0]], P[edges[:, 1]]
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    span = P.max(0) - P.min(0)
    cell = np.median(np.linalg.norm(b - a, axis=1)) * 2
    g0 = P.min(0)
    buckets = {}
    for k in range(len(edges)):
        i0, j0 = ((lo[k] - g0) // cell).astype(int)
        i1, j1 = ((hi[k] - g0) // cell).astype(int)
        for i in range(i0, i1 + 1):
            for j in range(j0, j1 + 1):
                buckets.setdefault((i, j), []).append(k)
    seen = set()
    count = 0

    def orient(p, q, r):
        return np.sign((q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]))

    for ks in buckets.values():
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                k, l = ks[x], ks[y]
                if (k, l) in seen:
                    continue
                seen.add((k, l))
                if len(set(edges[k]) | set(edges[l])) < 4:
                    continue  # share an endpoint
                p1, p2, p3, p4 = a[k], b[k], a[l], b[l]
                if (orient(p1, p2, p3) * orient(p1, p2, p4) < 0
                        and orient(p3, p4, p1) * orient(p3, p4, p2) < 0):
                    count += 1
    return count

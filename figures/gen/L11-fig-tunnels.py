#!/usr/bin/env python3
"""Figure L11:fig:tunnels -- the MIT tunnels as a graph with absorbing states.

Two panels, side by side and at the same scale:
  (left)  a schematic campus map: building footprints, street areas and
          building numbers, with the tunnel graph drawn on top; three circled
          vertices at the Stata Center (building 32) and one large circled
          vertex at building 54;
  (right) the same tunnel graph alone, with an "Absorbing States" callout.

Where the numbers come from.  The lecture slide shows the MIT Department of
Facilities "Tunnel Map" with the tunnel graph drawn over it, and the same
graph alone.  We do not reproduce the map image.  Instead this script traces
the slide once (with --trace) and stores plain data under figures/data/:
  * the tunnel graph: black vertex dots (connected components of dark
    pixels), the absorbing vertices (centers of the red and blue disks), and
    the edges (a pair of vertices is joined when the straight segment between
    them runs over the yellow edge color for at least 97% of its length);
  * building footprints: the map's uniform building gray, with the overlaid
    tunnel lines, icons and labels filled back in, traced to polygons and
    simplified (Douglas-Peucker, 1.5 px at 300 dpi);
  * street areas: the map's white regions, traced the same way.
The building numbers and their positions were read off the map by eye.
The traced footprints are drawn flat, without icons or street names, so the
left panel is a schematic of the map, not a copy of it.

Usage (from the repository root):
  python3 figures/gen/L11-fig-tunnels.py --trace <path>/Lecture11-4up.pdf
      re-traces the slide (needs pdftoppm) and rewrites the data files;
  python3 figures/gen/L11-fig-tunnels.py
      rewrites figures/L11-fig-tunnels.tex from the existing data files.
Only numpy, scipy and the standard library are used.
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.dirname(HERE)
DATA = os.path.join(FIG, "data")
PFX = "L11-fig-tunnels"

# Page regions of slide page 5 rendered at 300 dpi (pixel coordinates).
DPI = 300
PAGE = 5
GRAPH_BOX = (1655, 100, 3295, 1270)   # x0, y0, x1, y1: the graph-only panel
MAP_BOX = (250, 455, 1560, 1155)      # the tunnel map (its top edge is the
                                      # lower edge of the slide's text box)
# Map window that is visible on the slide, in map-box pixels.
WIN = (5, 7, 1306, 696)               # x0, y0, x1, y1
SCALE = 0.00623                       # cm per 300-dpi pixel in the figure

# Building numbers, at positions read off the map (map-box pixels).  Some
# positions are moved a little off the tunnel lines; 54 is written just below
# the large disk that covers the building on the slide.
LABELS = [
    ("35", 78, 56), ("37", 221, 46), ("39", 304, 46), ("38", 373, 29),
    ("34", 436, 42), ("33", 98, 109), ("17", 133, 133), ("31", 218, 116),
    ("24", 382, 130), ("9", 98, 186), ("13", 253, 240), ("12", 411, 239),
    ("7A", 128, 271), ("11", 188, 291), ("10", 300, 300), ("12A", 460, 274),
    ("26", 535, 143), ("16", 569, 256), ("8", 470, 334), ("32", 640, 43),
    ("57", 690, 153), ("68", 925, 150), ("E19", 1050, 100), ("E28", 1227, 150),
    ("E18", 1040, 200), ("E17", 1012, 238), ("E25", 1170, 262), ("66", 818, 270),
    ("56", 686, 258), ("3", 188, 410), ("6C", 467, 382), ("6B", 467, 442),
    ("6", 522, 428), ("1", 144, 650), ("2", 527, 560), ("62", 808, 413),
    ("64", 898, 414), ("E15", 1003, 364), ("E14", 1014, 453),
    ("E23", 1157, 393), ("E33", 1268, 383), ("E34", 1268, 353),
    ("50", 787, 597), ("E2", 1064, 596), ("E1", 986, 640), ("14", 644, 610),
    ("18", 625, 372), ("54", 757, 420),
]


# ---------------------------------------------------------------------------
# Tracing (only with --trace)
# ---------------------------------------------------------------------------
def read_ppm(path):
    with open(path, "rb") as f:
        data = f.read()
    fields, i = [], 0
    while len(fields) < 4:
        while data[i:i + 1].isspace():
            i += 1
        if data[i:i + 1] == b"#":
            while data[i:i + 1] != b"\n":
                i += 1
            continue
        j = i
        while not data[j:j + 1].isspace():
            j += 1
        fields.append(data[i:j])
        i = j
    i += 1
    w, h = int(fields[1]), int(fields[2])
    img = np.frombuffer(data[i:i + w * h * 3], dtype=np.uint8)
    return img.reshape(h, w, 3).astype(int)


def render_page(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "page")
        subprocess.run(["pdftoppm", "-r", str(DPI), "-f", str(PAGE), "-l",
                        str(PAGE), "-singlefile", pdf, out], check=True)
        return read_ppm(out + ".ppm")


def crop(img, box):
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def blobs(mask, amin, amax=None, disk=False):
    """Centers of connected components with amin <= area <= amax.  With
    disk=True, keep only round components (area >= 0.65 of the bounding
    box, which has nearly equal sides); this drops the callout arrows."""
    from scipy import ndimage as nd
    lab, n = nd.label(mask)
    out = []
    for k, sl in enumerate(nd.find_objects(lab), start=1):
        comp = lab[sl] == k
        a = int(comp.sum())
        if a < amin or (amax is not None and a > amax):
            continue
        h, w = comp.shape
        if disk and (a < 0.65 * h * w or not 0.8 < h / w < 1.25):
            continue
        cy, cx = nd.center_of_mass(comp)
        out.append((cx + sl[1].start, cy + sl[0].start, a))
    return out


def trace_graph(img):
    """Vertices, absorbing vertices and edges of the graph-only panel."""
    from scipy import ndimage as nd
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    black = (R < 70) & (G < 70) & (B < 70)
    red = (R > 180) & (G < 110) & (B < 110)
    blue = (B > 180) & (R < 110) & (G < 110)
    yellow = (R > 190) & (G > 190) & (B < 120)
    for m in (black, red, blue):
        m[:230, :] = False            # the callout box and its text
    # Vertex dots are 200-230 px; the black rings around the disks are larger.
    dots = [(x, y, "n") for x, y, a in blobs(black, 60, 300)]
    # The red disks are round blobs of ~1600 px; the callout arrows are not round.
    absorbing = [(x, y, "r") for x, y, a in blobs(red, 1000, disk=True)]
    absorbing += [(x, y, "b") for x, y, a in blobs(blue, 3000, disk=True)]
    V = dots + absorbing
    radius = {"n": 10, "r": 28, "b": 48}
    ok_mask = nd.binary_dilation(yellow, iterations=3) | black
    H, W = yellow.shape
    E = []
    P = np.array([v[:2] for v in V])
    for i in range(len(V)):
        for j in range(i + 1, len(V)):
            a, b = P[i], P[j]
            d = float(np.linalg.norm(b - a))
            if d > 700:
                continue
            ra, rb = radius[V[i][2]], radius[V[j][2]]
            if d < ra + rb + 4:       # touching dots: test center to center
                ra = rb = 0
            t = np.linspace(ra / d, 1 - rb / d, max(int(d), 10))
            pts = a[None, :] + t[:, None] * (b - a)[None, :]
            xs = np.clip(pts[:, 0].round().astype(int), 0, W - 1)
            ys = np.clip(pts[:, 1].round().astype(int), 0, H - 1)
            if ok_mask[ys, xs].mean() < 0.97:
                continue
            # Skip a-c when a vertex b lies on the segment (a-b-c collinear).
            u = (b - a) / d
            nrm = np.array([-u[1], u[0]])
            s = (P - a) @ u
            off = np.abs((P - a) @ nrm)
            mid = (s > 0) & (s < d) & (off < 8)
            mid[[i, j]] = False
            if not mid.any():
                E.append((i, j))
    return V, E


def trace_loops(mask):
    """Boundary loops of a binary mask, as lists of pixel-corner points."""
    m = np.pad(mask, 1)
    ys, xs = np.nonzero(mask)
    nxt = {}

    def add(p, q):
        nxt.setdefault(p, []).append(q)

    for y, x in zip(ys.tolist(), xs.tolist()):
        if not m[y, x + 1]:
            add((x, y), (x + 1, y))
        if not m[y + 1, x + 2]:
            add((x + 1, y), (x + 1, y + 1))
        if not m[y + 2, x + 1]:
            add((x + 1, y + 1), (x, y + 1))
        if not m[y + 1, x]:
            add((x, y + 1), (x, y))
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, p = [start], start
        while True:
            q = nxt[p].pop()
            if not nxt[p]:
                del nxt[p]
            if q == start:
                break
            loop.append(q)
            p = q
        loops.append(loop)
    return loops


def rdp(pts, eps):
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    if n == 0:
        dist = np.linalg.norm(pts - a, axis=1)
    else:
        dist = np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n
    k = int(np.argmax(dist))
    if dist[k] > eps:
        left = rdp(pts[:k + 1], eps)
        right = rdp(pts[k:], eps)
        return np.vstack([left[:-1], right])
    return np.vstack([a, b])


def simplify_loop(loop, eps):
    pts = np.asarray(loop, float)
    k = int(np.argmax(np.linalg.norm(pts - pts[0], axis=1)))
    first = rdp(pts[:k + 1], eps)
    second = rdp(np.vstack([pts[k:], pts[:1]]), eps)
    return np.vstack([first[:-1], second[:-1]])


def area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def polygons(mask, min_area, eps=1.5):
    out = []
    for loop in trace_loops(mask):
        if len(loop) < 8:
            continue
        poly = simplify_loop(loop, eps)
        if len(poly) >= 3 and abs(area(poly)) >= min_area:
            out.append(poly)
    return out


def trace_map(img):
    """Building and street polygons of the map, in map-box pixels."""
    from scipy import ndimage as nd
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    st = np.ones((3, 3), bool)
    gray = (abs(R - 170) < 10) & (abs(G - 171) < 10) & (abs(B - 172) < 10)
    yellow = (R > 180) & (G > 180) & (B < 140)
    red = (R > 150) & (G < 130) & (B < 130)
    dark = (R < 90) & (G < 90) & (B < 90)
    bluish = B > R + 40
    overlay = nd.binary_dilation(yellow | red | dark | bluish, iterations=2)
    # Buildings: fill the overlay back in where it sits on or next to a
    # building, remove slivers, and fill small holes (labels, icons).
    bld = gray | (overlay & nd.binary_dilation(gray, structure=st,
                                               iterations=14))
    bld = nd.binary_opening(bld, structure=st, iterations=2)
    holes = nd.binary_fill_holes(bld) & ~bld
    lab, n = nd.label(holes)
    size = nd.sum(holes, lab, range(1, n + 1))
    bld |= np.isin(lab, 1 + np.where(size < 400)[0])
    lab, n = nd.label(bld)
    size = nd.sum(bld, lab, range(1, n + 1))
    bld = np.isin(lab, 1 + np.where(size > 150)[0])
    # Streets: large white regions.
    white = (R > 246) & (G > 246) & (B > 246)
    white[:45, :115] = False          # the map legend box
    road = white | (overlay & nd.binary_dilation(white, structure=st,
                                                 iterations=10))
    road = nd.binary_opening(road, structure=st, iterations=3)
    lab, n = nd.label(road)
    size = nd.sum(road, lab, range(1, n + 1))
    road = np.isin(lab, 1 + np.where(size > 3000)[0]) & ~bld
    # Keep only the visible window.
    x0, y0, x1, y1 = WIN
    for m in (bld, road):
        m[:y0, :] = False
        m[y1:, :] = False
        m[:, :x0] = False
        m[:, x1:] = False
    blue = (B > 180) & (R < 110) & (G < 110)
    (bx, by, _), = blobs(blue, 3000)
    return polygons(bld, 40), polygons(road, 200), (bx, by)


def to_cm(x, y):
    return (x - WIN[0]) * SCALE, (WIN[3] - y) * SCALE


def write_polys(path, polys, comment):
    with open(path, "w") as f:
        f.write("# %s\n# x y in cm; one closed polygon per block, blocks "
                "separated by nan rows\nx y\n" % comment)
        for poly in polys:
            for x, y in list(poly) + [poly[0]]:
                f.write("%.3f %.3f\n" % to_cm(x, y))
            f.write("nan nan\n")


def do_trace(pdf):
    page = render_page(pdf)
    V, E = trace_graph(crop(page, GRAPH_BOX))
    blds, roads, (mbx, mby) = trace_map(crop(page, MAP_BOX))
    # The two panels of the slide show the graph at the same scale; align
    # the graph with the map through the center of the large blue disk.
    (gbx, gby), = [(x, y) for x, y, k in V if k == "b"]
    dx, dy = mbx - gbx, mby - gby
    V = [(x + dx, y + dy, k) for x, y, k in V]
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, PFX + "-vertices.dat"), "w") as f:
        f.write("# tunnel-graph vertices traced from the slide; x y in cm;"
                " kind n = vertex, r = absorbing (Stata), b = absorbing (54)\n"
                "x y kind\n")
        for x, y, k in V:
            f.write("%.3f %.3f %s\n" % (to_cm(x, y) + (k,)))
    with open(os.path.join(DATA, PFX + "-edges.dat"), "w") as f:
        f.write("# tunnel-graph edges as segments; x y in cm; "
                "segments separated by nan rows\nx y\n")
        for i, j in E:
            for x, y, _ in (V[i], V[j]):
                f.write("%.3f %.3f\n" % to_cm(x, y))
            f.write("nan nan\n")
    write_polys(os.path.join(DATA, PFX + "-buildings.dat"), blds,
                "building footprints traced from the slide's tunnel map")
    write_polys(os.path.join(DATA, PFX + "-streets.dat"), roads,
                "street areas traced from the slide's tunnel map")
    print("traced %d vertices, %d edges, %d building and %d street polygons"
          % (len(V), len(E), len(blds), len(roads)))


# ---------------------------------------------------------------------------
# TikZ output
# ---------------------------------------------------------------------------
def read_vertices():
    rows = []
    with open(os.path.join(DATA, PFX + "-vertices.dat")) as f:
        for line in f:
            p = line.split()
            if line.startswith("#") or p[0] == "x":
                continue
            rows.append((float(p[0]), float(p[1]), p[2]))
    return rows


def seg_dist(p, a, b):
    """Distance from point p to the segment ab."""
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) /
                     (dx * dx + dy * dy)))
    return ((ax + t * dx - px) ** 2 + (ay + t * dy - py) ** 2) ** 0.5


def arrow_tip(start, disk, disks):
    """Point on the boundary of disk where an arrow from start should end:
    the point facing start, turned around the disk as little as needed for
    the arrow to clear the other disks (never onto the disk's lower side)."""
    import math
    x, y, r = disk
    th0 = math.atan2(start[1] - y, start[0] - x)
    for k in range(0, 91):
        for th in (th0 + math.radians(k), th0 - math.radians(k)):
            tip = (x + r * math.cos(th), y + r * math.sin(th))
            if math.sin(th) < -0.2:
                continue                      # never aim at the lower side
            if all(seg_dist((ox, oy), start, tip) > orr + 0.02
                   for ox, oy, orr in disks if (ox, oy, orr) != disk):
                return tip
    raise SystemExit("no clear arrow path to disk at (%.2f, %.2f)" % (x, y))


def write_tex():
    V = read_vertices()
    with open(os.path.join(DATA, PFX + "-labels.dat"), "w") as f:
        f.write("# building numbers; x y in cm\nx y label\n")
        for lab, x, y in LABELS:
            f.write("%.3f %.3f %s\n" % (to_cm(x, y) + (lab,)))
    W = (WIN[2] - WIN[0]) * SCALE
    H = (WIN[3] - WIN[1]) * SCALE
    TOP = H + 0.35                           # headroom for the callout
    red = sorted([(x, y) for x, y, k in V if k == "r"])
    blue = [(x, y) for x, y, k in V if k == "b"][0]
    rr, rb = 28 * SCALE, 46 * SCALE          # disk radii as on the slide
    disks = [(x, y, rr) for x, y in red] + [blue + (rb,)]
    # Graph-only panel: same vertical window as the map, so each vertex sits
    # at the same height in both panels; the callout goes in the empty space
    # to the right of the Stata Center (its lower edge is the arrow origin).
    xs = [x for x, y, k in V]
    gx0, gx1 = min(xs) - 0.15, max(xs) + 0.15
    call = (to_cm(930, 0)[0], H - 0.1)
    arrows = [arrow_tip(call, disk, disks) for disk in disks]
    d = "figures/data/" + PFX
    out = []
    w = out.append
    w("% Generated by figures/gen/L11-fig-tunnels.py; edit that script, not")
    w("% this file.  Data: figures/data/L11-fig-tunnels-*.dat (traced from the")
    w("% lecture slide; see the script).  Both panels use the same scale.")
    w("\\pgfplotsset{tunnelaxis/.style={hide axis, scale only axis,")
    w("  x=1cm, y=1cm, clip=false, title style={font=\\small, yshift=-2pt}},")
    w("  tunneledges/.style={no marks, unbounded coords=jump},")
    w("  tunnelvertices/.style={only marks, mark=*, mark size=0.9pt,")
    w("    mark options={fill=black, draw=black}}}")
    w("\\begin{tikzpicture}")
    # Left panel.
    w("\\begin{axis}[tunnelaxis, name=map, title={MIT tunnel map},")
    w("  xmin=0, xmax=%.3f, ymin=0, ymax=%.3f]" % (W, TOP))
    w("  \\fill[black!9] (0,0) rectangle (%.3f,%.3f);" % (W, H))
    w("  \\addplot[fill=white, draw=none, even odd rule, unbounded coords=jump]")
    w("    table {%s-streets.dat};" % d)
    w("  \\addplot[fill=black!33, draw=black!55, line width=0.15pt,")
    w("    even odd rule, unbounded coords=jump] table {%s-buildings.dat};" % d)
    w("  \\draw[black!70, line width=0.4pt] (0,0) rectangle (%.3f,%.3f);"
      % (W, H))
    w("  \\addplot[tunneledges, black!80, line width=1.25pt] table {%s-edges.dat};" % d)
    w("  \\addplot[tunneledges, yellow, line width=0.7pt] table {%s-edges.dat};" % d)
    w("  \\addplot[tunnelvertices] table {%s-vertices.dat};" % d)
    w("  \\addplot[only marks, mark=none, nodes near coords,")
    w("    point meta=explicit symbolic, nodes near coords style={anchor=center,")
    w("    font=\\fontsize{4.5}{5}\\selectfont\\sffamily\\bfseries, inner sep=0pt}]")
    w("    table[meta=label] {%s-labels.dat};" % d)
    for x, y in red:
        w("  \\draw[black, line width=0.6pt, fill=red, fill opacity=0.8]"
          " (%.3f,%.3f) circle[radius=%.3f];" % (x, y, rr))
    w("  \\draw[black, line width=0.6pt, fill=blue, fill opacity=0.8]"
      " (%.3f,%.3f) circle[radius=%.3f];" % (blue + (rb,)))
    w("\\end{axis}")
    # Right panel.
    w("\\begin{axis}[tunnelaxis, at={($(map.south east)+(0.4cm,0)$)},")
    w("  anchor=south west, title={The tunnel graph},")
    w("  xmin=%.3f, xmax=%.3f, ymin=0, ymax=%.3f]" % (gx0, gx1, TOP))
    w("  \\addplot[tunneledges, black!80, line width=1.25pt] table {%s-edges.dat};" % d)
    w("  \\addplot[tunneledges, yellow, line width=0.7pt] table {%s-edges.dat};" % d)
    w("  \\addplot[tunnelvertices] table {%s-vertices.dat};" % d)
    for x, y in red:
        w("  \\draw[black, line width=0.6pt, fill=red, fill opacity=0.8]"
          " (%.3f,%.3f) circle[radius=%.3f];" % (x, y, rr))
    w("  \\draw[black, line width=0.6pt, fill=blue, fill opacity=0.8]"
      " (%.3f,%.3f) circle[radius=%.3f];" % (blue + (rb,)))
    w("  \\node[draw=red!60!black, rounded corners=2pt, fill=white,")
    w("    font=\\footnotesize, inner sep=2pt, anchor=south] (abs) at (%.3f,%.3f)"
      % call)
    w("    {Absorbing States};")
    for tx, ty in arrows:
        w("  \\draw[-{Stealth[length=3.5pt]}, red!60!black, line width=0.5pt]"
          " (abs.south) -- (%.3f,%.3f);" % (tx, ty))
    w("\\end{axis}")
    w("\\end{tikzpicture}")
    with open(os.path.join(FIG, PFX + ".tex"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("wrote", os.path.join(FIG, PFX + ".tex"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--trace":
        do_trace(sys.argv[2])
    elif len(sys.argv) != 1:
        sys.exit(__doc__)
    write_tex()

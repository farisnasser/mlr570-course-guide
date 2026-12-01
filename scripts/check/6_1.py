"""Part 6.1 Clustering: the k-means worked example (distances, WCSS, centroids, the switch of x7, convergence),
k-means++ probabilities, the medoid table, the three DBSCAN cases (both neighbourhood conventions), the close-call
distances and the HDBSCAN core / mutual-reachability numbers, plus the datasets of the visuals."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import check, done  # noqa: E402
from common_rng import rng, gauss  # noqa: E402

X = np.array([(1, 1), (1.5, 2), (3, 4), (5, 7), (3.5, 5), (4.5, 5), (3.5, 4.5), (2, 2), (8, 8), (9, 11)], float)
D2 = lambda Z: ((X[:, None] - np.array(Z, float)[None]) ** 2).sum(2)
assign = lambda Z: np.argmin(D2(Z), 1)  # argmin keeps the lower index on ties
Z0 = [(1, 1), (5, 7)]
d = D2(Z0)
check("d^2(x2, z1) = 1.25, d^2(x2, z2) = 37.25", d[1], [1.25, 37.25])
check("x3 tie: 13 and 13", d[2], [13, 13])
check("distance table", d, [[0, 52], [1.25, 37.25], [13, 13], [52, 0], [22.25, 6.25], [28.25, 4.25], [18.5, 8.5], [2, 34], [98, 10], [164, 32]])
a0 = assign(Z0)
check("C1 = {x1, x2, x3, x8}", list(np.where(a0 == 0)[0] + 1), [1, 2, 3, 8])
check("WCSS(0) = 77.25", d.min(1).sum(), 77.25)
Z1 = [X[a0 == k].mean(0) for k in (0, 1)]
check("z1(1) = (1.875, 2.25), z2(1) = (5.5833, 6.75)", np.round(Z1, 4), [[1.875, 2.25], [5.5833, 6.75]])
check("added note: same assignment, new centroids -> 65.52", round(sum(((X[a0 == k] - Z1[k]) ** 2).sum() for k in (0, 1)), 2), 65.52)
d1 = D2(Z1)
check("x7: 7.7031 vs 9.4028", np.round(d1[6], 4), [7.7031, 9.4028])
a1 = assign(Z1)
check("C1(2) = {x1, x2, x3, x7, x8}", list(np.where(a1 == 0)[0] + 1), [1, 2, 3, 7, 8])
check("WCSS(1) ~ 63.82", round(d1.min(1).sum(), 2), 63.82)
Z2 = [X[a1 == k].mean(0) for k in (0, 1)]
check("z(2) = (2.2, 2.7), (6.0, 7.2)", Z2, [[2.2, 2.7], [6.0, 7.2]])
Z, trace = Z2, []
for _ in range(10):
    a = assign(Z); trace.append(round(D2(Z).min(1).sum(), 2))
    Zn = [X[a == k].mean(0) for k in (0, 1)]
    if np.allclose(Zn, Z):
        break
    Z = Zn
check("continuation: 56.29, 48.29, then 43.12 at convergence", trace, [56.29, 48.29, 43.12])
check("final centroids (2.714, 3.357), (7.333, 8.667)", np.round(Z, 3), [[2.714, 3.357], [7.333, 8.667]])
check("final C2 = {x4, x9, x10}", list(np.where(a == 1)[0] + 1), [4, 9, 10])
# TSS = WCSS + BCSS on the converged clustering
xb = X.mean(0)
tss = ((X - xb) ** 2).sum(); w = sum(((X[a == k] - Z[k]) ** 2).sum() for k in (0, 1)); bc = sum((a == k).sum() * ((Z[k] - xb) ** 2).sum() for k in (0, 1))
check("TSS = WCSS + BCSS", tss, w + bc)
# boundary: x^T (z2 - z1) = (|z2|^2 - |z1|^2)/2 is the equidistant set
z1, z2 = np.array(Z0[0], float), np.array(Z0[1], float); p = np.array([3, 4.0])
check("x3 lies on the initial bisector", p @ (z2 - z1), (z2 @ z2 - z1 @ z1) / 2)
check("k-means++: 1/21, 4/21, 16/21", [1 / 21, 4 / 21, 16 / 21], np.array([1, 4, 16]) / 21)
tot = {m: sum(abs(v - m) for v in (1, 2, 3, 100)) for m in (1, 2, 3, 100)}
check("medoid table 102, 100, 100, 294; mean 26.5", [tot[1], tot[2], tot[3], tot[100], (1 + 2 + 3 + 100) / 4], [102, 100, 100, 294, 26.5])
P = {'A': (1, 2), 'B': (2, 2), 'C': (2, 3), 'D': (8, 7), 'E': (8, 8), 'F': (25, 80)}
dist = lambda p, q: math.dist(P[p], P[q])


def dbscan(eps, mp, self=False):
    N = {p: [q for q in P if q != p and dist(p, q) <= eps + 1e-12] for p in P}
    core = [p for p in P if len(N[p]) + self >= mp]
    lab, c = {}, 0
    for p in P:
        if p in lab or p not in core:
            continue
        c += 1; lab[p] = c; Q = [p]
        while Q:
            u = Q.pop(0)
            if u in core:
                for v in N[u]:
                    if v not in lab:
                        lab[v] = c; Q.append(v)
    typ = {p: 'core' if p in core else ('border' if p in lab else 'noise') for p in P}
    return {p: len(N[p]) for p in P}, typ, c


n1, t1, c1 = dbscan(2, 3)
check("Case 1 counts 2,2,2,1,1,0", list(n1.values()), [2, 2, 2, 1, 1, 0])
check("Case 1: all noise", set(t1.values()) == {"noise"}, True)
n2, t2, c2 = dbscan(2, 2)
check("Case 2: one cluster {A, B, C}", c2 == 1 and [p for p in P if t2[p] != "noise"] == ["A", "B", "C"], True)
n3, t3, c3 = dbscan(8, 3)
check("Case 3 counts 2,3,4,3,2,0", list(n3.values()), [2, 3, 4, 3, 2, 0])
check("Case 3: core B,C,D; border A,E; noise F; one cluster", t3 == {"A": "border", "B": "core", "C": "core", "D": "core", "E": "border", "F": "noise"} and c3 == 1, True)
_, ts, _ = dbscan(2, 3, self=True)
check("added note: counting the point itself, Case 1 makes A, B, C core", [p for p in P if ts[p] == "core"] == ["A", "B", "C"], True)
check("close calls: d(B,D) = d(C,E) = 7.81; d(A,D) = 8.60; d(B,E) = 8.49", [round(dist('B', 'D'), 2), round(dist('C', 'E'), 2), round(dist('A', 'D'), 2), round(dist('B', 'E'), 2)], [7.81, 7.81, 8.60, 8.49])
core2 = {p: sorted(dist(p, q) for q in P if q != p)[1] for p in P}
check("core distances k=2: B 1, A = C 1.41, D 7.21, E 7.81", [round(core2[p], 2) for p in 'ABCDE'], [1.41, 1, 1.41, 7.21, 7.81])
mr = lambda p, q: max(core2[p], core2[q], dist(p, q))
check("d_mr(A,B) = 1.41, d_mr(D,E) = 7.81", [round(mr('A', 'B'), 2), round(mr('D', 'E'), 2)], [1.41, 7.81])
# visual dataset: k-means++ blobs (rng 17)
r = rng(17); blobs = [(m[0] + 0.55 * gauss(r), m[1] + 0.55 * gauss(r)) for m in [(-2.4, -1.2), (0.3, 2.1), (2.6, -1.4)] for _ in range(30)]
Dp = np.array([((np.array(b) - blobs[3]) ** 2).sum() for b in blobs])
print(f"   (k-means++ visual: 90 points, largest P after seed 1 = {Dp.max() / Dp.sum():.3f})")
check("k-means++ probabilities sum to 1 and the seed has P = 0", [round((Dp / Dp.sum()).sum(), 12), Dp[3]], [1, 0])
done()

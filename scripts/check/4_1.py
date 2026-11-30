"""Part 4.1 Decision Trees: the Play Tennis entropies and gains, the recursive gains, Gini/Tsallis identities, the
threshold example, cost-complexity numbers, and the CART dataset the depth visual is built on."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from common import check, done  # noqa: E402
from common_rng import rng  # noqa: E402

T = [l.split() for l in """Sunny Hot High Weak No
Sunny Hot High Strong No
Overcast Hot High Weak Yes
Rain Mild High Weak Yes
Rain Cool Normal Weak Yes
Rain Cool Normal Strong No
Overcast Cool Normal Strong Yes
Sunny Mild High Weak No
Sunny Cool Normal Weak Yes
Rain Mild Normal Weak Yes
Sunny Mild Normal Strong Yes
Overcast Mild High Strong Yes
Overcast Hot Normal Weak Yes
Rain Mild High Strong No""".splitlines()]
F = ["Outlook", "Temp", "Humidity", "Wind"]
lg = lambda x: math.log2(x) if x > 0 else 0
Hb = lambda p: -(p * lg(p) + (1 - p) * lg(1 - p))


def H(days):
    y = sum(T[d - 1][4] == "Yes" for d in days)
    return Hb(y / len(days)) if days else 0


def gain(days, f):
    j = F.index(f)
    vals = sorted({T[d - 1][j] for d in days})
    after = sum(len(s) / len(days) * H(s) for s in ([d for d in days if T[d - 1][j] == v] for v in vals))
    return H(days) - after, after


ALL = list(range(1, 15))
check("9 Yes, 5 No", [sum(r[4] == "Yes" for r in T), sum(r[4] == "No" for r in T)], [9, 5])
check("H_before = 0.940", round(H(ALL), 3), 0.940)
check("H(2/5) = 0.971, H(3/7) = 0.985, H(6/7) = 0.592, H(6/8) = 0.811, H(4/6) = 0.918", [round(Hb(p), 3) for p in (2 / 5, 3 / 7, 6 / 7, 6 / 8, 4 / 6)], [0.971, 0.985, 0.592, 0.811, 0.918])
check("H_after: Outlook 0.694, Humidity 0.789, Wind 0.892, Temp 0.911", [round(gain(ALL, f)[1], 3) for f in ("Outlook", "Humidity", "Wind", "Temp")], [0.694, 0.788, 0.892, 0.911])
check("Gain(Outlook) = 0.247, Gain(Wind) = 0.048, Gain(Temp) = 0.029", [round(gain(ALL, f)[0], 3) for f in ("Outlook", "Wind", "Temp")], [0.247, 0.048, 0.029])
g_h = gain(ALL, "Humidity")[0]
check("Gain(Humidity) exact", round(g_h, 4), 0.1518)
print("   NOTES DISCREPANCY: Humidity H_after = 0.78845 -> 0.788 and Gain = 0.15184 -> 0.152; the notes write 0.789 and"
      " 0.151 (computed from the rounded 0.985 and 0.592). The ranking is unchanged.")
SUN, RAIN = [1, 2, 8, 9, 11], [4, 5, 6, 10, 14]
check("Sunny gains: Humidity 0.971, Wind 0.020, Temp 0.571", [round(gain(SUN, f)[0], 3) for f in ("Humidity", "Wind", "Temp")], [0.971, 0.020, 0.571])
check("Rain gains: Wind 0.971, Humidity 0.020, Temp 0.020", [round(gain(RAIN, f)[0], 3) for f in ("Wind", "Humidity", "Temp")], [0.971, 0.020, 0.020])
check("99/1 coin: H ~ 0.08", round(Hb(0.99), 2), 0.08)


def id3(days, used):
    y = sum(T[d - 1][4] == "Yes" for d in days)
    rem = [f for f in F if f not in used]
    if y in (0, len(days)) or not rem:
        return 1
    best = max(rem, key=lambda f: gain(days, f)[0])
    j = F.index(best)
    return sum(id3([d for d in days if T[d - 1][j] == v], used + [best]) for v in sorted({T[d - 1][j] for d in days}))


check("ID3 tree has 5 leaves", id3(ALL, []), 5)
p = 9 / 14
check("Gini root = 1 - 0.413 - 0.128 = 0.459", [round(p * p, 3), round((1 - p) ** 2, 3), round(1 - p * p - (1 - p) ** 2, 3)], [0.413, 0.128, 0.459])
e = 0.07
check("Gini(0.5 + e) = 0.5 - 2 e^2 exactly", 2 * (0.5 + e) * (0.5 - e), 0.5 - 2 * e * e)
check("2.885 = 2 / ln 2", round(2 / math.log(2), 3), 2.885)
check("entropy near 0.5 ~ 1 - 2.885 e^2", Hb(0.5 + 0.01), 1 - 2 / math.log(2) * 0.0001, tol=1e-6)
ts = lambda p, q: (p ** q + (1 - p) ** q - 1) / (1 - q)
check("S_2 = Gini", ts(0.3, 2), 2 * 0.3 * 0.7)
check("S_q -> natural-log entropy as q -> 1", ts(0.3, 1 + 1e-7), -(0.3 * math.log(0.3) + 0.7 * math.log(0.7)), tol=1e-6)
check("visual default: S_0.5(9/14) = 0.799", round(ts(p, 0.5), 3), 0.799)
# threshold example
TEMPS = [(20.0, 1), (20.6, 1), (21.1, 1), (21.7, 0), (22.0, 0)]
check("theta = (21.1 + 21.7)/2 = 21.4", (21.1 + 21.7) / 2, 21.4, tol=1e-12)
L, R = [t for t in TEMPS if t[0] <= 21.4], [t for t in TEMPS if t[0] > 21.4]
check("threshold gain = H(3/5) = 0.971", round(Hb(3 / 5) - (len(L) / 5 * 0 + len(R) / 5 * 0), 3), 0.971)
check("Gain(x1) for XOR = 0", 1 - (0.5 * Hb(0.5) + 0.5 * Hb(0.5)), 0)
check("cost complexity alpha=0.005: A 0.14, B 0.155; alpha=0.02: A 0.26, B 0.20",
      [0.10 + 8 * 0.005, 0.14 + 3 * 0.005, 0.10 + 8 * 0.02, 0.14 + 3 * 0.02], [0.14, 0.155, 0.26, 0.20], tol=1e-12)

# CART dataset of the depth visual (rng 41, circle, 15% flips): training accuracy reaches 1, validation peaks early
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
r = rng(41)


def mk(n):
    out = []
    for _ in range(n):
        x, y = r() * 2 - 1, r() * 2 - 1
        c = 1 if x * x + y * y < 0.5 else 0
        out.append([x, y, 1 - c if r() < 0.15 else c])
    return out


TR, VA = mk(150), mk(400)


def gini(s):
    if not s:
        return 0
    q = sum(a[2] for a in s) / len(s)
    return 2 * q * (1 - q)


def cart(pts, md, d=0):
    ones = sum(a[2] for a in pts)
    node = {"pred": 1 if ones * 2 >= len(pts) else 0}
    if d >= md or ones in (0, len(pts)):
        return node
    best = None
    for j in (0, 1):
        s = sorted(pts, key=lambda a: a[j])
        for i in range(1, len(s)):
            if s[i - 1][j] == s[i][j]:
                continue
            imp = (i * gini(s[:i]) + (len(s) - i) * gini(s[i:])) / len(s)
            if best is None or imp < best[0] - 1e-12:
                best = (imp, j, (s[i - 1][j] + s[i][j]) / 2)
    if best is None or best[0] >= gini(pts) - 1e-12:
        return node
    _, j, t = best
    node.update(j=j, t=t, l=cart([a for a in pts if a[j] <= t], md, d + 1), r=cart([a for a in pts if a[j] > t], md, d + 1))
    return node


def pred(n, a):
    while "j" in n:
        n = n["l"] if a[n["j"]] <= n["t"] else n["r"]
    return n["pred"]


acc = lambda t, s: sum(pred(t, a) == a[2] for a in s) / len(s)
trA = [acc(cart(TR, d), TR) for d in range(13)]
vaA = [acc(cart(TR, d), VA) for d in range(13)]
print("   (depth visual: train", [round(v, 3) for v in trA], "val", [round(v, 3) for v in vaA], ")")
check("fully grown tree fits training data (>= 0.99)", trA[12] >= 0.99, True)
check("validation peaks at depth 4 and the grown tree is worse", [vaA.index(max(vaA)), vaA[12] < max(vaA)], [4, True])
done()

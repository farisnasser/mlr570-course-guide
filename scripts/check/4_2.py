"""Part 4.2 Neural Networks: softmax / cross-entropy numbers, the softmax Jacobian, the 2->2->2 forward and backward
pass, activation-derivative facts, initialization numbers, and the datasets/seeds behind the visuals."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import check, done  # noqa: E402
from common_rng import rng, gauss  # noqa: E402


def softmax(z):
    e = np.exp(np.array(z, float) - max(z))
    return e / e.sum()


o = softmax([2, 1])
check("softmax(2,1) = (0.731, 0.269)", np.round(o, 3), [0.731, 0.269])
check("-ln 0.9 = 0.105, -ln 0.1 = 2.303", [round(-math.log(0.9), 3), round(-math.log(0.1), 3)], [0.105, 2.303])
check("visual default L = -ln 0.731 = 0.313", round(-math.log(o[0]), 3), 0.313)
J = np.diag(o) - np.outer(o, o)
check("Jacobian entries +-0.197", np.round(J, 3), [[0.197, -0.197], [-0.197, 0.197]])
check("columns of J sum to 0", J.sum(0), [0, 0])
check("delta = o - p = (-0.269, 0.269)", np.round(o - [1, 0], 3), [-0.269, 0.269])
z = np.array([0.3, -1.2, 2.0]); p = np.array([0, 0, 1.0]); s = softmax(z)
num = [(-(p * np.log(softmax(z + h * np.eye(3)[t]))).sum() + (p * np.log(s)).sum()) / h for t in range(3) for h in [1e-6]]
check("dL/dz = o - p (finite differences, 3 classes)", num, s - p, tol=1e-5)
check("two-way softmax = sigma(z1 - z2)", softmax([2, 1])[0], 1 / (1 + math.exp(-(2 - 1))))
check("adding a constant to every logit changes nothing", softmax([5, 4]), softmax([2, 1]))

# the 2->2->2 example
x = np.array([1, 2.]); W1 = np.array([[1, -1], [0.5, 1]]); b1 = np.array([0, -1.]); W2 = np.array([[1, 1], [-1, 0]]); b2 = np.array([0.5, 0])
z1 = W1 @ x + b1; a1 = np.maximum(z1, 0); z2 = W2 @ a1 + b2; o2 = softmax(z2); pp = np.array([0, 1.])
check("z1 = (-1, 1.5), a1 = (0, 1.5)", [z1, a1], [[-1, 1.5], [0, 1.5]])
check("z2 = (2, 0), o = (0.881, 0.119)", [z2, np.round(o2, 3)], [[2, 0], [0.881, 0.119]])
d2 = o2 - pp
check("delta2 = (0.881, -0.881)", np.round(d2, 3), [0.881, -0.881])
gW2 = np.outer(d2, a1)
check("grad W2 = [[0, 1.321], [0, -1.321]]", np.round(gW2, 3), [[0, 1.321], [0, -1.321]])
back = W2.T @ d2
check("W2^T delta2 = (1.762, 0.881)", np.round(back, 3), [1.762, 0.881])
d1 = back * (z1 > 0)
check("delta1 = (0, 0.881)", np.round(d1, 3), [0, 0.881])
check("grad W1 = [[0, 0], [0.881, 1.762]]", np.round(np.outer(d1, x), 3), [[0, 0], [0.881, 1.762]])
L = lambda W1_, W2_: -math.log(softmax(W2_ @ np.maximum(W1_ @ x + b1, 0) + b2)[1])
h = 1e-6; E = lambda i, j: np.eye(2)[i][:, None] * np.eye(2)[j][None, :]
fd = [[(L(W1, W2 + h * E(i, j)) - L(W1, W2)) / h for j in range(2)] for i in range(2)]
check("grad W2 matches finite differences", fd, gW2, tol=1e-5)
fd1 = [[(L(W1 + h * E(i, j), W2) - L(W1, W2)) / h for j in range(2)] for i in range(2)]
check("grad W1 matches finite differences", fd1, np.outer(d1, x), tol=1e-5)
print(f"   (backprop visual: L = {L(W1, W2):.3f})")

# activations
sig = lambda t: 1 / (1 + math.exp(-t))
check("sigma'(0) = 0.25 is the maximum", [sig(0) * (1 - sig(0)), max(sig(t) * (1 - sig(t)) for t in np.linspace(-6, 6, 1201))], [0.25, 0.25])
check("tanh z = 2 sigma(2z) - 1", math.tanh(0.7), 2 * sig(1.4) - 1)
check("0.25^10 ~ 9.5e-7, 1.5^10 ~ 58", [round(0.25 ** 10 * 1e7, 1), round(1.5 ** 10)], [9.5, 58])
# initialization numbers
check("He/Xavier for W1 (3->4): 2/3, std 0.816, 2/7, a = 0.926", [round(2 / 3, 3), round(math.sqrt(2 / 3), 3), round(2 / 7, 3), round(math.sqrt(6 / 7), 3)], [0.667, 0.816, 0.286, 0.926])
check("He/Xavier for W2 (4->2): 0.5, 0.333, a = 1", [2 / 4, round(2 / 6, 3), math.sqrt(6 / 6)], [0.5, 0.333, 1])
r = np.random.default_rng(0); a = 1.3; U = r.uniform(-a, a, 400000)
check("Var(U[-a,a]) = a^2/3", round(U.var(), 2), round(a * a / 3, 2))
check("parameter count 3->4->2 = 26", 12 + 4 + 8 + 2, 26)
w = r.normal(0, 0.3, 400000); xx = r.normal(0, 1.7, 400000)
check("Var(w x) = E[w^2] E[x^2] for independent zero-mean w, x", round((w * xx).var(), 2), round(0.09 * 1.7 ** 2, 2))


# init visual (seed 8): rebuild exactly what the page computes
def prop(act, init, Ln=10, n=100, B=200, seed=8):
    rr = rng(seed)
    A = np.array([[gauss(rr) for _ in range(n)] for _ in range(B)])
    out = []
    for _ in range(Ln):
        s2 = {"small": 0.25 / n, "xavier": 2 / (2 * n), "he": 2 / n, "big": 4 / n}[init]
        W = np.array([[math.sqrt(s2) * gauss(rr) for _ in range(n)] for _ in range(n)])
        Z = A @ W.T
        out.append(Z.var())
        A = np.maximum(Z, 0) if act == "relu" else np.tanh(Z)
    return out


he = prop("relu", "he")
print("   (init visual, ReLU + He: Var(z) per layer", [round(v, 2) for v in he], ")")
check("ReLU + He keeps Var(z) near 2 for 10 layers", [min(he) > 1, max(he) < 3], [True, True])
sm = prop("relu", "small")
check("too-small init vanishes (Var(z10) < 1e-4)", sm[-1] < 1e-4, True)

# XOR visual: dataset and a pure-python replay of the same training (He init, SGD + momentum)
rr = rng(5)
XOR = []
for _ in range(200):
    u, v = rr() * 2 - 1, rr() * 2 - 1
    XOR.append((u, v, 1 if u * v < 0 else 0))
check("XOR labels: y = 1 exactly when x1 x2 < 0", all((p_[0] * p_[1] < 0) == bool(p_[2]) for p_ in XOR), True)
print("   (xor visual: class balance", sum(q[2] for q in XOR), "of 200 )")


def make_net(seed=11, sizes=(2, 8, 8, 2)):
    g = rng(seed)
    Ws = [[[math.sqrt(2 / sizes[l - 1]) * gauss(g) for _ in range(sizes[l - 1])] for _ in range(sizes[l])] for l in range(1, len(sizes))]
    return {"W": Ws, "b": [[0.0] * sizes[l] for l in range(1, len(sizes))], "vW": [[[0.0] * len(r_) for r_ in W] for W in Ws],
            "vb": [[0.0] * sizes[l] for l in range(1, len(sizes))], "r": rng(seed + 1000)}


def sm_(z):
    m = max(z); e = [math.exp(v - m) for v in z]; s_ = sum(e)
    return [v / s_ for v in e]


def fwd(net, x_):
    zs, as_ = [], [x_]
    for l, (W, b) in enumerate(zip(net["W"], net["b"])):
        zz = [b[i] + sum(W[i][j] * as_[l][j] for j in range(len(as_[l]))) for i in range(len(W))]
        zs.append(zz); as_.append(sm_(zz) if l == len(net["W"]) - 1 else [max(0.0, v) for v in zz])
    return zs, as_


def epoch(net, data, eta=0.05, mu=0.9, B=20):
    idx = list(range(len(data)))
    for i in range(len(idx) - 1, 0, -1):
        j = math.floor(net["r"]() * (i + 1)); idx[i], idx[j] = idx[j], idx[i]
    loss = 0.0
    for s0 in range(0, len(idx), B):
        bat = idx[s0:s0 + B]
        gW = [[[0.0] * len(r_) for r_ in W] for W in net["W"]]; gb = [[0.0] * len(b) for b in net["b"]]
        for k in bat:
            x1, x2, y = data[k]; zs, as_ = fwd(net, [x1, x2]); Lw = len(net["W"])
            loss -= math.log(max(1e-12, as_[Lw][y]))
            d = [o_ - (1 if c == y else 0) for c, o_ in enumerate(as_[Lw])]
            for l in range(Lw - 1, -1, -1):
                for i in range(len(d)):
                    gb[l][i] += d[i]
                    for j in range(len(as_[l])):
                        gW[l][i][j] += d[i] * as_[l][j]
                if l:
                    d = [sum(d[i] * net["W"][l][i][j] for i in range(len(d))) * (1 if zs[l - 1][j] > 0 else 0) for j in range(len(as_[l]))]
        for l in range(len(net["W"])):
            for i, row in enumerate(net["W"][l]):
                for j in range(len(row)):
                    net["vW"][l][i][j] = mu * net["vW"][l][i][j] - eta * gW[l][i][j] / len(bat); row[j] += net["vW"][l][i][j]
            for i in range(len(net["b"][l])):
                net["vb"][l][i] = mu * net["vb"][l][i] - eta * gb[l][i] / len(bat); net["b"][l][i] += net["vb"][l][i]
    return loss / len(data)


net = make_net()
acc0 = sum((fwd(net, [a_, b_])[1][-1][1] > fwd(net, [a_, b_])[1][-1][0]) == bool(y_) for a_, b_, y_ in XOR) / 200
for _ in range(150):
    last = epoch(net, XOR)
acc = sum((fwd(net, [a_, b_])[1][-1][1] > fwd(net, [a_, b_])[1][-1][0]) == bool(y_) for a_, b_, y_ in XOR) / 200
print(f"   (xor visual: accuracy {acc0:.2f} at init, {acc:.2f} after 150 epochs, loss {last:.4f})")
check("XOR: initial accuracy 0.49, training reaches 100%", [round(acc0, 2), acc], [0.49, 1.0])
done()

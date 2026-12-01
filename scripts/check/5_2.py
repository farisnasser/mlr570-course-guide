"""Part 5.2 Recurrent Neural Networks: the H->E->L->L->O forward pass (a_t, s_t, p_t, losses, predictions), the
parameter counts (40; 24 / 72 / 96), r_1, the shift matrix, BPTT checked against finite differences, the 0.2^k /
0.9^k / 0.775 tables, and the plot values. The visuals open on these numbers (hello-rnn, bptt-hello, gru-vs-vanilla)."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import check, done  # noqa: E402

U = np.array([[0.2870, 0.8461, 0.5724, 0.4868], [0.9029, 0.8715, 0.6911, 0.1899], [0.5375, 0.0922, 0.5582, 0.4915]])
V = np.array([[0.3717, 0.9748, 0.8300], [0.3914, 0.2826, 0.6598], [0.6499, 0.0982, 0.3343], [0.9127, 0.3258, 0.9531]])
bs = np.full(3, 0.567001)
inp, tgt = [0, 1, 2, 2], [1, 2, 2, 3]
VOC = "HELO"


def forward(W):
    s, out = np.zeros(3), []
    for t in range(4):
        a = U[:, inp[t]] + W @ s + bs
        s = np.tanh(a)
        y = V @ s
        p = np.exp(y - y.max()); p /= p.sum()
        out.append((a, s, y, p, -math.log(p[tgt[t]])))
    return out


W = 0.4270 * np.eye(3)
F = forward(W)
r4 = lambda v: np.round(v, 4)
check("a_1 = (0.8540, 1.4699, 1.1045)", r4(F[0][0]), [0.8540, 1.4699, 1.1045])
check("s_1 = (0.6932, 0.8996, 0.8021)", r4(F[0][1]), [0.6932, 0.8996, 0.8021])
check("y_1 = (1.8003, 1.0547, 0.8070, 1.6902)", r4(F[0][2]), [1.8003, 1.0547, 0.8070, 1.6902])
check("p_1 = (0.3649, 0.1731, 0.1351, 0.3269)", r4(F[0][3]), [0.3649, 0.1731, 0.1351, 0.3269])
check("W s_1 = (0.2960, 0.3841, 0.3425)", r4(W @ F[0][1]), [0.2960, 0.3841, 0.3425])
check("a_2 = (1.7091, 1.8226, 1.0017)", r4(F[1][0]), [1.7091, 1.8226, 1.0017])
S = [[0.6932, 0.8996, 0.8021], [0.9365, 0.9491, 0.7623], [0.9120, 0.9307, 0.8958], [0.9102, 0.9296, 0.9065]]
P = [[0.3649, 0.1731, 0.1351, 0.3269], [0.3527, 0.1636, 0.1365, 0.3473], [0.3541, 0.1625, 0.1295, 0.3540], [0.3542, 0.1624, 0.1289, 0.3545]]
for t in range(4):
    check(f"table row t={t + 1}: s_t", r4(F[t][1]), S[t])
    check(f"table row t={t + 1}: p_t", r4(F[t][3]), P[t])
check("losses 1.753711, 1.991525, 2.044423, 1.037102", [round(f[4], 6) for f in F], [1.753711, 1.991525, 2.044423, 1.037102])
check("predictions H H H O (argmax indices 0 0 0 3)", [int(np.argmax(f[3])) for f in F], [0, 0, 0, 3])
check("p_4[O] ~ 0.35448 vs p_4[H] ~ 0.35423", [round(F[3][3][3], 5), round(F[3][3][0], 5)], [0.35448, 0.35423])
check("-ln 0.17313 = 1.7537", round(-math.log(0.17313), 4), 1.7537)
check("tanh: 1 - 0.9^2 = 0.19", 1 - 0.9 ** 2, 0.19)

# parameter counts
check("40 parameters (d_x=4, d_s=3, d_y=4)", 3 * 4 + 3 * 3 + 4 * 3 + 3 + 4, 40)
blk = 3 * 4 + 3 * 3 + 3
check("one block 24; vanilla 24, GRU 72, LSTM 96", [blk, blk, 3 * blk, 4 * blk], [24, 24, 72, 96])

# r_1 = p_1 - e_E
check("r_1 = (0.3649, -0.8269, 0.1351, 0.3269)", r4(F[0][3] - np.eye(4)[1]), [0.3649, -0.8269, 0.1351, 0.3269])

# shift matrix: notes print ones below the diagonal; right-multiplying that gives [s_2..s_T, 0]
T = 5
Sm = np.arange(1, T + 1)[None, :] * np.ones((2, 1))  # columns s_1..s_5 tagged 1..5
Zlow = np.eye(T, k=-1)
check("NOTES DISCREPANCY: S Z (Z as printed, ones below) = [s_2..s_T, 0]", (Sm @ Zlow)[0], [2, 3, 4, 5, 0])
print("NOTES DISCREPANCY: 5.2.2 shift matrix - with ones below the diagonal, SZ = [s_2, ..., s_T, 0]; "
      "[0, s_1, ..., s_{T-1}] needs S Z^T (ones above), or Z S^T on row-stacked data")
check("S Z^T = [0, s_1, ..., s_{T-1}]", (Sm @ Zlow.T)[0], [0, 1, 2, 3, 4])
check("Z S^T = [0, s_1, ..., s_{T-1}]^T", (Zlow @ Sm.T)[:, 0], [0, 1, 2, 3, 4])


# BPTT recurrence vs finite differences of L = sum of losses
def bptt(W):
    F = forward(W)
    d_next, D, G = np.zeros(3), [None] * 4, [None] * 4
    for t in range(3, -1, -1):
        r = F[t][3] - np.eye(4)[tgt[t]]
        g = V.T @ r + W.T @ d_next
        d = g * (1 - F[t][1] ** 2)
        D[t], G[t], d_next = d, g, d
    dW = sum(np.outer(D[t], F[t - 1][1] if t else np.zeros(3)) for t in range(4))
    dU = sum(np.outer(D[t], np.eye(4)[inp[t]]) for t in range(4))
    db = sum(D)
    return dW, dU, db, D, G


L = lambda W: sum(f[4] for f in forward(W))
dW, dU, db, D, G = bptt(W)
num = np.zeros((3, 3)); h = 1e-6
for i in range(3):
    for j in range(3):
        E = np.zeros((3, 3)); E[i, j] = h
        num[i, j] = (L(W + E) - L(W - E)) / (2 * h)
check("dL/dW = sum delta_t s_{t-1}^T matches finite differences", dW, num, tol=1e-6)


def L_b(b):
    s, tot = np.zeros(3), 0.0
    for t in range(4):
        s = np.tanh(U[:, inp[t]] + W @ s + b); y = V @ s; p = np.exp(y - y.max()); p /= p.sum(); tot -= math.log(p[tgt[t]])
    return tot


numb = np.array([(L_b(bs + h * np.eye(3)[i]) - L_b(bs - h * np.eye(3)[i])) / (2 * h) for i in range(3)])
check("dL/db_s = sum delta_t matches finite differences", db, numb, tol=1e-6)
print("  bptt-hello opens on: |delta_t| =", [round(float(np.linalg.norm(d)), 3) for d in D], " max |g_t| parts =",
      round(max(max(np.linalg.norm(V.T @ (forward(W)[t][3] - np.eye(4)[tgt[t]])) for t in range(4)), max(np.linalg.norm(W.T @ D[t]) for t in range(4))), 3))

# 5.2.6 plot and caption
check("0.75^10 ~ 0.056, 1.12^10 ~ 3.11", [round(0.75 ** 10, 3), round(1.12 ** 10, 2)], [0.056, 3.11])

# 5.2.9 tables
check("w alpha = 0.8 * 0.25 = 0.20", 0.8 * 0.25, 0.2)
want = [5.12e-7, 2.56e-6, 1.28e-5, 6.4e-5, 3.2e-4, 1.6e-3, 8e-3, 0.04, 0.2, 1]
check("(0.2)^(T-t), t = 1..10", [0.2 ** (10 - t) for t in range(1, 11)], want, tol=1e-12)
check("(0.9)^(T-t) table", [round(0.9 ** (10 - t), 3) for t in range(1, 11)], [.387, .430, .478, .531, .590, .656, .729, .810, .900, 1.000])
g2 = (1 - 0.3) + 0.3 * 0.25 * 1 * 1
check("GRU case 2: g = 0.775", g2, 0.775)
check("0.775^9 ~ 0.101", round(g2 ** 9, 3), 0.101)
check("ratio 0.387 / 5.12e-7 ~ 7.6e5", round(0.9 ** 9 / 0.2 ** 9 / 1e5, 1), 7.6)
check("plot points 0.775^d", [round(g2 ** d, 4) for d in range(10)], [1, 0.775, 0.6006, 0.4655, 0.3608, 0.2796, 0.2167, 0.1679, 0.1301, 0.1009])
done()

"""Part 6.2 Autoencoders: the worked numbers (784 -> 16, KL(0.05||0.20), z = 0.8, the Gaussian KL), the
reparameterization identity, and the linear-AE visual's claim that the reconstruction minimum is PCA's direction."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import check, done  # noqa: E402
from common_rng import rng, gauss  # noqa: E402

check("28 x 28 = 784; 784 / 16 = 49", [28 * 28, 784 / 16], [784, 49])
kl = lambda r, q: r * math.log(r / q) + (1 - r) * math.log((1 - r) / (1 - q))
check("KL(0.05 || 0.20) ~ 0.094", round(kl(0.05, 0.20), 3), 0.094)
check("pieces: 0.05 ln 0.25 = -0.069, 0.95 ln(0.95/0.8) = 0.163", [round(0.05 * math.log(0.25), 3), round(0.95 * math.log(0.95 / 0.8), 3)], [-0.069, 0.163])
check("KL(rho || rho) = 0", kl(0.05, 0.05), 0)
check("z = 1 + 0.5(-0.4) = 0.8", 1 + 0.5 * -0.4, 0.8)
kg = lambda m, s: 0.5 * (m * m + s * s - math.log(s * s) - 1)
check("Gaussian KL: mu=1, sigma=0.5 -> 0.818; mu=0, sigma=1 -> 0", [round(kg(1, 0.5), 3), kg(0, 1)], [0.818, 0])
# Gaussian KL formula vs numerical integration
z = np.linspace(-10, 10, 200001); q = np.exp(-0.5 * ((z - 1) / 0.5) ** 2) / (0.5 * math.sqrt(2 * math.pi)); p = np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
check("closed-form Gaussian KL matches the integral", np.trapezoid(q * np.log(q / p), z), kg(1, 0.5), tol=1e-6)
e = np.random.default_rng(0).normal(size=400000); zz = 1 + 0.5 * e
check("mu + sigma eps ~ N(mu, sigma^2)", [round(zz.mean(), 2), round(zz.std(), 2)], [1.0, 0.5])
# linear AE visual (rng 23): the angle minimising reconstruction MSE is PCA's first direction, error = lambda_2
r = rng(23); D = []
for _ in range(60):
    a, b = 1.6 * gauss(r), 0.5 * gauss(r); D.append((0.866 * a - 0.5 * b, 0.5 * a + 0.866 * b))
D = np.array(D); D -= D.mean(0)
S = D.T @ D / len(D); lam, U = np.linalg.eigh(S)
mse = lambda th: (((D - np.outer(D @ [math.cos(th), math.sin(th)], [math.cos(th), math.sin(th)])) ** 2).sum(1)).mean()
ths = np.linspace(0, math.pi, 200001); best = ths[np.argmin([mse(t) for t in ths[::100]]) * 100]
th_pca = math.atan2(U[1, 1], U[0, 1]) % math.pi
check("MSE minimum at PCA direction", round(best, 3), round(th_pca, 3), tol=2e-3)
check("min MSE = lambda_2 (discarded variance)", mse(th_pca), lam[0], tol=1e-12)
print(f"   (linear-AE visual: PCA angle {th_pca:.4f}, lambda = {lam[1]:.4f}, {lam[0]:.4f}; MSE at angle 0 = {mse(0):.4f})")
# Eckart-Young: rank-1 reconstruction error of the data matrix = sum of discarded squared singular values
s = np.linalg.svd(D, compute_uv=False)
check("Eckart-Young: ||D - D_1||_F^2 / n = sigma_2^2 / n = lambda_2", s[1] ** 2 / len(D), lam[0])
done()

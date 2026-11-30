"""Part 5.1 CNNs: every shape and parameter count in the notes, the edge-filter example, pooling, stride constraints,
receptive fields and bottleneck counts, plus the defaults of the visuals."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import check, done  # noqa: E402

out = lambda W, F, P, S: (W - F + 2 * P) / S + 1
params = lambda K, F, D: K * (F * F * D + 1)
check("224*224*3 = 150,528; x1000 ~ 1.5e8", [224 * 224 * 3, round(224 * 224 * 3 * 1000 / 1e8, 1)], [150528, 1.5])
check("5x5x3 filter: 75 weights", 5 * 5 * 3, 75)
X = np.array([[1, 1, 1, 0, 0, 0]] * 3); K = np.array([[1, 0, -1]] * 3)
Y = [int((X[:, j:j + 3] * K).sum()) for j in range(4)]
check("edge example Y = [0 3 3 0]", Y, [0, 3, 3, 0])
check("edge example size 4 x 1", [out(6, 3, 0, 1), out(3, 3, 0, 1)], [4, 1])
check("stride figure: width 7, F 3 -> 5 (S=1), 3 (S=2)", [out(7, 3, 0, 1), out(7, 3, 0, 2)], [5, 3])
check("P = (F-1)/2: F=3 -> 1, F=5 -> 2; same size", [(3 - 1) / 2, (5 - 1) / 2, out(32, 3, 1, 1), out(32, 5, 2, 1)], [1, 2, 32, 32])
check("W1=10, F=3, P=0, S=2 -> 4.5; fixes F=4 -> 4, W1=11 -> 5", [out(10, 3, 0, 2), out(10, 4, 0, 2), out(11, 3, 0, 2)], [4.5, 4, 5])
check("AlexNet: (227-11)/4+1 = 55; 290,400 activations; 363 / 364; 34,944", [out(227, 11, 0, 4), 55 * 55 * 96, 11 * 11 * 3, 11 * 11 * 3 + 1, params(96, 11, 3)], [55, 290400, 363, 364, 34944])
check("no sharing ~ 1.06e8, factor 3025", [round(290400 * 364 / 1e8, 2), 55 * 55], [1.06, 3025])
S = np.array([[1, 1, 2, 4], [5, 6, 7, 8], [3, 2, 1, 0], [1, 2, 3, 4]])
mx = [[S[i:i + 2, j:j + 2].max() for j in (0, 2)] for i in (0, 2)]; av = [[S[i:i + 2, j:j + 2].mean() for j in (0, 2)] for i in (0, 2)]
check("max pool -> [[6,8],[3,4]]; average -> [[3.25,5.25],[2,2]]", [mx, av], [[[6, 8], [3, 4]], [[3.25, 5.25], [2, 2]]])
check("[[1,2],[3,8]]: max 8, average 3.5", [8, (1 + 2 + 3 + 8) / 4], [8, 3.5])
check("dilation: F_eff = d(F-1)+1 = 5", 2 * (3 - 1) + 1, 5)
check("4x4x64 -> 1024", 4 * 4 * 64, 1024)
check("FC as conv: 7x7x512 -> 1x1x4096, 25,088 inputs", [out(7, 7, 0, 1), 7 * 7 * 512], [1, 25088])
check("224 = 2^5 * 7", 2 ** 5 * 7, 224)
check("224x224x64 = 3,211,264", 224 * 224 * 64, 3211264)
check("worked example: 32x32x16, 27 weights, 448 params, pool to 16", [out(32, 3, 1, 1), 27, params(16, 3, 3), out(32, 2, 0, 2)], [32, 27, 448, 16])
check("as an FC layer: 3072 x 16,384 + 16,384 ~ 5.0e7", round((3072 * 16384 + 16384) / 1e7, 1), 5.0)
check("LeNet shapes 32 -> 28 -> 14 -> 10 -> 5", [out(32, 5, 0, 1), out(28, 2, 0, 2), out(14, 5, 0, 1), out(10, 2, 0, 2)], [28, 14, 10, 5])
check("stacked 3x3: 5x5 and 7x7; 18C^2 vs 25C^2; 27C^2 vs 49C^2", [2 * 2 + 1, 2 * 3 + 1, 2 * 9, 3 * 9], [5, 7, 18, 27])
check("bottleneck 589,824 vs 69,632 (~8.5x)", [9 * 256 * 256, 256 * 64 + 9 * 64 * 64 + 64 * 256, round(9 * 256 * 256 / (256 * 64 + 9 * 64 * 64 + 64 * 256), 1)], [589824, 69632, 8.5])
check("end-to-end: 896, 18,496, 8x8x64 = 4096, FC 40,970", [params(32, 3, 3), params(64, 3, 32), 8 * 8 * 64, 4096 * 10 + 10], [896, 18496, 4096, 40970])
check("FC head ~ twice both conv layers", round(40970 / (896 + 18496), 1), 2.1)
check("visual default: 1 filter 3x3x1 has 10 parameters; FC-as-conv 102,764,544", [params(1, 3, 1), params(4096, 7, 512)], [10, 102764544])
done()

# RECIPE: RANSAC line fit with outliers + the number-of-iterations formula
# Use when: "RANSAC line", "how many iterations", "probability p", "outlier ratio", "inliers within δ".
import math
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
rng = np.random.default_rng(0)
x_in = rng.uniform(0, 10, 30); y_in = 2 * x_in + 1 + rng.normal(0, 0.2, 30)   # 30 points on y = 2x + 1
x_out = rng.uniform(0, 10, 10); y_out = rng.uniform(0, 25, 10)               # 10 random outliers
pts = np.c_[np.r_[x_in, x_out], np.r_[y_in, y_out]]
# pts = np.loadtxt("points.csv", delimiter=",")
DELTA = 0.5        # δ: inlier threshold = max perpendicular distance to the line (same units as data)
P_SUCCESS = 0.99   # wanted probability that at least one sample is all inliers
S = 2              # minimal sample size: line 2, circle 3, homography 4, fundamental 8 (or 7), rigid 3D 3
# =====================================================================================


def n_iterations(p, w, s):
    """N = log(1-p) / log(1 - w^s), w = inlier fraction. Round UP."""
    if w >= 1: return 1
    return math.ceil(math.log(1 - p) / math.log(1 - w ** s))


print("iterations for w = 0.5, 0.75 with p = 0.99:", n_iterations(0.99, 0.5, S), n_iterations(0.99, 0.75, S))
print("table N(p=0.99):  s  | w=0.9  0.8  0.7  0.6  0.5")
for s in (2, 3, 4, 8):
    print(f"                  {s:2d} |", "  ".join(f"{n_iterations(0.99, w, s):4d}" for w in (0.9, 0.8, 0.7, 0.6, 0.5)))

N = n_iterations(P_SUCCESS, 0.6, S)       # assume (pessimistically) 60% inliers
best = None
for _ in range(N):
    i, j = rng.choice(len(pts), 2, replace=False)        # 1. sample the minimal set
    d = pts[j] - pts[i]
    if np.hypot(*d) < 1e-12: continue
    nrm = np.array([-d[1], d[0]]) / np.hypot(*d)         # 2. fit: unit normal of the line through both points
    dist = np.abs((pts - pts[i]) @ nrm)                  # 3. perpendicular distance of every point
    inl = dist < DELTA                                   #    score = number of inliers
    if best is None or inl.sum() > best.sum(): best = inl
print(f"ran N = {N} iterations; best consensus: {best.sum()} of {len(pts)} points")

slope, icpt = np.polyfit(pts[best, 0], pts[best, 1], 1)  # 4. refit on ALL inliers of the best model
print(f"refit on inliers: y = {slope:.3f} x + {icpt:.3f}   (truth: y = 2x + 1)")
print("plain least squares on everything (pulled by outliers):", np.round(np.polyfit(pts[:, 0], pts[:, 1], 1), 3))

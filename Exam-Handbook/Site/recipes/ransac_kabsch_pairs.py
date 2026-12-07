# RECIPE: robust rigid transform from proposed point pairs, SOME OF WHICH ARE WRONG (RANSAC + Kabsch)
# Use when: "some pairs are bad", "outliers", "minimal triples", "consensus", "inlier threshold".
import itertools
import numpy as np
np.set_printoptions(suppress=True, precision=4)   # print 0.0001 instead of 1.000e-04

# ============ INPUT: replace with the exam's data ====================================
rng = np.random.default_rng(1)
A = rng.uniform(-2, 2, (40, 3))                                   # source XYZ, one row per point
R_true, _ = np.linalg.qr(rng.normal(size=(3, 3))); R_true *= np.sign(np.linalg.det(R_true))
B = A @ R_true.T + np.array([1.0, 0.5, -0.3]) + rng.normal(0, 0.01, A.shape)
B[::4] = rng.uniform(-3, 3, (10, 3))                              # every 4th pair deliberately wrong
# data = np.loadtxt("pairs.csv", delimiter=",")                 # columns: x y z  x' y' z'
# A, B = data[:, :3], data[:, 3:6]
THRESH = 0.05           # a pair is an inlier if ||R a + t - b|| < THRESH  (same units as the data)
EXHAUSTIVE = True       # True: try every triple (deterministic, fine for N <= ~60). False: random samples.
N_RANDOM = 2000         # number of random triples if EXHAUSTIVE is False
# =====================================================================================


def kabsch(A, B):
    cA, cB = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - cA).T @ (B - cB))
    D = np.eye(A.shape[1]); D[-1, -1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cB - R @ cA


def residuals(R, t):
    return np.linalg.norm(A @ R.T + t - B, axis=1)      # one distance per pair


N = len(A)
triples = itertools.combinations(range(N), 3) if EXHAUSTIVE else (rng.choice(N, 3, replace=False) for _ in range(N_RANDOM))
best = None                                             # (inlier count, -sum sq error, mask)
for tri in triples:
    tri = list(tri)
    # skip (nearly) collinear triples: they do not fix a 3D rotation
    if np.linalg.norm(np.cross(A[tri[1]] - A[tri[0]], A[tri[2]] - A[tri[0]])) < 1e-9:
        continue
    R, t = kabsch(A[tri], B[tri])
    r = residuals(R, t)
    mask = r < THRESH
    score = (mask.sum(), -np.sum(r[mask] ** 2))         # more inliers first, then lower squared error
    if best is None or score > best[:2]:
        best = (*score, mask)

mask = best[2]
R, t = kabsch(A[mask], B[mask])                         # REFIT on all inliers of the best sample
final_mask = residuals(R, t) < THRESH                   # recount inliers against the refit

print("inliers of best sample:", int(mask.sum()), " inliers after refit:", int(final_mask.sum()), "of", N)
print("t =", np.round(t, 4))
print("R =\n", np.round(R, 4))
print("outlier rows (0-based):", np.flatnonzero(~final_mask).tolist())
# HOW TO READ: b ≈ R a + t for the inlier pairs. The question's answer is usually "inlier count; t".

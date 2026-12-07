# RECIPE: ICP (Iterative Closest Point) with only NumPy + scikit-learn  — no Open3D needed
# Use when: two point clouds of the same thing, roughly aligned already, NO known pairs. You want the
# transform that moves the source onto the target, plus fitness / inlier RMSE.
import numpy as np
np.set_printoptions(suppress=True, precision=4)   # print 0.0001 instead of 1.000e-04
from sklearn.neighbors import NearestNeighbors

# ============ INPUT: replace with the exam's data ====================================
rng = np.random.default_rng(2)
target = rng.uniform(-1, 1, (400, 3)) * [2, 1, 0.5]               # (M, 3) target cloud
ang = np.deg2rad(10)
R_true = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
source = (target - [0.1, 0.05, 0]) @ R_true + rng.normal(0, 0.003, target.shape)   # (N, 3) source cloud
T_init = np.eye(4)              # initial guess (4x4). Use the global/RANSAC result here if you have one.
MAX_DIST = 0.2                  # pairs further apart than this are ignored (the "correspondence threshold")
MAX_ITER = 50
# =====================================================================================


def kabsch(A, B):
    cA, cB = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - cA).T @ (B - cB))
    D = np.eye(3); D[-1, -1] = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ D @ U.T
    return R, cB - R @ cA


def to_T(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


tree = NearestNeighbors(n_neighbors=1).fit(target)        # k-d tree style index for fast closest-point search
T = T_init.copy()
prev_rmse = np.inf
for it in range(MAX_ITER):
    moved = source @ T[:3, :3].T + T[:3, 3]               # 1. apply the current estimate to the source
    dist, idx = tree.kneighbors(moved)                    # 2. closest target point for every source point
    dist, idx = dist.ravel(), idx.ravel()
    keep = dist < MAX_DIST                                #    reject pairs that are too far apart
    R, t = kabsch(moved[keep], target[idx[keep]])         # 3. best rigid fit for THESE pairs
    T = to_T(R, t) @ T                                    # 4. left-compose the small update onto the total
    rmse = np.sqrt(np.mean(dist[keep] ** 2))
    if abs(prev_rmse - rmse) < 1e-7:                      # 5. stop when the error stops changing
        break
    prev_rmse = rmse

moved = source @ T[:3, :3].T + T[:3, 3]
dist = tree.kneighbors(moved)[0].ravel()
inl = dist < MAX_DIST
print("iterations:", it + 1)
print("T (source -> target) =\n", np.round(T, 4))
print("fitness     =", round(float(inl.mean()), 4), "  (fraction of source points with a target within MAX_DIST)")
print("inlier RMSE =", round(float(np.sqrt(np.mean(dist[inl] ** 2))), 5), "  (RMS distance over those points only)")
# HOW TO READ: target ≈ source @ T[:3,:3].T + T[:3,3]. High fitness AND low RMSE = good. Low RMSE alone means nothing.

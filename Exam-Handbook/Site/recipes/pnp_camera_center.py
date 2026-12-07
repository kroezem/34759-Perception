# RECIPE: 3D-2D pose (PnP) with RANSAC + refinement, then the CAMERA CENTRE in world coordinates
# Use when: known 3D points (world / reference / map frame) + their pixel positions in a new image + K.
# "solvePnP", "solvePnPRansac", "camera pose", "camera position", "camera centre", "3D-to-2D VO".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT: replace with the exam's data ====================================
K = np.array([[700.0, 0, 320], [0, 700.0, 240], [0, 0, 1]])        # 3x3 intrinsics
dist = None                                                          # "undistorted" -> None (or np.zeros(5))
rng = np.random.default_rng(0)
X = rng.uniform([-2, -1.5, 4], [2, 1.5, 8], (40, 3))                 # (N,3) 3D points in the WORLD frame
R_true = cv2.Rodrigues(np.array([0.05, -0.2, 0.02]))[0]
t_true = np.array([0.3, -0.1, 0.5])                                  # world -> camera translation
uv, _ = cv2.projectPoints(X, cv2.Rodrigues(R_true)[0], t_true, K, None)
uv = uv.reshape(-1, 2) + rng.normal(0, 0.5, (40, 2))                 # (N,2) pixels, with noise
uv[:6] += rng.uniform(-60, 60, (6, 2))                               # 6 bad matches (outliers)
# data = np.loadtxt("landmarks.csv", delimiter=","); X, uv = data[:, :3], data[:, 3:5]
# K = np.loadtxt("intrinsics.csv", delimiter=",")
REPROJ_ERR = 2.0          # px: a point is an inlier if it reprojects within this many pixels (default 8.0!)
ITERATIONS = 200          # default 100
CONFIDENCE = 0.999        # default 0.99
SEED = 0                  # cv2.setRNGSeed: RANSAC is random; same seed -> same result
# =====================================================================================

X = np.ascontiguousarray(X, dtype=np.float64)     # OpenCV wants contiguous float arrays;
uv = np.ascontiguousarray(uv, dtype=np.float64)   # a column slice of a bigger array is NOT contiguous
cv2.setRNGSeed(SEED)
ok, rvec, tvec, inliers = cv2.solvePnPRansac(
    X, uv, K, dist,
    iterationsCount=ITERATIONS, reprojectionError=REPROJ_ERR, confidence=CONFIDENCE,
    flags=cv2.SOLVEPNP_EPNP)                      # EPnP inside RANSAC (needs >= 4 points)
idx = inliers.ravel()                             # inliers = (M,1) array of row INDICES, not a count
print("RANSAC ok:", ok, "| inlier COUNT =", len(idx), "of", len(X))
print("inlier indices:", idx.tolist())

# Refine on the inliers only, starting from the RANSAC pose (Levenberg-Marquardt on reprojection error)
ok, rvec, tvec = cv2.solvePnP(X[idx], uv[idx], K, dist, rvec, tvec,
                              useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE)
R, _ = cv2.Rodrigues(rvec)                        # rvec (axis-angle) -> 3x3 rotation matrix
t = tvec.ravel()

C = -R.T @ t                                      # CAMERA CENTRE in world coordinates
proj, _ = cv2.projectPoints(X[idx], rvec, tvec, K, dist)
err = np.linalg.norm(proj.reshape(-1, 2) - uv[idx], axis=1)

print("R (world -> camera) =\n", R)
print("t (world origin seen from the camera) =", t)
print("CAMERA CENTRE C = -R.T @ t =", C, "   <- 'where is the camera'")
print("camera orientation in the world = R.T; its viewing direction (camera z-axis) =", R.T[:, 2])
print("mean reprojection error on inliers (px) =", round(float(err.mean()), 3))
print("true C (demo only) =", -R_true.T @ t_true)
# HOW TO READ: x_cam = R @ X_world + t. Camera position = C. Inlier count = len(inliers), never inliers[-1].

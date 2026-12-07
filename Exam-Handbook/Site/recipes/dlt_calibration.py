# RECIPE: DLT. Estimate the projection matrix P from >= 6 known 3D-2D pairs, and a homography H from >= 4 2D-2D pairs
# Use when: "how many points for DLT", "build the A matrix", "solve with SVD", "smallest singular value",
#           "homography from 4 points", "normalised DLT".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT (made from a known camera so we can check the answer) =================
rng = np.random.default_rng(0)
K = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1.0]])
R = cv2.Rodrigues(np.array([0.1, -0.2, 0.05]))[0]; t = np.array([0.2, 0.1, 4.0])
P_true = K @ np.c_[R, t]
Xw = rng.uniform(-1, 1, (8, 3))                                # 8 known 3D points (non-coplanar!)
x = (P_true @ np.c_[Xw, np.ones(8)].T).T; x = x[:, :2] / x[:, 2:]   # their pixels
# =====================================================================================

# --- P from 3D-2D: every pair gives 2 rows of A (slide 13); 11 unknowns -> need >= 6 points -----------------
rows = []
for (X, Y, Z), (u, v) in zip(Xw, x):
    rows.append([X, Y, Z, 1, 0, 0, 0, 0, -u * X, -u * Y, -u * Z, -u])
    rows.append([0, 0, 0, 0, X, Y, Z, 1, -v * X, -v * Y, -v * Z, -v])
A = np.array(rows)                                             # shape (2N, 12)
U, S, Vt = np.linalg.svd(A)
p = Vt[-1]                                                     # last row of V^T = last column of V (smallest singular value)
P = p.reshape(3, 4)
P = P / P[2, 3] * P_true[2, 3]                                 # P is only defined up to scale: rescale to compare
print("A shape:", A.shape, " smallest singular value:", S[-1].round(8))
print("estimated P =\n", P, "\ntrue P =\n", P_true)

# --- Homography from 2D-2D: 9 entries, 8 DoF -> >= 4 points; 2 rows each (slide 17) ---------------------------
src = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)        # e.g. corners of a square pattern (Z = 0 plane)
H_true = np.array([[200, 30, 100], [-10, 190, 80], [0.05, 0.02, 1]])
dst = (H_true @ np.c_[src, np.ones(4)].T).T; dst = dst[:, :2] / dst[:, 2:]
rows = []
for (xs, ys), (xd, yd) in zip(src, dst):
    rows.append([-xs, -ys, -1, 0, 0, 0, xs * xd, ys * xd, xd])
    rows.append([0, 0, 0, -xs, -ys, -1, xs * yd, ys * yd, yd])
H = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
print("H by DLT (scaled, H33=1):\n", H / H[2, 2])
print("cv2.findHomography:\n", cv2.findHomography(src, dst)[0])
# Normalised DLT (slide 18): translate points to zero mean and scale to average distance sqrt(2) BEFORE building A,
# then de-normalise H = T'^-1 H~ T. OpenCV does this internally. RANSAC + LM refinement handle outliers/accuracy.

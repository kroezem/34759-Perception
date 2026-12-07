# RECIPE: 2D-2D relative pose (monocular VO step): essential matrix -> R, t (UP TO SCALE) -> triangulate
# Use when: matched pixels in two images from ONE calibrated camera, no 3D points known.
# "findEssentialMat", "recoverPose", "relative rotation", "translation direction", "2D-to-2D".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT: replace with the exam's data ====================================
K = np.array([[700.0, 0, 320], [0, 700.0, 240], [0, 0, 1]])
rng = np.random.default_rng(1)
X = rng.uniform([-3, -2, 6], [3, 2, 12], (80, 3))                    # demo scene (unknown in a real problem)
R_true = cv2.Rodrigues(np.array([0.0, 0.1, 0.0]))[0]                 # camera 2 turned 0.1 rad about y
t_true = np.array([-1.0, 0.0, 0.1])                                  # and moved (true length ~1.005 m)
p1 = cv2.projectPoints(X, np.zeros(3), np.zeros(3), K, None)[0].reshape(-1, 2)
p2 = cv2.projectPoints(X, cv2.Rodrigues(R_true)[0], t_true, K, None)[0].reshape(-1, 2)
p1 += rng.normal(0, .3, p1.shape); p2 += rng.normal(0, .3, p2.shape)
# p1, p2 = (N,2) float arrays of matched pixels: row i of p1 matches row i of p2
# =====================================================================================

E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
# recoverPose: tries the 4 (R, t) decompositions of E and keeps the one with points IN FRONT of both cameras
n_good, R, t, mask_pose = cv2.recoverPose(E, p1, p2, K, mask=mask)
t = t.ravel()
print("E =\n", E / np.linalg.norm(E))
print("inliers of E (RANSAC):", int(mask.sum()), " points passing cheirality:", int(n_good))
print("R (camera-1 coords -> camera-2 coords) =\n", R)
print("t direction =", t, " |t| =", round(float(np.linalg.norm(t)), 6), " <- ALWAYS 1: scale is unknown")
print("rotation angle (deg) =", round(float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))), 3))

# Triangulate the inliers. The depths are in units of |t| (= 1), i.e. also UP TO SCALE.
P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])              # camera 1 = reference: [I | 0]
P2 = K @ np.hstack([R, t.reshape(3, 1)])                         # camera 2 = [R | t]
good = mask_pose.ravel() > 0
Xh = cv2.triangulatePoints(P1, P2, p1[good].T, p2[good].T)       # 4xN homogeneous
X_rec = (Xh[:3] / Xh[3]).T
print("first triangulated point (scale-free units):", X_rec[0])

# Fix the scale when you know ONE real distance, e.g. the true baseline (from wheel odometry / IMU / GPS):
true_baseline = np.linalg.norm(t_true)                           # <- in a real problem this is GIVEN
s = true_baseline / np.linalg.norm(t)
print("metric t =", t * s, "  metric first point =", X_rec[0] * s, "  (true:", X[good][0], ")")
# HOW TO READ: R and the DIRECTION of t are observable; |t| and all depths are only known up to one common scale.

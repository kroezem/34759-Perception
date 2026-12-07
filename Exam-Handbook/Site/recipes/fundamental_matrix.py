# RECIPE: fundamental and essential matrix. Estimate F (8-point / RANSAC), check the epipolar constraint,
#         epipolar lines, epipoles, rank 2, E = K^T F K, relative pose
# Use when: "fundamental matrix", "x'^T F x", "epipolar line of point", "epipole", "rank", "degrees of freedom",
#           "computeCorrespondEpilines", "findFundamentalMat".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=5)

# ============ INPUT (two synthetic views of random 3D points) ==========================
rng = np.random.default_rng(1)
K = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1.0]])
R = cv2.Rodrigues(np.array([0.02, -0.15, 0.01]))[0]        # camera 2 relative to camera 1: x2 = R x1 + t
t = np.array([-0.5, 0.02, 0.05])
X = np.c_[rng.uniform(-1.5, 1.5, 40), rng.uniform(-1, 1, 40), rng.uniform(4, 8, 40)]   # in camera-1 frame
x1 = (K @ X.T).T; x1 = x1[:, :2] / x1[:, 2:]
x2 = (K @ (X @ R.T + t).T).T; x2 = x2[:, :2] / x2[:, 2:]
x2[:6] += rng.uniform(-40, 40, (6, 2))                        # 6 wrong matches (outliers)
# pts1, pts2 = matched keypoints from SIFT + ratio test (see the feature matching recipe)
# =====================================================================================

F, mask = cv2.findFundamentalMat(x1, x2, cv2.FM_RANSAC, 1.0, 0.999)   # threshold in pixels, confidence
inl = mask.ravel() == 1
print("F =\n", F / F[2, 2], "\ninliers:", inl.sum(), "of", len(inl))
print("rank(F) =", np.linalg.matrix_rank(F, tol=1e-6), " det(F) =", np.linalg.det(F))     # rank 2 -> det 0

h1, h2 = np.c_[x1, np.ones(len(x1))], np.c_[x2, np.ones(len(x2))]
res = np.einsum("ij,jk,ik->i", h2, F, h1)                   # OpenCV convention: x2^T F x1 = 0
print("x2^T F x1 for 3 inliers:", res[inl][:3], " for 3 outliers:", res[~inl][:3])

l2 = F @ h1[10]                                              # epipolar line in image 2 of point 10 in image 1: a u + b v + c = 0
d = abs(l2 @ h2[10]) / np.hypot(l2[0], l2[1])
print("line in image 2 (a, b, c):", l2 / np.hypot(l2[0], l2[1]), " distance of the true match to it:", round(d, 4), "px")
lines = cv2.computeCorrespondEpilines(x1[10:11].reshape(-1, 1, 2), 1, F)   # same: whichImage=1 -> lines in image 2
print("cv2.computeCorrespondEpilines:", lines.ravel())

e1 = np.linalg.svd(F)[2][-1]; e1 = e1 / e1[2]                # epipole in image 1: F e1 = 0 (right null vector)
e2 = np.linalg.svd(F.T)[2][-1]; e2 = e2 / e2[2]              # epipole in image 2: F^T e2 = 0
print("epipole image 1:", e1[:2], " image 2:", e2[:2], " (true e2 = K t:", ((K @ t) / (K @ t)[2])[:2], ")")

E = K.T @ F @ K                                              # essential matrix (same K for both cameras)
s = np.linalg.svd(E)[1]; print("singular values of E (two equal, one zero):", s / s[0])
_, Rr, tr, _ = cv2.recoverPose(E, x1[inl], x2[inl], K)
print("recovered R matches true R:", np.allclose(Rr, R, atol=1e-2), " t direction:", tr.ravel(), " true:", t / np.linalg.norm(t))
# Slide convention is the TRANSPOSE: x^T F_slide x' = 0 with l = F_slide x'. So F_slide = F_opencv^T.

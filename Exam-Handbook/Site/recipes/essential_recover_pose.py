# RECIPE: 2D-2D relative pose on two real images (monocular VO step): SIFT -> match -> essential matrix
#         (RANSAC) -> recoverPose (R, t up to scale) -> rotation angle -> triangulate -> fix the scale.
# Use when: "two images from ONE calibrated camera (K given)", "findEssentialMat", "recoverPose", "relative rotation",
#           "translation direction", "how many inliers", "2D-to-2D", "triangulatePoints".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
# Exam gives FILES -> set the paths.  Exam gives CODE that builds the images or the matched points -> paste it here
# (images: call them img1, img2; already-matched pixel arrays: set p1, p2 and skip step 1).
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
img1 = cv2.imread(f"{DATA}/tsukuba_left.png", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread(f"{DATA}/tsukuba_right.png", cv2.IMREAD_GRAYSCALE)
K = np.array([[615.0, 0, 192], [0, 615.0, 144], [0, 0, 1]])   # intrinsics (GIVEN in the question)
RATIO = 0.75
KNOWN_BASELINE = 0.10      # one real distance (e.g. from odometry) to fix the scale; None if not given
# =====================================================================================

assert img1 is not None and img2 is not None, "imread returned None: wrong path"

# ---- 1. Matched pixels p1, p2 (row i = same physical point) -------------------------------------
sift = cv2.SIFT_create()
kp1, d1 = sift.detectAndCompute(img1, None)
kp2, d2 = sift.detectAndCompute(img2, None)
good = [p[0] for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2) if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
p1 = np.float64([kp1[m.queryIdx].pt for m in good])
p2 = np.float64([kp2[m.trainIdx].pt for m in good])
print(f"keypoints {len(kp1)} / {len(kp2)}, ratio-test matches {len(good)}")

# ---- 2. Essential matrix with RANSAC (needs K: it works on normalised coordinates internally) --------
E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
print("E =\n", E, f"\nRANSAC inliers: {int(mask.sum())} of {len(mask)}")
s = np.linalg.svd(E)[1]; print("singular values of E (σ, σ, 0):", (s / s[0]).round(4))

# ---- 3. Relative pose: tries the 4 (R, t) decompositions, keeps the one with points IN FRONT of both cameras --
n_front, R, t, mask_pose = cv2.recoverPose(E, p1, p2, K, mask=mask)
t = t.ravel()
angle = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
print(f"points in front of both cameras: {n_front}")
print("R (camera-1 coords -> camera-2 coords) =\n", R, f"\nrotation angle = {angle:.3f} deg")
print("t (direction only, |t| = 1 ALWAYS) =", t, "  -> dominant axis:", "xyz"[int(np.argmax(np.abs(t)))])
# Camera-2 centre in camera-1 coordinates: C2 = -R^T t (direction only)
print("camera 2 centre (camera-1 frame, unit scale):", -R.T @ t)

# ---- 4. Triangulate the inliers (depths in units of |t|) and fix the scale -----------------------------
P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
P2 = K @ np.hstack([R, t.reshape(3, 1)])
ok = mask_pose.ravel() > 0
Xh = cv2.triangulatePoints(P1, P2, p1[ok].T, p2[ok].T)
X = (Xh[:3] / Xh[3]).T
print(f"triangulated {len(X)} points; median depth {np.median(X[:, 2]):.3f} (units of |t|)")
if KNOWN_BASELINE:
    print(f"with |t| = {KNOWN_BASELINE} m: metric t = {t * KNOWN_BASELINE}, median depth {np.median(X[:, 2]) * KNOWN_BASELINE:.3f} m")
# R and the DIRECTION of t are observable from two views; |t| and every depth share ONE unknown scale.

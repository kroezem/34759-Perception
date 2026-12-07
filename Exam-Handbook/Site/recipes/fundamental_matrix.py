# RECIPE: fundamental-matrix pipeline on two real images: SIFT -> match -> N best -> F (RANSAC/LMEDS/8-point)
#         -> inliers -> epipolar lines in BOTH images -> AVERAGE line -> epipoles -> rank check -> E = K^T F K -> R, t.
# Use when: "fundamental matrix of left.png / right.png", "use the N best SIFT matches", "average epipolar line",
#           "coefficients a, b, c of the epipolar lines (ax + by + c = 0)", "epipolar line of point (x, y)",
#           "epipole", "rank of F", "how many inliers", "computeCorrespondEpilines", "findFundamentalMat".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=6)

# ============ INPUT ===================================================================
# Exam gives FILES -> set the two paths.  Exam gives CODE that builds the images -> paste it here, call them left, right.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
left = cv2.imread(f"{DATA}/tsukuba_left.png", cv2.IMREAD_GRAYSCALE)     # image 1
right = cv2.imread(f"{DATA}/tsukuba_right.png", cv2.IMREAD_GRAYSCALE)   # image 2
N_BEST = 2000            # "use the N best matching keypoints" (None = use all good matches)
MATCHING = "crosscheck"  # "crosscheck" (mutual best), "ratio" (Lowe 0.75), or "plain"
F_METHOD = cv2.FM_RANSAC # cv2.FM_RANSAC, cv2.FM_LMEDS (no threshold), cv2.FM_8POINT (all points, no outlier removal)
RANSAC_PX, CONF = 1.0, 0.99   # RANSAC distance threshold (px) and confidence
POINT = (150, 100)       # a pixel (x, y) in image 1 whose epipolar line in image 2 you want
K = None                 # 3x3 intrinsics if given (then E and R, t are computed too), e.g. np.array([[615,0,192],[0,615,144],[0,0,1.]])
# =====================================================================================

assert left is not None and right is not None, "imread returned None: wrong path"

# ---- 1. SIFT keypoints + descriptors ----------------------------------------------------
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(left, None)
kp2, des2 = sift.detectAndCompute(right, None)
print(f"SIFT keypoints: {len(kp1)} left, {len(kp2)} right")

# ---- 2. MATCH (this is what makes row i of pts1 and pts2 the same physical point) --------------
if MATCHING == "crosscheck":
    matches = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(des1, des2)
elif MATCHING == "ratio":
    matches = [p[0] for p in cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
               if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
else:
    matches = cv2.BFMatcher(cv2.NORM_L2).match(des1, des2)
matches = sorted(matches, key=lambda m: m.distance)        # best (smallest distance) first
if N_BEST:
    matches = matches[:N_BEST]
pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])   # (N, 2) in image 1
pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])   # (N, 2) in image 2, same order
print(f"matches used: {len(matches)} ({MATCHING}{', ' + str(N_BEST) + ' best' if N_BEST else ''})")

# ---- 3. Fundamental matrix ------------------------------------------------------------------
if F_METHOD == cv2.FM_RANSAC:
    F, mask = cv2.findFundamentalMat(pts1, pts2, F_METHOD, RANSAC_PX, CONF)
else:
    F, mask = cv2.findFundamentalMat(pts1, pts2, F_METHOD)
F = F[:3]                                                  # (some methods can return several stacked solutions)
inl = mask.ravel().astype(bool)
print("F (OpenCV convention: x2^T F x1 = 0) =\n", F)
print(f"inliers: {inl.sum()} of {len(inl)}   rank(F) = {np.linalg.matrix_rank(F)}   det(F) = {np.linalg.det(F):.2e}")

# ---- 4. Epipolar lines: (a, b, c) with a x + b y + c = 0, normalised so a^2 + b^2 = 1 ---------
lines_in_right = cv2.computeCorrespondEpilines(pts1.reshape(-1, 1, 2), 1, F).reshape(-1, 3)  # whichImage=1: points of image 1 -> lines in image 2
lines_in_left = cv2.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)   # whichImage=2: points of image 2 -> lines in image 1
print("AVERAGE epipolar line in the LEFT  image (a, b, c):", lines_in_left.mean(axis=0))
print("AVERAGE epipolar line in the RIGHT image (a, b, c):", lines_in_right.mean(axis=0))
print("   (inliers only)  left:", lines_in_left[inl].mean(axis=0), " right:", lines_in_right[inl].mean(axis=0))
# Rectified pair -> a ≈ 0, b ≈ ±1: horizontal lines y = -c/b. Sign of (a, b, c) is arbitrary: (a,b,c) and (-a,-b,-c) are the same line.

l = cv2.computeCorrespondEpilines(np.float32([[POINT]]), 1, F).ravel()
print(f"epipolar line in image 2 of pixel {POINT}: a={l[0]:.6f} b={l[1]:.6f} c={l[2]:.4f}"
      + (f"  -> y = {-(l[0] * POINT[0] + l[2]) / l[1]:.2f} at x = {POINT[0]}" if abs(l[1]) > 1e-9 else ""))
# By hand: l2 = F @ [x, y, 1]; divide by sqrt(a^2 + b^2). Distance of a pixel (u, v) to it: |a u + b v + c| (normalised line).
dist = np.abs(np.sum(lines_in_right * np.c_[pts2, np.ones(len(pts2))], axis=1))
print(f"distance of the matches to their epipolar lines: inliers mean {dist[inl].mean():.3f} px, all mean {dist.mean():.3f} px")

# ---- 5. Epipoles: e1 with F e1 = 0 (in image 1), e2 with F^T e2 = 0 (in image 2) ----------------
e1 = np.linalg.svd(F)[2][-1]; e2 = np.linalg.svd(F.T)[2][-1]
for name, e in (("image 1", e1), ("image 2", e2)):
    print(f"epipole {name}:", e[:2] / e[2] if abs(e[2]) > 1e-12 else "at infinity (direction " + str(e[:2]) + ")")
# Rectified stereo: epipoles at (or very near) infinity, epipolar lines horizontal.

# ---- 6. With intrinsics: essential matrix and relative pose ------------------------------------
if K is not None:
    E = K.T @ F @ K                                          # E = K^T F K (same camera)
    s = np.linalg.svd(E)[1]; print("E singular values (should be σ, σ, 0):", s / s[0])
    _, R, t, _ = cv2.recoverPose(E, pts1[inl], pts2[inl], K)
    print("R =\n", R, "\nt (unit length, scale unknown) =", t.ravel())
# Slide convention is the TRANSPOSE: x^T F_slide x' = 0 with l = F_slide x'.  F_slide = F_opencv^T.

# RECIPE: detect + describe + match features (SIFT or ORB), ratio test, cross-check, RANSAC homography
# Use when: "SIFT/ORB keypoints", "how many matches", "ratio test 0.75", "inliers of the homography",
#           "Hamming vs L2", "where does point (x, y) map to".
import numpy as np
import cv2

# ============ INPUT ===================================================================
rng = np.random.default_rng(0)
img1 = np.zeros((300, 400), np.uint8)                       # synthetic textured image; replace with
for _ in range(120):                                        # img1 = cv2.imread("a.png", cv2.IMREAD_GRAYSCALE)
    x, y, r = rng.integers(10, 390), rng.integers(10, 290), int(rng.integers(3, 12))
    cv2.circle(img1, (int(x), int(y)), r, int(rng.integers(60, 255)), -1)
H_true = np.array([[0.95, -0.10, 30], [0.08, 0.97, 10], [0, 0, 1]])   # known warp to check the answer
img2 = cv2.warpPerspective(img1, H_true, (400, 300))
METHOD = "SIFT"           # "SIFT" (float descriptors, L2) or "ORB" (binary descriptors, Hamming)
RATIO = 0.75              # Lowe ratio: keep best match if d1 < RATIO * d2
RANSAC_PX = 3.0           # reprojection threshold for the homography (pixels)
# =====================================================================================

if METHOD == "SIFT":
    det, norm = cv2.SIFT_create(), cv2.NORM_L2               # SIFT: 128 floats -> Euclidean distance
else:
    det, norm = cv2.ORB_create(1000), cv2.NORM_HAMMING       # ORB: 256 bits -> Hamming distance
kp1, des1 = det.detectAndCompute(img1, None)                 # keypoints (x, y, size, angle) + descriptors
kp2, des2 = det.detectAndCompute(img2, None)
print(f"{METHOD}: {len(kp1)} and {len(kp2)} keypoints; descriptor shape {des1.shape}, dtype {des1.dtype}")

# 1) plain best match (as in the exercise): every descriptor in img1 gets its nearest neighbour in img2
plain = cv2.BFMatcher(norm).match(des1, des2)
# 2) cross-check (mutual check): keep only pairs that are each other's best match
mutual = cv2.BFMatcher(norm, crossCheck=True).match(des1, des2)
# 3) ratio test: the best match must be clearly better than the second best
knn = cv2.BFMatcher(norm).knnMatch(des1, des2, k=2)
good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < RATIO * n.distance]
print(f"matches: plain {len(plain)}, cross-check {len(mutual)}, ratio<{RATIO} {len(good)}")

# 4) geometry: fit a homography with RANSAC and count inliers
src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)   # queryIdx -> image 1
dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)   # trainIdx -> image 2
H, inl = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)
print(f"homography inliers: {int(inl.sum())} of {len(good)}  (inlier ratio {inl.mean():.2f})")
print("H =\n", np.round(H / H[2, 2], 3))
p = cv2.perspectiveTransform(np.float32([[[100, 100]]]), H).ravel()
print("point (100, 100) maps to", p.round(2), " true:", (H_true @ [100, 100, 1])[:2].round(2))

# RECIPE: feature pipeline on two real images: SIFT / ORB keypoints -> descriptors -> matching
#         (plain, cross-check, ratio test, N best) -> RANSAC homography -> inliers -> where a point maps.
# Use when: "SIFT/ORB keypoints in image", "how many keypoints / matches", "ratio test 0.75", "the N best matches",
#           "mean distance of the best matches", "inliers of the homography", "Hamming vs L2", "where does (x, y) map to".
# Every number an exam asks for is printed. Change only the INPUT block.
import numpy as np
import cv2

# ============ INPUT ===================================================================
# Exam gives FILES -> set the two paths.  Exam gives CODE that builds the images -> paste it here and call them img1, img2.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
img1 = cv2.imread(f"{DATA}/tsukuba_left.png")             # BGR uint8 (or None if the path is wrong)
img2 = cv2.imread(f"{DATA}/tsukuba_right.png")
METHOD = "SIFT"          # "SIFT" (128 floats, L2 distance) or "ORB" (256-bit binary, Hamming distance)
N_FEATURES = 0           # SIFT: 0 = no limit.  ORB: number of features (ORB default 500)
RATIO = 0.75             # Lowe ratio test: keep best match if d1 < RATIO * d2
N_BEST = 50              # "use the N best matches" (smallest descriptor distance)
RANSAC_PX = 5.0          # homography reprojection threshold (pixels)
QUERY_PT = (100, 100)    # a pixel (x, y) in image 1 to map into image 2
# =====================================================================================

assert img1 is not None and img2 is not None, "imread returned None: wrong path (or run from the right folder)"
g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if img1.ndim == 3 else img1      # detectors want GRAYSCALE uint8
g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if img2.ndim == 3 else img2
print(f"image 1 {g1.shape} (rows=height, cols=width), image 2 {g2.shape}")

# ---- 1. Detect + describe ---------------------------------------------------------------
if METHOD == "SIFT":
    det, norm = cv2.SIFT_create(nfeatures=N_FEATURES), cv2.NORM_L2
else:
    det, norm = cv2.ORB_create(nfeatures=N_FEATURES or 500), cv2.NORM_HAMMING
kp1, des1 = det.detectAndCompute(g1, None)       # kp = list of cv2.KeyPoint: .pt=(x, y), .size, .angle, .response
kp2, des2 = det.detectAndCompute(g2, None)       # des = (N, 128) float32 for SIFT, (N, 32) uint8 for ORB
print(f"{METHOD}: {len(kp1)} keypoints in image 1, {len(kp2)} in image 2; descriptors {des1.shape} {des1.dtype}")
print("first keypoint of image 1: (x, y) =", np.round(kp1[0].pt, 2), " size", round(kp1[0].size, 2), " angle", round(kp1[0].angle, 1))
xy1 = np.float32([k.pt for k in kp1])            # ALL keypoint coordinates (N, 2). NOT matched to anything yet!

# ---- 2. Match. Three standard ways; row i of pts1 and pts2 below are the SAME physical point --
bf = cv2.BFMatcher(norm)
plain = bf.match(des1, des2)                                         # nearest neighbour for every descriptor of img1
mutual = cv2.BFMatcher(norm, crossCheck=True).match(des1, des2)      # keep only mutual best matches
knn = bf.knnMatch(des1, des2, k=2)                                   # 2 nearest neighbours each, for the ratio test
ratio = [p[0] for p in knn if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
print(f"matches: plain {len(plain)}, cross-check {len(mutual)}, ratio test < {RATIO}: {len(ratio)}")

best = sorted(mutual, key=lambda m: m.distance)[:N_BEST]             # "the N best matches" = smallest distance
print(f"{N_BEST} best (cross-check) matches: distance min {best[0].distance:.2f}, max {best[-1].distance:.2f}, "
      f"mean {np.mean([m.distance for m in best]):.2f}")
# m.queryIdx -> index into kp1 (image 1), m.trainIdx -> index into kp2 (image 2), m.distance -> descriptor distance

def pts(matches):                                                    # matched coordinates, ready for findHomography / findFundamentalMat
    return (np.float32([kp1[m.queryIdx].pt for m in matches]), np.float32([kp2[m.trainIdx].pt for m in matches]))

pts1, pts2 = pts(ratio)                                              # <- choose: ratio, mutual, best, or plain
d = pts2 - pts1
print(f"ratio matches: mean displacement (dx, dy) = {d.mean(0).round(2)} px  (dx<0: moved LEFT in image 2)")

# ---- 3. Geometry: RANSAC homography, inliers, mapping a point --------------------------------
H, inl = cv2.findHomography(pts1, pts2, cv2.RANSAC, RANSAC_PX)       # needs >= 4 matches; inl = (N,1) 0/1 mask
print(f"homography: {int(inl.sum())} inliers of {len(inl)} ({inl.mean():.1%})")
print("H (normalised so H[2,2] = 1) =\n", np.round(H / H[2, 2], 4))
q = cv2.perspectiveTransform(np.float32([[QUERY_PT]]), H).ravel()
print(f"point {QUERY_PT} in image 1 maps to ({q[0]:.2f}, {q[1]:.2f}) in image 2")

# ---- 4. Optional: FLANN instead of brute force (same results, faster on many keypoints) -------
if METHOD == "SIFT":
    flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))   # algorithm 1 = KD-tree (float descriptors)
    fl = [p[0] for p in flann.knnMatch(des1, des2, k=2) if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    print(f"FLANN + ratio test: {len(fl)} matches (≈ brute force; FLANN is approximate)")

# ---- 5. Optional: save a picture of the matches to look at -----------------------------------
vis = cv2.drawMatches(img1, kp1, img2, kp2, best[:30], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
# cv2.imwrite("matches.png", vis)

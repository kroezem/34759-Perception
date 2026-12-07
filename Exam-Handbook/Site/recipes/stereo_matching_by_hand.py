# RECIPE: stereo correspondence by hand. SAD / SSD / NCC cost for every candidate disparity along a scanline,
#         plus template matching with cv2.matchTemplate (which extreme to take for which method)
# Use when: "which disparity minimises SSD", "compute SAD for d = 0..3", "NCC score", "where is the template".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
left_row = np.array([10, 10, 50, 90, 40, 10, 10, 10, 10, 10], float)   # one scanline of the LEFT image
right_row = np.array([10, 50, 90, 40, 10, 10, 10, 10, 10, 10], float)  # the same scanline in the RIGHT image
X0 = 3              # pixel in the left image we want to match (index in the row)
HALF = 1            # window half-width: window = 2*HALF+1 = 3 pixels
D_MAX = 3           # try disparities d = 0..D_MAX  (right pixel = X0 - d)
# =====================================================================================

wl = left_row[X0 - HALF:X0 + HALF + 1]
print("left window:", wl)
print(" d | right window      SAD     SSD     NCC")
for d in range(D_MAX + 1):
    xr = X0 - d                                       # rectified: same row, shifted LEFT in the right image
    if xr - HALF < 0:
        print(f" {d} | window leaves the image: stop"); break
    wr = right_row[xr - HALF:xr + HALF + 1]
    sad = np.sum(np.abs(wl - wr))                     # Sum of Absolute Differences  (lower = better)
    ssd = np.sum((wl - wr) ** 2)                      # Sum of Squared Differences   (lower = better)
    a, b = wl - wl.mean(), wr - wr.mean()
    ncc = np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b) + 1e-12)   # Normalised Cross-Correlation (higher = better, max 1)
    print(f" {d} | {wr}   {sad:6.1f}  {ssd:7.1f}  {ncc:6.3f}")
# Here d = 1 gives SAD = SSD = 0 and NCC = 1: the point moved 1 px between the images.

# --- Same SAD / SSD search on a REAL rectified pair: one pixel, all disparities -------------------------
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
L = cv2.imread(f"{DATA}/tsukuba_left.png", cv2.IMREAD_GRAYSCALE).astype(float)   # float: uint8 differences WRAP
Rimg = cv2.imread(f"{DATA}/tsukuba_right.png", cv2.IMREAD_GRAYSCALE).astype(float)
PX, PY, W, DMAX = 150, 100, 5, 40            # pixel (x, y) in the LEFT image, window W x W (odd), max disparity
hw = W // 2
wl = L[PY - hw:PY + hw + 1, PX - hw:PX + hw + 1]
costs = []
for d in range(DMAX + 1):
    xr = PX - d                               # same row, shifted LEFT in the right image
    if xr - hw < 0:
        break
    wr = Rimg[PY - hw:PY + hw + 1, xr - hw:xr + hw + 1]
    costs.append((d, np.sum(np.abs(wl - wr)), np.sum((wl - wr) ** 2)))
c = np.array(costs)
print(f"real pair, pixel ({PX}, {PY}), {W}x{W} window: best SAD d = {int(c[np.argmin(c[:, 1]), 0])}, "
      f"best SSD d = {int(c[np.argmin(c[:, 2]), 0])}  (min SAD {c[:, 1].min():.0f})")

# --- Template matching (Week 3 exercise 1): find the nose template in the strip ----------------------
img = cv2.imread(f"{DATA}/nose_span.png", cv2.IMREAD_GRAYSCALE)   # the image to search (7 x 384 strip)
tpl = cv2.imread(f"{DATA}/nose_left.png", cv2.IMREAD_GRAYSCALE)   # the template (7 x 7)
# Exam style: tpl = img[y0:y0+h, x0:x0+w] cut from another image, or two files.
for name, method, use_max in [("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED, True),
                              ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED, True),
                              ("TM_SQDIFF", cv2.TM_SQDIFF, False),
                              ("TM_SQDIFF_NORMED", cv2.TM_SQDIFF_NORMED, False)]:
    res = cv2.matchTemplate(img, tpl, method)         # shape (H-h+1, W-w+1): one score per TOP-LEFT position
    mn, mx, mn_loc, mx_loc = cv2.minMaxLoc(res)       # locations are (x, y)!
    top_left = mx_loc if use_max else mn_loc          # SQDIFF: take the MINIMUM; CCORR/CCOEFF: the MAXIMUM
    best = mx if use_max else mn
    print(f"{name:17s}: top-left {top_left}, centre {(top_left[0] + tpl.shape[1] // 2, top_left[1] + tpl.shape[0] // 2)}, score {best:.4g}")

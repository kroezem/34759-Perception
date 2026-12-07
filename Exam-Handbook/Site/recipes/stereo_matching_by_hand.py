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

# --- Template matching (Week 3 exercise 1) ---------------------------------------------------
rng = np.random.default_rng(1)
img = (rng.random((120, 160)) * 255).astype(np.uint8)
tpl = img[40:60, 70:100].copy()                       # a 20x30 template cut from (x=70, y=40)
for name, method, use_max in [("TM_CCORR_NORMED", cv2.TM_CCORR_NORMED, True),
                              ("TM_CCOEFF_NORMED", cv2.TM_CCOEFF_NORMED, True),
                              ("TM_SQDIFF", cv2.TM_SQDIFF, False)]:
    res = cv2.matchTemplate(img, tpl, method)         # shape (H-h+1, W-w+1): one score per TOP-LEFT position
    mn, mx, mn_loc, mx_loc = cv2.minMaxLoc(res)       # locations are (x, y)!
    top_left = mx_loc if use_max else mn_loc          # SQDIFF: take the MINIMUM; CCORR/CCOEFF: the MAXIMUM
    print(f"{name:17s}: top-left {top_left}, centre {(top_left[0] + tpl.shape[1] // 2, top_left[1] + tpl.shape[0] // 2)}")

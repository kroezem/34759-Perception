# RECIPE: segment and count objects. Threshold (fixed / inverse / Otsu / adaptive / HSV colour), morphology
#         (erode, dilate, open, close), connected components (4 vs 8), contours, areas, centroids
# Use when: "how many objects", "area of the largest blob", "after opening how many", "Otsu threshold value".
import numpy as np
import cv2

# ============ INPUT ===================================================================
img = np.full((120, 160), 230, np.uint8)               # bright background, dark objects (like the Week 1 tetris image)
cv2.rectangle(img, (10, 10), (50, 40), 40, -1)
cv2.circle(img, (100, 30), 15, 60, -1)
cv2.rectangle(img, (20, 70), (60, 100), 50, -1)
cv2.rectangle(img, (61, 101), (80, 110), 50, -1)        # touches the block above only DIAGONALLY (corner to corner)
img[60, 120] = 30                                       # a 1-pixel speck of noise
# img = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)
T = 128
KERNEL = np.ones((3, 3), np.uint8)                      # structuring element (3x3 square); try cv2.getStructuringElement
# =====================================================================================

# THRESH_BINARY: 255 where pixel > T.  THRESH_BINARY_INV: 255 where pixel <= T (dark objects become WHITE).
_, mask = cv2.threshold(img, T, 255, cv2.THRESH_BINARY_INV)
otsu_T, mask_otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)   # T is chosen for you
print("Otsu chose threshold:", otsu_T)
adaptive = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 11, 2)  # uneven light

for conn in (4, 8):
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=conn)
    areas = stats[1:, cv2.CC_STAT_AREA]                 # row 0 is the BACKGROUND: skip it
    print(f"{conn}-connectivity: {n - 1} components, areas {sorted(areas.tolist())}")

ops = {"erode": cv2.erode(mask, KERNEL), "dilate": cv2.dilate(mask, KERNEL),
       "open (erode->dilate)": cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL),
       "close (dilate->erode)": cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)}
for name, m in ops.items():
    n = cv2.connectedComponents(m, connectivity=8)[0] - 1
    print(f"after {name:22s}: white pixels {int(np.count_nonzero(m)):5d}, components {n}")
# Erosion removed the speck AND broke the diagonal corner link (4 objects). Opening removed the speck but
# re-grew the square corners, so the diagonal link is back (3 objects with 8-connectivity). Closing fills holes/gaps.

# Contours (Week 1 exercise style): outer outlines only, then filter tiny ones by area
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
big = [c for c in cnts if cv2.contourArea(c) > 20]
print(f"contours: {len(cnts)} total, {len(big)} with area > 20")

# Colour segmentation in HSV (OpenCV hue 0..179). Yellow ~ 25..35. Red wraps: 0..10 AND 170..179.
bgr = np.zeros((10, 10, 3), np.uint8); bgr[:, :5] = (0, 255, 255)        # yellow in BGR
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
yellow = cv2.inRange(hsv, np.array([25, 150, 150]), np.array([35, 255, 255]))
print("yellow pixels:", int(np.count_nonzero(yellow)))

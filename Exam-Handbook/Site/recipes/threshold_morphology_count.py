# RECIPE: segment-and-count on a real image: grey / colour -> threshold (fixed, inverse, Otsu, adaptive,
#         HSV range) -> foreground pixel count -> morphology (erode, dilate, open, close, any kernel) -> connected
#         components (4 vs 8) with areas, centroids, the largest blob -> contours.
# Use when: "threshold with Otsu", "how many foreground pixels", "opening with a 3x3 kernel", "how many objects /
#           components", "area of the largest", "centroid", "count the red objects", "after closing how many".
import numpy as np
import cv2

# ============ INPUT ===================================================================
# Exam gives a FILE -> set the path.  Exam gives CODE that builds the image (2026 style) -> paste it here, call it img.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
img = cv2.imread(f"{DATA}/tsukuba_left.png")
T = 128                                   # fixed threshold
INVERT = False                            # True when the OBJECTS are DARK on a bright background
KERNEL = np.ones((3, 3), np.uint8)        # or cv2.getStructuringElement(cv2.MORPH_ELLIPSE / MORPH_CROSS, (5, 5))
CONN = 8                                  # connectivity the question asks for: 4 or 8
MIN_AREA = 0                              # ignore components smaller than this (if the question says so)
HSV_LO, HSV_HI = (0, 100, 100), (10, 255, 255)   # colour range in OpenCV HSV (H 0..179). Red also needs 170..179!
# =====================================================================================

assert img is not None, "imread returned None: wrong path"
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
mode = cv2.THRESH_BINARY_INV if INVERT else cv2.THRESH_BINARY

# ---- 1. Thresholds (foreground = 255) -----------------------------------------------------------------
_, fixed = cv2.threshold(gray, T, 255, mode)                       # BINARY: 255 where pixel > T (strictly greater)
otsu_T, otsu = cv2.threshold(gray, 0, 255, mode + cv2.THRESH_OTSU)  # Otsu picks T; the 0 you pass is ignored
adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, mode, 11, 2)   # block 11, subtract C = 2
print(f"fixed T={T}: {int(np.count_nonzero(fixed))} foreground pixels")
print(f"Otsu chose T = {otsu_T}: {int(np.count_nonzero(otsu))} foreground pixels")
print(f"adaptive mean (11, 2): {int(np.count_nonzero(adapt))} foreground pixels")

mask = otsu                                                        # <- choose the mask the question uses

# ---- 2. Morphology ------------------------------------------------------------------------------------
ops = {"original": mask,
       "erode": cv2.erode(mask, KERNEL), "dilate": cv2.dilate(mask, KERNEL),
       "open (erode then dilate: removes specks)": cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL),
       "close (dilate then erode: fills holes)": cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)}
# iterations=2 repeats the operation: cv2.erode(mask, KERNEL, iterations=2)

# ---- 3. Connected components (label 0 = BACKGROUND: never count it) -------------------------------------
def components(m, conn=CONN):
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=conn)
    areas = st[1:, cv2.CC_STAT_AREA]
    keep = areas >= MIN_AREA
    return int(keep.sum()), areas[keep], cen[1:][keep], st[1:][keep]

for name, m in ops.items():
    n4 = components(m, 4)[0]; n8 = components(m, 8)[0]
    print(f"{name:42s}: {int(np.count_nonzero(m)):6d} white px, components 4-conn {n4}, 8-conn {n8}")

n, areas, cents, stats = components(mask)
i = int(np.argmax(areas))
print(f"{CONN}-conn on the chosen mask: {n} components; largest area {areas[i]} at centroid (x, y) = {cents[i].round(2)}; "
      f"bounding box x,y,w,h = {stats[i, :4]}")
print("5 largest areas:", sorted(areas.tolist(), reverse=True)[:5])

# ---- 4. Contours (outer outlines only) -------------------------------------------------------------------
cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"external contours: {len(cnts)}; with contour area > 100: {sum(cv2.contourArea(c) > 100 for c in cnts)}")
# contourArea uses the polygon, so it differs slightly from the component pixel count.

# ---- 5. Colour segmentation (only if img is colour) ------------------------------------------------------
if img.ndim == 3:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)                     # imread gives BGR: use COLOR_BGR2HSV
    col = cv2.inRange(hsv, np.array(HSV_LO), np.array(HSV_HI))     # 255 inside the range (bounds INCLUSIVE)
    print(f"HSV range {HSV_LO}..{HSV_HI}: {int(np.count_nonzero(col))} pixels, {components(col)[0]} components")
    b, g, r = cv2.split(img)                                       # or a BGR rule, e.g. "red": r > 150 & g < 100 & b < 100
    print("BGR rule 'r>150, g<100, b<100':", int(np.count_nonzero((r > 150) & (g < 100) & (b < 100))), "pixels")

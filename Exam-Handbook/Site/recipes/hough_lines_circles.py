# RECIPE: Hough on a real image: grey -> blur -> Canny -> HoughLines (rho, theta), HoughLinesP (segments),
#         HoughCircles (x, y, r): counts, strongest line, longest segment, radii; then a hand-made accumulator.
# Use when: "how many lines / circles", "rho and theta of the strongest line", "radius of the largest circle",
#           "HoughCircles with param1, param2, minDist", "accumulator", "votes".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
# Exam gives a FILE -> set the path.  Exam gives CODE that builds the image -> paste it here and call it img.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
img = cv2.imread(f"{DATA}/tsukuba_left.png")
CANNY_LO, CANNY_HI = 50, 150
LINE_VOTES = 120                     # HoughLines threshold (minimum votes)
SEG_VOTES, MIN_LEN, MAX_GAP = 50, 40, 5
CIRC = dict(dp=1, minDist=20, param1=100, param2=30, minRadius=5, maxRadius=60)   # copy the question's values
# =====================================================================================

assert img is not None, "imread returned None: wrong path"
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
edges = cv2.Canny(gray, CANNY_LO, CANNY_HI)          # lines vote with EDGE pixels
print(f"edge pixels: {int(np.count_nonzero(edges))}")

# ---- 1. Standard Hough: infinite lines (rho, theta) --------------------------------------------
lines = cv2.HoughLines(edges, 1, np.pi / 180, LINE_VOTES)            # (N, 1, 2) sorted by votes, or None
if lines is None:
    print("HoughLines: none -> lower LINE_VOTES")
else:
    L = lines.reshape(-1, 2)          # reshape: works for every OpenCV version's output shape
    print(f"HoughLines: {len(L)} lines; strongest rho={L[0, 0]:.1f} px, theta={np.degrees(L[0, 1]):.1f} deg")
    print("   first 5 (rho, theta deg):", [(round(float(r), 1), round(float(np.degrees(t)), 1)) for r, t in L[:5]])
    # x cos(theta) + y sin(theta) = rho.  theta = 0 -> vertical line x = rho.  theta = 90 -> horizontal y = rho.

# ---- 2. Probabilistic Hough: finite segments ------------------------------------------------------
segs = cv2.HoughLinesP(edges, 1, np.pi / 180, SEG_VOTES, minLineLength=MIN_LEN, maxLineGap=MAX_GAP)
if segs is None:
    print("HoughLinesP: none")
else:
    S = segs.reshape(-1, 4); lens = np.hypot(S[:, 2] - S[:, 0], S[:, 3] - S[:, 1])
    print(f"HoughLinesP: {len(S)} segments; longest {lens.max():.1f} px: {S[np.argmax(lens)].tolist()} (x1, y1, x2, y2)")

# ---- 3. Circles: give it the (blurred) GREY image, not edges: it runs Canny itself (param1 = high threshold) --
blur = cv2.medianBlur(gray, 5)
circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, **CIRC)       # (1, N, 3) or None
if circles is None:
    print("HoughCircles: none -> lower param2")
else:
    C = circles.reshape(-1, 3)
    print(f"HoughCircles: {len(C)} circles; radii min {C[:, 2].min():.1f}, max {C[:, 2].max():.1f}, mean {C[:, 2].mean():.2f}")
    print("   first 3 (x, y, r):", np.round(C[:3], 1).tolist())
# param2 SMALLER -> more circles (also false ones). minDist: minimum distance between centres.

# ---- 4. Hand-made line accumulator (what HoughLines does inside) -------------------------------------
pts = np.array([[0, 2], [3, 2], [6, 2], [9, 2], [4, 7]])           # four points on y = 2 plus one stray
thetas = np.deg2rad(np.arange(0, 180, 1))
rmax = int(np.ceil(np.hypot(*pts.max(0)))) + 1
H = np.zeros((2 * rmax + 1, len(thetas)), int)
for x, y in pts:
    r = np.round(x * np.cos(thetas) + y * np.sin(thetas)).astype(int)   # each point votes along a sinusoid
    H[r + rmax, np.arange(len(thetas))] += 1
pk = np.unravel_index(np.argmax(H), H.shape)
print(f"hand accumulator: max {H.max()} votes at rho={pk[0] - rmax}, theta={np.degrees(thetas[pk[1]]):.0f} deg (line y = 2)")

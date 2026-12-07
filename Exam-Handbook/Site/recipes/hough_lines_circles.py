# RECIPE: Hough transform for lines and circles (OpenCV) + a hand-made line accumulator to see the voting
# Use when: "find lines", "rho/theta", "accumulator", "votes", "HoughLines", "HoughCircles", "number of circles".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
img = np.zeros((200, 300), np.uint8)              # synthetic test image; replace with cv2.imread(..., 0)
cv2.line(img, (50, 20), (50, 180), 255, 2)        # vertical line x = 50
cv2.line(img, (80, 150), (280, 150), 255, 2)      # horizontal line y = 150
cv2.circle(img, (200, 70), 30, 255, 2)            # circle centre (200, 70), radius 30
# img = cv2.imread("image.png", cv2.IMREAD_GRAYSCALE)
RHO_RES, THETA_RES, VOTES = 1, np.pi / 180, 100   # accumulator bin sizes (pixels, radians) + vote threshold
# =====================================================================================

edges = cv2.Canny(img, 50, 150)                   # Hough lines votes with EDGE pixels, not the raw image

# --- Standard Hough: infinite lines as (rho, theta) -----------------------------------
lines = cv2.HoughLines(edges, RHO_RES, THETA_RES, VOTES)     # shape (N, 1, 2) or None!
if lines is None:
    print("no lines: lower VOTES")
else:
    print(f"{len(lines)} lines (rho px, theta deg); OpenCV convention: x*cos(theta) + y*sin(theta) = rho")
    for rho, th in lines[:, 0]:
        print(f"  rho={rho:7.1f}  theta={np.degrees(th):6.1f}")
    # theta=0 -> vertical line x = rho.  theta=90 -> horizontal line y = rho (y grows DOWN in images).
    # Two nearly identical entries = the same line voted into neighbouring bins.

# --- Probabilistic Hough: finite segments (x1, y1, x2, y2) ----------------------------
segs = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=40, maxLineGap=5)
print("segments:", None if segs is None else segs[:, 0].tolist())

# --- Circles: works on the GRAY image (it runs its own Canny with param1 as the high threshold) --
blur = cv2.GaussianBlur(img, (5, 5), 1.5)
circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT, dp=1, minDist=40,
                           param1=100, param2=20, minRadius=10, maxRadius=60)
# param2 = accumulator threshold for centres: SMALLER -> more (also false) circles
print("circles (x, y, r):", None if circles is None else np.round(circles[0], 1).tolist())

# --- Hand-made accumulator for a few points (what the algorithm does inside) -----------
pts = np.array([[0, 2], [3, 2], [6, 2], [9, 2], [4, 7]])    # four points on y = 2 plus one stray
thetas = np.deg2rad(np.arange(0, 180, 1))
rho_max = int(np.ceil(np.hypot(*pts.max(0)))) + 1
H = np.zeros((2 * rho_max + 1, len(thetas)), int)           # rows: rho from -rho_max..rho_max, cols: theta
for x, y in pts:
    rhos = np.round(x * np.cos(thetas) + y * np.sin(thetas)).astype(int)   # each point votes on a sinusoid
    H[rhos + rho_max, np.arange(len(thetas))] += 1
peak = np.argwhere(H == H.max())                           # all bins sharing the top vote count
print(f"hand accumulator: max {H.max()} votes, rho = {sorted(set((peak[:, 0] - rho_max).tolist()))},"
      f" theta from {np.degrees(thetas[peak[:, 1]].min()):.0f} to {np.degrees(thetas[peak[:, 1]].max()):.0f} deg")
print("  -> the line theta = 90 deg, rho = 2, i.e. y = 2. Coarse rho bins (1 px) make neighbouring thetas tie:")
print("     finer bins = more precise but votes split; coarser bins = robust but less precise.")

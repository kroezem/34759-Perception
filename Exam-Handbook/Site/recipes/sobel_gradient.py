# RECIPE: gradients and edges on a real image: Sobel gx, gy (CV_64F!), magnitude, orientation, value at a
#         pixel, convertScaleAbs, Laplacian, Canny edge counts for several thresholds; then the gradient BY HAND.
# Use when: "apply Sobel with ksize", "gradient magnitude at (x, y)", "edge direction", "how many edge pixels with
#           Canny(low, high)", "mean gradient magnitude", "Laplacian", "apply this kernel to this 3x3 patch".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
# Exam gives a FILE -> set the path.  Exam gives CODE that builds the image -> paste it here and call it img.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
img = cv2.imread(f"{DATA}/tsukuba_left.png")
KSIZE = 3                          # Sobel aperture (1, 3, 5, 7)
PIX = (150, 100)                   # pixel (x, y) to report
CANNY = [(100, 200), (50, 150), (10, 30)]   # (low, high) threshold pairs to try
BLUR_FIRST = False                 # some questions say "blur with a 5x5 Gaussian first"
# =====================================================================================

assert img is not None, "imread returned None: wrong path"
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
if BLUR_FIRST:
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

# ---- 1. Sobel on the whole image. CV_64F keeps NEGATIVE gradients (uint8 would clip them to 0!) --------
gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=KSIZE)       # d/dx: responds to VERTICAL edges
gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=KSIZE)       # d/dy: responds to HORIZONTAL edges
mag = np.hypot(gx, gy)                                    # sqrt(gx^2 + gy^2)
ang = np.degrees(np.arctan2(gy, gx))                      # -180..180, direction of steepest INCREASE (y points DOWN)
x, y = PIX
print(f"at (x={x}, y={y}) [index row y, col x]: gx={gx[y, x]:.1f}, gy={gy[y, x]:.1f}, |g|={mag[y, x]:.2f}, angle={ang[y, x]:.1f} deg")
print(f"whole image: mean |g| = {mag.mean():.3f}, max |g| = {mag.max():.1f}; pixels with |g| > 100: {int(np.sum(mag > 100))}")
mag2, ang2 = cv2.cartToPolar(gx, gy, angleInDegrees=True)  # same magnitude; angle in 0..360
abs8 = cv2.convertScaleAbs(gx)                              # |gx| clipped to uint8 (for display / "absolute Sobel" questions)
print(f"cartToPolar angle at pixel: {ang2[y, x]:.1f} deg (0..360 convention); convertScaleAbs(gx) there = {abs8[y, x]}")
lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=KSIZE)
print(f"Laplacian at pixel = {lap[y, x]:.1f}; mean |Laplacian| = {np.abs(lap).mean():.3f}")

# ---- 2. Canny: count edge pixels (output is 0 / 255) ---------------------------------------------------
for lo, hi in CANNY:
    e = cv2.Canny(gray, lo, hi)                           # uint8 input; does its own Sobel + NMS + hysteresis
    print(f"Canny({lo}, {hi}): {int(np.count_nonzero(e))} edge pixels")
# Lower thresholds -> more edge pixels. high: starts an edge; low: an edge may continue down to it (hysteresis).

# ---- 3. BY HAND on a small patch (exam gives numbers) ---------------------------------------------------
patch = np.array([[10, 10, 80], [10, 10, 80], [10, 10, 80]], float)   # 3x3 around the pixel; replace
Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)           # slide Sobel kernels (x right, y DOWN)
Ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float)
gxh, gyh = np.sum(Kx * patch), np.sum(Ky * patch)                     # element-wise multiply and sum
print(f"by hand: gx={gxh}, gy={gyh}, |g|={np.hypot(gxh, gyh):.2f}, angle={np.degrees(np.arctan2(gyh, gxh)):.1f} deg")
# The same patch from the real image: gray[y-1:y+2, x-1:x+2]  -> np.sum(Kx * that) equals gx[y, x] for KSIZE = 3.
real = gray[y - 1:y + 2, x - 1:x + 2].astype(float)
print("check on the real image:", np.sum(Kx * real), "==", gx[y, x])

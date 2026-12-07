# RECIPE: image gradient by hand and with OpenCV: Sobel gx, gy, magnitude, orientation; Canny edge count
# Use when: "gradient at pixel", "Sobel", "edge strength / direction", "apply this kernel", "Canny thresholds".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
# A small image (rows = y going DOWN, columns = x going RIGHT). Replace with the exam's numbers
# or load an image: img = cv2.imread("file.png", cv2.IMREAD_GRAYSCALE)
img = np.array([[10, 10, 10, 80, 80],
                [10, 10, 10, 80, 80],
                [10, 10, 10, 80, 80],
                [10, 10, 10, 80, 80],
                [10, 10, 10, 80, 80]], dtype=float)
PIXEL = (2, 2)          # (row y, column x) where you want the gradient
CANNY_LOW, CANNY_HIGH = 50, 150
# =====================================================================================

# Sobel kernels exactly as on the lecture slide 10 (x grows to the right, y grows DOWN)
Kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
Ky = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], float)

y, x = PIXEL
patch = img[y - 1:y + 2, x - 1:x + 2]               # the 3x3 neighbourhood around the pixel
gx = float(np.sum(Kx * patch))                      # element-wise multiply and sum (correlation)
gy = float(np.sum(Ky * patch))
mag = np.hypot(gx, gy)                              # g = sqrt(gx^2 + gy^2)
theta = np.degrees(np.arctan2(gy, gx))              # Θ = atan2(gy, gx): direction of steepest INCREASE
print("3x3 patch:\n", patch)
print(f"by hand: gx={gx}, gy={gy}, magnitude={mag:.3f}, orientation={theta:.1f} deg")
print("  the gradient points ACROSS the edge (dark -> bright). The edge line itself runs perpendicular to it.")

# Same with OpenCV (ksize=3 uses the same kernels). CV_64F keeps negative values!
gx_cv = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
gy_cv = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
print("OpenCV at the pixel:", gx_cv[y, x], gy_cv[y, x])
mag_img, ang_img = cv2.cartToPolar(gx_cv, gy_cv, angleInDegrees=True)   # whole-image magnitude/angle

# Simple 1D central difference [-1, 0, 1] (slide 8) along the middle row:
row = img[y]
print("1D derivative f(x+1)-f(x-1) along row:", np.convolve(row, [1, 0, -1], mode="valid"))

# Canny needs an 8-bit image. Count edge pixels to compare threshold settings.
img8 = np.clip(img, 0, 255).astype(np.uint8)
big = cv2.resize(img8, (100, 100), interpolation=cv2.INTER_NEAREST)
noise = np.random.default_rng(0).normal(0, 12, big.shape)          # add sensor noise to see the effect
big = np.clip(big + noise, 0, 255).astype(np.uint8)
big = cv2.GaussianBlur(big, (5, 5), 1.0)                            # step 1 of Canny: smoothing
for lo, hi in [(CANNY_LOW, CANNY_HIGH), (10, 30), (200, 400)]:
    edges = cv2.Canny(big, lo, hi)                  # edges: 255 where edge, 0 elsewhere
    print(f"Canny({lo},{hi}): {int(np.count_nonzero(edges))} edge pixels")
# Lower thresholds -> MORE edge pixels (noise becomes edges). Higher -> fewer (weak edges vanish).

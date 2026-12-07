# RECIPE: Harris corner detector by hand (structure tensor M, eigenvalues, R) and with OpenCV
# Use when: "is this a corner / edge / flat", "Harris response", "eigenvalues of M", "cornerHarris",
#           "goodFeaturesToTrack / Shi-Tomasi", "count corners".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
K = 0.04                  # Harris k (typically 0.04-0.06)
# Gradients Ix, Iy inside a small window (e.g. 3x3). Replace with the exam's numbers.
cases = {
    "flat":   (np.zeros((3, 3)),                    np.zeros((3, 3))),
    "edge":   (np.full((3, 3), 10.0),               np.zeros((3, 3))),          # only x-gradient
    "corner": (np.array([[10, 10, 0], [10, 10, 0], [0, 0, 0]], float),
               np.array([[0, 0, 0], [0, 10, 10], [0, 10, 10]], float)),        # x- AND y-gradients
}
# =====================================================================================

for name, (Ix, Iy) in cases.items():
    # Structure tensor (second-moment matrix), summed over the window (w = 1 everywhere here):
    M = np.array([[np.sum(Ix * Ix), np.sum(Ix * Iy)],
                  [np.sum(Ix * Iy), np.sum(Iy * Iy)]])
    lam = np.linalg.eigvalsh(M)                      # λ1 <= λ2
    R = np.linalg.det(M) - K * np.trace(M) ** 2      # Harris: R = det(M) - k trace(M)^2 = λ1λ2 - k(λ1+λ2)^2
    kind = "corner (R >> 0)" if R > 1e-9 else ("edge (R < 0)" if R < -1e-9 else "flat (R ≈ 0)")
    print(f"{name:6s}: M={M.tolist()}  eigenvalues={lam}  R={R:.1f}  -> {kind}")
    print(f"        Shi-Tomasi score = min eigenvalue = {lam[0]:.1f}")

# --- OpenCV on an image (as in the Week 2 exercise) ------------------------------------
img = np.zeros((120, 120), np.uint8)
cv2.rectangle(img, (30, 30), (90, 90), 255, -1)     # a white square has 4 corners
gray = np.float32(img)
dst = cv2.cornerHarris(gray, blockSize=2, ksize=3, k=K)   # blockSize: window, ksize: Sobel aperture
mask = dst > 0.01 * dst.max()                         # the exercise's threshold: 1% of the max response
n_blobs, _ = cv2.connectedComponents(mask.astype(np.uint8))
print("Harris corner blobs found:", n_blobs - 1)       # -1: label 0 is the background
pts = cv2.goodFeaturesToTrack(img, maxCorners=50, qualityLevel=0.01, minDistance=10)
print("Shi-Tomasi corners (x, y):", pts.reshape(-1, 2).tolist())

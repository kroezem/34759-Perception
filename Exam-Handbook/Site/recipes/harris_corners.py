# RECIPE: Harris / Shi-Tomasi on a real image (cornerHarris, every common "count" question, corner
#         locations, Shi-Tomasi), then Harris BY HAND from gradients (structure tensor M, eigenvalues, R).
# Use when: "apply cv2.cornerHarris with blockSize, ksize, k", "how many values are above T", "above 1% of the max",
#           "how many corners", "goodFeaturesToTrack", "is this a corner / edge / flat", "eigenvalues of M".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
# Exam gives a FILE -> set the path.  Exam gives CODE that builds the image -> paste it here and call it img.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
img = cv2.imread(f"{DATA}/tsukuba_left.png")
BLOCK, KSIZE, K = 2, 3, 0.04       # cornerHarris(blockSize = window, ksize = Sobel aperture, k)
ABS_T = 0.01                       # "how many values are ABOVE 0.01" (an absolute threshold on the response)
REL_T = 0.01                       # "above 1% of the maximum" (the OpenCV tutorial threshold)
# =====================================================================================

assert img is not None, "imread returned None: wrong path"
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
# NOTE: cv2.imread(path, cv2.IMREAD_GRAYSCALE) can give slightly different grey values than cvtColor -> slightly
#       different counts. Use exactly what the question says.

# ---- 1. Harris response for every pixel ------------------------------------------------------
dst = cv2.cornerHarris(np.float32(gray), blockSize=BLOCK, ksize=KSIZE, k=K)   # float32 input; same size as image
print(f"image {gray.shape}; response min {dst.min():.4g}, max {dst.max():.4g}")
print(f"values > {ABS_T} (absolute):          {int(np.sum(dst > ABS_T))}")
print(f"values > {REL_T} * max (relative):    {int(np.sum(dst > REL_T * dst.max()))}")
print(f"negative values (edge pixels):        {int(np.sum(dst < 0))}")
# On uint8 input the response scale depends on the image; read the question: absolute or relative threshold?

# ---- 2. Corners as objects: blobs of above-threshold pixels, and their centres ------------------
mask = (dst > REL_T * dst.max()).astype(np.uint8)
n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
print(f"corner blobs (8-connected regions above threshold): {n - 1}")   # label 0 = background
print("first 5 corner centres (x, y):", np.round(cents[1:6], 1).tolist())
ys, xs = np.unravel_index(np.argmax(dst), dst.shape)
print(f"strongest corner at (x, y) = ({xs}, {ys})   <- argmax gives (row, col): swap to (x, y)!")

# ---- 3. Shi-Tomasi: score = min eigenvalue; returns the corner list directly -----------------------
pts = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
print(f"goodFeaturesToTrack: {len(pts)} corners, shape {pts.shape} (N, 1, 2) as (x, y); first: {pts[0, 0]}")
pts_h = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10, useHarrisDetector=True, k=K)
print(f"goodFeaturesToTrack with Harris score: {len(pts_h)} corners")

# ---- 4. Harris BY HAND: structure tensor M from gradients in a window ------------------------------
# Same as OpenCV inside: M = sum over window of [[Ix^2, IxIy], [IxIy, Iy^2]],  R = det M - k (trace M)^2
cases = {                                  # (Ix, Iy) in a 3x3 window. Replace with the exam's numbers.
    "flat":   (np.zeros((3, 3)), np.zeros((3, 3))),
    "edge":   (np.full((3, 3), 10.0), np.zeros((3, 3))),
    "corner": (np.array([[10, 10, 0], [10, 10, 0], [0, 0, 0]], float), np.array([[0, 0, 0], [0, 10, 10], [0, 10, 10]], float)),
}
for name, (Ix, Iy) in cases.items():
    M = np.array([[np.sum(Ix * Ix), np.sum(Ix * Iy)], [np.sum(Ix * Iy), np.sum(Iy * Iy)]])
    lam = np.linalg.eigvalsh(M)
    R = np.linalg.det(M) - K * np.trace(M) ** 2          # = λ1 λ2 - k (λ1 + λ2)^2
    kind = "corner (R >> 0)" if R > 1e-9 else ("edge (R < 0)" if R < -1e-9 else "flat (R ≈ 0)")
    print(f"by hand {name:6s}: M={M.tolist()} eigenvalues={lam} R={R:.1f} -> {kind}; Shi-Tomasi score={lam[0]:.1f}")

# ---- 5. By hand at ONE pixel of the real image (what cornerHarris computes there, Sobel gradients) ---
Y, X = 100, 150                                           # pixel (row y, col x)
gx = cv2.Sobel(np.float32(gray), cv2.CV_32F, 1, 0, ksize=KSIZE); gy = cv2.Sobel(np.float32(gray), cv2.CV_32F, 0, 1, ksize=KSIZE)
win = (slice(Y - 1, Y + 2), slice(X - 1, X + 2))
M = np.array([[np.sum(gx[win] ** 2), np.sum(gx[win] * gy[win])], [np.sum(gx[win] * gy[win]), np.sum(gy[win] ** 2)]])
print(f"pixel (x={X}, y={Y}): eigenvalues of M (3x3 box window) {np.linalg.eigvalsh(M)}, R = {np.linalg.det(M) - K * np.trace(M) ** 2:.4g}")
# (OpenCV also scales the Sobel output internally, so its R differs by a constant factor; the SIGN and ranking agree.)

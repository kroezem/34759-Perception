# RECIPE: optical flow. Lucas-Kanade BY HAND for one window, then sparse LK and dense Farneback in OpenCV
# Use when: "Ix, Iy, It given, find (u, v)", "Lucas-Kanade", "calcOpticalFlowPyrLK", "Farneback",
#           "how many points moved more than d pixels", "mean flow".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT (by hand) =========================================================
# Gradients in a window, one entry per pixel. Replace with the exam's numbers.
Ix = np.array([1.0, 2.0, 0.0, 1.0, 3.0])
Iy = np.array([0.0, 1.0, 2.0, 1.0, 1.0])
It = np.array([-1.0, -2.5, -1.0, -1.5, -3.5])
# =====================================================================================

A = np.c_[Ix, Iy]                                   # one row [Ix Iy] per pixel
b = -It                                             # Ix u + Iy v = -It
ATA = A.T @ A                                       # = [[ΣIx², ΣIxIy], [ΣIxIy, ΣIy²]]  (Harris' M!)
uv = np.linalg.solve(ATA, A.T @ b)                  # least squares (normal equations)
print("AᵀA =\n", ATA, "\neigenvalues:", np.linalg.eigvalsh(ATA), "(one ~0 -> edge -> aperture problem)")
print("flow (u, v) =", uv)

# ============ INPUT (images) ==========================================================
rng = np.random.default_rng(3)
f1 = cv2.GaussianBlur((rng.random((200, 200)) * 255).astype(np.uint8), (7, 7), 2)
SHIFT = (4, -2)                                     # true motion: 4 px right, 2 px UP (y grows down)
f2 = cv2.warpAffine(f1, np.float32([[1, 0, SHIFT[0]], [0, 1, SHIFT[1]]]), (200, 200))
# f1 = cv2.imread("OF1.jpg", 0); f2 = cv2.imread("OF2.jpg", 0)
# =====================================================================================

# Sparse: corners in frame 1 -> track them into frame 2 (as in the Week 2 / Week 9 exercises)
p0 = cv2.goodFeaturesToTrack(f1, maxCorners=100, qualityLevel=0.01, minDistance=7)
p1, status, err = cv2.calcOpticalFlowPyrLK(f1, f2, p0, None, winSize=(21, 21), maxLevel=3)
ok = status.ravel() == 1                            # 0 = point lost: DROP it
d = (p1 - p0).reshape(-1, 2)[ok]                    # displacement = NEW - OLD, per point (dx, dy)
print(f"sparse LK: {ok.sum()}/{len(ok)} tracked, median flow {np.median(d, 0)}")
print("points moving more than 3 px:", int(np.sum(np.linalg.norm(d, axis=1) > 3)))

# Dense: one (dx, dy) per pixel. Arguments: pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
inner = (slice(20, -20), slice(20, -20))            # ignore borders (warp fills them with black)
print("dense Farneback: flow shape", flow.shape, " mean (dx, dy) inside:", flow[inner].reshape(-1, 2).mean(0),
      " mean magnitude:", mag[inner].mean().round(3))

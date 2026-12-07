# RECIPE: optical flow on two real frames: Shi-Tomasi corners -> pyramidal Lucas-Kanade -> keep tracked
#         points -> displacement per point (max / mean / median, in x and y) -> dense Farneback; then LK BY HAND.
# Use when: "goodFeaturesToTrack then calcOpticalFlowPyrLK", "maximum movement in x", "how many points moved more
#           than d px", "mean flow", "Farneback", "Ix, Iy, It given, find (u, v)".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=3)

# ============ INPUT ===================================================================
# Exam gives FILES -> set the paths.  Exam gives CODE that builds the frames -> paste it here, call them frame1, frame2.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
frame1 = cv2.imread(f"{DATA}/tsukuba_left.png")       # first frame
frame2 = cv2.imread(f"{DATA}/tsukuba_right.png")      # second frame (here: camera moved sideways)
MAX_CORNERS, QUALITY, MIN_DIST = 100, 0.3, 7         # goodFeaturesToTrack parameters (the OpenCV tutorial values)
WIN, LEVELS = (15, 15), 2                            # calcOpticalFlowPyrLK winSize and maxLevel (OpenCV tutorial values)
MOVE_T = 10.0                                        # "how many points moved more than MOVE_T px"
# =====================================================================================

assert frame1 is not None and frame2 is not None, "imread returned None: wrong path"
g1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY) if frame1.ndim == 3 else frame1
g2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY) if frame2.ndim == 3 else frame2

# ---- 1. Points to track (Shi-Tomasi corners in frame 1) ----------------------------------------
p0 = cv2.goodFeaturesToTrack(g1, maxCorners=MAX_CORNERS, qualityLevel=QUALITY, minDistance=MIN_DIST)  # (N, 1, 2) float32 (x, y)
print(f"corners to track: {len(p0)}")

# ---- 2. Track them into frame 2 ------------------------------------------------------------------
p1, st, err = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None, winSize=WIN, maxLevel=LEVELS,
                                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
ok = st.ravel() == 1                                  # status 0 = lost: DROP these points
old, new = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
d = new - old                                         # displacement (dx, dy) per point = NEW - OLD
mag = np.linalg.norm(d, axis=1)
print(f"tracked {ok.sum()} of {len(ok)}")
print(f"dx: max {d[:, 0].max():.2f}, min {d[:, 0].min():.2f}, max |dx| {np.abs(d[:, 0]).max():.2f}, mean {d[:, 0].mean():.2f}")
print(f"dy: max {d[:, 1].max():.2f}, min {d[:, 1].min():.2f}, max |dy| {np.abs(d[:, 1]).max():.2f}, mean {d[:, 1].mean():.2f}")
print(f"magnitude: max {mag.max():.2f}, mean {mag.mean():.2f}, median {np.median(mag):.2f}; moved > {MOVE_T} px: {int(np.sum(mag > MOVE_T))}")
i = int(np.argmax(mag)); print(f"largest motion: from {old[i].round(1)} to {new[i].round(1)}")
# Image axes: +x = right, +y = DOWN. dx < 0 means the point moved LEFT.

# ---- 3. Dense flow: one (dx, dy) per pixel ---------------------------------------------------------
flow = cv2.calcOpticalFlowFarneback(g1, g2, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3,
                                    poly_n=5, poly_sigma=1.2, flags=0)    # shape (H, W, 2): [..., 0]=dx, [..., 1]=dy
fm, fa = cv2.cartToPolar(flow[..., 0], flow[..., 1], angleInDegrees=True)
print(f"Farneback: mean (dx, dy) = {flow.reshape(-1, 2).mean(0)}, mean magnitude {fm.mean():.3f}, max {fm.max():.2f}")
Y, X = 100, 150
print(f"Farneback flow at pixel (x={X}, y={Y}) = {flow[Y, X]}   <- index [row y, col x]")

# ---- 4. Lucas-Kanade BY HAND for one window (Ix u + Iy v = -It for every pixel, least squares) -------
Ix = np.array([1.0, 2.0, 0.0, 1.0, 3.0])            # replace with the exam's numbers
Iy = np.array([0.0, 1.0, 2.0, 1.0, 1.0])
It = np.array([-1.0, -2.5, -1.0, -1.5, -3.5])
A, b = np.c_[Ix, Iy], -It
ATA = A.T @ A                                       # [[ΣIx², ΣIxIy], [ΣIxIy, ΣIy²]] = Harris' structure tensor
print("by hand: AᵀA =", ATA.tolist(), " eigenvalues", np.linalg.eigvalsh(ATA), "(one ≈ 0 -> aperture problem)")
print("by hand: flow (u, v) =", np.linalg.solve(ATA, A.T @ b))

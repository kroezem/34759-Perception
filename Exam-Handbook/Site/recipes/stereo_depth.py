# RECIPE: stereo on a real rectified pair: StereoBM / StereoSGBM disparity map -> /16 -> valid pixels ->
#         disparity at a pixel, statistics -> depth map Z = f B / d -> 3D point; then the formulas by hand.
# Use when: "compute the disparity map of left.png / right.png", "numDisparities / blockSize", "disparity at (x, y)",
#           "mean / max disparity", "depth of a pixel", "f, B, d -> Z", "depth error", "reprojectImageTo3D".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
# Exam gives FILES -> set the paths.  Exam gives CODE that builds the images -> paste it here, call them left, right.
DATA = "/Users/makro/Projects/DTU/Perception/Exam-Handbook/Weekly-Projects/Week-03/data"
left = cv2.imread(f"{DATA}/tsukuba_left.png", cv2.IMREAD_GRAYSCALE)    # must be RECTIFIED + GRAYSCALE uint8
right = cv2.imread(f"{DATA}/tsukuba_right.png", cv2.IMREAD_GRAYSCALE)
NUM_DISP, BLOCK = 16 * 4, 15     # numDisparities: multiple of 16.  blockSize: odd (BM: 5..255)
f = 615.0                        # focal length in PIXELS (given in the question)
B = 0.10                         # baseline in METRES (given in the question)
cx, cy = 192.0, 144.0            # principal point (pixels); image centre if not given
PIX = (150, 100)                 # pixel (x, y) to report
# =====================================================================================

assert left is not None and right is not None, "imread returned None: wrong path"
assert left.shape == right.shape and left.dtype == np.uint8 and left.ndim == 2, "need two same-size GRAYSCALE uint8 images"

# ---- 1. Disparity maps ------------------------------------------------------------------------
bm = cv2.StereoBM_create(numDisparities=NUM_DISP, blockSize=BLOCK)
disp_bm = bm.compute(left, right).astype(np.float32) / 16.0          # int16 fixed point -> divide by 16 for PIXELS
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=NUM_DISP, blockSize=5,
                             P1=8 * 5 ** 2, P2=32 * 5 ** 2)             # P1 < P2: smoothness penalties (small / big jumps)
disp_sgbm = sgbm.compute(left, right).astype(np.float32) / 16.0

for name, disp in (("StereoBM", disp_bm), ("StereoSGBM", disp_sgbm)):
    valid = disp > 0                                                  # invalid pixels come out as minDisparity - 1 (= -1)
    x, y = PIX
    print(f"{name}: valid {valid.mean():.1%} of pixels; disparity min {disp[valid].min():.2f}, max {disp[valid].max():.2f}, "
          f"mean {disp[valid].mean():.2f}, median {np.median(disp[valid]):.2f}; at (x={x}, y={y}): {disp[y, x]:.2f}")
    print(f"   raw (not /16) max = {disp.max() * 16:.0f}   <- if your numbers are 16x too big you forgot the /16")

# ---- 2. Depth map and a 3D point --------------------------------------------------------------
disp = disp_sgbm
valid = disp > 0
Z = np.zeros_like(disp); Z[valid] = f * B / disp[valid]              # Z = f B / d  (metres)
x, y = PIX
print(f"depth at (x={x}, y={y}): Z = f*B/d = {f}*{B}/{disp[y, x]:.2f} = {Z[y, x]:.3f} m;  median depth {np.median(Z[valid]):.3f} m")
X3, Y3 = (x - cx) * Z[y, x] / f, (y - cy) * Z[y, x] / f
print(f"3D point of that pixel (camera frame): ({X3:.3f}, {Y3:.3f}, {Z[y, x]:.3f}) m")
Q = np.float32([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, f], [0, 0, 1 / B, 0]])   # ideal Q (or from cv2.stereoRectify)
P3 = cv2.reprojectImageTo3D(disp, Q)                                 # (H, W, 3): X, Y, Z for every pixel
print("reprojectImageTo3D at that pixel:", P3[y, x])

# ---- 3. The formulas by hand ----------------------------------------------------------------------
xL, xR = 412.0, 394.0                         # same point in LEFT and RIGHT image (x coordinates)
d = xL - xR                                   # disparity = xL - xR > 0
print(f"by hand: d = {d}, Z = f B / d = {f * B / d:.4f} m;  disparity at Z = 2 m: {f * B / 2:.2f} px")
for Zt in (1.0, 5.0, 20.0):                   # depth error from a 1-px disparity error grows with Z^2
    print(f"   Z = {Zt:5.1f} m: d = {f * B / Zt:6.2f} px, 1-px error -> ΔZ ≈ Z²/(fB) = {Zt ** 2 / (f * B):.3f} m")

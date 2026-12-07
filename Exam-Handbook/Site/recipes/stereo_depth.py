# RECIPE: depth from disparity (rectified stereo), depth error, 3D point from a pixel, and OpenCV StereoBM/SGBM
# Use when: "focal length f, baseline B, disparity d -> depth Z", "what disparity at depth Z", "depth resolution",
#           "3D coordinates of pixel (u, v)", "compute a disparity map", "numDisparities / blockSize".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
f = 720.0        # focal length in PIXELS (fx)
B = 0.12         # baseline in metres (distance between the two camera centres)
xL, xR = 412.0, 394.0          # x-coordinate (pixels) of the same point in the LEFT and RIGHT rectified image
cx, cy = 320.0, 240.0          # principal point (pixels) of the rectified left camera
v = 300.0                      # row of the point in the left image
# =====================================================================================

d = xL - xR                    # disparity (pixels). Positive for points in front with this convention.
Z = f * B / d                  # depth: Z = f B / (xL - xR)
X = (xL - cx) * Z / f          # back-project the left pixel: X = (u - cx) Z / f
Y = (v - cy) * Z / f
print(f"disparity d = {d} px -> depth Z = f*B/d = {Z:.4f} m;  3D point (X, Y, Z) = ({X:.3f}, {Y:.3f}, {Z:.3f}) m")
print(f"disparity of a point at Z = 2 m: d = f*B/Z = {f * B / 2.0:.2f} px")
# Depth error from a disparity error Δd: |ΔZ| ≈ Z^2 / (f B) * |Δd|   (grows with Z SQUARED)
for Zt in (1.0, 5.0, 20.0):
    print(f"  at Z = {Zt:5.1f} m: d = {f * B / Zt:6.2f} px, a 1-px disparity error -> ΔZ ≈ {Zt ** 2 / (f * B):.3f} m")

# --- OpenCV block matching on a synthetic rectified pair -------------------------------------
rng = np.random.default_rng(0)
left = (rng.random((200, 300)) * 255).astype(np.uint8)          # random texture (easy to match)
right = np.roll(left, -16, axis=1)                                # background: everything shifted 16 px left
left[60:140, 100:180] = (rng.random((80, 80)) * 255).astype(np.uint8)
right[60:140, 100 - 40:180 - 40] = left[60:140, 100:180]          # a near square: disparity 40 px
# left = cv2.imread("left.png", 0); right = cv2.imread("right.png", 0)   # must be RECTIFIED and grayscale

stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)    # numDisparities: multiple of 16; blockSize: odd
raw = stereo.compute(left, right)                                # int16, fixed point: real disparity * 16
disp = raw.astype(np.float32) / 16.0                             # -> pixels. Invalid pixels are <= minDisparity-1
print("StereoBM disparity (background, square):", np.median(disp[20:50, 200:280]), np.median(disp[80:120, 120:160]))
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=64, blockSize=7, P1=8 * 7 ** 2, P2=32 * 7 ** 2)
disp2 = sgbm.compute(left, right).astype(np.float32) / 16.0      # SGBM: semi-global, smoothness penalties P1 < P2
print("StereoSGBM disparity (background, square):", np.median(disp2[20:50, 200:280]), np.median(disp2[80:120, 120:160]))

valid = disp > 0
depth = np.zeros_like(disp); depth[valid] = f * B / disp[valid]   # depth map in metres
print("depth of the square:", np.median(depth[80:120, 120:160]).round(3), "m  (f*B/40 =", f * B / 40, ")")

# Full 3D with a Q matrix (from cv2.stereoRectify, or built by hand for the ideal case):
Q = np.float32([[1, 0, 0, -cx], [0, 1, 0, -cy], [0, 0, 0, f], [0, 0, 1 / B, 0]])
pts = cv2.reprojectImageTo3D(disp, Q)                             # (H, W, 3) array of X, Y, Z
print("reprojectImageTo3D at a square pixel:", pts[100, 140])

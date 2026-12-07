# RECIPE: camera calibration with a chessboard (Zhang), radial distortion by hand, undistortion
# Use when: "calibrateCamera", "reprojection error", "distortion coefficients k1 k2", "undistort a point",
#           "how many views", "objp grid".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT (synthetic views from a known camera; real use: findChessboardCorners on images) ==========
K_true = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
dist_true = np.array([-0.25, 0.08, 0, 0, 0])                 # k1, k2, p1, p2, k3 (OpenCV order). k1<0: barrel
NV, NH, SQUARE = 6, 7, 0.03                                 # inner corners (6 x 7, as in the Week 4 exercise), 3 cm squares
img_size = (640, 480)                                       # (width, height)
# =====================================================================================

objp = np.zeros((NV * NH, 3), np.float32)
objp[:, :2] = np.mgrid[0:NV, 0:NH].T.reshape(-1, 2) * SQUARE    # Z = 0: the pattern is a plane
rng = np.random.default_rng(0)
objpoints, imgpoints = [], []
for i in range(12):                                         # 12 views with DIFFERENT orientations
    rvec = rng.uniform(-0.5, 0.5, 3); tvec = np.array([-0.08, -0.1, 0.45]) + rng.uniform(-0.05, 0.05, 3)
    pts, _ = cv2.projectPoints(objp, rvec, tvec, K_true, dist_true)
    objpoints.append(objp); imgpoints.append((pts + rng.normal(0, 0.2, pts.shape)).astype(np.float32))
# Real images:
#   ret, corners = cv2.findChessboardCorners(gray, (NV, NH), None)
#   if ret: objpoints.append(objp); imgpoints.append(corners)

rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_size, None, None,
                                                 flags=cv2.CALIB_FIX_K3)   # k3 fixed at 0: fewer unknowns, more stable
print(f"RMS reprojection error: {rms:.3f} px  (good calibrations: well below 1 px)")
print("K =\n", K, "\ndistortion (k1, k2, p1, p2, k3) =", dist.ravel())

# Radial distortion by hand (slide 21): x_d = x (1 + k1 r^2 + k2 r^4) in NORMALISED coordinates
k1, k2 = dist.ravel()[:2]
xn = np.array([0.4, 0.3]); r2 = xn @ xn
xd = xn * (1 + k1 * r2 + k2 * r2 ** 2)
print(f"normalised point {xn} (r = {np.sqrt(r2):.2f}) -> distorted {xd}  (k1 < 0 pulls it INWARD: barrel)")
u_d = K[0, 0] * xd[0] + K[0, 2]; v_d = K[1, 1] * xd[1] + K[1, 2]
und = cv2.undistortPoints(np.array([[[u_d, v_d]]]), K, dist, P=K)   # back to the ideal pixel
print("distorted pixel", (round(float(u_d), 2), round(float(v_d), 2)), "-> undistorted", und.ravel().round(2),
      " ideal:", (round(float(K[0, 0] * xn[0] + K[0, 2]), 2), round(float(K[1, 1] * xn[1] + K[1, 2]), 2)))
# Whole image: dst = cv2.undistort(img, K, dist); newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 1, (w, h))

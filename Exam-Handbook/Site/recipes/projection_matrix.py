# RECIPE: camera projection. Build K and P = K [R | t], project 3D points to pixels, get the camera centre,
#         decompose P back into K, R, t
# Use when: "pixel coordinates of world point X", "camera matrix", "intrinsics / extrinsics", "how many DoF",
#           "where is the camera", "decompose P".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
fx, fy, cx, cy, skew = 800.0, 800.0, 320.0, 240.0, 0.0      # intrinsics (pixels)
rvec = np.array([0.0, np.deg2rad(10), 0.0])                 # camera rotation (axis-angle), world -> camera
t = np.array([0.1, -0.2, 2.0])                              # translation, world -> camera: x_cam = R X + t
Xw = np.array([[0.0, 0.0, 0.0], [0.5, 0.2, 1.0], [-0.3, 0.4, 3.0]])   # world points, one per row
# =====================================================================================

K = np.array([[fx, skew, cx], [0, fy, cy], [0, 0, 1]])      # calibration (intrinsic) matrix: 5 DoF
R = cv2.Rodrigues(rvec)[0]
P = K @ np.c_[R, t]                                          # 3x4 projection matrix: 11 DoF (12 entries, up to scale)
print("K =\n", K, "\nP = K[R|t] =\n", P)

Xh = np.c_[Xw, np.ones(len(Xw))]                             # homogeneous world points [X Y Z 1]
x = (P @ Xh.T).T                                             # [λu, λv, λ]
uv = x[:, :2] / x[:, 2:]                                     # divide by λ (= depth in camera frame)
print("pixels (u, v):\n", uv)
print("depth λ of each point (Z in camera frame):", x[:, 2])
uv_cv, _ = cv2.projectPoints(Xw, rvec, t, K, None)          # same with OpenCV (also handles distortion)
print("cv2.projectPoints:\n", uv_cv.reshape(-1, 2))

# By hand, step by step, for the second point:
Xc = R @ Xw[1] + t                                           # 1) world -> camera (extrinsics)
xn = Xc[:2] / Xc[2]                                          # 2) perspective division -> normalised coords
u = fx * xn[0] + skew * xn[1] + cx; v = fy * xn[1] + cy      # 3) apply intrinsics -> pixels
print("by hand:", Xc, "->", xn, "->", (round(float(u), 4), round(float(v), 4)))

C = -R.T @ t                                                 # camera centre in world coordinates
print("camera centre C = -R^T t =", C, "| check: P @ [C,1] =", P @ np.r_[C, 1])   # = 0: the centre has no image
Kd, Rd, Ch, *_ = cv2.decomposeProjectionMatrix(P)            # RQ decomposition of P
print("decomposed K (normalised):\n", Kd / Kd[2, 2], "\ncentre from decomposition:", (Ch[:3] / Ch[3]).ravel())

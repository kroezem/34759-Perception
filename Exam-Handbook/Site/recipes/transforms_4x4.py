# RECIPE: everything you can do with a 4x4 rigid transform (build, apply, invert, compose, read off angles)
import numpy as np
np.set_printoptions(suppress=True, precision=4)   # print 0.0001 instead of 1.000e-04
import cv2

# ============ INPUT ===================================================================
R = cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(30)]))[0]   # 3x3 rotation (here 30° about z)
t = np.array([1.0, 2.0, 0.5])                                # translation, 3-vector
p = np.array([0.2, -0.4, 3.0])                               # a point in the SOURCE frame
# =====================================================================================

T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t                   # T = [[R, t], [0 0 0 1]]
q = R @ p + t                                                # apply: same as (T @ [p, 1])[:3]
q_h = (T @ np.append(p, 1))[:3]

T_inv = np.eye(4); T_inv[:3, :3] = R.T; T_inv[:3, 3] = -R.T @ t   # inverse WITHOUT np.linalg.inv
assert np.allclose(T_inv, np.linalg.inv(T))

T2 = np.eye(4); T2[:3, 3] = [0, 0, -1]                       # a second transform (frame B -> frame C)
T_total = T2 @ T                                             # first T, then T2 (right-to-left!)

angle = np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))   # total rotation angle
rvec = cv2.Rodrigues(R)[0].ravel()                           # axis * angle (radians)

print("q =", q, " same via 4x4:", q_h)
print("T_inv =\n", np.round(T_inv, 4))
print("T2 @ T =\n", np.round(T_total, 4))
print("rotation angle =", round(float(angle), 3), "deg; axis-angle rvec =", np.round(rvec, 4))
print("det(R) =", round(float(np.linalg.det(R)), 6), "  R.T @ R = I ?", np.allclose(R.T @ R, np.eye(3)))
# Camera centre from a world->camera pose (x_cam = R X + t):  C = -R.T @ t   (see the VO / PnP page)

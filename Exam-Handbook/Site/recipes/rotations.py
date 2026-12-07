# RECIPE: convert between rotation representations: matrix, axis-angle (rvec), quaternion, Euler angles
# Use when: "rotation vector", "Rodrigues", "quaternion", "roll/pitch/yaw", "rotation angle", gimbal lock.
import numpy as np
import cv2
from scipy.spatial.transform import Rotation as Rot     # scipy ships with scikit-learn
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
rvec = np.array([0.0, 0.0, np.deg2rad(90)])            # axis-angle: axis = rvec/|rvec|, angle = |rvec| (radians)
# =====================================================================================

R, _ = cv2.Rodrigues(rvec)                              # axis-angle -> 3x3 matrix (OpenCV)
r = Rot.from_matrix(R)
print("R =\n", R)
print("axis-angle rvec:", cv2.Rodrigues(R)[0].ravel(), " angle(deg) =", np.degrees(np.linalg.norm(rvec)))
print("quaternion [x, y, z, w] (scipy order!):", r.as_quat())     # w is LAST in scipy, FIRST in many textbooks
print("Euler ZYX = (yaw, pitch, roll) in deg:", r.as_euler("ZYX", degrees=True))
print("angle from trace:", np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))

# Gimbal lock demo: at pitch = 90° a change in yaw and a change in roll move the body the same way.
for pitch in (30, 90):
    print(f"\npitch = {pitch}°   (Euler order ZYX: yaw about z, then pitch about y, then roll about x)")
    for yaw, roll in [(0, 0), (20, 0), (0, 20)]:
        Rm = Rot.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
        print(f"  yaw={yaw:3d} roll={roll:3d}:  body x-axis -> {Rm[:, 0]}   body y-axis -> {Rm[:, 1]}")
# At pitch 90 the (yaw 20) and (roll 20) rows differ only by the SIGN of one component of the y-axis:
# both spin the body about the same world axis -> one degree of freedom is lost.

# Interpolating halfway between two orientations (smooth, only possible cleanly with quaternions):
from scipy.spatial.transform import Slerp
key = Rot.from_euler("z", [[0], [90]], degrees=True)
print("\nSLERP halfway between 0° and 90° about z:", Slerp([0, 1], key)(0.5).as_euler("ZYX", degrees=True))

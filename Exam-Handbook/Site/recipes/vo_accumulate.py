# RECIPE: chain relative motions into a trajectory (C_k = C_{k-1} T_k), and get positions / final pose
# Use when: "a list of relative transforms", "compute the final pose / position", "concatenate".
import numpy as np
import cv2
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
# Each T_k = relative pose of camera k expressed in camera k-1's frame (4x4), e.g. built from recoverPose/PnP.
# Demo: drive forward 1 m (along camera z) and turn 10 degrees about the camera y axis at every step.
def make_T(rvec, t):
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(np.array(rvec, float))[0]; T[:3, 3] = t
    return T
relative = [make_T([0, np.deg2rad(10), 0], [0, 0, 1.0]) for _ in range(9)]
C0 = np.eye(4)            # starting pose (camera 0 = world)
# NOTE on direction: recoverPose / solvePnP give the transform that maps points from frame k-1 INTO frame k
# (x_k = R x_{k-1} + t). The POSE of camera k in frame k-1 is the INVERSE of that: use invert(T) first.
# =====================================================================================


def invert(T):
    Ti = np.eye(4); Ti[:3, :3] = T[:3, :3].T; Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


C = C0.copy()
positions = [C[:3, 3].copy()]
for T in relative:
    C = C @ T                         # C_k = C_{k-1} T_k: compose in order, right-multiplying
    positions.append(C[:3, 3].copy())
positions = np.array(positions)

print("positions (x, y, z) of every camera in the world frame:\n", positions)
print("final pose C_n =\n", C)
print("final position:", C[:3, 3], " total heading change (deg):",
      round(float(np.degrees(np.linalg.norm(cv2.Rodrigues(C[:3, :3])[0]))), 2))
print("distance travelled:", round(float(np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1))), 3))
# Errors in each T_k are multiplied along the chain -> DRIFT, which grows with distance travelled.

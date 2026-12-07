# RECIPE: ONE predict step and/or ONE update step with given matrices (4D state [x, x', y, y'])
# Use when: "the current state is … covariance is … what is the next predicted state / covariance",
#           "you have just predicted … measured … what is the state after the update (only the update step)".
import numpy as np
np.set_printoptions(suppress=True, precision=6)

# ============ INPUT (predict) ========================================================
dt = 0.5
x = np.array([1.0, 2.0, 0.0, -1.0])                 # state ORDER as printed: [x, x', y, y']
P = np.array([[2, 0.5, 0, 0], [0.5, 1, 0, 0], [0, 0, 2, 0.5], [0, 0, 0.5, 1.]])
Q = np.zeros((4, 4))                                # "no process noise"
u = np.zeros(4)                                     # "no external forces / no control input"
# =====================================================================================
# Constant-velocity F for state order [x, x', y, y']. If the order is [x, y, x', y'] instead, use F_xyvv below.
F = np.array([[1, dt, 0, 0],
              [0, 1, 0, 0],
              [0, 0, 1, dt],
              [0, 0, 0, 1]], float)
F_xyvv = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)

x_pred = F @ x + u
P_pred = F @ P @ F.T + Q
print("PREDICT  x- =", x_pred)                      # [2, 2, -0.5, -1]
print("P- =\n", P_pred)                             # each block [[2+0.5+0.25, 0.5+0.5],[1, 1]] = [[2.75, 1],[1, 1]]

# ============ INPUT (update only) ====================================================
x_pred = np.array([2.0, 1.0, 3.0, 0.5])
P_pred = np.array([[1, 0.5, 0, 0], [0.5, 1, 0, 0], [0, 0, 1, 0.5], [0, 0, 0.5, 1.]])
z = np.array([2.4, 2.6])                            # measured [x, y]
R = np.diag([1.0, 1.0])                             # measurement noise covariance (variances)
H = np.array([[1, 0, 0, 0],                         # picks x out of [x, x', y, y']
              [0, 0, 1, 0.]])                       # picks y
# =====================================================================================
y = z - H @ x_pred                                  # innovation: [0.4, -0.4]
S = H @ P_pred @ H.T + R                            # [[2, 0], [0, 2]]
K = P_pred @ H.T @ np.linalg.inv(S)                 # x gets 0.5 of the surprise, x' gets 0.25
x_new = x_pred + K @ y
P_new = (np.eye(4) - K @ H) @ P_pred
print("\nUPDATE  innovation y =", y)
print("S =\n", S, "\nK =\n", K)
print("x+ =", x_new)                                # [2.2, 1.1, 2.8, 0.4]
print("P+ =\n", P_new)

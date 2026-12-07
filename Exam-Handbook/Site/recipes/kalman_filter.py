# RECIPE: matrix Kalman filter over a sequence, WITH missing measurements (nan / None)
# Use when: state vector (e.g. [x, v]), matrices F, H, Q, R given, a list of measurements, some missing.
import numpy as np
np.set_printoptions(suppress=True, precision=5)

# ============ INPUT: replace with the exam's data ====================================
# Each row: time, measured position. nan = no measurement at that time (occluded / detector missed).
data = np.array([[0, 1.1], [1, 1.9], [2, np.nan], [3, 4.2], [4, np.nan], [5, np.nan], [6, 7.1], [7, 7.8]])
# data = np.loadtxt("measurements.csv", delimiter=",", ndmin=2)         # 'nan' in the CSV loads as np.nan
x = np.array([1.0, 1.0])                       # initial state mean [position, velocity]
P = np.array([[0.5, 0.0], [0.0, 0.5]])         # initial covariance (use EXACTLY what is printed, even if odd)
dt = 1.0
F = np.array([[1, dt], [0, 1]])                # constant velocity: x_new = x + v*dt, v_new = v
H = np.array([[1.0, 0.0]])                     # we measure position only
Q = np.diag([0.01, 0.01])                      # process noise covariance
R = np.array([[0.04]])                         # measurement noise covariance (VARIANCE: 0.2 std -> 0.04)
u = np.zeros(2)                                # known control increment (B·u); zero if none
FIRST_ROW_IS = "measurement_on_prior"          # "measurement_on_prior": row 0 is an UPDATE of the given prior
                                               #   (the prior is 'before its measurement').
                                               # "predict_first": predict once before EVERY row, including row 0.
# =====================================================================================
I = np.eye(len(x))


def predict(x, P):
    return F @ x + u, F @ P @ F.T + Q


def update(x, P, z):
    z = np.atleast_1d(z)
    y = z - H @ x                       # innovation: measurement minus what we expected to measure
    S = H @ P @ H.T + R                 # innovation covariance
    K = P @ H.T @ np.linalg.inv(S)      # Kalman gain
    return x + K @ y, (I - K @ H) @ P, K, y


print(f"{'row':>3} {'t':>4} {'z':>7} | step              | x (state)                 P[0,0]")
for k, (t, z) in enumerate(data):
    if k > 0 or FIRST_ROW_IS == "predict_first":
        x, P = predict(x, P)
        print(f"{k:>3} {t:>4g} {'':>7} | predict           | {x}  {P[0, 0]:.5f}")
    if np.isnan(z):
        print(f"{k:>3} {t:>4g} {'nan':>7} | NO update (missing)")
        continue                        # never update with nan, never invent z = 0
    x, P, K, y = update(x, P, z)
    print(f"{k:>3} {t:>4g} {z:>7g} | update K={K.ravel()} | {x}  {P[0, 0]:.5f}")

print("\nFINAL after consuming the last row: state =", x, " P[0,0] =", round(float(P[0, 0]), 6))
print("full P =\n", P)

# RECIPE: 1D linear (graph) SLAM by weighted least squares, exactly like Week 10 slides 18-25
# Use when: poses X0, X1, ... and landmarks L0, ... on a line; odometry "Xj - Xi = d"; landmark
# observations "Xi sees L at distance d"; an anchor "X0 = value"; maybe weights / variances.
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT: the slides' case 3 / case 4 ======================================
unknowns = ["X0", "X1", "X2", "L0"]
# Each constraint: (coefficients {name: coef}, measured value, weight)
#   anchor          X0 = -3               -> ({"X0": 1}, -3)
#   odometry        X1 - X0 = 5           -> ({"X1": 1, "X0": -1}, 5)
#   landmark obs    "X0 sees L0 at 10"    -> L0 - X0 = 10. The slides write it as X0 - L0 = -10: same thing.
constraints = [
    ({"X0": 1}, -3, 1.0),
    ({"X0": -1, "X1": 1}, 5, 1.0),
    ({"X1": -1, "X2": 1}, 3, 1.0),
    ({"X0": 1, "L0": -1}, -10, 1.0),
    ({"X1": 1, "L0": -1}, -5, 1.0),
    ({"X2": 1, "L0": -1}, -1, 5.0),     # weight 5 = "trust this 5x more" (slide case 4 uses W = diag(1,1,1,1,1,5))
]
# Weight = 1/variance. Slide 25 says "variance is 5" but its W matrix (and its answer) use WEIGHT 5.
# If a question really means variance 5, use weight 1/5 = 0.2 instead.
# =====================================================================================

A = np.zeros((len(constraints), len(unknowns)))
b = np.zeros(len(constraints))
w = np.zeros(len(constraints))
for r, (coefs, value, weight) in enumerate(constraints):
    for name, c in coefs.items():
        A[r, unknowns.index(name)] = c
    b[r], w[r] = value, weight
W = np.diag(w)

x = np.linalg.solve(A.T @ W @ A, A.T @ W @ b)      # x = (Aᵀ W A)^-1 Aᵀ W b   (W = I for plain least squares)
residual = A @ x - b
print("A =\n", A, "\nb =", b, "\nW diag =", w)
print("solution:", dict(zip(unknowns, np.round(x, 4))))
print("residuals (A x - b):", residual)
print("rank of A =", np.linalg.matrix_rank(A), "of", len(unknowns), "unknowns (rank < unknowns -> no unique solution: add an anchor)")
# Slide answers: case 2 (last b = -2, W = I) -> [-3, 2, 5, 7]; case 3 (b = -1, W = I) -> [-3, 2.125, 5.5, 6.875];
# case 4 (b = -1, weight 5 on the last row) -> [-3, 2.18, 5.71, 6.82].

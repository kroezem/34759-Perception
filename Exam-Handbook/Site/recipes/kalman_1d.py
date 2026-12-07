# RECIPE: 1D (scalar) Kalman filter = Gaussian update + Gaussian predict, exactly the slide formulas
# Use when: one number (a position) with a mean and a VARIANCE; "measurement variance", "motion variance".
import numpy as np

# ============ INPUT: replace with the exam's data (this is slide 23's exercise) ======
mu, var = 0.0, 10000.0               # belief before the first measurement: mean, VARIANCE (σ², not σ!)
measurements = [5, 6, 7, 9, 10]      # z_k
R = 4.0                              # measurement VARIANCE (r²). Given a std dev s? use R = s**2
motions = [1, 1, 2, 1, 1]            # displacement u_k applied after measurement k
Q = 2.0                              # motion (process) VARIANCE
# =====================================================================================


def update(mu, var, z, R):
    """Fuse belief N(mu, var) with measurement N(z, R). Same as K = var/(var+R); mu + K(z-mu); (1-K)var."""
    new_mu = (R * mu + var * z) / (var + R)
    new_var = var * R / (var + R)       # = 1 / (1/var + 1/R): always smaller than both
    return new_mu, new_var


def predict(mu, var, u, Q):
    """Move by u with uncertainty Q: means add, variances add."""
    return mu + u, var + Q


print(f"{'k':>2} {'z':>6} {'K':>7} | {'mu after update':>15} {'var':>8} | {'mu after predict':>16} {'var':>8}")
for k, (z, u) in enumerate(zip(measurements, motions)):
    K = var / (var + R)                 # Kalman gain: 0 = ignore measurement, 1 = trust it fully
    mu, var = update(mu, var, z, R)
    mu_u, var_u = mu, var
    mu, var = predict(mu, var, u, Q)
    print(f"{k:>2} {z:>6} {K:7.4f} | {mu_u:15.4f} {var_u:8.4f} | {mu:16.4f} {var:8.4f}")

print("final belief: mean", round(mu, 4), " variance", round(var, 4))
# Slide 23 answer: after the last update (10.000, 2.006); after the last predict (11.000, 4.006).

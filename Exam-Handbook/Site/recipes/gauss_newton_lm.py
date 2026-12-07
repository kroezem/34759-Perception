# RECIPE: nonlinear least squares by Gauss-Newton, gradient descent and Levenberg-Marquardt (Week 10 slides 26-35)
# Use when: you need to see / compute what one GN or LM step does, or fit a nonlinear model.
import numpy as np
np.set_printoptions(suppress=True, precision=5)

# ============ INPUT: fit y = a * exp(b * x) to data (theta = [a, b]) =================
x = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
y = np.array([2.0, 2.9, 4.4, 6.8, 9.9, 15.1])
theta0 = np.array([1.0, 0.1])          # initial guess. GN/LM only find the minimum NEAR the start.


def f(theta):                          # residual vector f(theta) = model - measurement (slide: f(θ) = h(θ) - X)
    a, b = theta
    return a * np.exp(b * x) - y


def J(theta):                          # Jacobian: d f_i / d theta_j   (one row per residual, one column per parameter)
    a, b = theta
    return np.c_[np.exp(b * x), a * x * np.exp(b * x)]
# =====================================================================================


def cost(theta):
    return float(np.sum(f(theta) ** 2))


def gauss_newton(theta, iters=10):
    for k in range(iters):
        Jm, r = J(theta), f(theta)
        delta = np.linalg.solve(Jm.T @ Jm, -Jm.T @ r)       # JᵀJ Δ = -Jᵀ f   (slide 27)
        theta = theta + delta
        print(f"GN {k}: theta={theta}, cost={cost(theta):.5f}")
    return theta


def gradient_descent(theta, iters=2000, step=1e-4):
    for k in range(iters):
        theta = theta - step * (J(theta).T @ f(theta))       # λΔ = -Jᵀ f  (slide 30): go straight downhill
    print(f"GD after {iters} steps: theta={theta}, cost={cost(theta):.5f}")
    return theta


def levenberg_marquardt(theta, iters=20, lam=1e-2):
    for k in range(iters):
        Jm, r = J(theta), f(theta)
        A = Jm.T @ Jm
        delta = np.linalg.solve(A + lam * np.eye(len(theta)), -Jm.T @ r)   # (JᵀJ + λI) Δ = -Jᵀ f
        if cost(theta + delta) < cost(theta):
            theta, lam = theta + delta, lam / 10    # improvement: trust the quadratic model more (-> Gauss-Newton)
        else:
            lam *= 10                               # got worse: reject step, take smaller gradient-like steps
        print(f"LM {k}: theta={theta}, cost={cost(theta):.5f}, lambda={lam:.1e}")
    return theta


print("start cost:", cost(theta0))
# From this (poor) start pure Gauss-Newton OVERSHOOTS and wanders (slide 29 "Gauss-Newton failure");
# gradient descent creeps downhill slowly; LM first rejects bad steps (λ grows), then converges fast.
gauss_newton(theta0.copy(), 6)
gradient_descent(theta0.copy())
levenberg_marquardt(theta0.copy(), 8)
# Small λ -> LM ≈ Gauss-Newton (fast near the minimum). Large λ -> LM ≈ short gradient-descent steps (safe far away).

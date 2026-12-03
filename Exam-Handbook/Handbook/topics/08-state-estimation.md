# 08 · Histogram, Gaussian and Kalman filters

[Start](../README.md) · [Day index](../reference/day-index.md) · [Runnable filters and missed detections](../examples/13_state_estimation.py)

**Source:** Day 13 State Estimation PDF pp. 5–13 (histogram), 15–24 (scalar), 25–34 (multivariate and extensions); Week 7 histogram/Kalman solutions and rolling-ball project notebook.

## Choose a representation

- Histogram: discrete cells with probability masses, can represent multiple plausible locations. Finer grids increase memory and transition cost; normalize after measurement.
- Gaussian: store mean and covariance, exact Bayes filtering for linear dynamics/measurement models with Gaussian noise and Gaussian prior. One Gaussian cannot faithfully represent well-separated hypotheses.
- EKF linearizes nonlinear models with Jacobians; UKF propagates representative sigma points. Particle filter approximates a belief with weighted samples (can be multimodal) and often resamples; too few effective samples can cause degeneracy.

## Histogram update and prediction

Measurement: `p_post[i] = p_prior[i] * likelihood(z | i)`, then divide by the sum. The likelihood is not the posterior; the prior still matters. Motion: `p_next[j] = sum_i p(j | i, action) * p_post[i]`. For a circular grid `np.roll` wraps correctly; for walls, use a boundary-aware transition instead. If using a matrix, define whether entries are `T[next, prev]` or the transpose, then match the multiplication. Start a new time step with the prior that was actually predicted for that time.

Example: uniform over five cells with likelihoods `[.8,.2,.2,.8,.2]` leads to `[.3636,.0909,.0909,.3636,.0909]`. A single Gaussian centered between repeated doors may put its mean at a physically implausible location.

## Scalar Kalman

An independent uncertain displacement adds its mean and variance in the prediction. For a direct measurement, gain `K=P/(P+R)`; posterior mean `mu+K*(z-mu)`; posterior variance `(1-K)*P`. `P,R` are **variances**; square supplied standard deviations. With prior mean 0/variance 4 and measurement 5/variance 1, the result is 4/variance 0.8. Low R pulls toward the measurement; high R trusts the prior more.

## Matrix Kalman

| Step | Formula |
| --- | --- |
| Predict state | `x- = F @ x + B @ u` |
| Predict covariance | `P- = F @ P @ F.T + Q` |
| Innovation | `y = z - H @ x-` |
| Innovation covariance | `S = H @ P- @ H.T + R` |
| Gain | `K = P- @ H.T @ inv(S)` (prefer a linear solve) |
| State and covariance correction | `x+ = x- + K @ y`; Joseph form `P+ = (I-KH) @ P- @ (I-KH).T + K @ R @ K.T`. |

For state `[px,py,vx,vy,ax,ay]`, the position update is `p + v*dt + .5*a*dt²`; velocity updates by `a*dt`; H extracts the first two states for a direct image-position measurement. Correlated state uncertainty lets a position measurement revise velocity or acceleration without a direct sensor for them. Consistent state indexing and `dt` units come before tuning.

**Day 14 rolling-ball task:** Detect a centroid or circle, update only when a reasonable detection exists, then draw both corrected and predicted positions. If there is no measurement, predict only; do not insert a fake zero or reuse the last observation as if new. Increasing Q tends to make a responsive filter that trusts measurements faster, at the cost of noisier estimates and different extrapolation under occlusion. Increasing R does the opposite. If logging errors, separate misses, reacquisition error and smoothness; no ground truth means smoothness alone is not accuracy.

## Gaussian fusion and slide examples

From the slides (prior `N(μ, σ²)`, measurement `N(ν, r²)`):

- **Update (product of Gaussians):** `μ' = (r²μ + σ²ν)/(σ² + r²)`, `σ'² = σ²r²/(σ² + r²)`. The mean lies **between** prior and measurement, **closer to the more certain one**; the posterior is **narrower than either input** (even if the two strongly disagree, which is a sign the model is wrong).
- **Predict (independent displacement):** means add, variances add: `μ' = μ + u`, `σ'² = σ² + q²`.
- **Worked (checked):** (10, 4) & (12, 4) → **11, var 2**; (10, 8) & (13, 2) → **12.4, var 1.6**; predict (8, 4) + (10, 6) → **18, var 10**.
- **Slide scalar exercise** (μ0 = 0, σ² = 10000; z = 5, 6, 7, 9, 10 with R = 4; then move u = 1, 1, 2, 1, 1 with Q = 2; update then predict):

  | step | after update (mean, var) | after predict (mean, var) |
  | --- | --- | --- |
  | 1 | 4.998, 3.998 | 5.998, 5.998 |
  | 2 | 5.999, 2.400 | 6.999, 4.400 |
  | 3 | 7.000, 2.095 | 9.000, 4.095 |
  | 4 | 9.000, 2.024 | 10.000, 4.024 |
  | 5 | 10.000, 2.006 | **11.000, 4.006** |

  Recompute with `python examples/18_calculators.py kf1d --mu 0 --var 10000 --z "[5,6,7,9,10]" --u "[1,1,2,1,1]" --R 4 --Q 2`.
- **Slide histogram example:** 5 cells `[green, red, red, green, green]`, uniform prior 0.2, sensor `P(red | red cell) = 0.6`, `P(red | green cell) = 0.2`, measure red → unnormalised `[.04, .12, .12, .04, .04]`, **sum 0.36** (the evidence p(z)), posterior `[1/9, 1/3, 1/3, 1/9, 1/9]`.
- **Instructor motion model:** `np.roll(p, U)` then `convolve1d(q, [0.1, 0.8, 0.1], mode='wrap')` (cyclic world). Repeating many moves without sensing → the belief tends to **uniform** (information is lost on every uncertain motion).

## Theory checklist

Formulas: [formula sheet §10](../reference/formulas.md#10-state-estimation). Code: [cookbook](../reference/cookbook.md#histogram-and-kalman-filters). KalmanNet: [topic 11](11-learned-methods.md#state-estimation-and-detection).

- **State estimation:** choose a state vector, estimate it over time from sensors plus a motion model, and **report uncertainty**. Uses: localisation, tracking, prediction, sensor fusion.
- **Belief shape table:** state **discrete** → histogram filter (multimodal possible); **continuous** → Kalman (unimodal Gaussian) or particle filter (multimodal).

  | Filter | State | Belief | Modality |
  | --- | --- | --- | --- |
  | Histogram | discrete grid | probability mass per cell | multimodal |
  | Kalman (KF/EKF/UKF) | continuous | one Gaussian (mean, covariance) | unimodal |
  | Particle | continuous | weighted samples | multimodal |

- **Localisation = sense/move cycle:** sensing (measurement update, Bayes rule: posterior ∝ prior × likelihood, then normalise by the evidence p(z)) gains information; moving (prediction, law of total probability: a convolution with the motion kernel) loses information. A known exact shift transports the belief unchanged; uncertain motion spreads it.
- **Histogram cost:** m bins per dimension, d dimensions → **mᵈ cells**. Fine in low dimensions only.
- **Kalman:** the Bayes recursion stays the same; the belief becomes one Gaussian. The posterior is **exact for a linear model, Gaussian initial state and independent Gaussian noise**. A single Gaussian cannot represent separate hypotheses (the repeated-doors example puts the mean between doors).
- **Probability density vs mass:** a histogram stores mass per cell (sums to 1); a continuous state has a density (area under the curve = 1, the peak can exceed 1).
- **Vector state:** position measured directly, velocity **inferred over time** through the covariance (off-diagonal terms couple position and velocity). F = state transition, H = maps state to measurement, Q = unmodelled-motion covariance, R = measurement noise, y = innovation, K = gain.
- **Nonlinear:** e.g. radar measures range and bearing while the state is Cartesian. **EKF**: evaluate the nonlinear f and h, use their local Jacobians for the covariance. **UKF**: pass selected sigma points through f and h. Both keep one Gaussian.
- **Particle filter:** weighted state samples; sample motion → weight by measurement likelihood → normalise → **resample** when needed. Needs enough particles in plausible regions; check recovery, run-to-run variability, compute cost.
- **Tuning:** larger Q → trusts measurements more (responsive, noisier); larger R → smoother, slower to react.

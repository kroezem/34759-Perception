# 10 · Visual odometry, bundle adjustment and visual SLAM

[Start](../README.md) · [Day index](../reference/day-index.md) · [VO code](../examples/14_visual_odometry.py) · [SLAM graph code](../examples/15_pose_graph_slam.py)

**Source:** Visual Odometry PDF pp. 4–8 (definitions/orientation), 9–18 (tracking/relative pose), 19–29 (pipelines, drift, VIO); Visual SLAM PDF pp. 14–25 (graph and 1D examples), 26–40 (optimization and BA), 41–46 (architecture). Use PDF page numbers rather than printed slide numbers, which differ in the split version.

## Pick the relative-pose estimator by available observations

| Correspondences | Estimator | Scale / failure |
| --- | --- | --- |
| 3D ↔ 3D | SE(3) rigid fit / RANSAC; ICP if pair IDs unknown | Metric with metric input; depth noise on both sides. |
| 3D ↔ 2D | PnP, preferably inside RANSAC; minimize reprojection error | Metric if input 3D points are metric; enforce reference frame and K/distortion convention. |
| 2D ↔ 2D | Feature matching/tracking → essential matrix → recover pose → triangulate | Monocular translation direction only; unknown scale without extra information. Near-pure rotation and low parallax are problematic. |

A rotation matrix is redundant but easy to compose; axis-angle stores rotation axis and magnitude, and a unit quaternion avoids Euler representation singularities. A quaternion and its negation represent the same rotation. Euler order and reference frames matter.

**VO loop:** detect/track → reject unreliable matches → estimate relative pose with geometry → compose into trajectory → optionally refine in a local window. LK uses local brightness constancy and needs textured neighborhoods; redetect when track count or spatial coverage drops. Check physical direction and units, not only inlier count. If `T_21` maps frame 1 coordinates to frame 2, then `T_20=T_21@T_10`. Camera center in frame 0 is `-R_20.T @ t_20`. For `recoverPose`, choose the physically feasible hypothesis using triangulated points with positive depth in both views; do not treat unit t as meters.

## VO vs SfM vs SLAM

VO estimates camera motion incrementally and accumulates drift. Structure from motion reconstructs camera poses **and** scene geometry, often offline with a larger batch. SLAM estimates a trajectory and a map with data association and can correct drift by recognizing revisited locations and adding loop constraints. Not every resemblance is a good loop closure; verify geometrically. VIO combines visual and inertial measurement constraints; the IMU can improve short-term tracking, but biases and scale observability still matter.

## Graphs and weighted least squares

Nodes may be poses or landmarks. A motion edge compares measured relative motion against the relative motion implied by two nodes; a landmark edge compares the prediction to an observed feature. Greater uncertainty means less weight. For 1D edge i→j with measured z and standard deviation sigma, solve rows `(xj-xi-z)/sigma`; squaring yields the expected (1/variance) weight. Anchor the first pose or otherwise fix gauge: relative constraints alone cannot determine a global origin.

**Bundle adjustment** jointly refines camera poses and 3D structure to minimize image reprojection residuals; pose-only refinement fixes the 3D points. Gauss–Newton linearizes `r(x+δ)≈r+Jδ`: solve `Jδ≈-r`; avoid explicitly inverting `J.T@J`. Levenberg–Marquardt adds damping to reduce instability when the linearization is poor; plain gradient descent steps along `-J.T@r`. Apply pose updates consistently on the chosen rotation manifold rather than elementwise adding to an orthogonal matrix.

**Sanity checks:** Enough well-distributed observations, few large residuals, triangulation in front of both cameras, proper rotations, graph anchored, loop residual reasonable. A solver reaching a small cost is not proof of correct data association.

## Rotation representations (slide table)

| Representation | Pros | Cons |
| --- | --- | --- |
| **Rotation matrix** (9 numbers, "the king of orientation") | unique, **no gimbal lock**, easy to compose | no direct perturbation/interpolation, redundant, unintuitive |
| **Euler angles** (3) | minimal, intuitive | **gimbal lock**, order matters (non-commutative) |
| **Axis–angle** / exponential coordinates (3, `rvec = θ·k`) | no gimbal lock, minimal, nice for perturbation, linear mapping to the rotation matrix (Rodrigues) | not linear "scaling" w.r.t. magnitude |
| **Quaternion** (4, unit) | all axis-angle pros, smooth trajectories/interpolation | no direct geometric picture; `q ≡ −q` |

`cv2.Rodrigues(rvec)` ↔ R. Angle = `‖rvec‖` (radians); axis = `rvec/‖rvec‖`.

## Relative pose details

- **VO definition:** estimate the pose (position + orientation) of a mobile system with cameras from the apparent motion of a **static** world. Assumes the only moving thing is the camera. **VO is not SfM** (SfM also solves for the 3D structure, often offline: given projections `x = π(R_f X_p + t_f)`, solve for all R, t, X) and **not V-SLAM** (SLAM keeps a map and uses re-observations/loop closures to optimise). VO is an alternative to wheel odometry and is often fused with GPS, IMU, laser or wheels.
- **In-image tracking:** feature-based (detect + match in both images) or optical flow / block matching around the previous position (small motion). LK: brightness constancy + small displacement give `Ix u + Iy v + It = 0` (one line in (u, v) space: under-determined "global flow"). Assuming constant velocity in a window (5×5 → 25 equations) turns the line into a point. Fails on edges and large uniform areas; iterate estimate → warp → repeat.
- **3D–3D:** both frames give 3D points (stereo/RGB-D). Use PCA, SVD (Kabsch), RANSAC (3 points), ICP; minimise `Σ ‖X_{k−1} − (R X_k + t)‖²`.
- **3D–2D (PnP):** previous frame in 3D, current frame in 2D: find `R ∈ SO(3), t` with `λ_i [u_i, v_i, 1]ᵀ = K (R P_i + t)`. **P3P:** centre of perspective O, control points P1, P2, P3, cosine law on the triangle sides (`s_i² + s_j² − 2 s_i s_j cos θ_ij = d_ij²`) → 2 quadratic equations in 2 unknowns → **up to 4 solutions**. Disambiguate with RANSAC or a 4th point (orientation consistency); once the depths are known it becomes 3D–3D. **EPnP** (n ≥ 4) reformulates with virtual control points. OpenCV: `solvePnPRansac` (Week 9 instructor code).
- **2D–2D:** both frames 2D. **Minimal case = 5 point correspondences** (E has 5 DoF). Solve by minimising reprojection error. **Scale problem:** E is known only up to scale, so t is too. Recover scale from a known relative motion, e.g. stereo baseline, IMU, wheel odometry, known object size, or consistency with previously triangulated points.
- **Slide questions:** *Why are 2D–2D and 3D–2D better than 3D–3D?* 3D–3D minimises errors on triangulated 3D points, whose depth uncertainty grows quadratically with distance; 2D–2D/3D–2D minimise **image reprojection error**, where the measurement noise actually lives. *Why is stereo VO better even with 2D–2D?* The fixed baseline gives **metric scale** (no scale drift) and lets you triangulate in a single frame. *Why does VO drift?* `C_n = T_n T_{n−1} … T_1 C_0` accumulates every relative error and the uncertainty only grows. *Fix:* windowed bundle adjustment, other sensors, and loop closure (SLAM).
- **Windowed BA:** like pose optimisation but **also optimises 3D points** over the last frames: `min Σ ‖p_i^k − π(C_k, X_i)‖²`. Needs a good initialisation (local minima); solved with Levenberg–Marquardt.

## Visual-inertial odometry (VIO)

- **VIO** estimates pose **and velocity** from one or more cameras plus IMU(s). Cameras are **slow and information rich**; IMUs are **fast but noisy**.
- **Why an IMU gives metric scale:** a single moving camera recovers geometry and motion only up to an unknown scale (`project(p) = project(s·p)`). The accelerometer measures metric acceleration including **gravity**, which makes **scale and gravity direction observable**.
- **Kalman state:** IMU 6-DoF pose, velocity, accelerometer bias `b_a`, gyroscope bias `b_g`.
- **Loosely coupled:** vision produces a pose estimate that is fused with the IMU as a separate measurement. **Tightly coupled:** raw visual features (and IMU measurements) go into one joint estimator. Tightly coupled is more accurate, but costlier.
- **Examples as listed on the slide:** MSCKF (Multi-State Constraint KF): **tightly**; OKVIS (keyframe-based VI-SLAM): **tightly**; ROVIO (EKF): **tightly**; VINS-Mono: **loosely** (as the slide says; it is usually described as tightly coupled in the literature, so answer per the slide if asked); SVO + MSF: **loosely**.

## 1D linear SLAM worked example (slides)

Robot poses X0, X1, X2 and landmark L0 on a line. X0 = −3 (anchor), odometry X1 − X0 = 5, X2 − X1 = 3. Each row of `A x = b` is one constraint, with unknowns `x = [X0, X1, X2, L0]`:

| constraint | row of A | b |
| --- | --- | --- |
| anchor X0 = −3 | `[1, 0, 0, 0]` | −3 |
| odometry X1 − X0 = 5 | `[−1, 1, 0, 0]` | 5 |
| odometry X2 − X1 = 3 | `[0, −1, 1, 0]` | 3 |
| X0 sees L0 at 10: X0 − L0 = −10 | `[1, 0, 0, −1]` | −10 |
| X1 sees L0 at 5 | `[0, 1, 0, −1]` | −5 |
| X2 sees L0 at 2 (case 3/4: at 1) | `[0, 0, 1, −1]` | −2 (−1) |

| case | method | result `[X0, X1, X2, L0]` |
| --- | --- | --- |
| 1 · odometry only (3×3) | `X = A⁻¹B` | `[−3, 2, 5]` |
| 2 · consistent, over-determined | `X = (AᵀA)⁻¹AᵀB` | `[−3, 2, 5, 7]` |
| 3 · X2 sees L0 at 1 ("wrong") | least squares | `[−3, 2.125, 5.5, 6.875]` |
| 4 · weighted | `X = (AᵀWA)⁻¹AᵀWB`, `W = diag(1/σ²)` | slide: `W = diag(1,1,1,1,1,5)` → `[−3, 2.18, 5.71, 6.82]` |

⚠ In case 4 the slide text says "X2 variance is 5", but its W gives that row **weight 5** (variance 1/5). With weight 0.2 (true variance 5) you get `[−3, 2.05, 5.2, 6.95]`. Without the anchor row, the system is rank deficient (global translation is unobservable). Calculator: `python examples/18_calculators.py wls --A ... --b ... --w ...`.

## Non-linear least squares

| Method | Step | Behaviour |
| --- | --- | --- |
| Gauss–Newton | `(JᵀJ) Δ = −Jᵀr` (linearise `r(x+Δ) ≈ r + JΔ`) | fast near the solution; can diverge or overshoot far away (slide: 1D "iteration (failure)") |
| Gradient descent | `Δ = −α Jᵀr` | always downhill but slow, zig-zags |
| Levenberg–Marquardt | `(JᵀJ + λI) Δ = −Jᵀr` | blends both (large λ → gradient descent, small λ → GN); slides: **LM displays robustness** |

## Bundle adjustment and SLAM systems

- **Bundle adjustment** = non-linear optimisation of **reprojection error** over camera poses (extrinsics) **and** 3D point positions. Linearise with the **Jacobian of the projection**; orientation parameterised as axis-angle `(wx, wy, wz)` via **Rodrigues**. Notes: provide the Jacobian, usually a covariance (weights), solve with LM; exploit the **sparsity** of `AX = b` → **Sparse Bundle Adjustment**. BA and graph optimisation are the **backbone of all SLAM algorithms**.
- **Pose uncertainty:** `C_k = f(C_{k−1}, T_k)` → `Σ_k = J_{C} Σ_{k−1} J_Cᵀ + J_T Σ_{T_k} J_Tᵀ`. It **always increases** when concatenating transformations, so keep each transformation's uncertainty small.
- **Graph-based SLAM:** the SLAM problem as a Bayes network (poses `x_t`, controls `u_t`, map `m = {m1, m2, …}`, arrows = causality). As a graph: **nodes** = robot poses or landmark locations; **edges** = odometry measurements or landmark observations. Optimise all poses and landmarks to minimise the total constraint error. Re-observing places adds edges between **non-successive** poses (loop closures). Intuition: constraints are **elastic springs** and we minimise the total spring energy.
- **Modern V-SLAM architecture:**

  | Front end (raw data → graph) | Back end (graph → poses + map) |
  | --- | --- |
  | Data association (frame-to-frame, multi-frame) | Filter-based: EKF, particle filters |
  | Loop-closure detection | Least-squares optimisation: bundle adjustment, graph optimisation |
  | Geometric initialisation: pose estimation, landmark triangulation | Keyframes |
  | System formation: observation matrix, covariance matrix, graph generation/update | |

- **Towards real time:** **keyframing** (optimise only selected frames, because BA is expensive), **bag of (visual) words** for robust place recognition / loop closure (quantise descriptors into a vocabulary and compare word histograms), **co-visibility graph** (keyframes linked when they observe the same map points).
- **ORB-SLAM:** one of the best open-source visual SLAM systems. **Three parallel threads:** (1) **tracking**: localise the camera every frame and decide when to insert a keyframe; (2) **local mapping**: process new keyframes and run **local BA** around the current pose; (3) **loop closing**: search for loops with every new keyframe, then correct via the **essential graph** (a sparse subgraph of the co-visibility graph used for fast pose-graph optimisation).
- **VO vs SfM vs V-SLAM (formal):** VO = incremental camera pose only; SfM = poses **and** structure from unordered images, typically offline batch BA; V-SLAM = online poses **and** map, with loop closure to correct drift.

## Theory checklist

- Can you say which estimator (3D–3D / 3D–2D / 2D–2D) and minimal sample (3 / P3P 3 + 1 / 5) applies? See [the table above](#pick-the-relative-pose-estimator-by-available-observations) and [DoF table](../reference/formulas.md#7-degrees-of-freedom-and-minimal-samples).
- `solvePnP` returns world→camera; camera position = `−Rᵀt` (Week 9 instructor code inverts exactly like this).
- Monocular: scale unknown → recover it from stereo, IMU, known motion or object size. Stereo VO has metric scale.
- Drift accumulates in `C_n = T_n…T_1C_0`; reduce it with windowed BA, IMU and loop closure.
- BA optimises poses + points, uses LM and sparsity. Pose-graph optimisation optimises poses only.
- Slide quizzes: [practice/slide-quizzes.md](../practice/slide-quizzes.md#week-9-visual-odometry-and-vio).

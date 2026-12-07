---
title: Visual odometry, VIO, bundle adjustment & SLAM
nav_title: "10 · Visual odometry & SLAM"
section: Topics
decks: [w09, w10]
order: 10
summary: "Weeks 9–10. Estimating how a camera moves from its images: rotation representations, 3D-3D / 3D-2D (PnP) / 2D-2D (essential matrix) motion estimation, the scale problem, drift, bundle adjustment, visual-inertial odometry, graph SLAM with the 1D least-squares examples, and Gauss-Newton / gradient descent / Levenberg-Marquardt."
keywords: "week 9 week 10 visual odometry VO VIO SLAM structure from motion SfM PnP P3P EPnP solvePnP solvePnPRansac essential matrix 5-point recoverPose scale ambiguity drift bundle adjustment pose graph loop closure gauss newton levenberg marquardt gradient descent quaternion euler gimbal lock axis angle rodrigues ORB-SLAM keyframe IMU loosely tightly coupled camera centre"
---

::: tip How to use this page
Read **[At a glance](#at-a-glance)**, then use the contents on the right. For numbers, go to **[Which recipe?](#which-recipe-for-which-question)**. Hover dotted teal words for definitions.
:::

## At a glance

**[[Visual odometry]] (VO)** estimates how a camera (and the robot it is on) moves, purely from the **apparent motion of the static world** in its images. Each new frame gives a **relative** motion $T_k$ (frame $k-1$ → frame $k$), and chaining them gives the trajectory. Every $T_k$ is a little wrong, so the chained trajectory **[[drift|drifts]]**.

How $T_k$ is computed depends on what you know (slides 7, 13–21):

| Variant | You have | Method | Minimal points | Metric scale? |
|---|---|---|---|---|
| **3D-3D** | 3D points in both frames (stereo / depth) | rigid registration: [[Kabsch algorithm|Kabsch]]/SVD + [[RANSAC]], ICP | 3 | yes |
| **3D-2D** | 3D points (earlier frames) + their pixels in the new image | **[[PnP]]** (P3P, EPnP) + RANSAC | 3 (P3P), 4 (EPnP) | yes (from the 3D points) |
| **2D-2D** | matched pixels in two images, one calibrated camera | **[[essential matrix]]** (5-point) → R, t | 5 | **no: t up to scale** |

Then three ways to fight drift:
- **[[Bundle adjustment]]:** re-optimise poses **and** 3D points over a window of frames by minimising [[reprojection error]].
- **[[Visual-inertial odometry|VIO]]:** add an IMU, which gives metric scale and gravity.
- **[[SLAM]]:** keep a map and recognise revisited places ([[loop closure]]), then optimise the whole pose graph.

![Slide 7: the three variants of VO.](slide:w09/7)

![Slide 12 (Week 10): SfM ⊃ VSLAM ⊃ VO.](slide:w10/12)

---

## What VO is (and is not)

::: term Visual odometry | VO
Using cameras to estimate the **pose (position and orientation)** of a mobile system by observing the **apparent motion of the "static" world** (slide 4). VO assumes the world is static and **the only moving thing is the robot**. VO **does not** build a map, and does not use earlier visits to improve accuracy (that is SLAM). It focuses on pose, **not full structure** (that is SfM).
:::

::: term Wheel odometry | odometry
Estimating motion by counting wheel rotations. VO was proposed as an alternative to it (slide 5): wheels slip, cameras don't.
:::

::: term Structure from motion | SfM | SFM
Given calibrated projections of points $p = 1..N$ in frames $f = 1..F$, solve **both** the camera motions $R_f, t_f$ **and** the 3D point positions $X_p$ satisfying the projection equations $(x_p^f, y_p^f)^\top = \pi(R_f X_p + t_f)$ (slide 6). Usually offline, over an unordered photo collection.
:::

::: term Visual SLAM | VSLAM
Visual **S**imultaneous **L**ocalization **A**nd **M**apping: like VO, but it also keeps a map and uses state estimation to exploit **additional constraints and re-observations of the same areas (loop closures)** to optimise the localization (slide 6). Nesting on slide 12: **SfM ⊃ VSLAM ⊃ VO**.
:::

::: term Static world assumption
VO assumes everything it sees stands still, so all apparent image motion comes from the camera. Moving cars or people break this; their features become outliers that RANSAC must reject.
:::

::: exam VO facts (slides 4–6)
- VO is an alternative to **wheel odometry**; typical accuracy **~1%** of distance travelled (for reasonable trajectories).
- VO is usually **combined with other sensors**: GPS, IMU, laser, wheel odometry. VIO / VINS = visual-inertial.
- VO ≠ SfM (no full structure) and VO ≠ VSLAM (no map, no loop closures).
:::

![Slide 4.](slide:w09/4)

![Slide 5.](slide:w09/5)

![Slide 6: VO is neither SfM nor VSLAM.](slide:w09/6)

---

## Orientation (attitude) representations

The slide's pros/cons list (slide 8) is a classic theory question. Every representation describes the same thing: how a body is rotated.

![Slide 8.](slide:w09/8)

| Representation | Numbers | Pros (slide 8) | Cons (slide 8) |
|---|---|---|---|
| [[Rotation matrix]] | 9 (3 DoF) | "the king of orientation": **unique, no gimbal lock** | no perturbation / interpolation, unintuitive |
| [[Euler angles]] | 3 | **minimal**, intuitive | **gimbal lock**, non-commutative (order matters) |
| [[Axis-angle]] | 3 | no gimbal lock, minimal, nice for perturbation, linear mapping to the rotation matrix | not linear "scaling" w.r.t. magnitude; "exponential coordinates" |
| [[Quaternion]] | 4 | all the axis-angle pros, **smooth trajectories / interpolation** | no direct geometric representation |

::: term Euler angles | roll pitch yaw | yaw pitch roll
Three successive rotations about coordinate axes, e.g. yaw about z, then pitch about y, then roll about x ("ZYX"). Minimal and intuitive, but the result depends on the **order** (rotations don't commute), and they suffer from [[gimbal lock]].
:::

::: term Gimbal lock
In Euler angles: when the middle rotation reaches ±90° (pitch = 90° for ZYX), the first and third rotation axes line up, so changing yaw and changing roll do the same thing, and one degree of freedom is lost. The orientation itself is fine; the **parametrisation** breaks (derivatives blow up, interpolation jumps).
:::

::: example Tiny worked example: gimbal lock in numbers (from the rotations recipe)
Euler order ZYX. Where does the body's y-axis point?

| pitch | yaw +20°, roll 0 | yaw 0, roll +20° |
|---|---|---|
| 30° | (−0.34, 0.94, 0.00) | (0.17, 0.94, 0.30) → **different** motions |
| 90° | (−0.34, 0.94, 0.00) | (+0.34, 0.94, 0.00) → **the same motion** (roll +20° = yaw −20°) |

At pitch 90° the body x-axis points along (0, 0, −1) whatever yaw and roll are.
:::

::: term Axis-angle | rotation vector | rvec | Rodrigues | exponential coordinates
A rotation described as **one axis** (unit vector $\hat n$) and **one angle** $\theta$ about it, stored as a single 3-vector $r = \theta\,\hat n$ (direction = axis, length = angle in **radians**). OpenCV's `rvec` is exactly this; `cv2.Rodrigues(rvec)` converts it to a 3×3 matrix and back. Rodrigues' formula: $R = I + \sin\theta\,[\hat n]_\times + (1-\cos\theta)[\hat n]_\times^2$.
:::

::: term Quaternion | quaternions | unit quaternion
Four numbers $q = (w, x, y, z)$ with $w^2+x^2+y^2+z^2 = 1$; for a rotation $\theta$ about unit axis $\hat n$: $w = \cos(\theta/2)$, $(x,y,z) = \sin(\theta/2)\,\hat n$. No gimbal lock, cheap to compose, and **smooth interpolation (SLERP)**, which is why they are preferred for drones / VIO. $q$ and $-q$ are the same rotation. Watch the order: textbooks often use (w, x, y, z), SciPy uses (x, y, z, w).
:::

::: example Tiny worked example: 90° about z in every form
- Axis-angle: `rvec = [0, 0, 1.5708]` (π/2 rad).
- Matrix: $\begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix}$.
- Quaternion (w, x, y, z) = $(\cos 45°, 0, 0, \sin 45°) = (0.707, 0, 0, 0.707)$.
- Euler ZYX: yaw 90°, pitch 0, roll 0.
- Angle from the trace: $\arccos((0+0+1-1)/2) = \arccos(0) = 90°$.
:::

@@recipe rotations.py

---

## Tracking features between frames (slides 9–12)

Before any pose can be computed, the same scene points must be found in consecutive images. Two approaches (slide 9):

- **Feature based:** detect features (e.g. corners, SIFT/ORB) in both images and match descriptors; or detect once and **block-match** around the old position (for small motion).
- **[[Optical flow]]:** follow pixels by their brightness from frame to frame. The Week 9 exercise tracks with `cv2.calcOpticalFlowPyrLK`.

::: term Optical flow
The **apparent motion** of image brightness patterns between frames: a 2D vector $(u, v)$ per pixel (dense) or per tracked point (sparse). It comes from camera motion and object motion.
:::

::: term Brightness constancy | optical flow constraint
The assumption that a moving point keeps its intensity: $I(x, y, t) = I(x + dx, y + dy, t + dt)$. A first-order Taylor expansion gives the **optical flow constraint equation**
$$I_x u + I_y v + I_t = 0$$
which is **one equation in two unknowns** $(u, v)$: a **line** in $(u, v)$ space (slides 10–11). Solving it at every pixel alone is under-determined ("global optical flow is hard").
:::

::: vars Every symbol in the optical flow equation
| Symbol | Meaning |
|---|---|
| $I(x, y, t)$ | image intensity at pixel $(x, y)$ at time $t$ |
| $I_x, I_y$ | spatial image gradients (change of brightness per pixel in x and y) |
| $I_t$ | temporal derivative (change of brightness at that pixel between frames) |
| $u, v$ | the unknown motion of the pixel in x and y, in pixels per frame |
:::

::: term Lucas-Kanade | LK | KLT | Lukas Kanade
Solves optical flow by assuming **all pixels in a small window move the same** (constant "velocity" in the neighbourhood). A 5×5 window gives **25 equations** for the 2 unknowns, solved by least squares:
$$\begin{bmatrix}I_x(p_1) & I_y(p_1)\\ \vdots & \vdots \\ I_x(p_{25}) & I_y(p_{25})\end{bmatrix}\begin{bmatrix}u\\v\end{bmatrix} = -\begin{bmatrix}I_t(p_1)\\ \vdots \\ I_t(p_{25})\end{bmatrix}, \qquad (A^\top A)\,d = A^\top b$$
It **fails on edges** (all gradients point the same way, so $A^\top A$ is nearly singular: the [[aperture problem]]) and for **large motions** (Taylor expansion invalid). The fixes are iterating (estimate motion → warp image → repeat until no change) and image **pyramids** (coarse-to-fine: `calcOpticalFlowPyrLK`).
:::

::: term Aperture problem
Seen through a small window, a straight edge's motion **along** the edge is invisible: only the component perpendicular to the edge (along the gradient) can be measured. For a vertical edge (horizontal gradient), vertical motion is unobservable. Mathematically, $A^\top A$ has one near-zero eigenvalue. Corners (two strong gradient directions) don't have this problem, which is why trackers use corners.
:::

![Slide 10: brightness constancy gives one equation per pixel.](slide:w09/10)

![Slide 11: the constraint is a line in (u, v); LK makes it a point by assuming constant motion in a window.](slide:w09/11)

![Slide 12: 25 equations for a 5×5 window; fails on edges and large areas; fix by iterating.](slide:w09/12)

![Slide 9.](slide:w09/9)

---

## Relative pose: three cases

![Slide 13: which method depends on whether you have 3D or 2D data.](slide:w09/13)

### 3D-3D: registration

Both frames give **3D** points (stereo or RGB-D). This is exactly the point-cloud problem of Week 5: with known correspondences, use **Kabsch/SVD inside RANSAC with 3-point samples**; without them, use PCA / ICP (slide 14). It minimises $\sum_i \Vert X_{k-1}^i - (R X_k^i + t) \Vert^2$. Recipes: [Kabsch](06-point-cloud-registration.html#recipe-kabsch-on-known-pairs), [RANSAC + Kabsch](06-point-cloud-registration.html#recipe-ransac-kabsch-on-pairs-with-outliers).

![Slide 14.](slide:w09/14)

### 3D-2D: Perspective-n-Point (PnP)

::: term PnP | perspective-n-point | perspective from n points
Given $n$ **3D points** $P_i = (X_i, Y_i, Z_i)^\top$ (known in some world/map frame) and their **2D projections** $q_i = (u_i, v_i)^\top$ in a new image of a camera with known $K$, find the rotation $R \in SO(3)$ and translation $t \in \mathbb{R}^3$ with
$$\lambda_i \begin{bmatrix}u_i\\v_i\\1\end{bmatrix} = K\,(R\,P_i + t)$$
(slide 15). The answer is the camera pose for that image. In VO, the 3D points come from triangulating earlier frames (Algorithm 3).
:::

::: vars Every symbol in the PnP equation
| Symbol | Meaning | Shape |
|---|---|---|
| $P_i$ | 3D point $i$ in the **world** (reference / map) frame | 3 |
| $(u_i, v_i)$ | where that point is seen in the image, in pixels | 2 |
| $K$ | camera intrinsic matrix (focal lengths $f_x, f_y$, principal point $c_x, c_y$) | 3×3 |
| $R, t$ | the unknown pose: **world → camera** ($x_{cam} = R P + t$) | 3×3, 3 |
| $\lambda_i$ | depth of the point in front of the camera (scale factor, $> 0$) | scalar |
| $SO(3)$ | the set of all 3×3 rotation matrices | |
:::

::: term P3P
The minimal PnP solver: **3 points**. With $O$ the centre of perspective and $P_1, P_2, P_3$ the "control points", the unknown distances $s_1, s_2, s_3$ from $O$ to the points satisfy the **law of cosines** for each pair ($s_2^2 + s_3^2 - 2s_2s_3\cos\alpha = a^2$, etc., where $\alpha$ is the angle between the two viewing rays and $a$ is the known 3D distance). This reduces to polynomial equations with **up to 4 solutions** for $R, t$. Pick the right one with a **4th point** or inside RANSAC. Once the depths are known it becomes a 3D-3D problem.
:::

::: term EPnP
Efficient PnP for $n \ge 4$ points (Lepetit et al. 2009): expresses every 3D point as a weighted sum of **4 virtual control points**, solves for those, and runs in $O(n)$. `flags=cv2.SOLVEPNP_EPNP`.
:::

::: term Reprojection error
The pixel distance between where a feature **was observed** and where its 3D point **projects** with the current estimate: $\Vert p_i - \pi(K[R\,|\,t]X_i)\Vert$. PnP refinement, 2D-2D refinement and bundle adjustment all minimise the sum of its squares. In `solvePnPRansac`, `reprojectionError` is the inlier threshold in pixels.
:::

![Reprojection error: blue = observed, orange = projected with the current pose.](diagram:vo_reprojection.png)

![Slide 15: PnP, P3P with the cosine law, EPnP.](slide:w09/15)

### Where is the camera? Camera centre vs t

::: term Camera centre | camera center | camera position
For a world → camera pose $x_{cam} = R X_{world} + t$ (what `solvePnP` returns), the camera's position **in world coordinates** is the point that maps to the camera origin: $0 = RC + t \Rightarrow$ **$C = -R^\top t$**. The vector $t$ is where the **world origin** appears in **camera** coordinates. The camera's orientation in the world is $R^\top$, and its viewing direction (camera z-axis) in world coordinates is the third column of $R^\top$.
:::

![Same pose, two viewpoints. t is the world origin seen from the camera; C is the camera seen from the world.](diagram:vo_camera_center.png)

::: example Tiny worked example: C from R and t
$R = I$ (camera not rotated), $t = (0, 0, 5)$: the world origin is 5 m in front of the camera. Camera centre $C = -I\cdot(0,0,5) = (0, 0, -5)$: the camera sits 5 m **behind** the world origin.
With a 90° turn about z, $R = \begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix}$, $t = (1, 0, 0)$: $C = -R^\top t = -(0, -1, 0) = (0, 1, 0)$, not $(1, 0, 0)$.
:::

::: trap Four PnP mistakes that change the answer
1. Reporting **t** when the question asks for the camera position: use $-R^\top t$.
2. Forgetting a parameter: `reprojectionError` defaults to **8.0 px** and `iterationsCount` to 100. Pass every value the question gives.
3. Reading the inlier **count** wrong: `inliers` is an (M, 1) array of **indices**. The count is `len(inliers)`, not the last number printed.
4. Passing non-contiguous slices (`data[:, :3]`): wrap them in `np.ascontiguousarray`. Set `cv2.setRNGSeed` if a seed is given.
:::

@@recipe pnp_camera_center.py

### 2D-2D: the essential matrix

::: term Essential matrix | E
The 3×3 matrix relating **normalised** (calibrated) image coordinates of the same point in two views of one camera: $p_2^\top E\,p_1 = 0$ (the epipolar constraint), with $E = [t]_\times R$. It encodes **only the relative pose** (R and the **direction** of t), with no intrinsics. It has 5 degrees of freedom (3 rotation + 2 translation direction, since overall scale is lost), so **at least 5 point correspondences** are needed (5-point algorithm, Nistér). The linear 8-point method stacks one row $[x_1x_2,\ y_1x_2,\ z_1x_2,\ x_1y_2,\ y_1y_2,\ z_1y_2,\ x_1z_2,\ y_1z_2,\ z_1z_2]$ per match and solves $A\,e = 0$ by SVD (slide 17). Decomposing E (again by SVD) gives **4 possible (R, t)**; the right one puts the points **in front of both cameras** ([[cheirality]]).
:::

::: term Skew-symmetric matrix | cross-product matrix | [t]x
$[t]_\times = \begin{bmatrix}0&-t_z&t_y\\t_z&0&-t_x\\-t_y&t_x&0\end{bmatrix}$, the matrix with $[t]_\times v = t \times v$ for any $v$.
:::

::: term Cheirality
The condition that reconstructed points lie **in front of** the cameras (positive depth). `cv2.recoverPose` tests all 4 decompositions of E and keeps the one with the most points in front of both cameras.
:::

::: vars Every symbol in the epipolar constraint (slide 17)
| Symbol | Meaning |
|---|---|
| $p_1 = (x_1, y_1, z_1)^\top$ | the point in image 1, homogeneous, **normalised** ($K^{-1}$ applied) |
| $p_2$ | the same point in image 2 |
| $E$ | essential matrix, $E = [t]_\times R$ |
| $R, t$ | rotation and translation from camera 1 to camera 2 |
:::

![Slide 16: 2D-2D relative pose; the minimal case is 5 correspondences.](slide:w09/16)

![Slide 17: the essential matrix, the epipolar constraint and the linear system solved by SVD.](slide:w09/17)

### The scale problem

::: term Scale ambiguity | up to scale | unknown scale
From images of **one** moving camera you can recover rotation and the **direction** of translation, but **not its length**. Scaling the whole scene and the motion by any $s$ gives identical images: $\text{project}(p) = \text{project}(s\cdot p)$ (slide 28). `recoverPose` therefore returns $\Vert t\Vert = 1$, and triangulated depths share the same unknown factor. Monocular 2D-2D VO must get the scale from elsewhere: a known baseline (stereo), a known object size or distance, wheel odometry, GPS, or an **IMU** (slides 18, 26, 28).
:::

![Identical images from a small close scene and a big far scene: the scale cannot be seen.](diagram:vo_scale_ambiguity.png)

![Slide 18: E and therefore t are only up to scale.](slide:w09/18)

::: example Tiny worked example: fixing the scale
`recoverPose` gives $t = (-0.995, 0.015, 0.08)$ (unit length). Wheel odometry says the robot moved 0.50 m. Metric translation $= 0.50 \times t = (-0.498, 0.008, 0.04)$ m, and every triangulated point is also multiplied by 0.50.
:::

::: why Why does an IMU fix the scale? (slide 26 question)
An accelerometer measures **metric acceleration** (m/s², and gravity, whose size is known). Integrating it over the short time between frames gives a metric displacement to compare with the scale-free visual translation. A single camera sees only angles.
:::

@@recipe essential_recover_pose.py

---

## The three VO algorithms (slides 19–21)

::: steps Algorithm 1: VO from 2D-to-2D correspondences (monocular)
1. Capture new frame $I_k$.
2. Extract and match features between $I_{k-1}$ and $I_k$.
3. Compute the essential matrix for the image pair.
4. Decompose E into $R_k$ and $t_k$, and form $T_k$.
5. Compute the **relative scale** and rescale $t_k$ accordingly.
6. Concatenate: $C_k = C_{k-1} T_k$.
7. Repeat from 1.
:::

::: steps Algorithm 2: VO from 3D-to-3D correspondences (stereo)
1. Capture two stereo pairs $I_{l,k-1}, I_{r,k-1}$ and $I_{l,k}, I_{r,k}$.
2. Extract and match features between $I_{l,k-1}$ and $I_{l,k}$.
3. Triangulate matched features for each stereo pair.
4. Compute $T_k$ from the 3D features $X_{k-1}$ and $X_k$ (registration).
5. Concatenate: $C_k = C_{k-1}T_k$.
6. Repeat from 1.
:::

::: steps Algorithm 3: VO from 3D-to-2D correspondences (the Week 9 exercise)
1. **Once:** capture $I_{k-2}, I_{k-1}$, extract and match features, triangulate them.
2. **Each iteration:** capture $I_k$ → extract features and match/track with $I_{k-1}$ → compute the camera pose by **PnP** from the 3D-to-2D matches → triangulate all new matches between $I_k$ and $I_{k-1}$ → iterate.

In the exercise, tracking is `cv2.calcOpticalFlowPyrLK` (keep `status == 1` points and drop the same rows from the 3D array), the pose is `cv2.solvePnPRansac`, and the camera position is `-R.T @ tvec`.
:::

![Slide 19: 3D-3D.](slide:w09/19)

![Slide 20: 3D-2D.](slide:w09/20)

![Slide 21: 2D-2D.](slide:w09/21)

::: why Slide 22/23 questions: why are 2D-2D and 3D-2D better than 3D-3D?
- **3D-3D minimises error in 3D**, but triangulated 3D points are very uncertain in **depth** (the error grows with distance², because disparity becomes tiny far away). Those noisy depths go straight into the fit.
- **3D-2D and 2D-2D minimise reprojection error in the image**, where the measurements actually were made and where the noise is small and well behaved. This is also what the lecture's Algorithm 3 does.
- **Why is stereo VO better even with 2D-2D?** Stereo gives **metric scale** every frame (known baseline), so there is no scale drift and no relative-scale estimation step.
- **Improving VO:** more and better-spread features, windowed bundle adjustment, keyframes, extra sensors (IMU, GPS, wheel odometry, compass, laser).
:::

![Slide 22.](slide:w09/22)

---

## Drift: what happens over time

::: term Drift
The growing error of a trajectory obtained by **chaining** relative motions: $C_n = T_n T_{n-1}\cdots T_1 C_0$ (slide 24). Every $T_k$ carries a small error, and those errors (especially in rotation) compound, so the estimated position wanders further from the truth the longer you travel. Fixes: windowed bundle adjustment (local), loop closure (global), other sensors.
:::

![VO alone drifts; a loop closure in SLAM pulls the trajectory back.](diagram:vo_drift_loop.png)

![Slide 24: concatenating transformations; the fix is bundle adjustment over the last m poses.](slide:w09/24)

::: example Tiny worked example: chaining (slide 24's $C_n = T_n\cdots T_1 C_0$)
Two moves, each "1 m forward along x, no rotation": $T = \begin{bmatrix}I & (1,0,0)\\0&1\end{bmatrix}$. $C_2 = C_0 T_1 T_2$ puts the camera at $(2, 0, 0)$. If the first move also rotated 90° about z, the second "1 m forward" would go along the **new** forward direction, so the camera ends up at $(1, 1, 0)$, not $(2, 0, 0)$. Order matters.
:::

::: trap Which way round does T go?
`recoverPose`/`solvePnP` give the transform that maps points **from frame k−1 into frame k**. The **pose** of camera k in frame k−1 is its **inverse**. Chain poses (not point transforms) with $C_k = C_{k-1}T_k$. If the trajectory comes out moving backwards or spiralling, you chained the wrong one.
:::

::: term Pose uncertainty propagation | covariance propagation
Slide 40: $C_k = f(C_{k-1}, T_k)$, so its covariance is $\Sigma_k = J\begin{bmatrix}\Sigma_{k-1}&0\\0&\Sigma_{k,k-1}\end{bmatrix}J^\top = J_{C}\Sigma_{k-1}J_C^\top + J_T\Sigma_{k,k-1}J_T^\top$, where $J_C, J_T$ are the [[Jacobian|Jacobians]] of $f$ with respect to the previous pose and the new transform. **Camera-pose uncertainty always increases when concatenating transformations**, so keep each transform's uncertainty small.
:::

![Uncertainty grows with every chained transform.](diagram:vo_cov_growth.png)

![Slide 40 (Week 10).](slide:w10/40)

@@recipe vo_accumulate.py

---

## Bundle adjustment

::: term Bundle adjustment | BA
**Nonlinear least squares** over camera poses **and** 3D points together: find the poses (extrinsics) and point positions that minimise the total **reprojection error** of all observations (Week 10 slide 36):
$$\arg\min_{w,\,\theta}\ \sum_{f=1}^{F}\sum_{n=1}^{N} \big\Vert x^f_n - \pi(w_n;\ \theta^f)\big\Vert_2^2$$
"Bundles" are the bundles of light rays from each 3D point to the cameras. It is solved with **Levenberg-Marquardt**, needs a **good initial guess** (otherwise a [[local minimum]]), needs the Jacobian of the projection, and exploits the **sparsity** of the problem ("sparse bundle adjustment"). It is the backbone of all SLAM back-ends (slide 39).
:::

::: vars Every symbol in bundle adjustment (slide 36)
| Symbol | Meaning |
|---|---|
| $x^f_n$ | the observed 2D position of point $n$ in frame $f$ (pixels) |
| $w_n$ | 3D position of point $n$ (unknown, optimised) |
| $\theta^f$ | extrinsics (pose) of frame $f$ (unknown, optimised) |
| $\pi$ | projection function (applies pose and K, divides by depth) |
| $F, N$ | number of frames, number of points |
| $\rho$ (slide 37) | visibility: 1 if point $n$ is seen in frame $f$, else 0 |
:::

::: term Windowed bundle adjustment | local bundle adjustment | windowed BA
Bundle adjustment over only the **last m frames** (a sliding window) and the points they see (Week 9 slide 25, Week 10 slide 9). It is like pose optimisation but **also optimises the 3D points**. It reduces drift cheaply enough to run online. It still needs a good initialisation (the VO estimate) and uses Levenberg-Marquardt.
:::

![Slide 36 (Week 10): bundle adjustment.](slide:w10/36)

![Slide 25 (Week 9): windowed BA over the last m poses.](slide:w09/25)

![Slide 37: linearising the projection around the current estimate.](slide:w10/37)

![Slide 38: the Jacobian of the projection, with the orientation as axis-angle via Rodrigues.](slide:w10/38)

![Slide 39: comments, sparsity of A and b → sparse BA.](slide:w10/39)

::: term Sparse bundle adjustment | sparsity | sparse Jacobian
Each residual $x^f_n - \pi(w_n; \theta^f)$ is **one observation**: point $n$ seen by camera $f$. It depends **only on that camera's pose $\theta^f$ and that point's position $w_n$**. Its derivatives with respect to **every other** pose and **every other** point are **zero**. So each row (pair of rows: u and v) of the Jacobian has non-zero entries in just **one 6-column pose block and one 3-column point block**: the Jacobian (and $A = J^\top J$ in the normal equations $AX = b$, slide 39) is mostly zeros. Solvers exploit that block structure (e.g. by eliminating the points first: the Schur complement) instead of treating it as a dense matrix. That is **sparse bundle adjustment**. It is about **which** derivatives are zero, not about updating one camera at a time.
:::

![The Jacobian of a small bundle adjustment: each observation row touches one camera block and one point block; everything else is zero.](diagram:ba_sparsity.png)

::: example Tiny worked example: how sparse?
3 cameras, 4 points, every point seen by every camera: 12 observations × 2 rows = **24 rows**; unknowns $3\cdot6 + 4\cdot3 = $ **30 columns** → 720 entries. Each row has only $6 + 3 = 9$ non-zeros → $24\cdot9 = 216$ non-zero (30%). With 100 cameras and 10,000 points the non-zero fraction falls below 0.1%.
:::

---

## Visual-inertial odometry (VIO)

::: term Visual-inertial odometry | VIO | VINS
Estimating the state (**pose and velocity**) of an agent using only one or more cameras plus one or more **IMUs** attached to it (Scaramuzza & Zhang 2019, slide 27). Cameras are **slow and information-rich**; IMUs are **fast but noisy**; together they complement each other. The IMU makes **metric scale and gravity direction observable**.
:::

::: term IMU | inertial measurement unit | accelerometer | gyroscope
A sensor with an **accelerometer** (measures linear acceleration including gravity, m/s²) and a **gyroscope** (measures angular velocity, rad/s), typically at 100–1000 Hz. Integrating it gives motion over short times but drifts quickly because of noise and **biases**.
:::

::: term IMU bias | bias
A slowly changing offset in IMU readings (accelerometer bias $b_a$, gyroscope bias $b_g$). VIO estimates the biases as part of the state, because integrating even a tiny constant error gives position errors that grow with time².
:::

::: vars The VIO Kalman state (slide 28)
$X_i = [T^i_{w1},\ v^i_{w1},\ b^i_a,\ b^i_g]$ for frames $i = 1..N$:

| Symbol | Meaning |
|---|---|
| $T_{w1}$ | 6-DoF pose of the IMU in the world frame |
| $v_{w1}$ | velocity of the IMU in the world frame |
| $b_a$ | accelerometer bias |
| $b_g$ | gyroscope bias |
:::

::: term Loosely coupled | loose coupling
VIO where the camera pipeline first produces its own **pose estimate** (a full VO output), and a filter then fuses that pose with the IMU (slide 27, lower diagram). Simpler and modular, but loses information (the visual uncertainty is summarised in one pose).
:::

::: term Tightly coupled | tight coupling
VIO where raw **visual feature measurements** and IMU measurements go **into one estimator together** (slide 27, upper diagram). More accurate and robust, more complex.
:::

::: exam VIO examples as labelled on slide 29
| System | Coupling (as the slide says) |
|---|---|
| MSCKF (Multi-State Constraint Kalman Filter) | tightly |
| OKVIS (Open Keyframe-based Visual-Inertial SLAM) | tightly |
| ROVIO (Robust VIO, EKF-based) | tightly |
| VINS-Mono | loosely |
| SVO + MSF | loosely |

(In the research literature VINS-Mono is usually called tightly coupled; for this course, answer as the slide says.)
:::

![Slide 26: other sensors; why does an IMU give absolute scale?](slide:w09/26)

![Slide 27: VIO definition, loosely vs tightly coupled.](slide:w09/27)

![Slide 28: the VIO state; project(p) = project(s·p) for a single camera.](slide:w09/28)

![Slide 29.](slide:w09/29)

---

## SLAM

![Slides 10–11 (Week 10): formal definitions, VO / SfM / BA / VSLAM.](slide:w10/10)

::: term SLAM | simultaneous localization and mapping
Building a **map** of an unknown environment while **localising** in it at the same time. Each depends on the other: you need the map to localise and your pose to place map points. Visual SLAM does this with cameras and corrects drift with **loop closures**.
:::

::: term Loop closure
Recognising that the robot has returned to a **previously seen place** (e.g. with bag of words). This adds a constraint between **non-successive** poses (slide 16), which lets the optimiser remove the drift accumulated around the loop.
:::

::: term Bayes network | pose-landmark graph
SLAM drawn as a graph of random variables (slide 14): robot poses $x_t$, controls / movements $u_t$, map landmarks $m = \{m_1, m_2, \ldots\}$ and observations $z_t$. Arrows show causal relationships (the pose and the landmark cause the observation; the previous pose and the control cause the next pose).
:::

![Slide 14: the pose-landmark Bayes network.](slide:w10/14)

### Graph-based SLAM

::: term Graph-based SLAM | graph SLAM | pose graph | pose graph optimization
Represent the problem as a graph: **nodes** are robot poses (and landmark locations); **edges** are constraints from **odometry measurements** and **landmark observations** (slide 15). Then find the node configuration that **minimises the error introduced by the constraints**. Intuition (slide 16): each constraint is a soft elastic **spring**; minimise the total spring energy.
:::

::: vars The error of one observation edge (slide 17, 2D sensor)
$$\hat z_{ij}(x_i, x_j) = R_i^\top(x_j - t_i), \qquad e_{ij} = \hat z_{ij} - z_{ij} = R_i^\top(x_j - t_i) - z_{ij}$$
| Symbol | Meaning |
|---|---|
| $x_i$ | robot pose $i$ (with rotation $R_i$ and translation $t_i$) |
| $x_j$ | landmark $j$ position (world frame) |
| $\hat z_{ij}$ | **expected** observation: where landmark $j$ should appear in robot $i$'s own frame |
| $z_{ij}$ | the **actual** observation |
| $e_{ij}$ | error of that edge; the optimiser minimises $\sum e_{ij}^\top \Omega_{ij} e_{ij}$ ($\Omega$ = information = inverse covariance, i.e. the weight) |
:::

![Slide 15: graph-based SLAM.](slide:w10/15)

![Slide 16: constraints as springs.](slide:w10/16)

![Slide 17: the error of an observation.](slide:w10/17)

### 1D linear SLAM (slides 18–25)

Everything on a line. Robot poses $X_0, X_1, X_2$; one landmark $L_0$. Unknowns $x = [X_0, X_1, X_2, L_0]^\top$. Every measurement is one **linear** equation, i.e. one row of $Ax = b$:

| Measurement | Equation | Row of A | b |
|---|---|---|---|
| anchor: "X0 = −3" | $X_0 = -3$ | `[1, 0, 0, 0]` | −3 |
| odometry: "moved 5" | $X_1 - X_0 = 5$ | `[-1, 1, 0, 0]` | 5 |
| odometry: "moved 3" | $X_2 - X_1 = 3$ | `[0, -1, 1, 0]` | 3 |
| "X0 sees L0 at distance 10" | $X_0 - L_0 = -10$ | `[1, 0, 0, -1]` | −10 |
| "X1 sees L0 at distance 5" | $X_1 - L_0 = -5$ | `[0, 1, 0, -1]` | −5 |
| "X2 sees L0 at distance d" | $X_2 - L_0 = -d$ | `[0, 0, 1, -1]` | −d |

::: vars Every symbol in the 1D SLAM solution
$$x = (A^\top A)^{-1}A^\top b \qquad\text{or weighted:}\qquad x = (A^\top W A)^{-1}A^\top W b$$
| Symbol | Meaning | Shape |
|---|---|---|
| $A$ | one row per measurement, one column per unknown; entries are the coefficients | m×n |
| $x$ | unknown positions (poses and landmarks) | n |
| $b$ | measured values | m |
| $W$ | diagonal weights, **weight = 1/variance** of each measurement (more trusted → bigger) | m×m |
| $(A^\top A)^{-1}A^\top$ | the pseudo-inverse: least-squares solution when $A$ is not square |
:::

| Case | What changes | Result $[X_0, X_1, X_2, L_0]$ |
|---|---|---|
| 1 (slides 18–19) | only anchor + odometry: 3 equations, 3 unknowns, $x = A^{-1}b$ | $[-3, 2, 5]$ |
| 2 (slides 20–21) | add 3 landmark observations, consistent ($d = 2$): overdetermined, all satisfied | $[-3, 2, 5, 7]$ |
| 3 (slides 22–23) | X2 sees L0 at **1 (wrong)**: no exact solution; least squares spreads the error | $[-3, 2.125, 5.5, 6.875]$ |
| 4 (slides 24–25) | same as 3, with weight **5** on the last measurement | $[-3, 2.18, 5.71, 6.82]$ |

![Every measurement is a spring; least squares finds the lowest total energy.](diagram:slam_1d_springs.png)

![Slide 21: case 2, the consistent overdetermined problem.](slide:w10/21)

![Slide 23: case 3, an inconsistent measurement handled by least squares.](slide:w10/23)

![Slide 25: case 4, weighted. Note the W matrix: the 5 is a WEIGHT.](slide:w10/25)

::: trap "Variance 5" on slide 25 is used as a weight of 5
Slide 25 says "X₂ variance is 5", but its W matrix has **5** on the diagonal and its answer $[-3, 2.18, 5.71, 6.82]$ only comes out with **weight** 5. Weight = 1/variance, so if a question genuinely says "variance 5", use weight $1/5$, which gives $[-3, 2.05, 5.2, 6.95]$. Read carefully which one is meant, and check against the options.
:::

::: example Tiny worked example by hand: least squares with one conflict
Unknown $X_1$ (with $X_0 = 0$ fixed). Odometry says $X_1 = 4$; a landmark at known position 10 is seen at distance 5, so $X_1 = 5$. Rows: $[1]X_1 = 4$ and $[1]X_1 = 5$. $A^\top A = 2$, $A^\top b = 9$, so $X_1 = 4.5$: split evenly. With weight 3 on the landmark: $(1\cdot4 + 3\cdot5)/(1+3) = 4.75$, pulled toward the trusted measurement.
:::

::: exam A loop closure is just one more row, and it is supposed to disagree
A loop edge "$X_k - X_0 = m$" is a relative measurement like odometry: row with $-1$ under $X_0$, $+1$ under $X_k$, value $m$. If the odometry steps add up to something other than $m$, the equations **do not fit together; that is the point**. Drift made the chain wrong, and least squares finds the compromise. Nothing is wrong with the question.

**Shortcut for one loop with equal weights:** the discrepancy $D$ = (sum of odometry) − (loop measurement) is shared **equally by every edge in the loop**. With $n$ edges (odometry edges + the loop edge), each absorbs $D/n$: every odometry step shrinks by $D/n$ and the loop residual is $+D/n$. With unequal weights, the more trusted edges absorb less.
:::

::: example Tiny worked example: spreading a loop-closure discrepancy
Anchor $X_0 = 0$. Odometry: $X_1 - X_0 = 4$, $X_2 - X_1 = 4$, $X_3 - X_2 = 4$. Loop closure: $X_3 - X_0 = 9$. Equal weights.

1. Chaining the odometry gives $X_3 = 12$, but the loop says 9: discrepancy $D = 12 - 9 = 3$.
2. The loop has $n = 4$ edges (3 odometry + 1 loop), so each absorbs $3/4 = 0.75$.
3. Each step becomes $4 - 0.75 = 3.25$: $X_1 = 3.25$, $X_2 = 6.5$, $X_3 = 9.75$.
4. Check the residuals ($Ax - b$): odometry $-0.75, -0.75, -0.75$; loop $9.75 - 9 = +0.75$. All equal in size ✔.

Wrong answers you could fall for: keep the odometry exact and put all the error on the loop ($X_3 = 12$); or treat the loop as exact and squeeze only the odometry ($X_3 = 9$). In the recipe below, add the loop as `({"X0": -1, "X3": 1}, 9, 1.0)`.
:::

::: term Gauge freedom | anchor | gauge
If all constraints are **relative** (differences like $X_j - X_i$), adding the same constant to every position changes nothing, so the solution is not unique and $A^\top A$ is singular. A loop closure adds another relative constraint: it fixes relative drift **but not** the global position. You need an **anchor** (e.g. $X_0 = -3$, the first row above) to fix it.
:::

@@recipe slam_1d.py

---

## Nonlinear least squares: Gauss-Newton, gradient descent, Levenberg-Marquardt

Real SLAM and BA problems are **nonlinear** (rotations, projection), so they are solved iteratively from an initial guess (slides 26–35).

::: vars The problem (slide 26)
Measurement model $X = h(\theta)$ with $h: \mathbb{R}^m \to \mathbb{R}^n$; $X$ = measurement vector, $\theta$ = parameter vector. Residual $f(\theta) = h(\theta) - X$. Minimise $\Vert f(\theta)\Vert^2$ over all $\theta$. $J = \partial f/\partial\theta$ is the [[Jacobian]] (n×m).
:::

::: term Gauss-Newton | GN
Repeatedly **linearise** the residual at the current estimate, $f(\theta_i + \Delta) \approx f(\theta_i) + J\Delta$, and solve the resulting **linear** least-squares problem for the step:
$$J^\top J\,\Delta = -J^\top f \qquad \theta_{i+1} = \theta_i + \Delta$$
(slide 27). $J^\top J$ is an **approximation of the [[Hessian]]** (second derivatives) of the cost $\tfrac12\Vert f\Vert^2$, built from first derivatives only; that is what makes it Newton-like without computing second derivatives. **Fast (quadratic) convergence near the minimum**, but it can **overshoot** or diverge when the linearisation is poor, i.e. far from the minimum (slide 29 "failure").
:::

::: term Gradient descent | steepest descent
Step in the direction of **fastest descent** of the cost: $\lambda\Delta = -g_\theta = -J^\top f$ (slide 30). It always goes downhill, but **converges slowly** (zig-zags in narrow valleys), and needs a 1D line search in $\lambda$ for the step length.
:::

::: term Levenberg-Marquardt | LM | Levenberg-Marquadt | damping
A **mixture of Gauss-Newton and gradient descent** controlled by a damping parameter $\lambda$: $(J^\top J + \lambda I)\Delta = -J^\top f$ (or $\lambda\,\mathrm{diag}(J^\top J)$). It acts like **Gauss-Newton close to the minimum** (small $\lambda$, quadratic region) and like **gradient descent when improvement is difficult** (large $\lambda$). $\lambda$ controls both the GN/GD mix and the step length (slide 32). After a good step, decrease $\lambda$; after a bad step, reject it and increase $\lambda$. It is the most **robust** of the three (slide 35) and is used for BA and in `solvePnP(SOLVEPNP_ITERATIVE)`.
:::

![The same problem from the same start. GN takes huge jumps; GD crawls; LM is cautious when far and fast when close.](diagram:opt_gn_gd_lm.png)

![Slide 27: Gauss-Newton.](slide:w10/27)

![Slide 29: Gauss-Newton failure.](slide:w10/29)

![Slide 31: gradient descent.](slide:w10/31)

![Slide 32: Levenberg-Marquardt.](slide:w10/32)

![Slide 35: LM displays robustness.](slide:w10/35)

::: exam True or false: optimisers
| Statement | |
|---|---|
| Gauss-Newton can overshoot (diverge when far from the minimum) | **true** |
| Gradient descent suffers from slow convergence | **true** |
| Levenberg-Marquardt combines Gauss-Newton and gradient descent | **true** |
| Levenberg-Marquardt suffers from both of the above problems | **false**: it is designed to avoid them |
| All three need an initial guess and can end in a local minimum | **true** |
:::

::: example Tiny worked example: one Gauss-Newton step in 1D
Find $\theta$ with $\theta^2 = 4$: residual $f(\theta) = \theta^2 - 4$, Jacobian $J = 2\theta$. Start at $\theta_0 = 3$: $f = 5$, $J = 6$, step $\Delta = -J f / J^2 = -5/6$, so $\theta_1 = 2.167$. Next: $f = 0.694$, $J = 4.333$, $\Delta = -0.160$, so $\theta_2 = 2.006$. Fast near the answer.
:::

@@recipe gauss_newton_lm.py

---

## Modern visual SLAM systems (slides 41–45)

::: term Front end | frontend
The part of a SLAM system that turns **raw sensor data into a graph**: data association (frame-to-frame and multi-frame matching), **loop closure detection**, geometric initialisation (pose estimation, landmark triangulation) (slide 42).
:::

::: term Back end | backend
The part that, **given the graph with its constraints**, computes the poses and map points: filter-based estimation (EKF, particle filters) or least-squares optimisation (bundle adjustment, graph optimisation) over keyframes (slide 42).
:::

::: term Keyframe | keyframes
A selected frame kept for optimisation (not every frame). Bundle adjustment is expensive, so only informative frames (enough new view, enough shared features) become keyframes. This is what makes real-time BA possible (slide 43).
:::

::: term Bag of words | BoW | visual vocabulary
Describes an image by a **histogram of "visual words"**: feature descriptors quantised against a vocabulary learned offline (by clustering). Two images of the same place have similar histograms, so a database lookup finds **loop-closure candidates** quickly, independent of the current pose estimate (slide 43).
:::

::: term Co-visibility graph
A graph whose nodes are keyframes, with an edge between two keyframes when they **observe the same map points** (weighted by how many). It lets local mapping and loop closing work on only the relevant neighbourhood.
:::

::: term ORB-SLAM
A widely used open-source visual SLAM system (slide 44) built on ORB features, with **three parallel threads**: **tracking** (localise the camera every frame, decide when to insert a keyframe), **local mapping** (process new keyframes, run **local BA**) and **loop closing** (search for loops with every new keyframe, correct with the **essential graph**). It runs on monocular, stereo and RGB-D, e.g. on KITTI (slide 45).
:::

![Slide 41.](slide:w10/41)

![Slide 42: front end / back end.](slide:w10/42)

![Slide 43: keyframes, bags of words, co-visibility graph.](slide:w10/43)

![Slide 44: ORB-SLAM's three threads.](slide:w10/44)

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| 3D points + their pixels + K | camera pose / position, inlier count | [PnP recipe](#where-is-the-camera-camera-centre-vs-t) |
| Matched pixels in two images + K | relative R, translation direction | [essential matrix recipe](#the-scale-problem) |
| Matched 3D points in two frames | relative R, t | [Kabsch / RANSAC](06-point-cloud-registration.html#recipe-ransac-kabsch-on-pairs-with-outliers) |
| A list of relative transforms | final pose / trajectory | [chaining recipe](#drift-what-happens-over-time) |
| Poses / landmarks on a line with distances | positions by least squares | [1D SLAM recipe](#1d-linear-slam-slides-18-25) |
| A rotation in one representation | another representation, angle | [rotations recipe](#orientation-attitude-representations) |
| A nonlinear fit / "one GN step" | parameters, behaviour | [optimiser recipe](#nonlinear-least-squares-gauss-newton-gradient-descent-levenberg-marquardt) |

---

## Theory checklist (read before the exam)

Week 10's own sum-up (slides 46–47) lists the same topics: terminology, pose-landmark graph SLAM, linear 1D SLAM, non-linear optimisation, bundle adjustment, SLAM architecture, ORB-SLAM.

- [ ] VO: pose from the apparent motion of a static world; alternative to wheel odometry; ~1%; no map (≠ SLAM), no full structure (≠ SfM). SfM ⊃ VSLAM ⊃ VO.
- [ ] Rotation matrix (unique, no gimbal lock), Euler (minimal, intuitive, gimbal lock, order matters), axis-angle (minimal, no gimbal lock), quaternion (smooth interpolation, no geometric picture).
- [ ] Optical flow: $I_xu + I_yv + I_t = 0$ is one equation in two unknowns; LK assumes constant flow in a window (25 equations for 5×5); fails on edges (aperture) and for large motion → iterate / pyramid.
- [ ] 3D-3D: registration (3 points). 3D-2D: PnP (P3P: 3 points, up to 4 solutions; EPnP: n ≥ 4). 2D-2D: essential matrix, 5 points minimum, t only up to scale.
- [ ] Camera centre $C = -R^\top t$. Reprojection error = observed pixel − projected pixel.
- [ ] Monocular scale is unobservable: project(p) = project(s·p). An IMU (or stereo, odometry, known size) gives metric scale.
- [ ] 2D-2D and 3D-2D beat 3D-3D because they minimise image error, not noisy triangulated depth. Stereo gives scale.
- [ ] $C_n = T_n\cdots T_1 C_0$ → drift; uncertainty always grows when chaining. Windowed BA reduces it.
- [ ] BA: minimise reprojection error over poses and 3D points; LM; good initialisation; sparse.
- [ ] VIO: camera slow and rich, IMU fast and noisy; state = pose, velocity, biases; IMU makes scale and gravity observable; loosely vs tightly coupled; slide 29's examples.
- [ ] Graph SLAM: nodes = poses / landmarks, edges = odometry / observations; minimise spring energy; loop closures constrain non-successive poses.
- [ ] 1D SLAM: $x = (A^\top A)^{-1}A^\top b$; weighted $(A^\top WA)^{-1}A^\top Wb$, weight = 1/variance; you need an anchor.
- [ ] GN (fast near the minimum, can overshoot), GD (slow), LM (mix, λ controls the mix and step length, robust).
- [ ] Front end (data association, loop detection, initialisation) / back end (filter or optimisation). Keyframes, bag of words, co-visibility graph. ORB-SLAM: tracking, local mapping, loop closing.

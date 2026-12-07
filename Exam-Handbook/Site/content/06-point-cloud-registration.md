---
title: Point clouds, pose & registration (ICP, Kabsch, RANSAC, FPFH)
nav_title: "06 · Point-cloud registration"
section: Topics
decks: [w05]
order: 6
summary: "Week 5. How to find the rotation and translation that line up two 3D scans: ICP for the fine step, 3D descriptors + RANSAC for the rough step, Kabsch inside both. Every term, every symbol, a tiny example for each idea."
keywords: "week 5 point cloud registration pose estimation ICP iterative closest point Kabsch Procrustes SVD RANSAC FPFH PFH spin image open3d fitness inlier_rmse voxel normal"
---

::: tip How to use this page
Read **[At a glance](#at-a-glance)** first (two minutes). Then jump to whatever the question is about using the right-hand table of contents or search (⌘K / Ctrl K). Dotted <a class="term">teal words</a> are defined terms: hover them to see the definition. Every slide image links to the full slide deck.
:::

## At a glance

**The problem.** You have two 3D scans of the same object or scene, taken from different places. You want the **rotation** and **translation** that move one scan onto the other. That rotation + translation is called the [[pose]]. Finding it is called [[registration]].

**The lecture's answer** comes in two stages (slide 12 and the summary slide 39):

1. **[[Global alignment]] (rough):** compute a 3D [[feature descriptor]] ([[spin image]], [[PFH]] or [[FPFH]]) at many points, match descriptors between the scans, and use [[RANSAC]] to find a pose that most matches agree with. This works from **any** starting position.
2. **[[Local alignment]] (precise):** starting from the rough pose, run [[ICP]]. ICP repeatedly pairs every point with its nearest neighbour in the other scan and solves for the best rigid transform with the [[Kabsch algorithm]]. It is precise but needs a good start.

**Kabsch** is the closed-form "given matched pairs, what is the best rotation and translation?" solver. ICP calls it **every iteration**, and RANSAC calls it on **every sample**.

![The whole pipeline used in the Week 5 exercise (Open3D). v = voxel size.](diagram:reg_pipeline.png)

![Lecture summary slide: global (descriptors + RANSAC) then local (ICP + Kabsch).](slide:w05/39)

| If the exam question says… | It is about | Go to |
|---|---|---|
| "ICP", "closest point", "converge", "initial pose" | Local alignment | [ICP](#icp-iterative-closest-point) |
| "given pairs", "corresponding points", "SVD", "centroid", "rotation from matches" | Kabsch | [Kabsch](#kabsch-algorithm-procrustes-analysis) |
| "some pairs are wrong", "outliers", "triples", "consensus" | RANSAC + Kabsch | [RANSAC in 3D](#ransac-in-3d) and [recipe](#recipe-ransac-kabsch-on-pairs-with-outliers) |
| "spin image", "PFH", "FPFH", "descriptor", "rough alignment" | Global alignment | [3D descriptors](#global-alignment-3d-feature-descriptors) |
| "fitness", "inlier RMSE", "which registration is better" | Quality metrics | [Fitness vs RMSE](#judging-a-registration-fitness-and-inlier-rmse) |
| "4×4", "inverse", "compose", "frame" | Transform algebra | [Transforms](#rigid-transforms-in-detail) |

---

## Basic vocabulary

::: term Point cloud | point clouds | cloud
A set of 3D points $\{(x_i, y_i, z_i)\}$, usually from a LiDAR, a depth camera (RGB-D) or stereo. In NumPy it is an array of shape **(N, 3)**: one **row** per point, columns x, y, z. A cloud may also carry a colour and a [[normal]] per point. There is **no grid** (unlike an image), so "neighbours" must be searched for.
:::

::: term Pose | 6-DoF pose
The **rotation + translation** that maps one point cloud (model) onto another point cloud of the same object or scene (fully or partially overlapping). Equivalently (Szeliski, quoted on slide 8): *"determining a camera's position relative to a known 3D object or scene."* In 3D a pose has **6 degrees of freedom**: 3 for rotation and 3 for translation.
:::

![Slide 8: the lecture's definition of pose.](slide:w05/8)

::: term Degrees of freedom | DoF
The number of independent numbers you need to describe something. A 3D rotation has 3 (for example, roll, pitch and yaw), a 3D translation has 3 (x, y, z), so a 3D rigid pose has **6**. A 2D rigid pose has 3 (one angle + x, y).
:::

::: term Registration | point cloud registration | alignment
Finding the [[pose]] that brings two point clouds of the same object into the same coordinate frame, so that the overlapping parts lie on top of each other. The lecture splits it into [[global alignment]] (rough) and then [[local alignment]] (precise).
:::

::: term Rigid transform | rigid transformation | rigid-body transform
A transform that only **rotates and translates**: distances and angles between points are unchanged. It cannot scale, shear or mirror. Written $q = R\,p + t$.
:::

![A rigid transform: the shape keeps its size and handedness, it is only turned and moved.](diagram:reg_rigid_transform.png)

::: vars Every symbol in  q = R p + t
| Symbol | Meaning | Shape | Units |
|---|---|---|---|
| $p$ | a point in the **source** cloud (model 1), written as a column vector $(x, y, z)^\top$ | 3×1 | metres (or whatever the data uses) |
| $q$ | the **same physical point** expressed in the **target** cloud's frame (model 2) | 3×1 | same as $p$ |
| $R$ | [[rotation matrix]]: turns the point about the origin | 3×3 | none |
| $t$ | [[translation vector]]: shifts the point after rotating | 3×1 | same as $p$ |
:::

::: term Rotation matrix
A 3×3 matrix $R$ with $R^\top R = I$ (its columns are perpendicular unit vectors) and $\det R = +1$. Multiplying a point by $R$ turns it about the origin. Its inverse is just its transpose: $R^{-1} = R^\top$. If $\det R = -1$ the matrix is a **[[reflection]]** (a mirror image), not a rotation.
:::

::: term Translation vector
The 3-vector $t = (t_x, t_y, t_z)$ added after rotating. In $q = Rp + t$ it is **where the source origin ends up in the target frame**. It is *not* in general "where the camera is": see [[camera centre]].
:::

::: term Reflection | mirror | improper rotation
A matrix with $R^\top R = I$ but $\det R = -1$. It mirrors space, like seeing your left hand become a right hand. No physical motion can do that, so a registration result must never contain one. The SVD step in Kabsch can produce one when the data are noisy or nearly flat, so Kabsch includes a **determinant check** that flips it back.
:::

![Mirror vs rotation. The red shape cannot be reached from the orange one by turning it.](diagram:reg_reflection.png)

::: term Homogeneous transform | 4x4 transform | transformation matrix
The rotation and translation packed into one 4×4 matrix
$T = \begin{bmatrix} R & t \\ 0\;0\;0 & 1 \end{bmatrix}$. A point is written with a 1 appended, $\tilde p = (x, y, z, 1)^\top$, and then $\tilde q = T\tilde p$. Its advantage is that chaining transforms becomes plain matrix multiplication. Open3D's `result.transformation` is one of these.
:::

::: term Correspondence | correspondences | pair | match
A claimed pair $(p_i, q_i)$: "point $p_i$ in the source and point $q_i$ in the target are the **same physical point**". In ICP they come from [[nearest neighbour]] search; in global alignment they come from matching [[feature descriptor|descriptors]]; in an exam CSV they may simply be given row by row. Some correspondences can be wrong ([[outlier|outliers]]).
:::

::: term Normal | surface normal | normals
The unit vector perpendicular to the surface at a point, i.e. the direction the local surface patch faces. A point cloud has no surface, so normals are **estimated**: take the neighbours within a radius, fit a plane (PCA of the neighbours), and use the plane's perpendicular direction (the smallest-variance [[principal component]]). Open3D: `pcd.estimate_normals(KDTreeSearchParamHybrid(radius=…, max_nn=…))`. Normals are needed by [[point-to-plane]] ICP, [[spin image|spin images]], [[PFH]] and [[FPFH]].
:::

::: term Principal component
A direction of greatest (or least) spread in a set of points, found as an eigenvector of their covariance matrix. For normal estimation you take the direction with the **smallest** spread. (Full treatment: [PCA in chapter 09](09-classification-pca-detection.html#dimensionality-reduction-and-pca-slides-12-17).)
:::

::: why Why 3D point clouds at all? (slide 6)
- The world is 3D: objects are not fully described by 2D images, and 3D geometry and shape often matter (for grasping, inspection, AR, map building; slide 10).
- **But** 3D operations are computationally heavy, and **SIFT/SURF and other image descriptors do not work on point clouds.** That is why 3D needs its own descriptors (spin images, PFH, FPFH).
:::

![Slide 6.](slide:w05/6)

---

## Rigid transforms in detail

You will constantly need to **apply**, **invert** and **chain** transforms. Getting the direction wrong is the most common numerical mistake.

### Reading the direction of a transform

Name every transform after what it does: $T_{BA}$ ("B from A") takes a point written in frame A and gives the same point written in frame B:
$$\tilde p_B = T_{BA}\,\tilde p_A$$

![Chaining transforms: read right to left.](diagram:reg_frames.png)

| Operation | Formula | NumPy (rows = points) |
|---|---|---|
| Apply to one point | $q = R p + t$ | `q = R @ p + t` |
| Apply to N points stored as rows (N×3) | each row $q_i^\top = p_i^\top R^\top + t^\top$ | `Q = P @ R.T + t` |
| Inverse ("A from B") | $R^{-1} = R^\top,\; t^{-1} = -R^\top t$ | `R.T`, `-R.T @ t` |
| Chain: first A→B, then B→C | $T_{CA} = T_{CB}\,T_{BA}$ | `T_CA = T_CB @ T_BA` |
| Rotation angle | $\theta = \arccos\big((\operatorname{trace} R - 1)/2\big)$ | `np.degrees(np.arccos((np.trace(R)-1)/2))` |

::: trap Rows vs columns
Maths on the slides uses **column** vectors: $q = Rp + t$. NumPy data has **one point per row**, so the same thing is `Q = P @ R.T + t`. Writing `P @ R` instead applies $R^\top$, the **inverse** rotation, and you get the wrong answer while everything still "runs".
:::

::: trap `cloud.transform(T)` changes the cloud in place
In Open3D, `pcd.transform(T)` modifies `pcd` itself and returns it. If you still need the original, `copy.deepcopy(pcd)` first. That is why the instructor's `draw_registrations` deep-copies.
:::

::: tip Camera position is not t
For a world → camera pose $x_{cam} = RX + t$, the camera's position in the world is the [[camera centre]] $C = -R^\top t$, not $t$. Full picture on the [VO page](10-visual-odometry-slam.html#where-is-the-camera-camera-centre-vs-t).
:::

@@recipe transforms_4x4.py

---

## Registration = global, then local

![Slide 12: registration needs two steps.](slide:w05/12)

::: term Global alignment | rough alignment | coarse alignment
The first registration step. It brings two clouds into **rough** alignment **from any starting pose**, without needing an initial guess. Course method: compute 3D [[feature descriptor|descriptors]] → match them → [[RANSAC]] with [[Kabsch algorithm|Kabsch]] on 3 pairs at a time.
:::

::: term Local alignment | fine alignment | refinement
The second registration step. **Starting from a rough initial alignment**, it finds the exact, precise alignment. Course method: [[ICP]]. It can only fix small errors: if the start is too far off, it converges to a wrong pose ([[local minimum]]).
:::

::: exam What each step does in the registration pipeline
| Step | Input | Job | Output |
|---|---|---|---|
| Descriptors (FPFH, spin images) | each cloud (with normals) | describe each point's neighbourhood | one feature vector per point |
| Matching | the two sets of descriptors | pair points with similar descriptors | **tentative** matches, **many false** |
| **RANSAC + Kabsch** | the tentative matches | try many 3-pair hypotheses, keep the pose **most other matches agree with** (consensus); false matches are **ignored**, not averaged in | a **coarse** rigid pose |
| ICP | the coarse pose + both clouds | nearest-neighbour pairs, Kabsch, repeat | the **precise** pose |

RANSAC does **not** average all matches (one wrong match would drag an average), compute normals, build the k-d tree (that serves ICP's nearest-neighbour search) or label points.
:::

::: exam Order matters
**Global first, local second.** Any statement claiming local alignment comes first is **false**: local alignment (ICP) needs the rough pose that global alignment provides.
:::

---

## ICP (Iterative Closest Point)

::: term ICP | iterative closest point
The local alignment algorithm of Besl & McKay (1992). It repeats four steps until the error stops changing:

1. For **each** point $p$ in model 1 (source), find the **nearest** point $q$ in model 2 (target).
2. Use all those pairs $(p, q)$ to estimate the transformation from model 1 to model 2 (with [[Kabsch algorithm|Kabsch]]).
3. Apply that transformation to the points of model 1.
4. Repeat steps 1–3 until [[convergence]] or a stop criterion is met.

It needs **no** descriptors and **no** known pairs, but it does need the clouds to start **roughly aligned**.
:::

![Slide 14: the local alignment question. Two models that are almost aligned: what transformation fully aligns them?](slide:w05/14)

![Slide 15: the four ICP steps exactly as the lecture states them.](slide:w05/15)

### What it looks like

![Slide 16: the lecture's ICP demo (a video in the original slides), showing a scan being aligned iteratively in software.](slide:w05/16)

![Four real ICP iterations. Grey lines are the nearest-neighbour pairs used in that iteration. Early pairs are mostly wrong, but the Kabsch fit to them still moves the source in the right direction. With better alignment the pairs get better, and so on.](diagram:reg_icp_iterations.png)

### Every symbol in ICP

::: vars What ICP minimises in each iteration
$$\min_{R,\,t}\;\sum_{i=1}^{N} \big\Vert \,R\,p_i + t - q_{j(i)}\big\Vert ^2$$

| Symbol | Meaning |
|---|---|
| $p_i$ | the $i$-th source point, **already moved** by the transform estimated so far |
| $N$ | number of source points (after any downsampling and rejection of far pairs) |
| $j(i)$ | index of the target point nearest to $p_i$: $j(i) = \arg\min_j \Vert p_i - q_j\Vert $ |
| $q_{j(i)}$ | that nearest target point. It is the "partner" for this iteration only |
| $R, t$ | the **incremental** rotation and translation solved this iteration (by Kabsch) |
| $\Vert \cdot\Vert $ | Euclidean length of a vector |
:::

::: term Nearest neighbour | closest point | nearest neighbor
For a query point, the point of the other cloud at the smallest Euclidean distance. ICP step 1 uses it as a **guess** for the correspondence. The guess is wrong when the clouds are far apart, which is why ICP needs a good start.
:::

::: term k-d tree | kd-tree | KDTree
A data structure that recursively splits space along one coordinate axis at a time (x, then y, then z, …), like a binary search tree for points. It makes nearest-neighbour search roughly $O(\log M)$ per query instead of $O(M)$. **Slide 19:** with X points in model 1 and Y in model 2, brute force needs **X·Y** distance computations; k-d trees speed this up significantly. Open3D's `KDTreeSearchParamHybrid(radius, max_nn)` means "neighbours within `radius`, but at most `max_nn` of them".
:::

![Slide 19: the brute-force cost and the k-d tree fix.](slide:w05/19)

::: term Convergence | converge | stop criterion
ICP stops when the change in error (or in the transform) between iterations is below a tolerance, or after a maximum number of iterations. **Converging does not mean converging to the right answer:** see [[local minimum]].
:::

::: term Local minimum | local minima | wrong convergence
A pose where ICP's error cannot be reduced by small moves, even though a much better pose exists further away. ICP only "looks downhill" from where it starts, so a bad initial pose leads it into the wrong valley. This is why **global alignment comes first**.
:::

![Same clouds, same ICP. The only difference is the start. Right: ICP "converges" happily to a wrong pose.](diagram:reg_icp_local_minimum.png)

::: term Deterministic
Gives the same output every time for the same input. **ICP is deterministic**: there is no randomness in nearest neighbours or in Kabsch. **RANSAC is not** (random samples), unless you fix the random seed.
:::

### Why does ICP run Kabsch at every iteration? (slide 23 question)

![Slide 23: the lecture's own question.](slide:w05/23)

::: answer Answer
Because the **pairs change** every iteration. After moving the source, each source point has a (usually different) nearest target point, and the old transform was only optimal for the old pairs. Kabsch is the closed-form solution for the **current** pairs, so it has to be re-run each time. ICP alternates two things: (1) fix the transform and choose pairs; (2) fix the pairs and solve the transform (Kabsch).
:::

### Point-to-point vs point-to-plane

::: term Point-to-point | point-to-point ICP
The ICP variant that minimises the full 3D distance $\Vert Rp + t - q\Vert ^2$ between paired points. Its solution step is Kabsch. Open3D: `TransformationEstimationPointToPoint(False)` (`False` = no scaling).
:::

::: term Point-to-plane | point-to-plane ICP
The ICP variant that minimises only the part of the error **along the target's [[normal]]**: $\big((Rp + t - q)\cdot n_q\big)^2$. A point may slide along the surface without penalty. It usually converges in fewer iterations on smooth surfaces, needs **target normals**, and has no closed form (it is linearised and solved by least squares). Open3D: `TransformationEstimationPointToPlane()`.
:::

![The point-to-plane error is the green arrow (the part along the normal), not the full black arrow.](diagram:reg_point_to_plane.png)

::: vars Symbols in the point-to-plane error
| Symbol | Meaning |
|---|---|
| $p$ | source point (after current transform) |
| $q$ | its nearest target point |
| $n_q$ | unit normal of the target surface at $q$ |
| $(p-q)\cdot n_q$ | dot product = signed distance from $p$ to the tangent plane at $q$ |
:::

### True or false: ICP facts

::: exam True or false? Facts about ICP and Kabsch
| Statement | | Why |
|---|---|---|
| ICP is deterministic | **true** | No random step: same input → same output. (RANSAC is random.) |
| ICP converges to the right pose from any starting pose | **false** | A bad start leads to a [[local minimum]]. That is why global alignment comes first. |
| ICP needs known correspondences | **false** | It guesses them with nearest neighbours each iteration. |
| ICP is used inside the Kabsch algorithm | **false** | The reverse: Kabsch is the solver inside each ICP iteration. |
| In ICP the same cloud (the source, model 1) is moved every iteration | **true** | The target stays fixed (slide step 3). |
| ICP uses spin images or FPFH to find its transforms | **false** | Descriptors are for **global** alignment; ICP pairs by nearest neighbour. |
| ICP is robust to outliers | **false** | Every pair counts in the least-squares fit, so far-off points pull the result. |
| Kabsch and Procrustes analysis are interchangeable names for the transform step | **true** | The slides say "Kabsch algorithm / Procrustes analysis". |
| Kabsch is used in both global and local alignment | **true** | RANSAC calls it for every 3-pair sample; ICP for every iteration. |
| k-d trees speed up ICP's nearest-neighbour search | **true** | Brute force costs X·Y distance computations (slide 19). |
| Point-to-plane ICP needs normals | **true** | For the target surface. |
:::

---

## Kabsch algorithm (Procrustes analysis)

::: term Kabsch algorithm | Kabsch | Procrustes analysis | Procrustes | orthogonal Procrustes
The closed-form (no iterations) solution to: *"given N matched pairs $(p_i, q_i)$, find the rotation $R$ and translation $t$ that minimise $\sum_i \Vert R p_i + t - q_i\Vert ^2$."* Steps: subtract the [[centroid|centroids]], build the 3×3 [[cross-covariance matrix]], take its [[SVD]], read off $R$ (with a [[reflection]] fix), then $t$ from the centroids. **It needs the pairs to be known and correct**: with wrong pairs, wrap it in [[RANSAC]].
:::

![Slide 22: Kabsch as written in the lecture. Note the R = UVᵀ convention, explained in the trap box below.](slide:w05/22)

### The steps, with a picture

![The four Kabsch steps on real numbers.](diagram:reg_kabsch_steps.png)

::: steps Kabsch, step by step
1. **Centroids.** $c_p = \frac1N\sum_i p_i$, $\;c_q = \frac1N\sum_i q_i$.
2. **Centre** both sets so their centroids sit at the origin: $p_i' = p_i - c_p$, $\;q_i' = q_i - c_q$. Now only a rotation separates them.
3. **Cross-covariance:** $H = \sum_i p_i'\,{q_i'}^\top$, a 3×3 matrix. In NumPy with points as rows: `H = (P - cp).T @ (Q - cq)`.
4. **SVD:** $H = U S V^\top$.
5. **Rotation:** $R = V\,D\,U^\top$ with $D = \operatorname{diag}(1, 1, \det(VU^\top))$. The $D$ makes $\det R = +1$ (no mirror).
6. **Translation:** $t = c_q - R\,c_p$ (moves the rotated source centroid onto the target centroid).
:::

::: vars Every symbol in Kabsch
| Symbol | Meaning | Shape |
|---|---|---|
| $p_i, q_i$ | the $i$-th matched pair: source point and the target point it should land on | 3×1 each |
| $N$ | number of pairs (at least 3, not all on one line) | scalar |
| $c_p, c_q$ | [[centroid|centroids]] (means) of the source and target points | 3×1 |
| $p_i', q_i'$ | centred points | 3×1 |
| $H$ (slides: $C_{pq}$) | cross-covariance matrix of the centred pairs | 3×3 |
| $U, V$ | orthogonal matrices from the SVD (left and right singular vectors) | 3×3 |
| $S$ | diagonal matrix of singular values (how strongly the data constrain each axis) | 3×3 |
| $D$ | reflection-fix matrix: identity, except $-1$ in the last slot if $\det(VU^\top) = -1$ | 3×3 |
| $R, t$ | the answer: $q_i \approx R p_i + t$ | 3×3, 3×1 |
:::

::: term Centroid | centroids | mean point
The average of a set of points, $c = \frac1N\sum_i p_i$: the "centre of mass" if every point weighs the same. In Kabsch, subtracting the centroids removes the translation so that the rotation can be solved on its own.
:::

::: term Cross-covariance matrix | C_pq
In Kabsch: $H = \sum_i p_i' {q_i'}^\top$ (3×3). Entry $(a, b)$ measures how coordinate $a$ of the centred source points co-varies with coordinate $b$ of the centred target points. All the rotation information is in this matrix.
:::

::: term SVD | singular value decomposition
Any matrix can be written $H = U S V^\top$ with $U, V$ orthogonal (rotations or reflections) and $S$ diagonal with non-negative entries (singular values). NumPy: `U, S, Vt = np.linalg.svd(H)`. **Note:** NumPy returns $V^\top$ (`Vt`), not $V$, so $V$ = `Vt.T`.
:::

::: trap The slide formula gives the inverse rotation
Slide 22 writes $C_{pq} = \sum p' q'^\top = USV^\top$ and **$R = UV^\top$**. With $C_{pq}$ defined that way, the rotation that maps $p$ onto $q$ is $VU^\top$. The slide's $UV^\top$ is its transpose, i.e. the **inverse** ($q \to p$). Both conventions appear in textbooks, depending on whether $C$ is $\sum p'q'^\top$ or $\sum q'p'^\top$.

- **Theory question:** recognise the slide's steps (centre → covariance → SVD → R from U and V → $T = c_q - R c_p$). Don't fight the slide.
- **Code:** use `R = Vt.T @ D @ U.T` with `H = (P-cp).T @ (Q-cq)`, then **check** by applying it: `np.allclose(P @ R.T + t, Q, atol=…)`.
:::

::: trap Forgetting the determinant check
Without $D$, noisy or nearly planar data can give $\det R = -1$, a mirror image. Always check `np.linalg.det(R)` is $+1$.
:::

::: tip Minimum number of pairs
A 3D rigid transform has 6 [[degrees of freedom]], and each pair gives 3 equations, so **3 non-collinear pairs** is the minimum (2 pairs leave a rotation about the line through them undetermined). In 2D: 2 pairs. This is why 3D RANSAC samples **3** pairs.
:::

### Recipe: Kabsch on known pairs

@@recipe kabsch_known_pairs.py

---

## Global alignment: 3D feature descriptors

![Slide 28: we cannot use ICP if the initial poses are too different, so match 3D "features".](slide:w05/28)

::: term Feature descriptor | descriptor | 3D descriptor | 3D feature descriptor
A vector of numbers summarising the **local shape around a point**, designed so that the same surface spot in two scans gives (nearly) the same vector **regardless of the scans' poses**. Matching descriptors (nearest neighbour in descriptor space) gives candidate [[correspondence|correspondences]] without any initial alignment. It is the 3D counterpart of SIFT, which does not work on point clouds.
:::

### Spin images

::: term Spin image | spin images
A 3D descriptor (Johnson & Hebert, 1999). Take a point $p$ with normal $n$. Imagine a 2D grid attached to the normal axis and **spin it around the normal**. Every neighbouring point falls into one grid cell as the grid sweeps past, and the count in each cell is accumulated. The descriptor is that 2D grid of counts, an "image". Spinning removes the dependence on the rotation about the normal.
:::

::: vars The two coordinates of a neighbour x in the spin image of (p, n)
| Symbol | Formula | Meaning |
|---|---|---|
| $\beta$ | $n \cdot (x - p)$ | **height** of $x$ above the tangent plane, measured along the normal (grid row) |
| $\alpha$ | $\sqrt{\Vert x-p\Vert ^2 - \beta^2}$ | **radial distance** of $x$ from the normal axis (grid column) |
:::

![Slide 29: spin images.](slide:w05/29)

![Slide 30: building a spin image by spinning the grid around the normal.](slide:w05/30)

### PFH (Point Feature Histograms)

::: term PFH | point feature histogram | point feature histograms
A 3D descriptor (Rusu et al., 2008). For **every pair** of points within radius $r$ of the query point, compute 3 angles $(\alpha, \phi, \theta)$ (and optionally their distance $d$) describing how the two normals are oriented relative to each other and to the line between the points. Bin all these triplets (or quadruplets) into one multi-dimensional histogram. Cost $O(n\,k^2)$ for $n$ points with $k$ neighbours each (all pairs of neighbours).
:::

![Slide 31: PFH. The three angles are computed for all pairs within radius r.](slide:w05/31)

::: vars Every symbol in the PFH angles (slide 31)
For a pair of points $p_s$ (source) and $p_t$ (target) with normals $n_s, n_t$, build a local frame (the "Darboux frame") at $p_s$:

| Symbol | Formula | Meaning |
|---|---|---|
| $d$ | $\Vert p_t - p_s\Vert $ | distance between the two points |
| $u$ | $n_s$ | first axis = source normal |
| $v$ | $u \times \frac{p_t - p_s}{d}$ | second axis, perpendicular to $u$ and to the connecting line |
| $w$ | $u \times v$ | third axis |
| $\alpha$ | $\arccos(v \cdot n_t)$ | tilt of the target normal relative to $v$ |
| $\phi$ | $\arccos\big(u \cdot \frac{p_t - p_s}{d}\big)$ | angle between the source normal and the connecting line |
| $\theta$ | $\arctan(w \cdot n_t,\; u \cdot n_t)$ | twist of the target normal around $u$ |

They depend only on the **relative** geometry, so they do not change when the whole cloud is rotated or moved. That is what makes them usable for matching.
:::

### FPFH (Fast Point Feature Histograms)

::: term FPFH | fast point feature histogram | fast point feature histograms
A faster simplification of [[PFH]] (Rusu et al., 2009) that **reduces computational complexity** from $O(nk^2)$ to $O(nk)$ while **retaining most of PFH's discriminative power**.

1. For each point, compute the angles only between **the point and each of its own neighbours** (not all neighbour pairs). This gives the "simplified PFH" (SPFH).
2. The point's FPFH = its own SPFH + a distance-weighted average of its neighbours' SPFHs: $\text{FPFH}(p) = \text{SPFH}(p) + \frac{1}{k}\sum_{i=1}^{k}\frac{1}{\omega_i}\,\text{SPFH}(p_i)$, where $\omega_i$ is the distance to neighbour $p_i$.

In Open3D it is a **33-dimensional** vector per point (3 angles × 11 bins). The Week 5 solution uses feature radius = **5 × voxel size** and normal radius = **2 × voxel size**.
:::

![Slide 32: FPFH algorithm as stated in the lecture.](slide:w05/32)

![Slide 33: FPFH examples.](slide:w05/33)

::: exam Key facts: 3D descriptors
- **SIFT/SURF do not work on point clouds** (slide 6).
- **Spin image** = spin a 2D grid around the normal, count points per bin; the descriptor is that 2D image.
- **PFH** = 3 angles (+ distance) for all pairs within radius r, binned in a histogram.
- **FPFH** = simplified PFH: lower complexity, keeps most discriminative power, uses each point plus its neighbours' SPFH.
- All three need **normals**.
- Descriptors are for **global** alignment, not for ICP.
:::

---

## RANSAC in 3D

![Slide 35: matching 3D features gives many false matches. Fancier descriptors bring only a small gain for a big cost, so use an algorithm robust to outliers.](slide:w05/35)

::: term RANSAC | random sample consensus
A robust fitting method: repeatedly (1) pick a **minimal random sample** of data, (2) fit the model to just that sample, (3) count how many of **all** data agree with it ([[inlier|inliers]]); keep the model with the most inliers, then refit it on all of its inliers. It tolerates a large fraction of wrong data because a sample containing no outliers eventually turns up. For 3D registration: the data are descriptor [[correspondence|matches]], the minimal sample is **3 pairs**, and the model fit is [[Kabsch algorithm|Kabsch]]. (General RANSAC and its iteration formula are on the robust-fitting page.)
:::

![Slide 36: why RANSAC: matching 3D features gives many false matches. RANSAC uses model 1 and model 2 (points with normals) plus the feature matches (with many outliers) to estimate the rough pose difference.](slide:w05/36)

![Slide 37: RANSAC in 3D exactly as the lecture describes it.](slide:w05/37)

::: steps RANSAC for registration, step by step (slide 37)
1. Randomly choose **3 pairs** of matched points.
2. Estimate the relative pose from those 3 pairs (Kabsch).
3. Apply that transform and assess its "validity": the **number of inliers**, i.e. matched pairs whose distance became small after applying the transform (or the sum of distances).
4. Keep the transformation with the most inliers.
5. Repeat random sampling. At the end, refit Kabsch on all inliers of the best model.
:::

![Left: matches, some wrong. Middle: a sample containing a wrong pair gives a pose that almost nothing agrees with. Right: a clean sample gives a pose most pairs agree with (green).](diagram:reg_ransac_pairs.png)

::: term Inlier | inliers
A data item that agrees with the current model within a threshold. For registration: a pair $(p_i, q_i)$ with $\Vert R p_i + t - q_i\Vert  <$ threshold.
:::

::: term Outlier | outliers
A data item that does not fit the model, here a wrong correspondence (bad descriptor match, or a "bad pair" in an exam CSV). Least-squares methods like Kabsch and ICP are badly affected by outliers; RANSAC is designed to ignore them.
:::

::: term Consensus set | consensus
The set of inliers of a candidate model. "Prefer higher consensus" = prefer the model with more inliers.
:::

::: vars How many RANSAC iterations? (needed for exam questions)
$$k = \frac{\log(1-p)}{\log\!\big(1-w^{s}\big)}$$
| Symbol | Meaning |
|---|---|
| $k$ | number of iterations (random samples) needed; round **up** |
| $p$ | desired probability that at least one sample is outlier-free (e.g. 0.99) |
| $w$ | fraction of inliers among all data |
| $s$ | sample size: **3** for 3D rigid registration, 2 for a 2D line, 4 for a homography |

$k$ does **not** depend on how many data points there are (so doubling the dataset does not change it).
:::

### Recipe: RANSAC + Kabsch on pairs with outliers

Use this when the question hands you matched rows and says some are wrong. Do **not** reach for FPFH / Open3D here: the pairs are already given.

@@recipe ransac_kabsch_pairs.py

---

## Judging a registration: fitness and inlier RMSE

These are the two numbers Open3D prints for every registration result (Week 5 exercise). They are easy to misread.

::: term Correspondence distance threshold | max_correspondence_distance | distance threshold
The largest distance at which a source point and its nearest target point still count as a pair. Pairs further apart are ignored, both when fitting and when scoring. The Week 5 solution uses $1.5\times$ the voxel size for RANSAC. **Fitness and RMSE are only comparable at the same threshold.**
:::

::: term Fitness | fitness score
$$\text{fitness} = \frac{\#\{\text{source points with a target point within the threshold}\}}{\#\{\text{source points}\}}$$
A number between 0 and 1: the **fraction of the source that found a partner**, i.e. roughly the overlap. **Higher is better.** Open3D: `result.fitness`.
:::

::: term Inlier RMSE | inlier_rmse | RMSE
Root-mean-square distance, **computed only over the pairs that passed the threshold**:
$$\text{inlier RMSE} = \sqrt{\frac{1}{M}\sum_{i \in \text{inliers}} \Vert R p_i + t - q_{j(i)}\Vert ^2}$$
where $M$ is the number of inlier pairs. **Lower is better, but only together with a high fitness**: points that were rejected do not count at all. Open3D: `result.inlier_rmse`.
:::

::: term Correspondence set | correspondence_set
Open3D's list of the inlier index pairs `(source_index, target_index)` used for the fitness and RMSE. `len(result.correspondence_set) / len(source.points)` = fitness.
:::

![Two registrations with the same threshold. A has the lower RMSE, but only because 83% of its points were thrown away. B is the correct alignment.](diagram:reg_fitness_rmse.png)

::: example Tiny worked example: reading two results
Same threshold for both. Result A: fitness 0.08, inlier RMSE 0.01. Result B: fitness 0.79, inlier RMSE 0.02.
A's error is measured on **8%** of the points: the other 92% found no partner at all, so A is almost certainly a wrong alignment that happens to overlap in one small patch. B matches most of the cloud with a small error. Prefer B, but look at both before deciding. A lower RMSE alone **never** proves a better registration.
:::

::: tip Judging in practice
1. Same threshold for every result you compare.
2. High fitness (most of the expected overlap is matched) **and** low RMSE.
3. Look at it: `draw_registrations(source, target, T, recolor=True)` from the instructor code paints the source orange and the target blue.
:::

---

## Preprocessing: voxel downsampling and normals

::: term Voxel | voxel size
A small cube in a regular 3D grid (a "volume pixel"). The voxel size is the side length of the cube, in the cloud's units.
:::

::: term Voxel downsampling | voxel_down_sample | downsample
Divide space into voxels of a chosen size and replace all points inside each occupied voxel by **one point** (their average). The cloud gets much smaller and its density more even, which speeds up normals, descriptors and matching. Open3D: `pcd.voxel_down_sample(voxel_size)`.
:::

![Voxel downsampling: one point survives per occupied cube.](diagram:reg_voxel.png)

::: tip The Week 5 radii (memorise the ratios)
| Step | Parameter | Value |
|---|---|---|
| Downsample | `voxel_size` | $v$ (0.05 in the exercise) |
| Normals | `KDTreeSearchParamHybrid(radius=…, max_nn=30)` | radius $= 2v$ |
| FPFH | `KDTreeSearchParamHybrid(radius=…, max_nn=100)` | radius $= 5v$ |
| RANSAC inlier threshold | `distance_threshold` | $1.5v$ |
| ICP threshold | (instructor's refinement) | about $0.4v$ |

The radii scale with $v$ so the neighbourhoods contain a sensible number of points whatever the density.
:::

---

## Open3D: the full Week 5 pipeline

::: term Open3D
The Python library used in Week 5 for point clouds: reading (`o3d.io.read_point_cloud`), downsampling, normals, FPFH, RANSAC registration (`registration_ransac_based_on_feature_matching`), ICP (`registration_icp`) and display (`o3d.visualization.draw_geometries`). **The 2026 exam announcement only asks you to install numpy, opencv and scikit-learn**, so a point-cloud question is likely solvable with NumPy alone. That is what the [NumPy ICP recipe](#recipe-icp-with-numpy-only) is for.
:::

::: term Mutual filter | mutual_filter
In Open3D's RANSAC feature matching: keep a descriptor match $(a, b)$ only if $b$ is $a$'s best match **and** $a$ is $b$'s best match. This removes many wrong matches before RANSAC starts.
:::

::: term Correspondence checker | CorrespondenceCheckerBasedOnEdgeLength | CorrespondenceCheckerBasedOnDistance
Quick tests Open3D applies to each RANSAC sample **before** scoring it. `EdgeLength(0.9)`: the 3 source points and the 3 target points must form triangles with similar side lengths (ratio > 0.9). A rigid motion cannot change lengths, so a sample that fails contains a wrong pair. `Distance(thr)`: after the transform, the sample pairs must be within `thr`.
:::

@@recipe open3d_global_icp.py

::: read How to read the printed result
`RegistrationResult with fitness=0.93, inlier_rmse=0.0051, and correspondence_set size of 1704` means 93% of the (downsampled) source points ended within the threshold of a target point; over those, the RMS distance is 5.1 mm (if metres); 1704 pairs were used. `result.transformation` is the 4×4 [[homogeneous transform]] **source → target**.
:::

### Recipe: ICP with NumPy only

If Open3D is not available, or the data arrive as NumPy arrays from a code block:

@@recipe icp_numpy.py

---

## Which recipe for which question?

| The question gives you… | …and asks for | Use |
|---|---|---|
| Two arrays of matched rows, no outliers mentioned | R, t, angle, RMSE | [Kabsch recipe](#recipe-kabsch-on-known-pairs) |
| Matched rows, "some pairs are bad", a threshold | inlier count, t | [RANSAC + Kabsch recipe](#recipe-ransac-kabsch-on-pairs-with-outliers) |
| Two clouds (arrays), roughly aligned, no pairs | transform, fitness, RMSE | [NumPy ICP recipe](#recipe-icp-with-numpy-only) |
| Two `.ply`/`.pcd` files, unknown start | transform, fitness | [Open3D pipeline](#open3d-the-full-week-5-pipeline) |
| A 4×4 matrix and a point / a chain of frames | transformed point, inverse, composition | [Transform recipe](#rigid-transforms-in-detail) |
| Two candidate transforms to compare | which is better | `evaluate_registration` at the **same** threshold, compare fitness first |

---

## Theory checklist (read before the exam)

- [ ] Pose = rotation + translation mapping one cloud onto another of the same object (6 DoF in 3D).
- [ ] Applications: grasping/manipulation, quality inspection, AR, progressive map building.
- [ ] SIFT/SURF do not work on point clouds; 3D is computationally heavy.
- [ ] Registration = **global** (rough, descriptors + RANSAC) **then local** (precise, ICP).
- [ ] ICP: nearest neighbour pairs → Kabsch → apply to model 1 → repeat. Needs a good start. Deterministic. Not robust to outliers. k-d trees speed up the X·Y neighbour search.
- [ ] Kabsch: centroids → centre → $C = \sum p'q'^\top$ → SVD → R → $T = c_q - R c_p$. Needs known pairs. Fix $\det R = -1$. Re-run every ICP iteration because the pairs change.
- [ ] Spin image (2D grid spun about the normal, point counts), PFH (3 angles for all pairs in radius r → histogram), FPFH (faster, $O(nk)$, keeps most power, 33-D in Open3D).
- [ ] 3D matches have many false matches → RANSAC: 3 random pairs → Kabsch → count inliers → keep best → refit.
- [ ] Fitness = fraction of source with a partner within the threshold; inlier RMSE = error over those only. Compare at the same threshold.

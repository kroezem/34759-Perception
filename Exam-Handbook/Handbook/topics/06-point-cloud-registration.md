# 06 · Point clouds, pose and rigid registration

[Start](../README.md) · [Day index](../reference/day-index.md) · [Runnable RANSAC and ICP](../examples/11_registration.py)

**Source:** Day 9, Pose Estimation / 3D Point Cloud Processing, PDF pp. 7–12 (pose/pipeline), 14–24 (ICP), 26–37 (global alignment); Week 5 Exercises 1–2 and solutions.

A 6-DoF rigid pose has three rotation and three translation degrees of freedom. With column points and transform `T_target_from_source`, `p_target = R @ p_source + t`; inverse uses `R.T, -R.T @ t`. Compose transforms right to left, and check frame labels before chaining. A true rotation has `R.T@R=I` and determinant +1. If point sets already have known corresponding rows, mean-center both, use an SVD rigid fit (Kabsch), enforce proper rotation, then compute translation from centroids. Do not silently add scale for a metric rigid-body problem.

## Kabsch / Procrustes (correct form)

To find `R, t` with `q ≈ R p + t` for paired points:

1. Centroids `cp = mean(p)`, `cq = mean(q)`; centre `p' = p − cp`, `q' = q − cq`.
2. Cross-covariance `H = Σ p' q'ᵀ` (3×3); `numpy`: `H = (P - cp).T @ (Q - cq)` with points as rows.
3. SVD `H = U S Vᵀ`, then **`R = V Uᵀ`**. If `det R < 0` (reflection), negate the last row of `Vᵀ` and recompute.
4. `t = cq − R cp`.

> **⚠ Slide formula.** The Week 5 slide writes `Cpq = Σ p'q'ᵀ = USVᵀ`, `R = UVᵀ`, `T = cq − R cp`. With that definition of C, `UVᵀ` is the rotation q→p, i.e. **Rᵀ**. It is right if C is defined as `Σ q'p'ᵀ`. In a theory question, recognise the slide's steps (centre, covariance, SVD, R from U and V, t from centroids). In code, use `R = V Uᵀ` and check by applying R to a point.

**Why does ICP run Kabsch on every iteration?** (slide question) After each re-alignment the nearest-neighbour correspondences change, so the best rigid transform for the new pairs has to be solved again. Kabsch is the closed-form solve inside each ICP step.

## Choose global vs local

| Situation | Method | Important detail |
| --- | --- | --- |
| Need an initial alignment without a close pose | Voxel downsample → normals → local descriptors → feature matches → RANSAC | Check descriptor ambiguities; similar-looking regions can produce many mismatches. |
| Good initial guess, overlap and small residual | ICP | Alternate correspondences and fit; local optimizer can converge to a wrong alignment. |
| Matched landmarks already known | Closed-form SVD | No nearest-neighbor assignment needed; reject or downweight outliers first. |

Global alignment in the course: spin images encode local cylindrical surface geometry around an oriented point; PFH summarizes angular relationships, and FPFH approximates/speeds the calculation using a point and its neighbors. The Week 5 solution ties normal radius and FPFH radius to voxel size, typically `2*voxel` and `5*voxel`. The latter descriptor needs a larger neighborhood than normals. If objects repeat or overlap is limited, enforce geometric consistency (e.g. matching triangle edge lengths) before accepting a candidate. Three noncollinear pairs constrain a rigid 3D transform; reject degenerate samples.

## ICP loop and alignment metrics

1. Transform source by the current estimate.
2. Find nearest target points; optionally reject distant or incompatible pairs.
3. Solve an incremental rigid transform and **left-compose** it if it maps the *already moved source* to the target.
4. Iterate to convergence. Point-to-point minimizes Euclidean point error; point-to-plane minimizes the scalar normal projection of the residual and requires target normals. Point-to-plane often converges faster near the solution on smooth surfaces; a single plane underconstrains motion parallel to it and spinning about its normal.
5. Report both **fitness** (fraction of source points with in-threshold target correspondences in the shown implementation) and **inlier RMSE** (only on retained pairs, in cloud units). A low RMSE is meaningless if nearly everything was rejected. Compare metrics at the same threshold/resolution and visually check overlaps.

**Open3D map from the exercise:** `read_point_cloud` → `voxel_down_sample` → `estimate_normals` using `KDTreeSearchParamHybrid` → `compute_fpfh_feature` → `registration_ransac_based_on_feature_matching` → `registration_icp`. Start ICP with the returned global transform, not identity, unless you intend to rerun from scratch. Use the registration namespace's `TransformationEstimationPointToPoint` or `TransformationEstimationPointToPlane` explicitly. `cloud.transform(T)` mutates the cloud; copy first when comparing original and aligned views. The runnable code tests the core math without requiring Open3D.

**Project workflow:** If r1 and r3 already share a reference frame and you estimate `T_r1_from_r2` and `T_r1_from_r3`, transform each source exactly once into r1 before merging. For pairwise chained alignments, multiply order explicitly and check the loop: mismatched frame labels are a common cause of doubled rotations or visibly ghosted geometry.

## Theory checklist

Formulas: [formula sheet §8](../reference/formulas.md#8-point-clouds-and-registration). Code: [cookbook, point clouds](../reference/cookbook.md#point-clouds-open3d) and `python examples/17_point_clouds.py register source.pcd target.pcd --voxel 0.05`.

- **Why 3D point clouds?** The world is 3D and 2D images don't fully describe objects; 3D geometry and shape matter. But 3D operations are computationally heavy, and **SIFT/SURF do not work on point clouds**.
- **Pose** = the transformation (translation + rotation) that maps one point cloud (model) onto another of the same object or scene (fully or partially). Equivalently (Szeliski): a camera's position relative to a known 3D object or scene. Uses: robot grasping/manipulation, quality inspection, augmented reality, progressive map building.
- **Registration = 2 steps:** (1) **global alignment** gets a rough alignment from any start pose; (2) **local alignment** refines a rough initial alignment precisely (ICP). ICP cannot be used if the initial poses are too different.
- **ICP** (Besl & McKay 1992): for each point p in model 1 find the nearest q in model 2 → estimate the transform from all (p, q) pairs → apply it to model 1 → repeat until convergence. Brute-force nearest neighbours cost X·Y distance computations; use **k-d trees** to speed this up. The transform each iteration comes from **Kabsch/Procrustes** ([above](#kabsch--procrustes-correct-form)).
- **3D feature descriptors (global alignment):**
  - **Spin images** (Johnson & Hebert 1999): spin a discretised 2D grid around the surface normal of a point and count neighbouring points falling in each bin. The descriptor is that 2D histogram (an "image").
  - **PFH** (Point Feature Histograms, Rusu 2008): for **all pairs** of points within radius r, compute 3 angles from the normals and the connecting vector (plus optionally distance d); bin the triplets/quadruplets into a multi-dimensional histogram. Cost O(n·k²).
  - **FPFH** (Fast PFH, Rusu 2009): simplification that **reduces computational complexity** (O(n·k)) while keeping most of PFH's discriminative power. Find oriented neighbours in radius r (k-d tree), compute relative angles between the point's normal and the direction to each neighbour, then combine with the neighbours' histograms. Open3D gives 33 bins.
- **Matching 3D features gives many false matches.** Making descriptors fancier costs a lot for little accuracy gain, so use an algorithm robust to outliers: **RANSAC in 3D**: randomly choose **3 matched pairs** → estimate pose (Kabsch) → apply and assess validity (number of inliers = pairs whose distance became small, or the sum of distances) → keep the transform with most inliers → repeat.
- **Pipeline summary:** global (3D descriptors + RANSAC) → local (ICP with Kabsch).

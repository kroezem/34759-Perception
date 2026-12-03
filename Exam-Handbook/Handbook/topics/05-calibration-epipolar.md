# 05 · Camera calibration, epipolar geometry and rectification

[Start](../README.md) · [Day index](../reference/day-index.md) · [Calibration code](../examples/10_calibration.py) · [Manual stereo](../examples/09_manual_stereo.py)

**Source:** Day 7 Camera Calibration PDF pp. 4–21 and Epipolar Geometry PDF pp. 3–19; Week 4 Exercises 1–2 and solutions; Day 8 weekly project instructions.

## Camera model and calibration

- `X_cam = R @ X_world + t`; `x_image ~ K @ [R | t] @ X_world_h`. Divide by the third homogeneous component before comparing pixels. `R,t` transform world into camera; camera center in world is `-R.T @ t`, not generally `t`. `K` contains focal lengths in pixels and principal point.
- DLT stacks two homogeneous linear equations per 3D–2D correspondence. SVD picks the right null vector; scale of the projection matrix is arbitrary. Degenerate point configurations (e.g. all points coplanar if estimating a completely general 3D projective camera) cannot constrain the full solution. Normalize points for conditioning.
- For a planar checkerboard, `Z=0`; each view gives a plane-to-image **homography**, and several different views constrain the common intrinsics. Vary board orientation and position, not just distance. Corners are interior intersections; count along columns then rows, not squares.
- Detect corners, refine subpixel positions, collect known grid points and matched 2D detections, solve `calibrateCamera`, and inspect reprojection error. Keep image size `(width,height)`, use the same calibration resolution, and watch for mixed image sizes or failed detections. Week 4 Exercise 1's board is passed as `(6,7)` in its solution.
- Radial distortion depends on distance from principal point (typically `k1,k2,k3`); tangential distortion (typically `p1,p2`) models lens decentering. Never assume a small RMS guarantees accuracy outside the part of the image covered by corners.

## Fundamental and essential matrices

> **⚠ Two conventions are in use.** The lecture slides and OpenCV write F the opposite way round (one is the transpose of the other). Read which one the question uses.
>
> | | OpenCV / Hartley–Zisserman / mock exam | Week 4 epipolar **slides** |
> | --- | --- | --- |
> | Constraint | `x2ᵀ F x1 = 0` | `xᵀ F x' = 0` (x in image 1, x' in image 2) |
> | Line in image 2 for a point in image 1 | `F @ x1` | `F.T @ x` |
> | Line in image 1 for a point in image 2 | `F.T @ x2` | `F @ x'` |
> | Epipoles (null vectors) | `F e1 = 0`, `F.T e2 = 0` | `F e' = 0`, `F.T e = 0` |
>
> The slide says explicitly: "Convention here: l = F x′ – the transpose of the Hartley & Zisserman form used in the textbook". `findFundamentalMat(pts1, pts2)` and `computeCorrespondEpilines` use the left column. If a question just says "F maps a point to its epipolar line in the other image", the answer is **F x** in either convention; only the image the line lies in changes. Calculator: `python examples/18_calculators.py epiline --F "..." --x "[u,v]"` prints both `F x` and `Fᵀ x`.

Below, the OpenCV convention is used: homogeneous pixel points `p1,p2` with `p2.T @ F @ p1 = 0`. Then line in image 2 is `F @ p1`; line in image 1 is `F.T @ p2`. A line `(a,b,c)` means `a*x+b*y+c=0`. Point-to-line distance divides by `hypot(a,b)`; a raw algebraic residual changes with matrix scale.

- With normalized camera coordinates and relative transform from camera 1 to 2, `E=[t]_x @ R` and `F=inv(K2).T @ E @ inv(K1)`. F operates on undistorted pixel coordinates; E uses calibrated coordinates. Remember `x=[X/Z,Y/Z,1]` only after transforming into the correct camera.
- Ideal E and F have rank 2 for a nonzero translation; ideal E also has equal nonzero singular values. A normalized eight-point estimate uses ≥8 well-distributed nondegenerate feature matches, then enforces rank 2. `findFundamentalMat(..., FM_RANSAC)` rejects inconsistent matches; check whether output is one 3×3 matrix and use the mask. Pure rotation has no nonzero baseline and doesn't constrain stereo depth.
- `computeCorrespondEpilines(points_from_first, 1, F)` gives lines in image 2. Use point-to-line error and check multiple image regions. If plotting a near-vertical line, solve for x instead of dividing by a near-zero b.
- Learned correspondence and depth still need a geometry check. Metric scale in purely monocular depth does not come from a known physical baseline; a learned model relies on priors or other supplied constraints.

## Rectify a stereo rig

1. Match corresponding **pairs** of views; both cameras must see the same board at the same time and use consistent corner ordering. Calibrate each camera individually. Use **0.0336 m** (or 33.6 mm) per square for the Day 8 project; baseline and resulting 3D coordinates inherit these units.
2. Use `stereoCalibrate` with fixed intrinsics if already trusted, then `stereoRectify` for `R1,R2,P1,P2,Q`. For a horizontal rig the rectified correspondences should have nearly equal y.
3. `initUndistortRectifyMap` plus `remap` can combine lens correction and rectification in one pass. If images were already undistorted separately, use their new camera matrices and avoid applying the same distortion twice.
4. Verify disparities on the rectified frames. Keep calibration, crops, resolution and the Q matrix consistent; cropping changes pixel origins. The Day 8 project **does not allow OpenCV block/template matching**. Use [the NumPy-only matcher](../examples/09_manual_stereo.py) for that constraint, not StereoBM or StereoSGBM.

**Real files:** `python examples/10_calibration.py --images "/path/to/imgs" --pattern 6 7 --square 0.0336` illustrates single-camera calibration. Use the actual target dimensions for your data; 0.0336 is given for Day 8, not necessarily the Week 4 mono dataset.

## Theory checklist

Formulas, DoF and minimal samples: [formula sheet §5–7](../reference/formulas.md#5-camera-model-and-calibration). Learned calibration (GeoCalib) and learned stereo/depth: [topic 11](11-learned-methods.md#geometry-calibration-and-depth).

**Camera matrix and calibration (slides):**
- **Extrinsics** = camera pose (R, T) relative to world; **intrinsics** = everything else (focal length, principal point, pixel scaling, skew). Image position depends on the ratio X/Z.
- `P = K[R | t]` is 3×4 with **11 unknowns** (5 intrinsic + 6 extrinsic; 12 entries minus scale). The scale λ gives no extra equation, so each 3D–2D correspondence gives **2 equations** → **6 points** needed.
- **DLT:** stack the rows into `A p = 0`, SVD `A = UDVᵀ`, take the column of V for the smallest singular value, reshape into P.
- **Real world:** use a calibration pattern with known geometry. Since `Z = 0` on the plane, a column drops out and P reduces to a **homography** H (3×3, 9 entries, **8 DoF**, ≥ 4 correspondences).
- **Steps:** static camera, move the pattern (**not only one orientation**, or the homography estimation degenerates) → detect correspondences → **normalised DLT** (translate to zero mean, scale mean distance to √2, form A, SVD, last column of V, denormalise).
- **DLT is sensitive to outliers.** Two complementary tools: **RANSAC** for robustness (finds inliers, rejects wrong correspondences; loop: pick 4 random matches → normalised DLT for H → project, count distance < t → repeat N times → keep H with most inliers) and **nonlinear least squares** (Levenberg–Marquardt) to refine accuracy on the inliers.
- **Classical pipeline:** many views of a known planar target → detect corners → one homography per view (normalised DLT) → closed-form initial K from H constraints → nonlinear LM refinement of reprojection error → K, distortion coefficients, pose of every view. The known target geometry is what makes P solvable beyond "up to scale".
- **Lens distortion:** **barrel** (magnification decreases with radius), **pincushion** (increases), **fisheye** (extreme barrel). Modelled with a polynomial in r (usually quartic/biquadratic `1 + k1r² + k2r⁴`, or higher order).

**Epipolar geometry (slides):**
- General case: two views, a ray through a camera centre projects into the other view as the epipolar line. **Rectified/parallel cameras:** epipoles at infinity and epipolar lines are horizontal scanlines (used for disparity). **Forward motion:** epipole = focus of expansion inside the image, lines radiate from it.
- **Essential matrix** (calibrated, `x̂ = K⁻¹x`): from `x̂ = R x̂' + T`, take the cross product with T and then the dot product with x̂ to get `x̂ᵀ [T]× R x̂' = 0`, so `E = [t]× R`. Properties: epipolar lines `E x'`, `Eᵀ x`; `E e' = 0`, `Eᵀ e = 0`; **singular (rank 2)**; **5 DoF**.
- **Fundamental matrix** (uncalibrated pixels): `F = K⁻ᵀ E K'⁻¹`; **rank 2** (`det F = 0`), **7 DoF**.
- **8-point algorithm:** like DLT, one equation per pair, 8 pairs. Normalise coords → RANSAC with 8 points → SVD → **enforce det(F) = 0 by SVD** → denormalise `F = Tᵀ F̃ T'`.
- **Homography vs F:** H relates points when there is **no translation** (pure rotation) or the scene is a plane (`x' = Hx`); F needs translation and holds for any scene (`xᵀFx' = 0`).
- **Going to rectified stereo:** match points → compute F → rectify both images → scanlines aligned → block matching → disparity → `Z = fB/d`.

# Slide quiz bank: the lecturers' own questions

[Start](../README.md) · [Practice scenarios](scenarios.md) · [Official sample](official-sample.md) · [Formula sheet](../reference/formulas.md)

Every "check your understanding" or discussion question printed in the lecture slides, with an answer and a link. These are the closest thing to the lecturers' question style. "Slide answer" means the slide states it. "Reasoned" means the slide asks but does not answer, and the answer is derived from slide content.

## Week 1: Image processing

| Question | Answer | Where |
| --- | --- | --- |
| Mean filter (3×3) at a pixel whose neighbourhood sums to 60? | 60/9 = 6.67 (slide example: `(0+0+0+10+40+0+10+0+0)/9 = 6.66`; 5×5 example `/25 = 6.8`) | [topic 01](../topics/01-image-processing.md#filtering) |
| Cross-correlation of `[[1,2,3],[4,5,6],[7,8,9]]` with itself vs convolution? | correlation pairs 1·1 + 2·2 + … + 9·9 = **285**; convolution pairs 1·9 + 2·8 + … + 9·1 = **165** (kernel flipped) | [formulas §1](../reference/formulas.md#1-image-processing) |
| What does blurring take away, and how do you sharpen? | the detail `f − blur(f)`; add it back: `f + α·detail` | [topic 01](../topics/01-image-processing.md#theory-checklist) |
| Why is the median better than the mean for some noise? | the mean is sensitive to outliers (salt-and-pepper); the median ignores them | same |
| Opening vs closing? | opening (erode → dilate) removes small objects; closing (dilate → erode) fills small holes; both preserve the size of large objects | same |

## Week 2: Edges, features, fitting

| Question | Answer | Where |
| --- | --- | --- |
| **Canny: what happens when both thresholds are lowered?** A fewer, cleaner edges · B more weak edges and more noise · C same edges, different intensity | **B** (slide answer) | [topic 02](../topics/02-features-and-motion.md#theory-checklist) |
| **The same corner now appears twice as large.** A Harris at original scale finds it reliably · B a scale-space detector is needed · C no local detector can recover it | **B** (slide answer) | same |
| Why are corners good features and lines not? | along a line the patch is ambiguous (aperture problem); a corner has two strong gradient directions (both λ large) | same |
| How do we get scale and rotation invariance? | detect in scale space (DoG extrema) and assign a dominant orientation (36-bin histogram) to normalise the descriptor | same |
| **RANSAC: failure mechanism of** A threshold too small · B too few iterations · C sample larger than necessary | A: true inliers fall outside the band, consensus too small. B: may never draw an all-inlier sample, so a bad model stays best. C: every extra point must also be an inlier, so clean samples become less likely (slide answers) | [topic 03](../topics/03-robust-fitting.md#theory-checklist) |
| Why polar (ρ, θ) for Hough lines? | slope/intercept are unbounded (vertical lines); ρ, θ are bounded | same |
| Why RANSAC over Hough for complex models? | Hough's accumulator grows exponentially with the number of parameters (≤ ~4 practical) | same |
| Choose a pipeline (classical / learned sparse / detector-free) and justify it | texture, viewpoint change, runtime, failure modes; always end with RANSAC; report inlier count and ratio | [topic 11](../topics/11-learned-methods.md#features-matching-and-flow) |

## Week 3: Stereo

| Question | Answer | Where |
| --- | --- | --- |
| If we see a point in camera 1, are there constraints on where it appears in camera 2? | yes: on the **epipolar line**, so the search is 1D | [topic 04](../topics/04-stereo-vision.md#theory-checklist) |
| Where are the epipoles in the rectified case? | at infinity (epipolar lines parallel) | same |
| Sparse stereo (features): pros and cons? | pros: reliable, distinctive, fast; cons: few 3D points, no dense surface | same |
| Small vs big windows: pros and cons? | small: detail, but noisy/ambiguous; big: smooth and robust, but blurs depth edges and loses small structures | same |
| Good vs bad areas to match? | good: textured; bad: textureless (flat black wall), repetitive, occluded, specular | [official sample Q5](official-sample.md) |
| Local vs global methods? | local: disparity from each pixel's own neighbourhood; global: energy = data + smoothness optimised per scanline (DP) or per image (graph cuts) | same |

## Week 4: Calibration and epipolar geometry

| Question | Answer | Where |
| --- | --- | --- |
| How many unknowns in P? | **11** (5 intrinsic + 6 extrinsic) | [formulas §7](../reference/formulas.md#7-degrees-of-freedom-and-minimal-samples) |
| How many 3D–2D points for DLT? | **6** (2 equations per point) | same |
| How many correspondences for a homography? | **4** (8 unknowns) | same |
| Why not image the target in only one orientation? | the homographies become degenerate and cannot constrain K | [topic 05](../topics/05-calibration-epipolar.md#theory-checklist) |
| RANSAC vs nonlinear least squares in calibration? | complementary: RANSAC gives robustness (rejects bad correspondences); LM gives accuracy on the inliers | same |
| E: rank and DoF? F: rank and DoF? | E rank 2, 5 DoF; F rank 2, 7 DoF | same |
| Why is it called the 8-point algorithm? | one linear equation per pair, 8 for the 9 entries up to scale | same |
| How do you get from the general case to rectified stereo? | match points → F → rectify → scanline-aligned block matching | same |
| GeoCalib take-away questions (4) | see [topic 11](../topics/11-learned-methods.md#geocalib-single-image-calibration) | |
| Can a network give metric depth from one image? | no metric scale without a baseline or other prior; Depth Anything V2 gives relative depth | [topic 11](../topics/11-learned-methods.md#geometry-calibration-and-depth) |

## Week 5: Point-cloud registration

| Question | Answer | Where |
| --- | --- | --- |
| **Why does ICP employ Kabsch at every iteration?** | correspondences (nearest neighbours) change after each update, so the optimal rigid transform must be solved again for the new pairs | [topic 06](../topics/06-point-cloud-registration.md#kabsch--procrustes-correct-form) |
| How to compare all pairs efficiently in ICP? | k-d tree (otherwise X·Y distances) | same |
| Can we use ICP if the initial poses are very different? | no: global alignment first (3D descriptors + RANSAC) | same |
| How many pairs for RANSAC pose in 3D? | 3 | [formulas §7](../reference/formulas.md#7-degrees-of-freedom-and-minimal-samples) |
| PFH vs FPFH? | FPFH approximates PFH with lower complexity (O(nk) vs O(nk²)) and keeps most of its discriminative power | [topic 06](../topics/06-point-cloud-registration.md#theory-checklist) |

## Week 6: Clustering and regression

| Question | Answer | Where |
| --- | --- | --- |
| **DBSCAN, ε=1, MinPts=4: types of A, B, C?** | **A core, B border, C noise** | [topic 07](../topics/07-clustering-regression.md#pick-a-clusterer) |
| Noise points are not assigned to any cluster: is this necessarily bad? | no; it is robustness to outliers | [topic 07](../topics/07-clustering-regression.md#theory-checklist) |
| Which space to cluster a point cloud in? | XYZ, XYZRGB, XYZ+HSV/LUV, normals, gradients…, chosen by what separates the objects | same |
| How to define k? | elbow on distortion, silhouette analysis | same |
| k-means issues? | needs k, initialisation dependent, convex clusters only, expensive in high dimensions | same |
| What problems can regression tackle on point clouds? | line, plane, non-linear surface fitting | same |

## Week 7: Histogram and Kalman filters

| Question | Answer | Where |
| --- | --- | --- |
| Without any information, probability of each of 5 cells? | 0.2 each (uniform) | [topic 08](../topics/08-state-estimation.md#gaussian-fusion-and-slide-examples) |
| After sensing red (0.6/0.2) the weights sum to? What is missing? | **0.36**; normalisation (divide by the evidence) | same |
| Known shift vs uncertain motion? | known shift moves the belief unchanged; uncertain motion spreads it (entropy grows) | same |
| Which Gaussian has the smallest/largest variance? When is a narrow estimate trustworthy? | narrowest peak = smallest σ²; only when the model and noise are calibrated | same |
| Where is the updated mean (A, B, C between prior and measurement)? | between them, closer to the lower-variance one | same |
| How high is the posterior? | narrower (and taller) than either input | same |
| (10, σ²=8) and (13, r²=2)? | mean **12.4**, var **1.6** | same |
| What if the inputs strongly disagree? | the formula still gives a narrow posterior between them, which signals model/outlier trouble | same |
| Predict (8, 4) + displacement (10, 6)? | **18, 10** | same |
| Scalar filter exercise (z = 5, 6, 7, 9, 10; u = 1, 1, 2, 1, 1) | final **≈ 11.0, var 4.006** (table in topic 08) | same |
| How does position inform velocity? | the motion model couples them; after two position updates the covariance correlates p and v and the velocity estimate converges | [topic 08](../topics/08-state-estimation.md#theory-checklist) |
| One Gaussian for repeated doors? | fails (mean between doors) → histogram or particle filter | same |

## Week 8: Classification, PCA, detection

| Question | Answer | Where |
| --- | --- | --- |
| kNN with k=5: 4 red, 1 other neighbour. Class of the black dot? | red, with probability **4/5** | [topic 09](../topics/09-classification-pca.md#theory-checklist) |
| Which line is best for a linear classifier? | the max-margin one | same |
| How many points define the SVM boundary in the example? | only the **support vectors** (3 in the slide) | same |
| What are the principal components in the 2D scatter? | PC1 along the largest spread, PC2 orthogonal to it | same |
| Normal vector from PCA of a neighbourhood? | e3, smallest eigenvalue; flip towards the sensor | same |
| Why is PCA box heading biased for LiDAR cars? | only 1–2 sides visible (L-shape) | same |

## Week 9: Visual odometry and VIO

| Question | Answer | Where |
| --- | --- | --- |
| What is VO and what isn't it? | camera pose from apparent motion of a static world; not SfM (no structure), not SLAM (no map/loop closure) | [topic 10](../topics/10-visual-odometry-slam.md#relative-pose-details) |
| Minimal correspondences for 2D–2D? Why? | **5**: E has 5 DoF | same |
| E is up to scale: how to recover t's scale? | known relative motion: stereo baseline, IMU, wheel odometry, known object size | same |
| **Why are 2D–2D and 3D–2D better than 3D–3D?** | they minimise image reprojection error; 3D–3D uses triangulated points with large (∝ Z²) depth error | same |
| **Why is stereo VO better even with 2D–2D?** | the known baseline gives metric scale and triangulation in every frame (no scale drift) | same |
| What happens to `C_n = T_n…T_1C_0` over time? Fix? | drift accumulates; windowed BA, sensor fusion, loop closure | same |
| **Why does an IMU + one camera give absolute scale?** | the accelerometer measures metric acceleration incl. gravity, so scale (and gravity direction) become observable | [topic 10](../topics/10-visual-odometry-slam.md#visual-inertial-odometry-vio) |
| Loosely vs tightly coupled? | loosely: fuse the vision pose with the IMU; tightly: raw features + IMU in one estimator (MSCKF, OKVIS, ROVIO tightly; VINS-Mono, SVO+MSF loosely, per slide) | same |
| Gimbal lock: which representation? | Euler angles | [topic 10](../topics/10-visual-odometry-slam.md#rotation-representations-slide-table) |

## Week 10: Visual SLAM

| Question | Answer | Where |
| --- | --- | --- |
| How can we avoid the VO issue? | keep features from multiple frames (map), windowed BA, loop closures | [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems) |
| How do we know features are new? | data association against the map (descriptor matching, projection, co-visibility) | same |
| 1D SLAM cases 1–4 | `[−3,2,5]`, `[−3,2,5,7]`, `[−3,2.125,5.5,6.875]`, `[−3,2.18,5.71,6.82]` | [topic 10](../topics/10-visual-odometry-slam.md#1d-linear-slam-worked-example-slides) |
| Gauss–Newton vs gradient descent vs LM? | LM is the robust compromise | [topic 10](../topics/10-visual-odometry-slam.md#non-linear-least-squares) |
| What is BA? | non-linear minimisation of reprojection error over poses and 3D points (LM, Jacobian via Rodrigues, sparse) | same |
| Bag of words: what for? | fast place recognition / loop-closure detection | [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems) |
| ORB-SLAM threads? | tracking, local mapping (local BA), loop closing (essential graph) | same |
| Pose uncertainty when chaining? | always increases | same |

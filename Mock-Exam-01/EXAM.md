# DTU 34759 · Mock exam 01

**Unofficial practice. 120 minutes. 18 questions. 100 points.** Choose **one** best answer (A–D) per question. A correct answer earns the displayed weight; a wrong or blank answer earns zero. This is a new paper with synthetic data; it does not use or reveal any official exam questions or answers.

**Start:** Extract `MOCK-DATA.zip` beside this paper into `data/`. Use the handbook, your local Python environment, and other permitted offline resources. No internet, AI assistance, or answer key until you finish. Record your answer and lookup result before moving on. If helpful, spend the first 25 minutes on a quick theory pass, 75 on numerical work, and 20 reviewing.

For data questions, CSVs have **no headers**. Images are 8-bit grayscale. Array slices are NumPy order `[rows, columns]`, zero-based and half-open. Choose the closest option where the question gives decimals. All paths below are relative to the extracted `data/` folder.

## 1 · 4 points · Segmentation

A camera measures a red valve against a warm-colored backdrop. The LED changes overall intensity, some valve edges are dark, and red hue wraps across the hue axis in OpenCV. Which first-pass pipeline best addresses this information?

- A. Apply a single hue interval in the middle of OpenCV’s hue axis, then invert the mask.
- B. Sum the BGR channels and threshold on brightness only.
- C. Union the hue intervals on either side of the wrap, apply saturation/value limits, and use an opening for small stray foreground specks.
- D. Apply a closing first because closing specifically removes isolated foreground pixels.

## 2 · 4 points · Hough coordinates

An image uses x increasing right and y increasing down. Standard Hough uses x cos(theta) + y sin(theta) = rho. Two widely separated straight edge fragments both lie on y=36. Ignoring quantization, what should their supporting pixels do?

- A. Reinforce the same peak near theta=pi/2, rho=36.
- B. Reinforce one peak near theta=0, rho=36.
- C. Produce separate rho values because the segments are disconnected.
- D. Cancel their votes because their tangent angles have opposite signs.

## 3 · 8 points · Numerical filtering

Load `q03_intensity.png` in grayscale. Crop `image[8:24, 9:31]`. On the crop, use valid windows only (stride 1, **no padding**), signed arithmetic, and kernel:

```text
 0   1   1
-1   0   2
-2  -1   0
```

Calculate two response maps: correlation with the kernel as displayed, and convolution with that same kernel. For each, count how many responses are **at least +80** (do not take absolute values). Which pair is **(correlation count, convolution count)**?

- A. (66, 82)
- B. (82, 82)
- C. (148, 148)
- D. (82, 66)

## 4 · 4 points · Model selection for feature matches

You have many correct feature pairs across two translated views of a scene containing a wall and a foreground sculpture. A homography fitted robustly to wall features predicts the wall accurately but not the sculpture. With meaningful camera translation and a need to model correspondences across both depths, what is best?

- A. Increase the homography threshold until both objects are classed as inliers; that fixes the geometric model.
- B. Use an epipolar model estimated from correspondences across the scene, rather than expecting one plane-induced point-to-point warp to explain both depths.
- C. Change SIFT’s descriptor distance to Hamming; that corrects the depth dependence.
- D. Swap the query and train indices; that makes the homography valid at multiple depths.

## 5 · 4 points · Optical flow observability

The LK tracker fails on patches containing only a long vertical edge. With brightness constancy and no other texture, which explanation fits?

- A. The patch gradient is predominantly horizontal, so displacement along the vertical edge is weakly observed and the local normal equations are ill-conditioned.
- B. The patch necessarily has two strong independent gradient directions but an invalid sign on its vertical flow.
- C. Motion across the edge is unobservable, while motion along the edge is uniquely recovered.
- D. Increasing the pyramid depth alone supplies a second independent gradient direction from that same infinite edge.

## 6 · 4 points · Camera intrinsics under image transforms

A calibrated image has K with fx=800, fy=820, cx=320, cy=245. Crop 20 pixels from the left and 10 pixels from the top, then resize by 0.5 in both directions. Use the ideal coordinate convention u'=(u-20)/2, v'=(v-10)/2 and ignore pixel-center conventions. Which (fx', fy', cx', cy') is correct?

- A. (800, 820, 300, 235)
- B. (400, 410, 160, 122.5)
- C. (400, 410, 150, 117.5)
- D. (400, 410, 140, 112.5)

## 7 · 4 points · Epipolar geometry

Points are homogeneous column vectors. A fundamental matrix is defined so that x2ᵀ F x1 = 0 for corresponding points. Given a single point x1, what can you determine in image 2 without further scene information?

- A. The image-2 point directly as F x1, after dividing by its third coordinate.
- B. The image-2 epipolar line Fᵀ x1.
- C. A depth value equal to the first coordinate of F x1.
- D. The image-2 epipolar line F x1; the match can lie anywhere on that line.

## 8 · 8 points · Numerical stereo

Load `q08_left.png` and `q08_right.png` (already rectified). Treat each left patch as having one disparity. For ROI A use `left[23:72,38:85]`; for ROI B use `left[23:72,117:153]`. For each integer d=0…24, compare it to the same-sized right patch with its x interval shifted by **−d**. Choose the disparity that minimizes sum of absolute differences in **signed** arithmetic. With fx=520 px and baseline 0.14 m, which pair gives the winning disparities and approximate depths?

- A. A: 17 px, 4.28 m; B: 11 px, 6.62 m
- B. A: 11 px, 6.62 m; B: 17 px, 4.28 m
- C. A: 11 px, 0.61 m; B: 17 px, 0.87 m
- D. A: 12 px, 6.07 m; B: 16 px, 4.55 m

## 9 · 4 points · Registration diagnostics

At a fixed correspondence distance threshold, ICP result A has a lower inlier RMSE than result B, but A has fitness 0.08 and B has fitness 0.79. Which conclusion is justified?

- A. A’s lower RMSE guarantees better alignment of the whole clouds.
- B. B’s higher fitness makes inspection of its residuals and overlap unnecessary.
- C. A has a smaller error on a much smaller accepted subset; compare overlap and geometry before preferring either registration.
- D. Fitness and RMSE must move in opposite directions, so neither result is valid.

## 10 · 8 points · Numerical robust 3D fitting

Read `q10_pairs.csv`. Every row contains a source XYZ in meters followed by its proposed destination XYZ. Some pairs are bad. Estimate a **proper rigid source-to-destination** transform B ≈ R A + t (column-vector notation, no scale). Use minimal noncollinear triples, test residuals by Euclidean distance **<0.035 m**, and prefer higher consensus then lower inlier squared error. Refit to all inliers and count inliers against the refit. You may search all triples to avoid random sampling differences. Which pair describes the final **inlier count and t** (meters, rounded to 2 decimals)?

- A. 27; (0.34, −0.67, 1.08)
- B. 27; (−0.34, 0.67, −1.08)
- C. 36; (0.34, −0.67, 1.08)
- D. 27; (1.08, −0.67, 0.34)

## 11 · 4 points · Choosing a clustering method

Two similarly dense, curved clusters surround one another. Isolated observations should remain unassigned. The clusters have a clear low-density gap. Which clustering choice most directly expresses these goals?

- A. K-means with two centers, because its Voronoi regions can trace arbitrary nonconvex boundaries.
- B. DBSCAN with epsilon and minimum neighborhood count suited to the shared density scale; it can trace connected dense regions and mark sparse points as noise.
- C. Linear SVM without target labels, because the margin discovers the two curved clusters.
- D. PCA with two components, because each principal component is a cluster label.

## 12 · 9 points · Numerical classification

Use `q12_train.csv` and `q12_test.csv`: four continuous features then a binary class. Use an ordinary scikit-learn `StandardScaler()` and `SVC(kernel="linear", C=0.8)` with defaults otherwise. Fit scaling and classifier on the **provided training set only**. Make predictions on the held-out test set; class 1 is positive. Which is closest to **(false positives, false negatives, recall for class 1)**?

- A. (5, 7, 0.928)
- B. (7, 5, 0.901)
- C. (7, 5, 0.944)
- D. (7, 5, 0.928)

## 13 · 4 points · PCA and regression

In centered data, two features are nearly duplicate measurements, so the component proportional to their difference has low variance. A label y depends mainly on that difference. What follows if regression uses only principal components that explain most variance in the features?

- A. It may discard the predictive direction; explained variance in X is not a measure of association with y.
- B. It keeps every predictive direction because PCA is fitted to y before regression.
- C. It can recover the discarded component exactly by adding an intercept.
- D. It is guaranteed to improve test performance because retaining more than half of total feature variance bounds regression error.

## 14 · 4 points · State estimation under occlusion

For a linear position/velocity Kalman filter, a detector is absent for three frames. The process model still applies. Which treatment is best?

- A. Substitute measurement z=0 with the usual R at each frame.
- B. Freeze both mean and covariance until the detector returns.
- C. Predict state and covariance every frame, skip correction during missing observations, and correct with a valid measurement when one arrives.
- D. Use the predicted position as a fresh observation with normal R to preserve the estimated covariance.

## 15 · 9 points · Numerical state estimation

In `q15_measurements.csv`, columns are time (s), measured position (m); `nan` means missing. State is [x (m), v (m/s)]ᵀ. The time-zero **prior before its measurement** is x₀=[2, 0.7]ᵀ with covariance [[0.25, 0.04], [0.04, 0.16]]. For later rows, use a 1 s predict step with F=[[1,1],[0,1]] and Q=diag(0.04,0.02). Measurement model H=[[1,0]], R=[[0.09]]. Update at t=0 and any later finite measurement; advance through every missing frame with predict only. Which is closest to **(position, velocity, P[0,0])** immediately after consuming the last row?

- A. (7.94, 0.95, 0.0900)
- B. (8.01, 0.95, 0.0640)
- C. (7.21, 0.70, 0.0640)
- D. (8.01, 0.95, 0.2530)

## 16 · 4 points · Monocular motion

You estimate an essential matrix from calibrated two-view matches and recover relative rotation and translation with cheirality. No scene distances, known baseline, inertial measurements, or odometry are available. What is observable in the nondegenerate case?

- A. A metric translation magnitude from the focal length alone.
- B. Metric relative translation after choosing the rotation with most inliers.
- C. Absolute world position because rays are calibrated.
- D. Relative rotation and translation direction, but no metric translation scale.

## 17 · 10 points · Numerical PnP and camera center

Use `q17_landmarks.csv` (columns X,Y,Z in reference meters, then u,v in pixels in the new camera) and `q17_intrinsics.csv` (3×3 intrinsic matrix). Images are undistorted. Estimate the **reference-to-camera** pose with `solvePnPRansac`: `iterationsCount=200`, `reprojectionError=1.5`, `confidence=0.999`, `flags=cv.SOLVEPNP_EPNP`. Make both point arrays contiguous; `cv.setRNGSeed(802)` if setting a seed. Refine the returned RANSAC inliers with iterative PnP using its pose as the initial guess. Report the **camera center expressed in the reference frame**, not the translation in the forward projection. Which is closest to **(RANSAC inlier count; X,Y,Z in meters)**?

- A. 28; (−0.57, 0.09, 0.12)
- B. 32; (0.58, −0.06, −0.06)
- C. 28; (0.58, −0.06, −0.06)
- D. 28; (−0.58, 0.06, 0.06)

## 18 · 4 points · Pose graph

A 1D SLAM graph contains only differences x_j−x_i. A loop closure adds another relative measurement but no absolute position information. Before adding an anchor, which statement is correct?

- A. The loop can correct relative drift but does not fix a global translation; adding the same constant to every pose preserves all residuals.
- B. The loop closure fixes the global origin because the first and last states are linked.
- C. Positive measurement variance automatically fixes the gauge.
- D. Squaring the residuals makes the solution's absolute origin unique.

**Stop after 120 minutes.** Finish logging lookup results on the answer sheet before opening the answer-key ZIP.

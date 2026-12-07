# Mock Exam 03

**DTU 34759 · Perception for Autonomous Systems**

Time allowed is two hours. Select one answer per single-choice question and one judgment per matrix row. Record responses in the answer sheet.

## Question 1 · Otsu threshold selection (2% of the test grade)

An engineer uses the lecture's basic Otsu method on a grayscale image. Mark each statement Correct or Wrong.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1.1 | It picks the threshold that minimizes the variance of all original intensities pooled into one class. | ☐ | ☐ |
| 1.2 | It evaluates the two class variances with equal weights even when the classes have different numbers of pixels. | ☐ | ☐ |
| 1.3 | It picks one threshold for the image by searching across candidate thresholds. | ☐ | ☐ |

## Question 2 · Channels and pixel locations (2% of the test grade)

A 640 × 480, 8-bit RGB image has already been separated into three planes. How does the red plane relate to the full image?

- **A)** It has one third as many pixel locations and the same 8-bit value at each sampled location.
- **B)** It has the same number of pixel locations and one 8-bit value at each location.
- **C)** It has the same number of pixel locations and three 8-bit values stored at each location.

## Question 3 · Denoising before thresholding (Python) (5% of the test grade)

Run the code to create a noisy grayscale mask candidate.

```python
import cv2
import numpy as np

rng = np.random.default_rng(413)
img = np.full((28, 36), 35, dtype=np.int16)
img[6:23, 8:28] = 170
img += rng.integers(-7, 8, size=img.shape, dtype=np.int16)
idx = rng.choice(img.size, size=85, replace=False)
img.flat[idx[:50]] = 255
img.flat[idx[50:]] = 0
img = img.astype(np.uint8)
```

1. On the original image, use `cv2.threshold` with threshold 135, maximum 255 and `cv2.THRESH_BINARY`. Count nonzero pixels with `np.count_nonzero`.
2. Apply `cv2.medianBlur(img, 3)` to the original image and threshold the resulting image with the same settings. Count nonzero pixels again. Pixels strictly above 135 are foreground.

What are the two counts, in step order?

- **A)** 359 and 267
- **B)** 359 and 336
- **C)** 359 and 359
- **D)** 336 and 336

## Question 4 · Separating joined regions (2% of the test grade)

A binary mask contains two large filled squares joined by a one-pixel-wide straight foreground bridge. The squares are well separated apart from the bridge. You want to break the bridge and restore most of the surviving square interiors to their original extent. Which operation with a centered 3 × 3 square structuring element best fits the objective?

- **A)** Erode once, then stop.
- **B)** Dilate, then erode.
- **C)** Erode, then dilate.

## Question 5 · Detail-addition sharpening (3% of the test grade)

Before sharpening, two neighboring pixels have intensities 140 and 80. The blurred image has values 110 and 105 at the same two positions. Apply detail-addition sharpening with detail gain 0.6. Use floating-point intensities without clipping and round the outputs to the nearest integer. What are the two sharpened intensities, in the same order?

- **A)** 158 and 65
- **B)** 122 and 95
- **C)** 110 and 105
- **D)** 102 and 33

## Question 6 · Verifying learned correspondences (3% of the test grade)

LoFTR supplies confident candidate matches for two views of a repetitive facade. Some high-confidence matches land on the wrong repetition, with large residuals to the geometry shared by most matches. You need geometrically supported matches for pose estimation. What should you do next?

- **A)** Tighten confidence filtering and treat the survivors as geometric inliers.
- **B)** Fit a two-view model robustly and retain the geometrically consistent subset.
- **C)** Switch to SuperPoint and LightGlue, then accept the matcher's predicted correspondences directly.

## Question 7 · SIFT orientation and description (2% of the test grade)

Mark each statement Correct or Wrong for the lecture's SIFT pipeline.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 7.1 | The orientation assignment uses a histogram of local gradient directions. | ☐ | ☐ |
| 7.2 | The orientation assigned to a keypoint gives the camera's physical orientation in the world frame. | ☐ | ☐ |
| 7.3 | The bins for orientation assignment and the bins in each spatial cell of the descriptor have the same angular resolution. | ☐ | ☐ |

## Question 8 · Signed derivatives (Python) (5% of the test grade)

Run the code to generate an image containing vertical and horizontal intensity steps.

```python
import cv2
import numpy as np

rng = np.random.default_rng(806)
img = np.full((34, 42), 135, dtype=np.int16)
img[:, 16:] -= 50
img[19:, :] += 27
img += rng.integers(-3, 4, size=img.shape, dtype=np.int16)
img = img.astype(np.uint8)
```

1. Compute the x- and y-derivative images with `cv2.Sobel`, `ddepth=cv2.CV_32F`, `ksize=3`, `scale=1`, `delta=0`. Use derivative orders (dx, dy) of (1, 0) and (0, 1), respectively.
2. Use `np.median` to report the median x-derivative on `gx[4:14, 15]` and the median y-derivative on `gy[18, 22:32]`, in that order. Slices use zero-based [row, column] indices. Round both to one decimal.

Which pair do you obtain?

- **A)** 0.0 and 105.5
- **B)** -52.0 and 27.0
- **C)** -207.0 and 105.5
- **D)** 2.5 and 0.0

## Question 9 · Hough accumulator resolution (2% of the test grade)

A line detector produces one cluster of votes around the parameters of a real line. The edge positions are noisy. You make both accumulator bin widths much smaller without changing the parameter ranges or noise. What is a plausible immediate effect?

- **A)** The peak becomes more concentrated in one cell because each cell represents a more specific line.
- **B)** The peak keeps the same number of votes because the edge map and vote rule are unchanged.
- **C)** A single line's votes can spread over more cells, reducing the strongest cell's support.

## Question 10 · Choosing a flow estimator (2% of the test grade)

A small-window Lucas–Kanade tracker performs well on tiny frame-to-frame shifts. You now need a dense image-plane field on pairs with much larger displacements and several independently moving objects. Among the following options, which most directly addresses both requirements?

- **A)** Use RAFT to compare learned features across locations and refine a dense flow field.
- **B)** Keep sparse Lucas–Kanade and sample additional points within each existing feature window.
- **C)** Fit one homography to the tracked features and use it to predict every pixel's displacement.

## Question 11 · Evaluating robust fits (2% of the test grade)

Mark each statement Correct or Wrong for the RANSAC loop in the lecture.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 11.1 | The minimal subset supplies enough data to fit a candidate model. | ☐ | ☐ |
| 11.2 | The initial hypothesis is scored only on points in the subset that generated it. | ☐ | ☐ |
| 11.3 | Inlier membership can differ between two hypotheses even with the same residual cutoff. | ☐ | ☐ |
| 11.4 | The final refit uses all inliers supporting the selected hypothesis. | ☐ | ☐ |

## Question 12 · Missing stereo evidence (2% of the test grade)

A small scene point is visible in the left rectified image but fully occluded in the right image. Your scanline matcher finds a similarly colored candidate on the correct right-image epipolar line. What follows?

- **A)** The candidate is a valid match once its photometric cost is lower than every other candidate's.
- **B)** A left-to-right match is unsupported for this scene point even if a candidate has a low cost.
- **C)** Subpixel fitting around the candidate can recover the true correspondence if the intensity scores are smooth.

## Question 13 · Epipolar construction (2% of the test grade)

Mark each statement Correct or Wrong for a general two-camera rig with distinct centers and finite epipoles. The observed point lies off the camera baseline.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 13.1 | The camera centers and scene point determine an epipolar plane. | ☐ | ☐ |
| 13.2 | The epipole in an image is the principal point of that camera by definition. | ☐ | ☐ |
| 13.3 | Fixing one observed pixel fixes the 3D point on its viewing ray before the second image is used. | ☐ | ☐ |

## Question 14 · Regularization in stereo (3% of the test grade)

A joint stereo matcher minimizes a sum of data costs plus a weighted cost for changes in disparity between neighboring pixels. On a continuous wall of constant disparity, nearly periodic texture causes alternating disparities. Nonzero disparity jumps have positive penalty. Which change makes the constant-disparity solution more competitive without ruling out jumps at real depth boundaries?

- **A)** Decrease the change penalty so the strongest local matches dominate.
- **B)** Keep the change penalty and minimize each pixel's data cost independently.
- **C)** Enforce equal disparity across every scanline, including where a foreground object crosses the wall.
- **D)** Increase the relative weight of the disparity-change term in the joint objective.

## Question 15 · Cropped and resized stereo pair (3% of the test grade)

In a rectified stereo pair, a point is at a left horizontal coordinate of 244 px and a right horizontal coordinate of 220 px. The focal length is 720 px and the baseline is 0.18 m. A display pipeline removes the first 12 columns from the left image only, then scales both horizontal coordinate systems by exactly 0.5 about their new origins. Coordinates are zero-based, and this calculation uses the exact coordinate transform without interpolation offsets.

What are the **displayed** coordinate difference x_left − x_right in pixels and the **true** scene depth in metres? Round both to one decimal.

- **A)** 6.0 px and 10.8 m
- **B)** 12.0 px and 5.4 m
- **C)** 6.0 px and 5.4 m
- **D)** 18.0 px and 5.4 m

## Question 16 · Exposure offset in local matching (2% of the test grade)

A correct right-image patch differs from its left-image reference only by a nonzero additive brightness offset. A wrong candidate happens to have a lower raw SSD. The patches have nonzero variance, and the wrong candidate is not an affine copy of the reference. For normalized cross-correlation, center each patch by its own mean and scale it to unit Euclidean norm before taking the dot product. Which score ranks the correct patch above the wrong one?

- **A)** Zero-mean normalized cross-correlation, maximizing the score.
- **B)** SSD divided by the common number of pixels, minimizing the score.
- **C)** Raw SSD after subtracting one common intensity offset from both patches, minimizing the score.

## Question 17 · Where the camera is located (3% of the test grade)

Use a world-to-camera transform X_c = R X_w + t with column vectors. R is a +90° right-handed rotation about z, so it sends the world +x basis vector to camera +y. The translation is t = (2, −5, 1) m. What are the world coordinates of the camera center C, to the nearest metre?

- **A)** (−2, 5, −1)
- **B)** (5, 2, −1)
- **C)** (−5, −2, −1)
- **D)** (−5, −2, 1)

## Question 18 · A calibration system with excess equations (2% of the test grade)

You try to estimate an unconstrained 3 × 4 projection matrix by DLT from 40 exact 3D–2D correspondences in one view. All world points lie on the plane Z = 0. What best explains why the full matrix is underdetermined even with many equations?

- **A)** The terms multiplying world Z never contribute. The data determine at most a plane-to-image mapping.
- **B)** The matrix becomes determined once you normalize the coordinates before SVD.
- **C)** Forty points give 80 equations, so the full projection matrix is identifiable even for this planar target.

## Question 19 · Using a fundamental matrix in both directions (2% of the test grade)

Use the lecture convention xᵀ F x′ = 0 for homogeneous pixels in image 1 and image 2, respectively. Mark each statement Correct or Wrong.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 19.1 | For a fixed x in image 1, the mapping to its epipolar line in image 2 is F x. | ☐ | ☐ |
| 19.2 | After swapping the image names, Fᵀ is a valid fundamental matrix in the same convention. | ☐ | ☐ |
| 19.3 | Knowing F and satisfying the constraint makes the original scanlines horizontal and aligned. | ☐ | ☐ |

## Question 20 · What learned geometry still needs (2% of the test grade)

Mark each statement Correct or Wrong for the learned pipelines in the calibration and epipolar geometry lectures.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 20.1 | GeoCalib estimates camera parameters by fitting geometry to predicted measurements using a numerical optimizer. | ☐ | ☐ |
| 20.2 | At inference, GeoCalib's geometric fitting step updates the weights of the field-prediction network. | ☐ | ☐ |
| 20.3 | A single-image depth model trained to return relative depth can provide metric distances by sorting its predicted depths. | ☐ | ☐ |
| 20.4 | RAFT-Stereo replaces the matching stage but still expects rectified stereo images in the lecture pipeline. | ☐ | ☐ |

## Question 21 · Low ICP error at the wrong alignment (2% of the test grade)

Two scans of a corridor contain repeated, nearly identical alcoves. ICP initialized one alcove away converges with low nearest-neighbor error, but its estimated pose is displaced by one alcove. A distinctive structure visible in both scans was omitted from the registration. Which next step directly addresses the failure?

- **A)** Run more ICP iterations from the same converged alignment.
- **B)** Use matches on the distinctive structure to initialize the alignment, then refine with ICP.
- **C)** Reduce the distance cutoff so only the closest of the current pairs contribute.

## Question 22 · Describing a 3D neighborhood (2% of the test grade)

Mark each statement Correct or Wrong for the lecture's point-cloud descriptors.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 22.1 | A spin image accumulates neighbors in bins defined relative to the reference point's normal. | ☐ | ☐ |
| 22.2 | FPFH uses local surface normals and relative directions to construct a histogram. | ☐ | ☐ |
| 22.3 | Computing the FPFH descriptor at a single point directly estimates the rigid transform between two clouds. | ☐ | ☐ |

## Question 23 · Rigid fitting with known pairs (Python) (6% of the test grade)

Run the code to create matched 3D point sets in metres. Row i of `p` corresponds to row i of `q`. Fit the rigid transform from `p` to `q` using column vectors and the convention q ≈ Rp + t.

```python
import numpy as np

rng = np.random.default_rng(541)
p = np.array([
    [0.7, -0.5, 1.2],
    [1.0, 0.3, -0.6],
    [2.4, 1.8, 0.4],
    [3.1, -0.8, 2.2],
    [0.2, 1.5, 1.2],
    [-0.7, -1.2, 0.5],
    [2.9, 0.5, -0.7],
    [1.4, -0.9, -1.1],
])
q = np.array([
    [1.625, -0.546, 1.227],
    [0.911, -0.076, -0.573],
    [1.363, 2.107, -0.083],
    [3.901, 0.737, 1.391],
    [0.067, 0.794, 1.390],
    [0.782, -2.024, 1.021],
    [2.220, 1.122, -1.286],
    [1.790, -0.921, -1.176],
])
q += rng.normal(0.0, 0.025, size=q.shape)
probe = np.array([1.2, -0.8, 0.6])
```

1. Use `np.mean` along axis 0 to obtain both centroids and subtract them from their respective point sets. With centered row arrays `pc` and `qc`, apply `np.linalg.svd` to `qc.T @ pc` to obtain `U, _, Vt`. Use `R = U @ Vt`. The fitted determinant is positive for these data.
2. Recover the translation as `t = q.mean(axis=0) - R @ p.mean(axis=0)`. Transform the supplied probe with `R @ probe + t`.

What are the x-component of `t` and the y-component of the transformed probe, in metres? Round both to two decimals.

- **A)** 0.59 and -0.46
- **B)** 0.26 and -0.71
- **C)** 0.19 and 0.19
- **D)** 0.46 and -0.62

## Question 24 · Core bridges (2% of the test grade)

Two dense regions are joined by a sparse chain of core points in a DBSCAN result. The interior of each dense region will remain core under a modest increase in the required neighbor count. You keep ε fixed and raise that count until some bridge points cease to be core. There is then no path of core points between the interiors. What happens to the two interiors?

- **A)** They remain in one cluster if a chain of border points still connects them.
- **B)** They merge more strongly because a larger neighbor count relaxes the density requirement.
- **C)** The core interiors split into two clusters.

## Question 25 · k-means assignments (2% of the test grade)

Mark each statement Correct or Wrong for standard Euclidean k-means.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 25.1 | For fixed centroids, the assignment step uses the mean distance from each point to all other members of each cluster. | ☐ | ☐ |
| 25.2 | For fixed nonempty memberships, replacing each center with its assigned samples' centroid minimizes the within-cluster sum of squared distances. | ☐ | ☐ |
| 25.3 | Once assignments stop changing, the resulting distortion is guaranteed to be the global minimum over all assignments. | ☐ | ☐ |

## Question 26 · Testing a fitted range correction (Python) (5% of the test grade)

A sensor returns raw range x in metres. The reference range is y. Run the code to produce noisy calibration observations. The first 24 rows are for training. The last 9 rows are held out and come from a batch with a different offset.

```python
import numpy as np

rng = np.random.default_rng(671)
x = np.r_[np.linspace(2, 9, 24), np.linspace(3, 11, 9)].reshape(-1, 1)
y = 1.18 * x[:, 0] + 1.7 + rng.normal(0, 0.18, size=len(x))
y[24:] -= 0.95
```

1. Fit `sklearn.linear_model.LinearRegression(fit_intercept=True)` with `.fit(x[:24], y[:24])`.
2. Use `.predict(x[24:])` and `sklearn.metrics.mean_squared_error` to find the held-out MSE.

What are the predicted range at the first held-out row and the MSE over all held-out rows? Round both to two decimals.

- **A)** 4.34 and 1.87
- **B)** 5.17 and 0.40
- **C)** 5.26 and 0.88
- **D)** 5.26 and 0.03

## Question 27 · A change of bandwidth (2% of the test grade)

A mean-shift implementation uses a flat window. With a large bandwidth, windows started near two neighboring density peaks at first include samples from both groups and converge to one mode. Which change can make the groups separate, assuming both peaks remain well sampled?

- **A)** Decrease the bandwidth so the updates near each peak draw on a more local neighborhood.
- **B)** Increase the bandwidth so the two peaks exert influence over separate windows.
- **C)** Keep the bandwidth and run additional updates after all starts have converged.

## Question 28 · Predicting belief near a boundary (3% of the test grade)

A robot has belief (0.20, 0.50, 0.30) over cells 1, 2, 3. Its next action independently leaves it in the same cell with probability 0.25 or moves it one cell to the right with probability 0.75. An intended move right out of cell 3 leaves it in cell 3. No new measurement is used. What are the predicted probabilities for cells 2 and 3, in that order? Round to three decimals.

- **A)** 0.350 and 0.075
- **B)** 0.355 and 0.581
- **C)** 0.250 and 0.750
- **D)** 0.275 and 0.675

## Question 29 · Retuning for unpredictable motion (2% of the test grade)

In a scalar Kalman model with x_k = x_(k−1) + w_k and z_k = x_k + v_k, the robot makes faster, less predictable maneuvers. You increase the process variance Q. For the next step, keep the same prior variance and sensor variance R > 0. What happens to the predicted variance and to the measurement gain?

- **A)** The predicted variance increases and the gain decreases.
- **B)** The predicted variance and the gain both increase.
- **C)** The predicted variance stays fixed and the gain decreases.

## Question 30 · Approximating nonlinear or ambiguous beliefs (2% of the test grade)

Mark each statement Correct or Wrong for the lecture's state-estimation extensions.

| Item | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 30.1 | The UKF retains each sigma point as a persistent weighted location hypothesis so that its posterior can remain bimodal. | ☐ | ☐ |
| 30.2 | A particle filter can weight samples by measurement likelihood before normalizing and resampling. | ☐ | ☐ |
| 30.3 | In the lecture's KalmanNet diagram, the neural gain estimate still acts on an innovation derived from the measurement and prediction. | ☐ | ☐ |

## Question 31 · Orientation of a locally planar patch (2% of the test grade)

A centered PCA of a lidar neighborhood on an approximately flat surface has two large, comparable eigenvalues and one much smaller eigenvalue. You need a normal that points toward the sensor. Which procedure is appropriate?

- **A)** Choose the largest-eigenvalue direction and flip it toward the sensor.
- **B)** Choose the smallest-eigenvalue direction and retain the sign returned by the solver.
- **C)** Use the direction from the neighborhood centroid to the sensor as the surface normal.
- **D)** Choose the least-variance direction and flip its sign toward the sensor.

## Question 32 · Neighbor votes under feature noise (Python) (5% of the test grade)

Run the code to generate two local neighborhoods of labeled feature vectors and two query vectors. The two features are already on comparable scales.

```python
import numpy as np

rng = np.random.default_rng(819)
X = np.array([
    [0.45, 0.08], [0.82, 0.82], [1.00, 0.78], [1.37, 0.04],
    [6.45, 0.06], [6.85, 0.87], [7.03, 0.78], [7.41, 0.03],
])
X += rng.normal(0, 0.004, size=X.shape)
y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
query = np.array([[0.0, 0.0], [6.0, 0.0]])
```

1. Use `sklearn.neighbors.KNeighborsClassifier(n_neighbors=3, metric="euclidean", weights="uniform")` and fit it to `X, y`.
2. Use `.predict_proba(query)` to extract the class-1 probability for each query. Select the column for the class labeled 1.

Which probabilities result, in query row order? Round both to two decimals.

- **A)** 0.43 and 0.58
- **B)** 0.00 and 1.00
- **C)** 0.67 and 0.33
- **D)** 0.33 and 0.67

## Question 33 · Finding objects at an unseen scale (2% of the test grade)

A single-scale sliding-window detector rarely proposes a high-scoring box for vehicles that occupy about half the pixel width and height it was trained on. Its features and classifier remain fixed. Which change most directly lets its fixed-size window evaluate those small vehicles at a comparable apparent size?

- **A)** Use an image pyramid that includes a 2× enlargement of the original image.
- **B)** Use an image pyramid that includes a 2× downsampling of the original image.
- **C)** Halve the stride at the original scale.

## Question 34 · Choosing a patch for local tracking (2% of the test grade)

For Lucas–Kanade tracking, two equally bright patches have the same number of pixels. Patch A shows a straight edge with image gradients in essentially one direction. Patch B shows a corner with gradients in two independent directions. Small constant motion and brightness constancy hold in both. Which claim about the local displacement estimate is best supported?

- **A)** The two patches constrain it equally well because their linear systems contain the same number of equations.
- **B)** Patch B better constrains both displacement components.
- **C)** Patch A better constrains both components because the straight edge has a consistent gradient.

## Question 35 · Biases in a visual-inertial state (2% of the test grade)

Which pair of calibration errors does the lecture's visual-inertial tracking state explicitly model as sensor biases alongside pose and velocity?

- **A)** Camera principal-point bias and accelerometer bias.
- **B)** Gyroscope bias and camera focal-length bias.
- **C)** Accelerometer bias and gyroscope bias.

## Question 36 · An appearance match after a long loop (3% of the test grade)

A visual SLAM system returns to a lobby after a long route. Appearance retrieval proposes an old keyframe that looks similar. Several different lobbies in the building have the same decor. Which use of the candidate is appropriate?

- **A)** Add a loop constraint after geometric verification.
- **B)** Treat it as the previous frame and overwrite only the current pose with the stored old pose.
- **C)** Add a loop edge directly, with information proportional to visual similarity.

## Question 37 · Distributing an inconsistent loop residual (3% of the test grade)

In a 1D pose graph, anchor x₀ = 0 m. Two odometry edges measure x₁ − x₀ = +3 m and x₂ − x₁ = +5 m. A verified loop edge measures x₂ − x₀ = +5 m. All three residuals have equal weight. Choose x₁ and x₂ that minimize the sum of squared residuals. Round both to one decimal.

- **A)** 1.5 m and 5.0 m
- **B)** 3.0 m and 6.5 m
- **C)** 3.0 m and 8.0 m
- **D)** 2.0 m and 6.0 m

## Question 38 · Redundant views in visual SLAM (2% of the test grade)

A keyframe-based visual SLAM system spends most of its compute in local mapping. A robot frequently stops, and the tracker inserts nearly identical frames as keyframes while it is stationary. Which change reduces redundant mapping inputs while retaining per-frame tracking and local bundle adjustment?

- **A)** Keep tracking incoming frames but insert fewer near-duplicate keyframes into local mapping.
- **B)** Keep every keyframe and raise the minimum similarity for detecting loops.
- **C)** Keep every keyframe and reduce the number of local bundle-adjustment iterations.

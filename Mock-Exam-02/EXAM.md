# Mock Exam 02

**DTU 34759 · Perception for Autonomous Systems**

Time allowed is two hours. Select one answer per multiple-choice question and one judgment per grid row. Record all responses in the answer sheet.

## Question 1 · Bayer sampling (2% of the test grade)

What does one photosite measure in the Bayer color filter array shown in the lecture?

- **A.** A complete RGB triplet.
- **B.** One color-channel intensity.
- **C.** A hue and saturation pair.
- **D.** The average of the red and blue channels.
- **E.** A color gradient across adjacent sites.

## Question 2 · Smoothing and sharpening (2% of the test grade)

Mark each statement Correct or Wrong for the lecture's mean filter and detail-addition sharpening.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | Mean filtering can reduce noise by averaging nearby intensities. | ☐ | ☐ |
| 2 | The detail layer for sharpening is formed by subtracting the original image from its blurred version. | ☐ | ☐ |
| 3 | The detail layer is scaled and added to the original image to accentuate edges. | ☐ | ☐ |

## Question 3 · Binary morphology (2% of the test grade)

A foreground mask contains small dark holes entirely enclosed by large bright objects. Which operation is intended to fill these holes with a suitably sized structuring element?

- **A.** Opening.
- **B.** Erosion.
- **C.** Connected-component labeling.
- **D.** Closing.
- **E.** Cross-correlation with an edge kernel.

## Question 4 · Connectivity (3% of the test grade)

Two foreground regions are each 4-connected. They have one diagonal contact and no horizontal or vertical contact. No other foreground is present. What happens when labeling changes from 8-connectivity to 4-connectivity?

- **A.** One component becomes two.
- **B.** Two components become one.
- **C.** The regions remain one component.
- **D.** Both regions disappear.
- **E.** Every foreground pixel gets a separate label.

## Question 5 · Local averaging (Python) (4% of the test grade)

Run the code to create a grayscale image. Apply a normalized 3 × 3 mean filter and report the floating-point output at pixel (x, y) = (4, 2), with zero-based image indexing and array order [row, column] = [y, x]. Round to two decimals.

```python
import numpy as np

rng = np.random.default_rng(20260205)
img = np.full((7, 7), 12.0)
img[1:4, 3:6] += rng.permutation([0, 0, 0, 0, 0, 0, 9, 18, 27]).reshape(3, 3)
```

- **A.** 12.00
- **B.** 18.75
- **C.** 18.00
- **D.** 30.00
- **E.** 54.00

## Question 6 · Canny hysteresis (2% of the test grade)

Mark each statement Correct or Wrong. Consider the thresholding and hysteresis stages.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | Responses above the upper threshold are strong edge seeds. | ☐ | ☐ |
| 2 | Every response between the thresholds survives, even when isolated from strong seeds. | ☐ | ☐ |
| 3 | Changing the Gaussian smoothing scale changes the detail available before thresholding. | ☐ | ☐ |

## Question 7 · Detecting features at different scales (3% of the test grade)

A corner-like structure appears much larger in a second image. Which change most directly helps a detector search for it at a comparable scale?

- **A.** Increase the descriptor match tolerance while keeping the detector at one scale.
- **B.** Raise the minimum edge strength everywhere.
- **C.** Evaluate feature responses across a scale space.
- **D.** Increase the number of RANSAC iterations.
- **E.** Swap the query and train descriptors.

## Question 8 · Learned feature matching (2% of the test grade)

You already have SIFT keypoints and descriptors in both images. Which learned method in the slides takes those existing sets as input and can predict correspondences and unmatched points?

- **A.** SuperPoint.
- **B.** LoFTR.
- **C.** RAFT optical flow.
- **D.** Canny.
- **E.** LightGlue.

## Question 9 · Dense optical flow (2% of the test grade)

Which output best describes the dense optical flow discussed in the lecture?

- **A.** A homography shared by all image locations.
- **B.** An image-plane displacement vector for nearly every pixel.
- **C.** A categorical foreground or background label for every pixel.
- **D.** A scalar depth for every pixel.
- **E.** One three-dimensional translation vector for the camera.

## Question 10 · RANSAC hypotheses (2% of the test grade)

Mark each statement Correct or Wrong.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | The residual threshold determines which data points support a candidate model. | ☐ | ☐ |
| 2 | With independent draws and a fixed inlier fraction strictly between zero and one, increasing the sample size above the minimum makes an all-inlier draw more probable. | ☐ | ☐ |
| 3 | Too few iterations can leave an outlier-contaminated hypothesis as the best model tested. | ☐ | ☐ |

## Question 11 · Rejecting descriptor matches (4% of the test grade)

The best and second-best descriptor distances for four tentative matches are shown below. Apply a ratio test that keeps a match only when best distance / second-best distance is strictly less than 0.75. Which tentative matches survive?

| Match | Best | Second-best |
| --- | ---: | ---: |
| 1 | 2 | 8 |
| 2 | 5 | 8 |
| 3 | 6 | 8 |
| 4 | 4 | 5 |

- **A.** 1 only
- **B.** 1 and 3 only
- **C.** 2 and 4 only
- **D.** 1, 2 and 3 only
- **E.** 1 and 2 only

## Question 12 · Rectified search (2% of the test grade)

In the rectified stereo arrangement shown in the lecture, with a horizontal baseline and aligned scanlines, where should a correspondence for a visible left-image pixel be sought in the right image?

- **A.** Along the same row.
- **B.** Along the same column.
- **C.** At exactly the same pixel coordinates.
- **D.** Along a diagonal passing through the principal point.
- **E.** At a fixed displacement equal to the baseline in metres.

## Question 13 · Matching across a depth boundary (3% of the test grade)

A local stereo matcher assumes a single disparity in each square support window. What can happen when the window is enlarged across a sharp foreground–background depth boundary?

- **A.** The estimated disparities must approach zero everywhere.
- **B.** The depth boundary becomes exact because the window contains more samples.
- **C.** The epipolar lines rotate away from horizontal.
- **D.** Support from both surfaces can distort the disparity estimate near the boundary.
- **E.** The physical baseline effectively increases.

## Question 14 · Stereo matching strategies (2% of the test grade)

Mark each statement Correct or Wrong.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | Feature-based sparse stereo estimates disparities first at matched feature locations. | ☐ | ☐ |
| 2 | A local area-based method can score a candidate with a patch around each of the two pixels. | ☐ | ☐ |
| 3 | A global stereo objective must score every pixel independently of its neighbors. | ☐ | ☐ |

## Question 15 · From patch match to depth (4% of the test grade)

A rectified rig has a focal length of 360 pixels and a baseline of 0.15 m. A left-image patch centered at x = 56 has intensities [8, 10, 15]. Right-image candidates on the same row are listed below. Use the sum of squared intensity differences in the listed order, then use disparity d = x_left − x_right to estimate depth. Coordinates are zero-based, with x increasing rightward. Round depth to two decimals.

| Right-image patch center x | Intensities |
| ---: | --- |
| 47 | [9, 12, 14] |
| 50 | [8, 11, 15] |
| 53 | [9, 10, 13] |

- **A.** 6.00 m
- **B.** 9.00 m
- **C.** 18.00 m
- **D.** −9.00 m
- **E.** 1.50 m

## Question 16 · Robust homography calibration (3% of the test grade)

A calibration target is planar. Some detected corners have been paired with the wrong target coordinates. Why use RANSAC before nonlinear homography refinement?

- **A.** To avoid computing projected image coordinates.
- **B.** To estimate a different homography for every corner.
- **C.** To turn an ordinary least-squares objective into a linear system.
- **D.** To force all observed corners to have zero residual.
- **E.** To select a geometrically consistent subset before refining the model.

## Question 17 · Learned calibration (2% of the test grade)

Mark each statement Correct or Wrong for the GeoCalib pipeline shown in the slides.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | The CNN directly outputs focal length as its sole prediction. | ☐ | ☐ |
| 2 | The predicted fields describe projected up directions and latitude angles. | ☐ | ☐ |
| 3 | The solver can give less influence to pixels with low predicted confidence. | ☐ | ☐ |

## Question 18 · Epipolar coordinates (2% of the test grade)

Which pairing of matrices and image-point representations is correct? Follow the lecture convention xᵀ F x′ = 0 for homogeneous pixel points x and x′.

- **A.** E acts on homogeneous pixels, F on normalized camera coordinates.
- **B.** E and F both act only on normalized camera coordinates.
- **C.** E acts on normalized camera coordinates, F on homogeneous pixel coordinates.
- **D.** E acts on 3D world coordinates, F on normalized camera coordinates.
- **E.** F maps a pixel directly to its unique corresponding pixel.

## Question 19 · Pinhole projection (4% of the test grade)

A 3D point is already expressed in the camera frame as (X, Y, Z) = (1, −0.5, 5) metres. The pinhole camera has f_x = 500 px, f_y = 600 px, and principal point (c_x, c_y) = (320, 240) px, with zero skew and no distortion. Image x and y follow the signs of camera X and Y respectively. What is the projected pixel (x, y), to the nearest pixel?

- **A.** (420, 180)
- **B.** (100, −60)
- **C.** (420, 300)
- **D.** (440, 190)
- **E.** (820, −60)

## Question 20 · Learned stereo and metric scale (3% of the test grade)

A rectified stereo system uses RAFT-Stereo. Its disparity map is correct, the focal length is correct, but the software uses a baseline larger than the true baseline. What happens to the reconstructed metric depths?

- **A.** They become negative.
- **B.** They stay correct because the learned matcher knows metric scale.
- **C.** They are too small.
- **D.** They are too large.
- **E.** Only depths in textureless areas change.

## Question 21 · ICP correspondence updates (2% of the test grade)

Mark each statement Correct or Wrong for the lecture's point-to-point ICP loop, with model 1 as the source.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | A source point is associated with its nearest target point at the current alignment. | ☐ | ☐ |
| 2 | A k-d tree can accelerate nearest-neighbor search. | ☐ | ☐ |
| 3 | The first set of correspondences is kept fixed for all iterations. | ☐ | ☐ |

## Question 22 · Coarse point-cloud alignment (2% of the test grade)

Two scans of the same object start with a large pose difference. You already have tentative 3D descriptor matches, many of which are false. What is the role of RANSAC in the lecture's global alignment workflow?

- **A.** Calculate the surface normals from the final ICP residuals.
- **B.** Estimate a coarse rigid pose from matches supported by a consensus.
- **C.** Assign a semantic class to each matched point.
- **D.** Build a k-d tree for local nearest-neighbor lookup.
- **E.** Average transform estimates evenly across all tentative matches.

## Question 23 · One translation-only ICP step (4% of the test grade)

Consider a 2D translation-only version of point-to-point ICP. Start from identity alignment. The source points are (0, 0), (5, 1), and (10, 0). The target points are (1, 0), (6, 2), and (11, 2). Pair each source point with its Euclidean nearest target point. Then fit the translation t minimizing the sum of squared residuals in p_source + t − p_target for those pairs. What is t = (t_x, t_y), to two decimals?

- **A.** (−1.00, −1.00)
- **B.** (1.00, 0.00)
- **C.** (1.00, 2.00)
- **D.** (1.00, 1.00)
- **E.** (3.00, 3.00)

## Question 24 · Choosing k (3% of the test grade)

You run k-means for successive values of k. The distortion drops sharply through k = 3 and then decreases only slightly for larger k. What does the elbow heuristic suggest?

- **A.** Try k = 3 because additional clusters give relatively small reductions in distortion.
- **B.** Use the largest k tested because the elbow is always at the minimum distortion.
- **C.** Try k = 2 because the elbow is immediately before the last large drop.
- **D.** Try k = 1 because distortion measures proximity to the farthest centroid.
- **E.** Treat every point as noise until the curve is flat.

## Question 25 · Mean shift (2% of the test grade)

Mark each statement Correct or Wrong for the mean shift clustering procedure in the lecture.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | An update moves the search window to the mean of the data inside it. | ☐ | ☐ |
| 2 | The user must give the number of clusters before the iterations start. | ☐ | ☐ |
| 3 | Points that converge to nearby modes may be assigned to the same cluster. | ☐ | ☐ |

## Question 26 · Density-based clusters (Python) (4% of the test grade)

Run the code to create planar samples. Use DBSCAN with Euclidean distance, eps = 0.95 and min_samples = 4. Count the point itself among its neighbors. A sample with at least four neighbors within eps is core. Report the counts of core, border, and noise points, in that order. Count each input sample once.

```python
import numpy as np

rng = np.random.default_rng(20260226)
x = rng.permutation([0.0, 0.3, 0.6, 0.9, 1.8, 5.0])
points = np.column_stack((x, np.zeros_like(x)))
```

- **A.** (5, 0, 1)
- **B.** (4, 0, 2)
- **C.** (4, 1, 1)
- **D.** (1, 4, 1)
- **E.** (4, 2, 0)

## Question 27 · Learning task (2% of the test grade)

A sensor dataset pairs each feature vector with a measured continuous surface height. The goal is to predict the height of a new sample. Which lecture task does this describe?

- **A.** Supervised classification.
- **B.** Density-based clustering.
- **C.** Dimensionality reduction.
- **D.** Unsupervised clustering with k-means.
- **E.** Supervised regression.

## Question 28 · KalmanNet (2% of the test grade)

In the lecture's KalmanNet diagram, what does the recurrent network estimate from filter signals and their history?

- **A.** The entire state directly, without using an innovation.
- **B.** The Kalman gain.
- **C.** The latest sensor measurement.
- **D.** A histogram of location cells.
- **E.** The innovation alone.

## Question 29 · Histogram measurement update (4% of the test grade)

A robot has a prior over three cells (1, 2, 3) of (0.50, 0.30, 0.20). The likelihoods of the observed sensor reading in the same order are (0.10, 0.50, 0.50). Apply only the measurement update. What is the posterior probability of cell 2? Round to two decimals.

- **A.** 0.15
- **B.** 0.30
- **C.** 0.45
- **D.** 0.50
- **E.** 0.33

## Question 30 · Position-only sensing (3% of the test grade)

A Kalman filter tracks position and velocity. Its sensor observes position only. The predicted state covariance has a nonzero position–velocity cross-covariance, and the position innovation is nonzero. What can the measurement update do in the stated linear model?

- **A.** Correct both position and velocity in the state mean.
- **B.** Correct only position because the velocity column in the measurement matrix is zero.
- **C.** Correct only velocity because position is directly observed.
- **D.** Change the covariance while leaving both state means fixed.
- **E.** Estimate velocity only if the sensor reports it explicitly.

## Question 31 · Deep detectors (2% of the test grade)

Mark each statement Correct or Wrong.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | A two-stage detector such as Faster R-CNN proposes regions before classifying them. | ☐ | ☐ |
| 2 | A one-stage detector such as YOLO must first run a separate proposal stage. | ☐ | ☐ |
| 3 | Instance segmentation distinguishes individual objects of the same class. | ☐ | ☐ |

## Question 32 · Retaining principal components (2% of the test grade)

A PCA model has already been fitted. Which quantity tells you how much variance is explained by the direction of a particular principal component?

- **A.** The largest coordinate of its eigenvector.
- **B.** The mean of the projected training samples.
- **C.** The eigenvalue associated with that component.
- **D.** The number of entries in its eigenvector.
- **E.** The sign of the eigenvector.

## Question 33 · Suppressing overlapping boxes (Python) (4% of the test grade)

Run the code to create detection boxes for one class. Each row is [x_min, y_min, x_max, y_max] with continuous box boundaries, so width is x_max − x_min. IDs are 1-based row numbers. Apply greedy non-maximum suppression in descending score order. Suppress boxes with IoU strictly greater than 0.50 with a kept box. Which IDs remain?

```python
import numpy as np

rng = np.random.default_rng(20260233)
boxes = np.array([
    [0, 0, 4, 4],
    [1, 0, 5, 4],
    [2, 0, 6, 4],
    [8, 0, 12, 4],
    [9, 0, 13, 4],
], dtype=float)
boxes += np.tile(rng.integers(10, 40, size=2), 2)
scores = np.array([0.95, 0.90, 0.85, 0.80, 0.75])
```

- **A.** 1 and 4
- **B.** 1, 2 and 4
- **C.** 1, 3, 4 and 5
- **D.** 2, 4 and 5
- **E.** 1, 3 and 4

## Question 34 · 3D-to-2D odometry (2% of the test grade)

A VO system has metric 3D landmark coordinates from the previous frame, matched 2D pixel positions in the current frame, and known intrinsics. Which relative pose formulation uses those observations directly?

- **A.** 3D-to-3D rigid registration.
- **B.** Perspective from n points (PnP).
- **C.** 2D-to-2D essential matrix estimation.
- **D.** Dense optical flow.
- **E.** Single-view intrinsic calibration.

## Question 35 · Visual-inertial scale (3% of the test grade)

A monocular visual odometry system is upgraded with a calibrated IMU. The platform undergoes translational accelerations that sufficiently excite the visual-inertial estimator. Which quantity can now become observable compared with using the moving camera alone?

- **A.** The absolute world origin.
- **B.** The absolute altitude above sea level.
- **C.** The semantic category of each tracked feature.
- **D.** The metric scale of the trajectory.
- **E.** The absolute heading with respect to geographic north.

## Question 36 · SLAM system components (2% of the test grade)

Mark each statement Correct or Wrong for the lecture's visual SLAM architecture.

| Sub | Statement | Correct | Wrong |
| ---: | --- | :---: | :---: |
| 1 | The front end can establish data associations across frames. | ☐ | ☐ |
| 2 | The optimization back end is restricted to frame-to-frame feature matching. | ☐ | ☐ |
| 3 | ORB-SLAM has a loop-closing thread that searches for loops with new keyframes. | ☐ | ☐ |

## Question 37 · Weighting graph constraints (2% of the test grade)

In the lecture's linear SLAM example, independent scalar constraints have different measurement variances. Which diagonal weight multiplies each squared residual in the weighted least-squares objective?

- **A.** The inverse of that constraint's variance.
- **B.** The inverse of that constraint's standard deviation.
- **C.** The variance itself.
- **D.** The standard deviation itself.
- **E.** The squared measured value.

## Question 38 · Sparse bundle adjustment (2% of the test grade)

In bundle adjustment with known intrinsics, each ordinary image-observation residual comes from projecting one landmark into one camera. Why is the Jacobian of these residuals with respect to all poses and landmarks sparse?

- **A.** Only one camera pose can change in an iteration.
- **B.** Every projection residual is exactly zero after linearization.
- **C.** Each residual depends directly on its observing pose and observed landmark, so most other partial derivatives are zero.
- **D.** The solver removes all landmarks from the objective before computing derivatives.
- **E.** Known intrinsics make every derivative with respect to pose zero.

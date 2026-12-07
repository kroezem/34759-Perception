---
title: "Mock Exam 02: questions and answers"
nav_title: "Mock 02 Q&A"
section: Previous questions
order: 2
search_kind: question
summary: "All 38 questions of Mock Exam 02 with the correct answer, why it is right, why each other option is wrong, and the slides it comes from. Search finds these as <b>mock Q</b> results."
keywords: "mock exam 2 previous questions answers solutions practice"
---

::: tip How to use this page
Each question is shown as it was asked, followed by its answer. Grid questions have the answer filled in for every statement. The explanations are short; for the full theory, follow the slide reference to the topic chapter.
:::

## Q1 · Bayer sampling

*Mock 02 · Week 01 · 2%*

What does one photosite measure in the Bayer color filter array shown in the lecture?

- **A.** A complete RGB triplet.
- **B.** One color-channel intensity.
- **C.** A hue and saturation pair.
- **D.** The average of the red and blue channels.
- **E.** A color gradient across adjacent sites.

::: answer Answer: B
- **A.** The array samples color channels at different sites.
- **B (correct).** Each site has one color filter.
- **C.** These are color-space coordinates, not Bayer measurements.
- **D.** The site samples its own channel.
- **E.** A spatial derivative would require multiple samples.

Source — Week 01 - Image Processing, PDF pp. 7–11.
:::

## Q2 · Smoothing and sharpening

*Mock 02 · Week 01 · 2%*

Mark each statement Correct or Wrong for the lecture's mean filter and detail-addition sharpening.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | Mean filtering can reduce noise by averaging nearby intensities. | ✅ **Correct** |
| 2 | The detail layer for sharpening is formed by subtracting the original image from its blurred version. | ❌ **Wrong** |
| 3 | The detail layer is scaled and added to the original image to accentuate edges. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Correct
- **1. Correct.** Averaging reduces local fluctuations.
- **2. Wrong.** The procedure subtracts the blurred image from the original.
- **3. Correct.** Adding back a positive multiple emphasizes local detail.

Source — Week 01 - Image Processing, PDF pp. 18–20, 38–43.
:::

## Q3 · Binary morphology

*Mock 02 · Week 01 · 2%*

A foreground mask contains small dark holes entirely enclosed by large bright objects. Which operation is intended to fill these holes with a suitably sized structuring element?

- **A.** Opening.
- **B.** Erosion.
- **C.** Connected-component labeling.
- **D.** Closing.
- **E.** Cross-correlation with an edge kernel.

::: answer Answer: D
- **A.** Opening primarily removes small bright foreground structures.
- **B.** Erosion expands dark holes by shrinking their foreground boundary.
- **C.** Labeling identifies regions but does not fill them.
- **D (correct).** Dilation followed by erosion fills sufficiently small holes.
- **E.** The response measures changes around the holes instead of filling the mask.

Source — Week 01 - Image Processing, PDF pp. 54–57.
:::

## Q4 · Connectivity

*Mock 02 · Week 01 · 3%*

Two foreground regions are each 4-connected. They have one diagonal contact and no horizontal or vertical contact. No other foreground is present. What happens when labeling changes from 8-connectivity to 4-connectivity?

- **A.** One component becomes two.
- **B.** Two components become one.
- **C.** The regions remain one component.
- **D.** Both regions disappear.
- **E.** Every foreground pixel gets a separate label.

::: answer Answer: A
- **A (correct).** The diagonal contact supplies a path only under 8-connectivity.
- **B.** Removing diagonal adjacency cannot merge regions.
- **C.** There is no remaining edge between the regions.
- **D.** Connectivity changes the grouping, while foreground pixels remain.
- **E.** Paths within each region still connect its pixels.

Source — Week 01 - Image Processing, PDF pp. 59.
:::

## Q5 · Local averaging (Python)

*Mock 02 · Week 01 · 4%*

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

::: answer Answer: C
- **A.** This is the background level before the added intensities.
- **B.** This uses eight as the divisor for the added intensity.
- **C (correct).** The nine-pixel window contributes a total of 162.
- **D.** This divides the added intensity by three.
- **E.** This is the sum of the increments alone.

Source — Week 01 - Image Processing, PDF pp. 20, 28, 33.
:::

## Q6 · Canny hysteresis

*Mock 02 · Week 02 · 2%*

Mark each statement Correct or Wrong. Consider the thresholding and hysteresis stages.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | Responses above the upper threshold are strong edge seeds. | ✅ **Correct** |
| 2 | Every response between the thresholds survives, even when isolated from strong seeds. | ❌ **Wrong** |
| 3 | Changing the Gaussian smoothing scale changes the detail available before thresholding. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Correct
- **1. Correct.** These responses can start a retained edge chain.
- **2. Wrong.** Hysteresis requires a connection to a strong seed.
- **3. Correct.** Smoothing acts before the final edge selection.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 14–15.
:::

## Q7 · Detecting features at different scales

*Mock 02 · Week 02 · 3%*

A corner-like structure appears much larger in a second image. Which change most directly helps a detector search for it at a comparable scale?

- **A.** Increase the descriptor match tolerance while keeping the detector at one scale.
- **B.** Raise the minimum edge strength everywhere.
- **C.** Evaluate feature responses across a scale space.
- **D.** Increase the number of RANSAC iterations.
- **E.** Swap the query and train descriptors.

::: answer Answer: C
- **A.** Matching cannot supply keypoints the detector never found.
- **B.** A stronger threshold does not search for structures at a different scale.
- **C (correct).** Responses can then be sought at scales appropriate to each image.
- **D.** More samples help geometric verification after matching.
- **E.** Swapping matching direction leaves the detector scale unchanged.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 23–26.
:::

## Q8 · Learned feature matching

*Mock 02 · Week 02 · 2%*

You already have SIFT keypoints and descriptors in both images. Which learned method in the slides takes those existing sets as input and can predict correspondences and unmatched points?

- **A.** SuperPoint.
- **B.** LoFTR.
- **C.** RAFT optical flow.
- **D.** Canny.
- **E.** LightGlue.

::: answer Answer: E
- **A.** It detects keypoints and produces descriptors from images.
- **B.** It uses detector-free matching over image features.
- **C.** It estimates dense displacement from images.
- **D.** It detects edges in a single image.
- **E (correct).** It matches supplied keypoints and descriptors, including SIFT.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 60–62, 64.
:::

## Q9 · Dense optical flow

*Mock 02 · Week 02 · 2%*

Which output best describes the dense optical flow discussed in the lecture?

- **A.** A homography shared by all image locations.
- **B.** An image-plane displacement vector for nearly every pixel.
- **C.** A categorical foreground or background label for every pixel.
- **D.** A scalar depth for every pixel.
- **E.** One three-dimensional translation vector for the camera.

::: answer Answer: B
- **A.** Dense flow gives a local displacement field.
- **B (correct).** Each vector describes apparent image motion between frames.
- **C.** Flow vectors describe motion and do not assign these labels.
- **D.** Image displacement is a two-dimensional quantity.
- **E.** Camera translation is a different quantity from the dense image field.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 38–39, 64.
:::

## Q10 · RANSAC hypotheses

*Mock 02 · Week 02 · 2%*

Mark each statement Correct or Wrong.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | The residual threshold determines which data points support a candidate model. | ✅ **Correct** |
| 2 | With independent draws and a fixed inlier fraction strictly between zero and one, increasing the sample size above the minimum makes an all-inlier draw more probable. | ❌ **Wrong** |
| 3 | Too few iterations can leave an outlier-contaminated hypothesis as the best model tested. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Correct
- **1. Correct.** Points sufficiently close to the model count as inliers.
- **2. Wrong.** Every extra sampled point must also be an inlier.
- **3. Correct.** A clean minimal sample may never be drawn.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 50–53.
:::

## Q11 · Rejecting descriptor matches

*Mock 02 · Week 02 · 4%*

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

::: answer Answer: E
- **A.** Match 2 also passes.
- **B.** Match 3 sits exactly at the cutoff, and match 2 passes.
- **C.** Match 1 passes and match 4 exceeds the cutoff.
- **D.** This would include the equality case.
- **E (correct).** Their ratios are 0.25 and 0.625. The others are 0.75 and 0.8.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 35.
:::

## Q12 · Rectified search

*Mock 02 · Week 03 · 2%*

In the rectified stereo arrangement shown in the lecture, with a horizontal baseline and aligned scanlines, where should a correspondence for a visible left-image pixel be sought in the right image?

- **A.** Along the same row.
- **B.** Along the same column.
- **C.** At exactly the same pixel coordinates.
- **D.** Along a diagonal passing through the principal point.
- **E.** At a fixed displacement equal to the baseline in metres.

::: answer Answer: A
- **A (correct).** The aligned epipolar lines are horizontal.
- **B.** That corresponds to vertical displacement.
- **C.** A finite-depth point can have nonzero horizontal disparity.
- **D.** Horizontal rectification does not impose this diagonal.
- **E.** The pixel displacement depends on depth and focal length.

Source — Week 03 - Stereo Vision, PDF pp. 26–30, 50.
:::

## Q13 · Matching across a depth boundary

*Mock 02 · Week 03 · 3%*

A local stereo matcher assumes a single disparity in each square support window. What can happen when the window is enlarged across a sharp foreground–background depth boundary?

- **A.** The estimated disparities must approach zero everywhere.
- **B.** The depth boundary becomes exact because the window contains more samples.
- **C.** The epipolar lines rotate away from horizontal.
- **D.** Support from both surfaces can distort the disparity estimate near the boundary.
- **E.** The physical baseline effectively increases.

::: answer Answer: D
- **A.** Window size imposes no such value.
- **B.** Samples on opposite sides support different disparities.
- **C.** Changing a support window leaves rectification unchanged.
- **D (correct).** The single-disparity assumption fails across the window.
- **E.** The baseline is fixed by the camera centers.

Source — Week 03 - Stereo Vision, PDF pp. 52–55.
:::

## Q14 · Stereo matching strategies

*Mock 02 · Week 03 · 2%*

Mark each statement Correct or Wrong.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | Feature-based sparse stereo estimates disparities first at matched feature locations. | ✅ **Correct** |
| 2 | A local area-based method can score a candidate with a patch around each of the two pixels. | ✅ **Correct** |
| 3 | A global stereo objective must score every pixel independently of its neighbors. | ❌ **Wrong** |

::: answer Answers: 1 Correct, 2 Correct, 3 Wrong
- **1. Correct.** Sparse matching provides matches where features correspond.
- **2. Correct.** The patches supply local intensity evidence.
- **3. Wrong.** Global methods can jointly optimize with interactions between nearby disparities.

Source — Week 03 - Stereo Vision, PDF pp. 49–50, 56–59.
:::

## Q15 · From patch match to depth

*Mock 02 · Week 03 · 4%*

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

::: answer Answer: B
- **A.** This uses the disparity of the candidate at x = 47.
- **B (correct).** The x = 50 candidate has the smallest SSD, so d = 6 pixels.
- **C.** This uses the disparity of the candidate at x = 53.
- **D.** The disparity sign is reversed.
- **E.** This divides by the square of the disparity.

Source — Week 03 - Stereo Vision, PDF pp. 32–43, 52–53.
:::

## Q16 · Robust homography calibration

*Mock 02 · Week 04 · 3%*

A calibration target is planar. Some detected corners have been paired with the wrong target coordinates. Why use RANSAC before nonlinear homography refinement?

- **A.** To avoid computing projected image coordinates.
- **B.** To estimate a different homography for every corner.
- **C.** To turn an ordinary least-squares objective into a linear system.
- **D.** To force all observed corners to have zero residual.
- **E.** To select a geometrically consistent subset before refining the model.

::: answer Answer: E
- **A.** Evaluating inliers requires projecting candidate matches.
- **B.** The aim is one shared homography supported by the inliers.
- **C.** RANSAC is a hypothesis-and-consensus procedure.
- **D.** Mismatches should lose influence rather than be fit exactly.
- **E (correct).** Refinement can then improve fit on the selected inliers.

Source — Week 04 - Camera Projection and Calibration, PDF pp. 19.
:::

## Q17 · Learned calibration

*Mock 02 · Week 04 · 2%*

Mark each statement Correct or Wrong for the GeoCalib pipeline shown in the slides.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | The CNN directly outputs focal length as its sole prediction. | ❌ **Wrong** |
| 2 | The predicted fields describe projected up directions and latitude angles. | ✅ **Correct** |
| 3 | The solver can give less influence to pixels with low predicted confidence. | ✅ **Correct** |

::: answer Answers: 1 Wrong, 2 Correct, 3 Correct
- **1. Wrong.** It predicts dense geometric fields and confidence.
- **2. Correct.** These fields connect image evidence to camera geometry.
- **3. Correct.** Confidence weights the geometric fit.

Source — Week 04 - Camera Projection and Calibration, PDF pp. 23–27.
:::

## Q18 · Epipolar coordinates

*Mock 02 · Week 04 · 2%*

Which pairing of matrices and image-point representations is correct? Follow the lecture convention xᵀ F x′ = 0 for homogeneous pixel points x and x′.

- **A.** E acts on homogeneous pixels, F on normalized camera coordinates.
- **B.** E and F both act only on normalized camera coordinates.
- **C.** E acts on normalized camera coordinates, F on homogeneous pixel coordinates.
- **D.** E acts on 3D world coordinates, F on normalized camera coordinates.
- **E.** F maps a pixel directly to its unique corresponding pixel.

::: answer Answer: C
- **A.** The coordinate representations are reversed.
- **B.** F incorporates the intrinsics to work in pixel coordinates.
- **C (correct).** Each pixel point is premultiplied by its camera's inverse intrinsic matrix to obtain normalized coordinates for E.
- **D.** Both constraints use image rays or image points in their respective representations.
- **E.** The constraint restricts possible matches to an epipolar line.

Source — Week 04 - Epipolar Geometry and the Fundamental Matrix, PDF pp. 8–12.
:::

## Q19 · Pinhole projection

*Mock 02 · Week 04 · 4%*

A 3D point is already expressed in the camera frame as (X, Y, Z) = (1, −0.5, 5) metres. The pinhole camera has f_x = 500 px, f_y = 600 px, and principal point (c_x, c_y) = (320, 240) px, with zero skew and no distortion. Image x and y follow the signs of camera X and Y respectively. What is the projected pixel (x, y), to the nearest pixel?

- **A.** (420, 180)
- **B.** (100, −60)
- **C.** (420, 300)
- **D.** (440, 190)
- **E.** (820, −60)

::: answer Answer: A
- **A (correct).** Scale by inverse depth and add the principal point.
- **B.** This omits the principal-point offset.
- **C.** This reverses the specified sign of the vertical projection.
- **D.** This swaps f_x and f_y.
- **E.** This omits division by depth.

Source — Week 04 - Camera Projection and Calibration, PDF pp. 5–10.
:::

## Q20 · Learned stereo and metric scale

*Mock 02 · Week 04 · 3%*

A rectified stereo system uses RAFT-Stereo. Its disparity map is correct, the focal length is correct, but the software uses a baseline larger than the true baseline. What happens to the reconstructed metric depths?

- **A.** They become negative.
- **B.** They stay correct because the learned matcher knows metric scale.
- **C.** They are too small.
- **D.** They are too large.
- **E.** Only depths in textureless areas change.

::: answer Answer: D
- **A.** A positive baseline preserves the sign of depth for positive disparity.
- **B.** Converting its disparity to metric depth still uses the calibration.
- **C.** The baseline is in the numerator.
- **D (correct).** At fixed disparity and focal length, depth is proportional to the baseline supplied.
- **E.** The wrong scale affects every depth converted from a valid disparity.

Source — Week 04 - Epipolar Geometry and the Fundamental Matrix, PDF pp. 22–24.
:::

## Q21 · ICP correspondence updates

*Mock 02 · Week 05 · 2%*

Mark each statement Correct or Wrong for the lecture's point-to-point ICP loop, with model 1 as the source.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | A source point is associated with its nearest target point at the current alignment. | ✅ **Correct** |
| 2 | A k-d tree can accelerate nearest-neighbor search. | ✅ **Correct** |
| 3 | The first set of correspondences is kept fixed for all iterations. | ❌ **Wrong** |

::: answer Answers: 1 Correct, 2 Correct, 3 Wrong
- **1. Correct.** The current source locations determine proximity.
- **2. Correct.** It avoids exhaustively scanning the target for each source point.
- **3. Wrong.** The source moves, so nearest neighbors are sought again.

Source — Week 05 - Point Cloud Registration and Pose Estimation, PDF pp. 17–19.
:::

## Q22 · Coarse point-cloud alignment

*Mock 02 · Week 05 · 2%*

Two scans of the same object start with a large pose difference. You already have tentative 3D descriptor matches, many of which are false. What is the role of RANSAC in the lecture's global alignment workflow?

- **A.** Calculate the surface normals from the final ICP residuals.
- **B.** Estimate a coarse rigid pose from matches supported by a consensus.
- **C.** Assign a semantic class to each matched point.
- **D.** Build a k-d tree for local nearest-neighbor lookup.
- **E.** Average transform estimates evenly across all tentative matches.

::: answer Answer: B
- **A.** The workflow starts with models that already have normals.
- **B (correct).** It tests transformations against other matches to resist false correspondences.
- **C.** Consensus supports a pose estimate, while semantic labels are outside this task.
- **D.** A k-d tree supports efficient search in ICP.
- **E.** Consensus rejects hypotheses with weak support.

Source — Week 05 - Point Cloud Registration and Pose Estimation, PDF pp. 29–30, 34–37.
:::

## Q23 · One translation-only ICP step

*Mock 02 · Week 05 · 4%*

Consider a 2D translation-only version of point-to-point ICP. Start from identity alignment. The source points are (0, 0), (5, 1), and (10, 0). The target points are (1, 0), (6, 2), and (11, 2). Pair each source point with its Euclidean nearest target point. Then fit the translation t minimizing the sum of squared residuals in p_source + t − p_target for those pairs. What is t = (t_x, t_y), to two decimals?

- **A.** (−1.00, −1.00)
- **B.** (1.00, 0.00)
- **C.** (1.00, 2.00)
- **D.** (1.00, 1.00)
- **E.** (3.00, 3.00)

::: answer Answer: D
- **A.** This aligns target to source.
- **B.** This uses only the first matched displacement.
- **C.** This uses only the last matched displacement.
- **D (correct).** The three displacements are (1, 0), (1, 1), and (1, 2). Their mean minimizes squared error.
- **E.** This sums the displacements without averaging.

Source — Week 05 - Point Cloud Registration and Pose Estimation, PDF pp. 17–23.
:::

## Q24 · Choosing k

*Mock 02 · Week 06 · 3%*

You run k-means for successive values of k. The distortion drops sharply through k = 3 and then decreases only slightly for larger k. What does the elbow heuristic suggest?

- **A.** Try k = 3 because additional clusters give relatively small reductions in distortion.
- **B.** Use the largest k tested because the elbow is always at the minimum distortion.
- **C.** Try k = 2 because the elbow is immediately before the last large drop.
- **D.** Try k = 1 because distortion measures proximity to the farthest centroid.
- **E.** Treat every point as noise until the curve is flat.

::: answer Answer: A
- **A (correct).** This is the change from steep to shallow decrease.
- **B.** The heuristic uses the change in slope.
- **C.** This would omit the large improvement at k = 3.
- **D.** Distortion uses distances to the closest centroid.
- **E.** k-means assigns points to clusters, and the heuristic does not require a flat curve.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 22–23.
:::

## Q25 · Mean shift

*Mock 02 · Week 06 · 2%*

Mark each statement Correct or Wrong for the mean shift clustering procedure in the lecture.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | An update moves the search window to the mean of the data inside it. | ✅ **Correct** |
| 2 | The user must give the number of clusters before the iterations start. | ❌ **Wrong** |
| 3 | Points that converge to nearby modes may be assigned to the same cluster. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Correct
- **1. Correct.** The shifted center becomes the location for the next update.
- **2. Wrong.** The procedure groups points according to their converged modes.
- **3. Correct.** Mode proximity is used for grouping.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 27–29, 37–39.
:::

## Q26 · Density-based clusters (Python)

*Mock 02 · Week 06 · 4%*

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

::: answer Answer: C
- **A.** The five clustered samples include a border sample.
- **B.** The sample at 1.8 lies within reach of a core point.
- **C (correct).** The first four positions on the x-axis are core, 1.8 is border, and 5.0 is noise.
- **D.** All four positions from 0.0 to 0.9 qualify as core when the sample itself is counted.
- **E.** The isolated sample has no core neighbor and is noise.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 43–49.
:::

## Q27 · Learning task

*Mock 02 · Week 06 · 2%*

A sensor dataset pairs each feature vector with a measured continuous surface height. The goal is to predict the height of a new sample. Which lecture task does this describe?

- **A.** Supervised classification.
- **B.** Density-based clustering.
- **C.** Dimensionality reduction.
- **D.** Unsupervised clustering with k-means.
- **E.** Supervised regression.

::: answer Answer: E
- **A.** The target is a continuous measurement instead of a class.
- **B.** Clustering groups data without using the given target heights as supervision.
- **C.** Reducing feature dimensions does not itself predict the target.
- **D.** Centroid assignments do not use the paired heights as regression targets.
- **E (correct).** The observed height supplies a numerical target for each training vector.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 10–13, 19.
:::

## Q28 · KalmanNet

*Mock 02 · Week 07 · 2%*

In the lecture's KalmanNet diagram, what does the recurrent network estimate from filter signals and their history?

- **A.** The entire state directly, without using an innovation.
- **B.** The Kalman gain.
- **C.** The latest sensor measurement.
- **D.** A histogram of location cells.
- **E.** The innovation alone.

::: answer Answer: B
- **A.** The corrected state still uses the shared innovation-based update.
- **B (correct).** The learned gain multiplies the innovation in the state correction.
- **C.** The sensor supplies the measurement.
- **D.** The diagram concerns a Kalman-style update.
- **E.** The innovation comes from the actual and predicted measurements.

Source — Week 07 - State Estimation - Histogram and Kalman Filters, PDF pp. 34.
:::

## Q29 · Histogram measurement update

*Mock 02 · Week 07 · 4%*

A robot has a prior over three cells (1, 2, 3) of (0.50, 0.30, 0.20). The likelihoods of the observed sensor reading in the same order are (0.10, 0.50, 0.50). Apply only the measurement update. What is the posterior probability of cell 2? Round to two decimals.

- **A.** 0.15
- **B.** 0.30
- **C.** 0.45
- **D.** 0.50
- **E.** 0.33

::: answer Answer: D
- **A.** This is the unnormalized prior–likelihood product.
- **B.** This is the prior probability of cell 2.
- **C.** This normalizes the likelihoods alone and omits the prior.
- **D (correct).** The evidence is 0.05 + 0.15 + 0.10 = 0.30, so cell 2 has mass 0.15 / 0.30.
- **E.** Equal mass across the three cells ignores their different weighted likelihoods.

Source — Week 07 - State Estimation - Histogram and Kalman Filters, PDF pp. 10–11.
:::

## Q30 · Position-only sensing

*Mock 02 · Week 07 · 3%*

A Kalman filter tracks position and velocity. Its sensor observes position only. The predicted state covariance has a nonzero position–velocity cross-covariance, and the position innovation is nonzero. What can the measurement update do in the stated linear model?

- **A.** Correct both position and velocity in the state mean.
- **B.** Correct only position because the velocity column in the measurement matrix is zero.
- **C.** Correct only velocity because position is directly observed.
- **D.** Change the covariance while leaving both state means fixed.
- **E.** Estimate velocity only if the sensor reports it explicitly.

::: answer Answer: A
- **A (correct).** The cross-covariance couples the velocity correction to the position innovation.
- **B.** That column is zero, but the velocity row of the gain can be nonzero.
- **C.** The position gain is nonzero with the stated covariance.
- **D.** The nonzero innovation produces a mean correction.
- **E.** Correlation and the dynamics allow indirect estimation.

Source — Week 07 - State Estimation - Histogram and Kalman Filters, PDF pp. 26–30.
:::

## Q31 · Deep detectors

*Mock 02 · Week 08 · 2%*

Mark each statement Correct or Wrong.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | A two-stage detector such as Faster R-CNN proposes regions before classifying them. | ✅ **Correct** |
| 2 | A one-stage detector such as YOLO must first run a separate proposal stage. | ❌ **Wrong** |
| 3 | Instance segmentation distinguishes individual objects of the same class. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Correct
- **1. Correct.** Region proposals precede classification.
- **2. Wrong.** It predicts classes and boxes in one pass.
- **3. Correct.** It separates instances in addition to assigning categories.

Source — Week 08 - Classification, PCA and Object Detection, PDF pp. 38–41.
:::

## Q32 · Retaining principal components

*Mock 02 · Week 08 · 2%*

A PCA model has already been fitted. Which quantity tells you how much variance is explained by the direction of a particular principal component?

- **A.** The largest coordinate of its eigenvector.
- **B.** The mean of the projected training samples.
- **C.** The eigenvalue associated with that component.
- **D.** The number of entries in its eigenvector.
- **E.** The sign of the eigenvector.

::: answer Answer: C
- **A.** An eigenvector describes direction.
- **B.** A mean is not a measure of spread in that direction.
- **C (correct).** Eigenvalues quantify the variance along their corresponding axes.
- **D.** That is the dimension of the original feature space.
- **E.** Reversing the direction leaves its variance unchanged.

Source — Week 08 - Classification, PCA and Object Detection, PDF pp. 15–17.
:::

## Q33 · Suppressing overlapping boxes (Python)

*Mock 02 · Week 08 · 4%*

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

::: answer Answer: E
- **A.** Box 3 has too little overlap with box 1 and remains.
- **B.** Box 2 is suppressed by box 1, and box 3 remains.
- **C.** Box 4 suppresses box 5.
- **D.** Box 1 beats box 2 on score, and box 4 suppresses box 5.
- **E (correct).** IoU is 0.60 for 1 with 2 and 4 with 5, and 1/3 for 1 with 3. A suppressed box never suppresses another.

Source — Week 08 - Classification, PCA and Object Detection, PDF pp. 40.
:::

## Q34 · 3D-to-2D odometry

*Mock 02 · Week 09 · 2%*

A VO system has metric 3D landmark coordinates from the previous frame, matched 2D pixel positions in the current frame, and known intrinsics. Which relative pose formulation uses those observations directly?

- **A.** 3D-to-3D rigid registration.
- **B.** Perspective from n points (PnP).
- **C.** 2D-to-2D essential matrix estimation.
- **D.** Dense optical flow.
- **E.** Single-view intrinsic calibration.

::: answer Answer: B
- **A.** It would also require corresponding current-frame 3D coordinates.
- **B (correct).** PnP fits pose by projecting known 3D points into measured image locations.
- **C.** This formulation uses two sets of calibrated image observations and does not directly consume the known 3D points.
- **D.** Flow provides image displacements, rather than directly solving for pose from 3D-to-2D pairs.
- **E.** The intrinsics are given and the unknown is relative pose.

Source — Week 09 - Visual Odometry and VIO, PDF pp. 13–16, 19–21.
:::

## Q35 · Visual-inertial scale

*Mock 02 · Week 09 · 3%*

A monocular visual odometry system is upgraded with a calibrated IMU. The platform undergoes translational accelerations that sufficiently excite the visual-inertial estimator. Which quantity can now become observable compared with using the moving camera alone?

- **A.** The absolute world origin.
- **B.** The absolute altitude above sea level.
- **C.** The semantic category of each tracked feature.
- **D.** The metric scale of the trajectory.
- **E.** The absolute heading with respect to geographic north.

::: answer Answer: D
- **A.** Local inertial measurements do not supply a global position reference.
- **B.** A local metric trajectory does not supply a sea-level reference.
- **C.** Accelerations provide inertial information rather than category labels.
- **D (correct).** With sufficient excitation, inertial measurements provide a metric cue absent from monocular projection.
- **E.** Gravity can constrain tilt but supplies no north reference.

Source — Week 09 - Visual Odometry and VIO, PDF pp. 27–28.
:::

## Q36 · SLAM system components

*Mock 02 · Week 10 · 2%*

Mark each statement Correct or Wrong for the lecture's visual SLAM architecture.

| Sub | Statement | Answer |
| ---: | --- | :---: |
| 1 | The front end can establish data associations across frames. | ✅ **Correct** |
| 2 | The optimization back end is restricted to frame-to-frame feature matching. | ❌ **Wrong** |
| 3 | ORB-SLAM has a loop-closing thread that searches for loops with new keyframes. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Correct
- **1. Correct.** It supplies matches and related measurements for state estimation.
- **2. Wrong.** Bundle adjustment and graph optimization are among its roles.
- **3. Correct.** Loop closing runs alongside tracking and local mapping.

Source — Week 10 - Visual SLAM and Optimization, PDF pp. 41–44.
:::

## Q37 · Weighting graph constraints

*Mock 02 · Week 10 · 2%*

In the lecture's linear SLAM example, independent scalar constraints have different measurement variances. Which diagonal weight multiplies each squared residual in the weighted least-squares objective?

- **A.** The inverse of that constraint's variance.
- **B.** The inverse of that constraint's standard deviation.
- **C.** The variance itself.
- **D.** The standard deviation itself.
- **E.** The squared measured value.

::: answer Answer: A
- **A (correct).** Greater variance gives a smaller weight to its error.
- **B.** This can scale the unsquared residual, but the squared residual takes the inverse variance.
- **C.** This would increase the influence of noisier constraints.
- **D.** This also gives larger weights to noisier constraints.
- **E.** The weighting reflects uncertainty rather than the measurement magnitude.

Source — Week 10 - Visual SLAM and Optimization, PDF pp. 22–25.
:::

## Q38 · Sparse bundle adjustment

*Mock 02 · Week 10 · 2%*

In bundle adjustment with known intrinsics, each ordinary image-observation residual comes from projecting one landmark into one camera. Why is the Jacobian of these residuals with respect to all poses and landmarks sparse?

- **A.** Only one camera pose can change in an iteration.
- **B.** Every projection residual is exactly zero after linearization.
- **C.** Each residual depends directly on its observing pose and observed landmark, so most other partial derivatives are zero.
- **D.** The solver removes all landmarks from the objective before computing derivatives.
- **E.** Known intrinsics make every derivative with respect to pose zero.

::: answer Answer: C
- **A.** The solver can update multiple poses together.
- **B.** Linearization does not force residuals to vanish.
- **C (correct).** Changing unrelated poses and landmarks leaves that particular projection unchanged.
- **D.** Landmarks still enter the projection residuals.
- **E.** Extrinsic pose still affects where landmarks project.

Source — Week 10 - Visual SLAM and Optimization, PDF pp. 9, 36–39.
:::

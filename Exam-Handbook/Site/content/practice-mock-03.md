---
title: "Mock Exam 03: questions and answers"
nav_title: "Mock 03 Q&A"
section: Previous questions
order: 3
search_kind: question
summary: "All 38 questions of Mock Exam 03 with the correct answer, why it is right, why each other option is wrong, and the slides it comes from. Search finds these as <b>mock Q</b> results."
keywords: "mock exam 3 previous questions answers solutions practice"
---

::: tip How to use this page
Each question is shown as it was asked, followed by its answer. Grid questions have the answer filled in for every statement. The explanations are short; for the full theory, follow the slide reference to the topic chapter.
:::

## Q1 · Otsu threshold selection

*Mock 03 · Week 01 · 2%*

An engineer uses the lecture's basic Otsu method on a grayscale image. Mark each statement Correct or Wrong.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 1.1 | It picks the threshold that minimizes the variance of all original intensities pooled into one class. | ❌ **Wrong** |
| 1.2 | It evaluates the two class variances with equal weights even when the classes have different numbers of pixels. | ❌ **Wrong** |
| 1.3 | It picks one threshold for the image by searching across candidate thresholds. | ✅ **Correct** |

::: answer Answers: 1 Wrong, 2 Wrong, 3 Correct
- **1.1 Wrong.** It compares the weighted variances calculated within two classes. Pooling every original intensity would give the same variance for every threshold.
- **1.2 Wrong.** Their weights reflect their pixel fractions.
- **1.3 Correct.** The selected value may differ between images while remaining global within this image.

Source — Week 01 - Image Processing, PDF pp. 45–46.
:::

## Q2 · Channels and pixel locations

*Mock 03 · Week 01 · 2%*

A 640 × 480, 8-bit RGB image has already been separated into three planes. How does the red plane relate to the full image?

- **A)** It has one third as many pixel locations and the same 8-bit value at each sampled location.
- **B)** It has the same number of pixel locations and one 8-bit value at each location.
- **C)** It has the same number of pixel locations and three 8-bit values stored at each location.

::: answer Answer: B
- **A)** This confuses the full RGB planes with a color-filter mosaic.
- **B)** Each channel is a 2D array covering the same grid.
- **C)** Three values describe the joint RGB pixel, rather than one plane.

Source — Week 01 - Image Processing, PDF pp. 13–16.
:::

## Q3 · Denoising before thresholding (Python)

*Mock 03 · Week 01 · 5%*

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

::: answer Answer: B
- **A)** Use a 3 × 3 arithmetic mean with cv2.blur before the second threshold instead of a median.
- **B)** Apply the median to the original image, then use the same threshold for the second count.
- **C)** Skip median filtering and threshold the original image for both counts.
- **D)** Use the median-filtered image for both counts, reporting the second stage's count twice.

Source — Week 01 - Image Processing, PDF pp. 45, 48–50.
:::

## Q4 · Separating joined regions

*Mock 03 · Week 01 · 2%*

A binary mask contains two large filled squares joined by a one-pixel-wide straight foreground bridge. The squares are well separated apart from the bridge. You want to break the bridge and restore most of the surviving square interiors to their original extent. Which operation with a centered 3 × 3 square structuring element best fits the objective?

- **A)** Erode once, then stop.
- **B)** Dilate, then erode.
- **C)** Erode, then dilate.

::: answer Answer: C
- **A)** Erosion can remove the bridge but stopping there leaves the squares shrunken along their boundaries.
- **B)** Closing initially reinforces the bridge. On this mask it does not remove existing foreground with the stated symmetric kernel.
- **C)** The thin bridge cannot support the erosion kernel. Dilation then regrows the surviving interiors without regrowing the long bridge.

Source — Week 01 - Image Processing, PDF pp. 54–57.
:::

## Q5 · Detail-addition sharpening

*Mock 03 · Week 01 · 3%*

Before sharpening, two neighboring pixels have intensities 140 and 80. The blurred image has values 110 and 105 at the same two positions. Apply detail-addition sharpening with detail gain 0.6. Use floating-point intensities without clipping and round the outputs to the nearest integer. What are the two sharpened intensities, in the same order?

- **A)** 158 and 65
- **B)** 122 and 95
- **C)** 110 and 105
- **D)** 102 and 33

::: answer Answer: A
- **A)** Add 0.6 times the original-minus-blurred difference at each pixel.
- **B)** The sign of the detail layer is reversed.
- **C)** The blurred image has been used as the output rather than as an ingredient.
- **D)** This scales the original image and the detail together.

Source — Week 01 - Image Processing, PDF pp. 38–43.
:::

## Q6 · Verifying learned correspondences

*Mock 03 · Week 02 · 3%*

LoFTR supplies confident candidate matches for two views of a repetitive facade. Some high-confidence matches land on the wrong repetition, with large residuals to the geometry shared by most matches. You need geometrically supported matches for pose estimation. What should you do next?

- **A)** Tighten confidence filtering and treat the survivors as geometric inliers.
- **B)** Fit a two-view model robustly and retain the geometrically consistent subset.
- **C)** Switch to SuperPoint and LightGlue, then accept the matcher's predicted correspondences directly.

::: answer Answer: B
- **A)** It interprets correspondence confidence as an epipolar inlier test.
- **B)** RANSAC tests candidate matches against a common geometric model.
- **C)** Changing the detector and matcher can affect correspondence quality. Geometric evidence still requires testing a shared model.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 62, 65–67.
:::

## Q7 · SIFT orientation and description

*Mock 03 · Week 02 · 2%*

Mark each statement Correct or Wrong for the lecture's SIFT pipeline.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 7.1 | The orientation assignment uses a histogram of local gradient directions. | ✅ **Correct** |
| 7.2 | The orientation assigned to a keypoint gives the camera's physical orientation in the world frame. | ❌ **Wrong** |
| 7.3 | The bins for orientation assignment and the bins in each spatial cell of the descriptor have the same angular resolution. | ❌ **Wrong** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Wrong
- **7.1 Correct.** The histogram summarizes nearby gradients at the keypoint's scale.
- **7.2 Wrong.** The orientation is defined from local image structure.
- **7.3 Wrong.** The lecture's assignment uses 36 bins, while descriptor cells use 8.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 27–31.
:::

## Q8 · Signed derivatives (Python)

*Mock 03 · Week 02 · 5%*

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

::: answer Answer: C
- **A)** Use CV_8U for both derivatives. Negative values are clipped to zero.
- **B)** Set ksize to 1, replacing the stated 3 × 3 Sobel kernels.
- **C)** Keep the sign, take the indicated derivative in each region and use a 3 × 3 Sobel kernel.
- **D)** Use the y derivative in the first region and the x derivative in the second.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 7–11.
:::

## Q9 · Hough accumulator resolution

*Mock 03 · Week 02 · 2%*

A line detector produces one cluster of votes around the parameters of a real line. The edge positions are noisy. You make both accumulator bin widths much smaller without changing the parameter ranges or noise. What is a plausible immediate effect?

- **A)** The peak becomes more concentrated in one cell because each cell represents a more specific line.
- **B)** The peak keeps the same number of votes because the edge map and vote rule are unchanged.
- **C)** A single line's votes can spread over more cells, reducing the strongest cell's support.

::: answer Answer: C
- **A)** Distinct noisy votes can land in different cells when each cell is narrower.
- **B)** Total voting evidence is distinct from the number of votes landing in one quantized cell.
- **C)** Finer quantization improves resolution but can split the noisy vote cluster.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 44–49, 52.
:::

## Q10 · Choosing a flow estimator

*Mock 03 · Week 02 · 2%*

A small-window Lucas–Kanade tracker performs well on tiny frame-to-frame shifts. You now need a dense image-plane field on pairs with much larger displacements and several independently moving objects. Among the following options, which most directly addresses both requirements?

- **A)** Use RAFT to compare learned features across locations and refine a dense flow field.
- **B)** Keep sparse Lucas–Kanade and sample additional points within each existing feature window.
- **C)** Fit one homography to the tracked features and use it to predict every pixel's displacement.

::: answer Answer: A
- **A)** All-pairs feature correlations provide evidence for larger matches, and the output is dense.
- **B)** More equations in the same small neighborhood leave the small-displacement linearization and the sparse output in place.
- **C)** One global model extrapolates densely but cannot express the stated independent motions.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 38–39, 63–64.
:::

## Q11 · Evaluating robust fits

*Mock 03 · Week 02 · 2%*

Mark each statement Correct or Wrong for the RANSAC loop in the lecture.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 11.1 | The minimal subset supplies enough data to fit a candidate model. | ✅ **Correct** |
| 11.2 | The initial hypothesis is scored only on points in the subset that generated it. | ❌ **Wrong** |
| 11.3 | Inlier membership can differ between two hypotheses even with the same residual cutoff. | ✅ **Correct** |
| 11.4 | The final refit uses all inliers supporting the selected hypothesis. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Correct, 4 Correct
- **11.1 Correct.** Sampling begins with the number needed to produce the hypothesis.
- **11.2 Wrong.** Its residuals are checked on all data to find consensus.
- **11.3 Correct.** Their geometric predictions can differ.
- **11.4 Correct.** The refit exploits the consensus instead of limiting itself to the original sample.

Source — Week 02 - Edges, Features, Optical Flow and Robust Fitting, PDF pp. 50–53.
:::

## Q12 · Missing stereo evidence

*Mock 03 · Week 03 · 2%*

A small scene point is visible in the left rectified image but fully occluded in the right image. Your scanline matcher finds a similarly colored candidate on the correct right-image epipolar line. What follows?

- **A)** The candidate is a valid match once its photometric cost is lower than every other candidate's.
- **B)** A left-to-right match is unsupported for this scene point even if a candidate has a low cost.
- **C)** Subpixel fitting around the candidate can recover the true correspondence if the intensity scores are smooth.

::: answer Answer: B
- **A)** Being the best available candidate cannot create a projection of the hidden point.
- **B)** The line restricts possible locations of a visible correspondence. Occlusion removes that evidence.
- **C)** Subpixel fitting refines a supported minimum and cannot undo occlusion.

Source — Week 03 - Stereo Vision, PDF pp. 45–47, 55.
:::

## Q13 · Epipolar construction

*Mock 03 · Week 03 · 2%*

Mark each statement Correct or Wrong for a general two-camera rig with distinct centers and finite epipoles. The observed point lies off the camera baseline.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 13.1 | The camera centers and scene point determine an epipolar plane. | ✅ **Correct** |
| 13.2 | The epipole in an image is the principal point of that camera by definition. | ❌ **Wrong** |
| 13.3 | Fixing one observed pixel fixes the 3D point on its viewing ray before the second image is used. | ❌ **Wrong** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Wrong
- **13.1 Correct.** The three noncollinear points define the plane.
- **13.2 Wrong.** It is the projection of the other camera's center.
- **13.3 Wrong.** The pixel fixes the ray direction, while the point's depth remains unknown.

Source — Week 03 - Stereo Vision, PDF pp. 13–24.
:::

## Q14 · Regularization in stereo

*Mock 03 · Week 03 · 3%*

A joint stereo matcher minimizes a sum of data costs plus a weighted cost for changes in disparity between neighboring pixels. On a continuous wall of constant disparity, nearly periodic texture causes alternating disparities. Nonzero disparity jumps have positive penalty. Which change makes the constant-disparity solution more competitive without ruling out jumps at real depth boundaries?

- **A)** Decrease the change penalty so the strongest local matches dominate.
- **B)** Keep the change penalty and minimize each pixel's data cost independently.
- **C)** Enforce equal disparity across every scanline, including where a foreground object crosses the wall.
- **D)** Increase the relative weight of the disparity-change term in the joint objective.

::: answer Answer: D
- **A)** This lets small local cost differences favor the noisy alternating result.
- **B)** Independent minimization discards the relative cost of neighboring disparities.
- **C)** This can remove alternation but also rules out genuine disparities across an occluding foreground boundary. The request is about the relative costs in the given objective.
- **D)** This costs the alternating solution more because it introduces jumps across the wall.

Source — Week 03 - Stereo Vision, PDF pp. 56–59.
:::

## Q15 · Cropped and resized stereo pair

*Mock 03 · Week 03 · 3%*

In a rectified stereo pair, a point is at a left horizontal coordinate of 244 px and a right horizontal coordinate of 220 px. The focal length is 720 px and the baseline is 0.18 m. A display pipeline removes the first 12 columns from the left image only, then scales both horizontal coordinate systems by exactly 0.5 about their new origins. Coordinates are zero-based, and this calculation uses the exact coordinate transform without interpolation offsets.

What are the **displayed** coordinate difference x_left − x_right in pixels and the **true** scene depth in metres? Round both to one decimal.

- **A)** 6.0 px and 10.8 m
- **B)** 12.0 px and 5.4 m
- **C)** 6.0 px and 5.4 m
- **D)** 18.0 px and 5.4 m

::: answer Answer: C
- **A)** The observed difference is computed correctly, but the changed principal-point offset is ignored in converting this difference to depth.
- **B)** This accounts for resizing but forgets the left crop when reporting the displayed difference.
- **C)** The left coordinate first becomes 232, then the displayed difference is (232 − 220)/2. True depth comes from the original calibrated disparity of 24 px.
- **D)** This applies the crop offset with the opposite sign or to the right image instead of the left.

Source — Week 03 - Stereo Vision, PDF pp. 32–43.
:::

## Q16 · Exposure offset in local matching

*Mock 03 · Week 03 · 2%*

A correct right-image patch differs from its left-image reference only by a nonzero additive brightness offset. A wrong candidate happens to have a lower raw SSD. The patches have nonzero variance, and the wrong candidate is not an affine copy of the reference. For normalized cross-correlation, center each patch by its own mean and scale it to unit Euclidean norm before taking the dot product. Which score ranks the correct patch above the wrong one?

- **A)** Zero-mean normalized cross-correlation, maximizing the score.
- **B)** SSD divided by the common number of pixels, minimizing the score.
- **C)** Raw SSD after subtracting one common intensity offset from both patches, minimizing the score.

::: answer Answer: A
- **A)** Subtracting patch means removes the offset. The correct patch then correlates perfectly.
- **B)** This scales every raw SSD by the same positive factor, preserving their ranking.
- **C)** Subtracting the same offset from both inputs leaves every pixel difference unchanged.

Source — Week 03 - Stereo Vision, PDF pp. 46–47, 52–53.
:::

## Q17 · Where the camera is located

*Mock 03 · Week 04 · 3%*

Use a world-to-camera transform X_c = R X_w + t with column vectors. R is a +90° right-handed rotation about z, so it sends the world +x basis vector to camera +y. The translation is t = (2, −5, 1) m. What are the world coordinates of the camera center C, to the nearest metre?

- **A)** (−2, 5, −1)
- **B)** (5, 2, −1)
- **C)** (−5, −2, −1)
- **D)** (−5, −2, 1)

::: answer Answer: B
- **A)** This negates t without changing from the camera coordinate basis.
- **B)** Set X_c = 0 and solve C = −Rᵀt.
- **C)** This rotates by R instead of Rᵀ after negating t.
- **D)** This applies Rᵀ to t without the minus sign.

Source — Week 04 - Camera Projection and Calibration, PDF pp. 5–7.
:::

## Q18 · A calibration system with excess equations

*Mock 03 · Week 04 · 2%*

You try to estimate an unconstrained 3 × 4 projection matrix by DLT from 40 exact 3D–2D correspondences in one view. All world points lie on the plane Z = 0. What best explains why the full matrix is underdetermined even with many equations?

- **A)** The terms multiplying world Z never contribute. The data determine at most a plane-to-image mapping.
- **B)** The matrix becomes determined once you normalize the coordinates before SVD.
- **C)** Forty points give 80 equations, so the full projection matrix is identifiable even for this planar target.

::: answer Answer: A
- **A)** The corresponding coefficients cannot be recovered from these observations alone.
- **B)** Normalization can improve conditioning but cannot supply missing out-of-plane measurements.
- **C)** An equation count is necessary but does not establish rank. The plane makes the coefficients of Z invisible.

Source — Week 04 - Camera Projection and Calibration, PDF pp. 10–14, 16–18.
:::

## Q19 · Using a fundamental matrix in both directions

*Mock 03 · Week 04 · 2%*

Use the lecture convention xᵀ F x′ = 0 for homogeneous pixels in image 1 and image 2, respectively. Mark each statement Correct or Wrong.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 19.1 | For a fixed x in image 1, the mapping to its epipolar line in image 2 is F x. | ❌ **Wrong** |
| 19.2 | After swapping the image names, Fᵀ is a valid fundamental matrix in the same convention. | ✅ **Correct** |
| 19.3 | Knowing F and satisfying the constraint makes the original scanlines horizontal and aligned. | ❌ **Wrong** |

::: answer Answers: 1 Wrong, 2 Correct, 3 Wrong
- **19.1 Wrong.** The constraint is (Fᵀx)ᵀx′ = 0. The transpose belongs in this mapping direction.
- **19.2 Correct.** Transposing the scalar leaves the equation unchanged and changes the matrix order.
- **19.3 Wrong.** Rectification is a separate image warp. The constraint also applies before it.

Source — Week 04 - Epipolar Geometry and the Fundamental Matrix, PDF pp. 8–12, 15–16.
:::

## Q20 · What learned geometry still needs

*Mock 03 · Week 04 · 2%*

Mark each statement Correct or Wrong for the learned pipelines in the calibration and epipolar geometry lectures.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 20.1 | GeoCalib estimates camera parameters by fitting geometry to predicted measurements using a numerical optimizer. | ✅ **Correct** |
| 20.2 | At inference, GeoCalib's geometric fitting step updates the weights of the field-prediction network. | ❌ **Wrong** |
| 20.3 | A single-image depth model trained to return relative depth can provide metric distances by sorting its predicted depths. | ❌ **Wrong** |
| 20.4 | RAFT-Stereo replaces the matching stage but still expects rectified stereo images in the lecture pipeline. | ✅ **Correct** |

::: answer Answers: 1 Correct, 2 Wrong, 3 Wrong, 4 Correct
- **20.1 Correct.** The network supplies predicted fields and confidence for the geometric fit.
- **20.2 Wrong.** At inference the optimizer estimates camera parameters from the predicted fields. Gradients through the solver help train the field predictor during training.
- **20.3 Wrong.** Ordering imposes no metric length scale.
- **20.4 Correct.** It predicts disparity from a rectified pair. Its output can then be converted using the rig geometry.

Source — Week 04 - Camera Projection and Calibration / Epipolar Geometry and the Fundamental Matrix, PDF pp. 22–28 (Calibration), 21–24 (Epipolar).
:::

## Q21 · Low ICP error at the wrong alignment

*Mock 03 · Week 05 · 2%*

Two scans of a corridor contain repeated, nearly identical alcoves. ICP initialized one alcove away converges with low nearest-neighbor error, but its estimated pose is displaced by one alcove. A distinctive structure visible in both scans was omitted from the registration. Which next step directly addresses the failure?

- **A)** Run more ICP iterations from the same converged alignment.
- **B)** Use matches on the distinctive structure to initialize the alignment, then refine with ICP.
- **C)** Reduce the distance cutoff so only the closest of the current pairs contribute.

::: answer Answer: B
- **A)** A converged wrong local solution can remain stable under additional iterations.
- **B)** Those matches can break the symmetry that misled nearest-neighbor assignment.
- **C)** The incorrect repeated structures already form close pairs. Stricter gating can preserve them and discard less usual evidence.

Source — Week 05 - Point Cloud Registration and Pose Estimation, PDF pp. 14–17, 26–28.
:::

## Q22 · Describing a 3D neighborhood

*Mock 03 · Week 05 · 2%*

Mark each statement Correct or Wrong for the lecture's point-cloud descriptors.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 22.1 | A spin image accumulates neighbors in bins defined relative to the reference point's normal. | ✅ **Correct** |
| 22.2 | FPFH uses local surface normals and relative directions to construct a histogram. | ✅ **Correct** |
| 22.3 | Computing the FPFH descriptor at a single point directly estimates the rigid transform between two clouds. | ❌ **Wrong** |

::: answer Answers: 1 Correct, 2 Correct, 3 Wrong
- **22.1 Correct.** The binning grid is built around the surface normal.
- **22.2 Correct.** It summarizes local angular relationships.
- **22.3 Wrong.** Descriptors aid matching. Pose estimation needs relationships across the two clouds.

Source — Week 05 - Point Cloud Registration and Pose Estimation, PDF pp. 29–33.
:::

## Q23 · Rigid fitting with known pairs (Python)

*Mock 03 · Week 05 · 6%*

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

::: answer Answer: D
- **A)** Transpose the fitted rotation and use it in both the translation and residual calculation.
- **B)** Perform SVD on the uncentered cross-product q.T @ p, then compute translation with that rotation.
- **C)** Take t as the direct centroid difference without rotating the source centroid first.
- **D)** Center both clouds, use the fitted rotation from p to q and translate the rotated source centroid to the target centroid.

Source — Week 05 - Point Cloud Registration and Pose Estimation, PDF pp. 21–23.
:::

## Q24 · Core bridges

*Mock 03 · Week 06 · 2%*

Two dense regions are joined by a sparse chain of core points in a DBSCAN result. The interior of each dense region will remain core under a modest increase in the required neighbor count. You keep ε fixed and raise that count until some bridge points cease to be core. There is then no path of core points between the interiors. What happens to the two interiors?

- **A)** They remain in one cluster if a chain of border points still connects them.
- **B)** They merge more strongly because a larger neighbor count relaxes the density requirement.
- **C)** The core interiors split into two clusters.

::: answer Answer: C
- **A)** Border points can join a cluster but cannot supply edges in a path of core points.
- **B)** Raising the count tightens the criterion for core status.
- **C)** The core regions are no longer density-connected through core edges.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 43–49.
:::

## Q25 · k-means assignments

*Mock 03 · Week 06 · 2%*

Mark each statement Correct or Wrong for standard Euclidean k-means.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 25.1 | For fixed centroids, the assignment step uses the mean distance from each point to all other members of each cluster. | ❌ **Wrong** |
| 25.2 | For fixed nonempty memberships, replacing each center with its assigned samples' centroid minimizes the within-cluster sum of squared distances. | ✅ **Correct** |
| 25.3 | Once assignments stop changing, the resulting distortion is guaranteed to be the global minimum over all assignments. | ❌ **Wrong** |

::: answer Answers: 1 Wrong, 2 Correct, 3 Wrong
- **25.1 Wrong.** Assignment compares distances to centroids.
- **25.2 Correct.** The mean minimizes squared Euclidean deviations for that fixed cluster.
- **25.3 Wrong.** Initialization can lead to different locally stable assignments.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 20–25.
:::

## Q26 · Testing a fitted range correction (Python)

*Mock 03 · Week 06 · 5%*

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

::: answer Answer: C
- **A)** Fit with fit_intercept=False and force the regression through the origin.
- **B)** Fit on all rows, leaking the held-out observations into training.
- **C)** Fit the intercept and slope on the training rows, then evaluate on the held-out rows.
- **D)** Predict from the correct model but report MSE on the training rows.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 11–16.
:::

## Q27 · A change of bandwidth

*Mock 03 · Week 06 · 2%*

A mean-shift implementation uses a flat window. With a large bandwidth, windows started near two neighboring density peaks at first include samples from both groups and converge to one mode. Which change can make the groups separate, assuming both peaks remain well sampled?

- **A)** Decrease the bandwidth so the updates near each peak draw on a more local neighborhood.
- **B)** Increase the bandwidth so the two peaks exert influence over separate windows.
- **C)** Keep the bandwidth and run additional updates after all starts have converged.

::: answer Answer: A
- **A)** A smaller window reduces averaging across the gap.
- **B)** Larger windows encompass at least as much of the other group at a fixed starting position.
- **C)** Additional updates at the same fixed point do not separate the modes.

Source — Week 06 - Point Cloud Clustering and Regression, PDF pp. 27–29, 37–39.
:::

## Q28 · Predicting belief near a boundary

*Mock 03 · Week 07 · 3%*

A robot has belief (0.20, 0.50, 0.30) over cells 1, 2, 3. Its next action independently leaves it in the same cell with probability 0.25 or moves it one cell to the right with probability 0.75. An intended move right out of cell 3 leaves it in cell 3. No new measurement is used. What are the predicted probabilities for cells 2 and 3, in that order? Round to three decimals.

- **A)** 0.350 and 0.075
- **B)** 0.355 and 0.581
- **C)** 0.250 and 0.750
- **D)** 0.275 and 0.675

::: answer Answer: D
- **A)** This applies the shift to the left, with a matching stay-at-boundary rule.
- **B)** This discards the blocked rightward mass and renormalizes the remainder.
- **C)** This propagates only from the most likely starting cell.
- **D)** Cell 2 gets stationary mass from cell 2 and incoming mass from cell 1. Cell 3 retains all its prior mass and receives right-moving mass from cell 2.

Source — Week 07 - State Estimation - Histogram and Kalman Filters, PDF pp. 8–12.
:::

## Q29 · Retuning for unpredictable motion

*Mock 03 · Week 07 · 2%*

In a scalar Kalman model with x_k = x_(k−1) + w_k and z_k = x_k + v_k, the robot makes faster, less predictable maneuvers. You increase the process variance Q. For the next step, keep the same prior variance and sensor variance R > 0. What happens to the predicted variance and to the measurement gain?

- **A)** The predicted variance increases and the gain decreases.
- **B)** The predicted variance and the gain both increase.
- **C)** The predicted variance stays fixed and the gain decreases.

::: answer Answer: B
- **A)** This uses the gain's response to increased measurement noise instead of process noise.
- **B)** Process noise raises predicted variance, which raises its share of the total predicted measurement variance.
- **C)** That describes an increase in R alone, which does not enter the state prediction.

Source — Week 07 - State Estimation - Histogram and Kalman Filters, PDF pp. 22, 29–30.
:::

## Q30 · Approximating nonlinear or ambiguous beliefs

*Mock 03 · Week 07 · 2%*

Mark each statement Correct or Wrong for the lecture's state-estimation extensions.

| Item | Statement | Answer |
| ---: | --- | :---: |
| 30.1 | The UKF retains each sigma point as a persistent weighted location hypothesis so that its posterior can remain bimodal. | ❌ **Wrong** |
| 30.2 | A particle filter can weight samples by measurement likelihood before normalizing and resampling. | ✅ **Correct** |
| 30.3 | In the lecture's KalmanNet diagram, the neural gain estimate still acts on an innovation derived from the measurement and prediction. | ✅ **Correct** |

::: answer Answers: 1 Wrong, 2 Correct, 3 Correct
- **30.1 Wrong.** Its sigma points approximate moments of a single Gaussian.
- **30.2 Correct.** This implements the measurement update on a sample representation.
- **30.3 Correct.** It replaces gain computation while retaining the innovation-based correction.

Source — Week 07 - State Estimation - Histogram and Kalman Filters, PDF pp. 31–34.
:::

## Q31 · Orientation of a locally planar patch

*Mock 03 · Week 08 · 2%*

A centered PCA of a lidar neighborhood on an approximately flat surface has two large, comparable eigenvalues and one much smaller eigenvalue. You need a normal that points toward the sensor. Which procedure is appropriate?

- **A)** Choose the largest-eigenvalue direction and flip it toward the sensor.
- **B)** Choose the smallest-eigenvalue direction and retain the sign returned by the solver.
- **C)** Use the direction from the neighborhood centroid to the sensor as the surface normal.
- **D)** Choose the least-variance direction and flip its sign toward the sensor.

::: answer Answer: D
- **A)** That direction follows large spread within the plane.
- **B)** Eigenvector sign is arbitrary, so that sign does not guarantee sensor-facing orientation.
- **C)** That is a viewing direction and is generally not perpendicular to the patch.
- **D)** That direction is perpendicular to the two dominant directions. The dot product with the sensor direction determines the facing sign.

Source — Week 08 - Classification, PCA and Object Detection, PDF pp. 19–21.
:::

## Q32 · Neighbor votes under feature noise (Python)

*Mock 03 · Week 08 · 5%*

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

::: answer Answer: C
- **A)** Use inverse-distance weighting instead of uniform votes.
- **B)** Use only the closest neighbor, producing a probability of 0 or 1.
- **C)** Use the three Euclidean nearest neighbors of each query and divide the class-1 count by three.
- **D)** Use Manhattan distance, which changes the third selected neighbor at each query.

Source — Week 08 - Classification, PCA and Object Detection, PDF pp. 23–26.
:::

## Q33 · Finding objects at an unseen scale

*Mock 03 · Week 08 · 2%*

A single-scale sliding-window detector rarely proposes a high-scoring box for vehicles that occupy about half the pixel width and height it was trained on. Its features and classifier remain fixed. Which change most directly lets its fixed-size window evaluate those small vehicles at a comparable apparent size?

- **A)** Use an image pyramid that includes a 2× enlargement of the original image.
- **B)** Use an image pyramid that includes a 2× downsampling of the original image.
- **C)** Halve the stride at the original scale.

::: answer Answer: A
- **A)** The smaller vehicles occupy roughly the training footprint in that enlarged image.
- **B)** That makes those vehicles even smaller relative to the window.
- **C)** Finer placement helps alignment but does not change the ratio of object size to window size.

Source — Week 08 - Classification, PCA and Object Detection, PDF pp. 38–41.
:::

## Q34 · Choosing a patch for local tracking

*Mock 03 · Week 09 · 2%*

For Lucas–Kanade tracking, two equally bright patches have the same number of pixels. Patch A shows a straight edge with image gradients in essentially one direction. Patch B shows a corner with gradients in two independent directions. Small constant motion and brightness constancy hold in both. Which claim about the local displacement estimate is best supported?

- **A)** The two patches constrain it equally well because their linear systems contain the same number of equations.
- **B)** Patch B better constrains both displacement components.
- **C)** Patch A better constrains both components because the straight edge has a consistent gradient.

::: answer Answer: B
- **A)** Many equations from parallel gradients can still constrain just one motion component.
- **B)** Independent gradient directions give independent motion constraints.
- **C)** A consistent direction constrains motion across the edge while leaving motion along it weakly constrained.

Source — Week 09 - Visual Odometry and VIO, PDF pp. 9–12.
:::

## Q35 · Biases in a visual-inertial state

*Mock 03 · Week 09 · 2%*

Which pair of calibration errors does the lecture's visual-inertial tracking state explicitly model as sensor biases alongside pose and velocity?

- **A)** Camera principal-point bias and accelerometer bias.
- **B)** Gyroscope bias and camera focal-length bias.
- **C)** Accelerometer bias and gyroscope bias.

::: answer Answer: C
- **A)** The state discussed includes two IMU bias vectors. Camera principal point is an intrinsic parameter outside this listed state.
- **B)** The gyroscope bias belongs here, while focal length is not the other inertial bias.
- **C)** The state carries a separate bias for each inertial sensor.

Source — Week 09 - Visual Odometry and VIO, PDF pp. 27–28.
:::

## Q36 · An appearance match after a long loop

*Mock 03 · Week 10 · 3%*

A visual SLAM system returns to a lobby after a long route. Appearance retrieval proposes an old keyframe that looks similar. Several different lobbies in the building have the same decor. Which use of the candidate is appropriate?

- **A)** Add a loop constraint after geometric verification.
- **B)** Treat it as the previous frame and overwrite only the current pose with the stored old pose.
- **C)** Add a loop edge directly, with information proportional to visual similarity.

::: answer Answer: A
- **A)** A verified loop edge lets the graph optimize the trajectory while respecting other measurements.
- **B)** Old and new views may differ in pose. Overwriting one node also ignores the chain of graph constraints.
- **C)** Similar appearance is retrieval evidence but does not establish a geometric relationship.

Source — Week 10 - Visual SLAM and Optimization, PDF pp. 14–17, 42–43.
:::

## Q37 · Distributing an inconsistent loop residual

*Mock 03 · Week 10 · 3%*

In a 1D pose graph, anchor x₀ = 0 m. Two odometry edges measure x₁ − x₀ = +3 m and x₂ − x₁ = +5 m. A verified loop edge measures x₂ − x₀ = +5 m. All three residuals have equal weight. Choose x₁ and x₂ that minimize the sum of squared residuals. Round both to one decimal.

- **A)** 1.5 m and 5.0 m
- **B)** 3.0 m and 6.5 m
- **C)** 3.0 m and 8.0 m
- **D)** 2.0 m and 6.0 m

::: answer Answer: D
- **A)** This treats the loop measurement as an exact constraint and only spreads the discrepancy across the odometry edges.
- **B)** This fixes the first odometry edge exactly and compromises only at the last pose.
- **C)** This satisfies both odometry edges exactly and puts the entire discrepancy on the loop.
- **D)** The two odometry increments shrink by 1 m each and the loop residual is +1 m. Equal weights spread the discrepancy equally in magnitude.

Source — Week 10 - Visual SLAM and Optimization, PDF pp. 15–16, 18–23.
:::

## Q38 · Redundant views in visual SLAM

*Mock 03 · Week 10 · 2%*

A keyframe-based visual SLAM system spends most of its compute in local mapping. A robot frequently stops, and the tracker inserts nearly identical frames as keyframes while it is stationary. Which change reduces redundant mapping inputs while retaining per-frame tracking and local bundle adjustment?

- **A)** Keep tracking incoming frames but insert fewer near-duplicate keyframes into local mapping.
- **B)** Keep every keyframe and raise the minimum similarity for detecting loops.
- **C)** Keep every keyframe and reduce the number of local bundle-adjustment iterations.

::: answer Answer: A
- **A)** Tracking can continue per frame while mapping and bundle adjustment use a selected subset.
- **B)** A stricter retrieval gate affects loop candidates, leaving the many duplicate keyframes in local mapping.
- **C)** That reduces solver effort per update, while the duplicate keyframes still enter the map.

Source — Week 10 - Visual SLAM and Optimization, PDF pp. 36, 41–44.
:::

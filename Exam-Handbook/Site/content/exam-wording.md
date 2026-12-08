---
title: "Exam wording vs strict definitions: loosely true, strictly wrong"
nav_title: "Exam wording traps"
section: Exam tools
order: 3
summary: "Statements that exam papers phrase loosely, and which way to answer them. The left column is what you read in the question, the middle what is strictly true, the right the answer the course expects. Covers every week."
keywords: "exam wording loose strict hessian structure tensor invariant optimal global local deterministic guaranteed equals approximates always never all any correct wrong statement trap terminology"
---

::: tip How to use this page
Correct/Wrong statements are often **true in the course's sense but loosely worded**, or **sound right but contain one overreaching word** ("always", "guaranteed", "global", "equals", "fully"). Find the statement here and answer as in the last column. Rule of thumb: if the statement matches what the slides **say**, answer Correct even if a textbook would be pickier. If it adds a strong word the slides never claim, it is usually Wrong.
:::

## Week 1 · Image processing

| Statement as written | Strictly | Course answer |
|---|---|---|
| "RGB encodes intensity explicitly" | intensity is spread across R, G, B | **Wrong** (HSV's V and Lab's L do encode it) |
| "A Bayer sensor measures R, G and B at every pixel" | each photosite measures **one** channel; the other two are interpolated (demosaicing) | **Wrong** |
| "The median filter is linear" | it is a non-linear (order-statistic) filter | **Wrong** |
| "Convolution and correlation give the same result" | only for kernels **symmetric** under 180° rotation | **Wrong** in general; **Correct** for symmetric kernels (mean, Gaussian) |
| "Otsu minimises the within-class variance" / "maximises the between-class variance" | the same thing, two ways of saying it | **Correct** (both) |
| "Opening = erosion then dilation" | yes; closing = dilation then erosion | **Correct** |
| "8-connectivity gives more components than 4-connectivity" | it gives **the same or fewer** | **Wrong** |

## Week 2 · Edges, features, flow, robust fitting

| Statement as written | Strictly | Course answer |
|---|---|---|
| "Harris uses the eigenvalues of the **Hessian**" | it uses the **structure tensor** (first derivatives), which is the Hessian of the window's **error surface**, not of the image | **Correct** (see [Harris](02-edges-features-flow.html#harris-corners)) |
| "Harris is used to detect edges" | its R classifies flat / edge (R < 0) / corner | **Correct** |
| "Harris is rotation invariant" | eigenvalues don't change under rotation | **Correct** |
| "Harris is scale invariant" | a fixed window: a corner at another scale can look like an edge | **Wrong** |
| "Harris uses Sobel / Canny edge detection" | it uses derivatives, not an edge detector | **Wrong**; "the original Harris uses a [−2 −1 0 1 2] filter": **Correct** (DTU sample) |
| "SIFT detection is based on the gradient" / "description is based on DoG" | swapped | **Wrong** (detection = DoG, description = gradient) |
| "The Hough transform can't handle outliers" | outliers vote randomly | **Wrong**; "use RANSAC instead when the dimension is high": **Correct** |
| "SIFT is invariant to scale and rotation" | yes, by design (scale space + dominant orientation) | **Correct** |
| "SIFT is fully affine / viewpoint invariant" | only **partially** robust to viewpoint and illumination | **Wrong** |
| "DoG approximates the LoG" | yes (scale-normalised) | **Correct**; "DoG **equals** LoG": **Wrong** |
| "The gradient points along the edge" | it points **across** the edge (towards brighter) | **Wrong** |
| "Canny uses hysteresis with two thresholds" | yes | **Correct** |
| "ORB descriptors are compared with Euclidean distance" | binary descriptors → **Hamming** | **Wrong** |
| "RANSAC always finds the best model" | probabilistic: succeeds with probability *p* for *N* iterations | **Wrong** ("guaranteed", "always") |
| "RANSAC gives the same result on every run" | random sampling (unless the seed is fixed) | **Wrong** |
| "Least squares is robust to outliers" | squared errors make outliers dominate | **Wrong** |
| "Optical flow measures the true 3D motion" | it measures **apparent** motion of brightness patterns | **Wrong** |
| "Lucas-Kanade assumes brightness constancy, small motion and locally constant flow" | the three assumptions | **Correct** |
| "On a straight edge only the flow **perpendicular** to the edge can be measured" | the aperture problem | **Correct** |
| "A learned matcher (LightGlue, LoFTR) makes RANSAC unnecessary" | outputs still need geometric verification | **Wrong** |

## Week 3 · Stereo

| Statement as written | Strictly | Course answer |
|---|---|---|
| "A larger baseline is always better" | better precision, but harder matching and more occlusion | **Wrong** |
| "Depth error grows linearly with depth" | grows with $Z^2$ | **Wrong** |
| "A distant point has disparity close to zero" | $d = fB/Z \to 0$ | **Correct** |
| "In rectified images, epipolar lines are horizontal scanlines" | yes, the epipoles are at infinity | **Correct** |
| "Epipoles do not exist in rectified stereo, because all epipolar lines are parallel" | **false strictly**: they exist **at infinity** (slides W3·30, W4·5) | **Correct** (the 2020 marking: "at infinity" read as "no epipole in the image"). "The epipoles are at infinity" is **also Correct** |
| "Rectified pairs can be obtained by physically mounting both sensors on a common plane (no further rectification)" | mounting is never perfect | **Wrong** |
| "Convolution can be used for (dis-)similarity in stereo matching" | correlation = convolution with the flipped kernel | **Correct** ("yes, with proper kernel formulation") |
| "Smaller windows are preferred for finer texture" | yes; big windows blur depth edges | **Correct** ("bigger windows **always** better / worse": Wrong) |
| "Block matching works well on textureless surfaces" | ambiguous costs there | **Wrong** |
| "Global methods are faster than local ones" | slower, but better results | **Wrong** |

## Week 4 · Camera, calibration, epipolar geometry

| Statement as written | Strictly | Course answer |
|---|---|---|
| "P has 11 degrees of freedom" | 12 entries − scale | **Correct** (5 intrinsic + 6 extrinsic) |
| "Calibration needs at least 6 known 3D points" (DLT) | 11 unknowns, 2 equations per point | **Correct** |
| "t is the camera position in the world" | camera centre $C = -R^\top t$ | **Wrong** |
| "The focal length is an extrinsic parameter" | intrinsic (in K) | **Wrong** |
| "Lens distortion is part of the intrinsics" | yes, though kept outside K | **Correct** |
| "E has 5 DoF, F has 7, H has 8" | yes | **Correct** |
| "The fundamental matrix projects image points from one image to the other" | strictly it maps a point to its epipolar **line** | **Correct** as the 2020 and 2021 papers mark it (see [past papers](past-papers.html#stereo-projection-e-f-and-epipoles-grid)). Answer Wrong only if the statement says it gives the **corresponding point** itself |
| "The camera matrix can be calculated from F" | yes, up to a projective ambiguity | **Correct** ("cannot" is Wrong) |
| "F can be computed without calibration" | from pixel matches alone | **Correct** |
| "E can be used directly on pixel coordinates" | needs normalised coordinates | **Wrong** |
| "A homography relates any two views of a scene" | only for a **planar** scene or a **purely rotating** camera | **Wrong** |
| "Knowing F rectifies the images" | rectification is a separate warp computed from F | **Wrong** |
| "The 8-point algorithm needs exactly 8 points" | **at least** 8 (more with least squares) | answer by the wording: "at least 8" **Correct**; "only works with exactly 8" **Wrong** |
| "Normalising coordinates improves the 8-point / DLT result" | better conditioning | **Correct** |

## Week 5 · Point-cloud registration

| Statement as written | Strictly | Course answer |
|---|---|---|
| "ICP finds the global optimum" | local; needs a good initial alignment | **Wrong** |
| "ICP is deterministic" | for a given start, the same result | **Correct** |
| "ICP needs known correspondences" | it **estimates** them (nearest neighbours) each iteration | **Wrong** |
| "Kabsch / SVD solves the rigid transform in closed form given correspondences" | yes, least squares | **Correct** |
| "Kabsch is robust to wrong correspondences" | least squares: not robust | **Wrong** (use RANSAC around it) |
| "A rotation has 3 DoF, a rigid transform 6" | yes | **Correct** |
| "FPFH / spin images are invariant to rigid motion" | local, pose-invariant descriptors | **Correct** |
| "Higher fitness and lower inlier RMSE are better" | yes | **Correct** |

## Week 6 · Clustering and regression

| Statement as written | Strictly | Course answer |
|---|---|---|
| "k-means finds the global optimum" | local; depends on initialisation | **Wrong** |
| "k-means needs the number of clusters" | yes | **Correct** |
| "DBSCAN needs the number of clusters" | it needs ε and MinPts | **Wrong** |
| "DBSCAN can find clusters of arbitrary shape and marks noise" | yes | **Correct** |
| "DBSCAN needs to assign some points as noise" / "**always** has noise points" | it can, but need not | first wording: **Correct** (2020); with "always": **Wrong** (2021) |
| "Mean shift needs k" | needs a **bandwidth** | **Wrong** |
| "A lower training MSE means a better model" | may be overfitting; judge on test / cross-validation | **Wrong** |
| "Polynomial regression is linear regression" | linear **in the coefficients** | **Correct** |
| "Clustering is supervised learning" | unsupervised (no labels) | **Wrong** |

## Week 7 · State estimation

| Statement as written | Strictly | Course answer |
|---|---|---|
| "The Kalman filter is optimal" | optimal for **linear** models with **Gaussian** noise | **Correct** as stated in the course; "optimal for any system": **Wrong** |
| "The EKF is optimal" | an approximation (linearisation) | **Wrong** |
| "A Kalman filter can represent multiple hypotheses" | one Gaussian: unimodal | **Wrong** (particle / histogram filters can) |
| "The prediction step increases the uncertainty" | yes | **Correct** |
| "The update step can increase the uncertainty" | it never increases it | **Wrong** |
| "Without a measurement, skip the update step" | yes; P keeps growing | **Correct** |
| "A position-only sensor cannot correct velocity" | it can, through the P correlation | **Wrong** |
| "The histogram filter is a discrete Bayes filter" | yes | **Correct** |

## Week 8 · Classification, PCA, detection

| Statement as written | Strictly | Course answer |
|---|---|---|
| "PCA is supervised" | unsupervised (no labels) | **Wrong** |
| "Principal components are orthogonal" | eigenvectors of a symmetric matrix | **Correct** |
| "The first component has the largest variance" | yes | **Correct** |
| "PCA keeps the most discriminative directions" | the highest-**variance** directions, not necessarily the class-separating ones | **Wrong** |
| "k-NN has a training phase that learns parameters" | it only stores the data (lazy) | **Wrong** |
| "All training points are support vectors" | only those on or inside the margin | **Wrong** |
| "SVM maximises the margin" | yes | **Correct** |
| "The kernel trick computes the high-dimensional features explicitly" | only inner products, implicitly | **Wrong** |
| "YOLO is a one-stage detector; Faster R-CNN is two-stage" | yes | **Correct** |
| "Semantic segmentation separates individual instances" | that is **instance** segmentation | **Wrong** |
| "NMS keeps the highest-scoring box and removes boxes overlapping it above the IoU threshold" | yes | **Correct** |

## Weeks 9–10 · VO and SLAM

| Statement as written | Strictly | Course answer |
|---|---|---|
| "Monocular VO recovers metric scale" | only up to scale | **Wrong** |
| "Stereo VO recovers metric scale" | the known baseline fixes it | **Correct** |
| "VO has no drift" | errors accumulate | **Wrong** |
| "SLAM uses loop closures; VO does not" | yes | **Correct** |
| "Bundle adjustment optimises camera poses and 3D points jointly" | yes, minimising reprojection error | **Correct** |
| "Bundle adjustment's Jacobian is dense" | sparse: each residual touches one pose and one point | **Wrong** |
| "Euler angles suffer from gimbal lock; quaternions do not" | yes | **Correct** |
| "The axis-angle representation suffers from gimbal lock" | only Euler angles do | **Wrong** |
| "3D-to-3D VO is less accurate than 3D-to-2D" | two triangulations vs one | **Correct** |
| "2D-to-2D VO = computing the essential matrix" / "= the fundamental matrix" | calibrated → E | essential: **Correct**; fundamental: **Wrong** |
| "ICP needs Kabsch or Procrustes analysis" | they are the same solver | **Correct**; "only Kabsch, not Procrustes": **Wrong** |
| "A quaternion uses 3 numbers" | 4 (unit norm, so 3 DoF) | **Wrong** |
| "PnP needs at least 3 points (P3P)" | minimal 3, with up to 4 solutions; a 4th point disambiguates | **Correct** |
| "Gauss-Newton always converges" | can diverge far from the minimum; LM is more robust | **Wrong** |
| "A loop closure fixes the global position" | fixes relative drift; an anchor fixes the gauge | **Wrong** |

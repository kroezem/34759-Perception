---
title: "What happens if X goes up? Every parameter in the course"
nav_title: "What happens if…"
section: Exam tools
order: 2
summary: "One lookup for every 'what happens if this parameter increases / decreases' question, week by week. Each row: the change, the effect, and the reason in one line. Check against the formula when one is given."
keywords: "what happens if increase decrease larger smaller bigger more less effect parameter direction trade-off too large too small doubles halves sensitivity tuning"
---

::: tip How to use this page
Find the parameter, read the row, and check the **why** column against the question's wording. When two options say opposite things ("more" vs "fewer", "too large" vs "too small"), **plug in an extreme**: make the parameter huge or zero and see what happens. Every row below is written as "parameter **↑**". For **↓**, reverse the effect.
:::

## Week 1 · Image processing

| Parameter ↑ | Effect | Why |
|---|---|---|
| Mean / Gaussian kernel size, or Gaussian σ | more smoothing: less noise, **blurrier edges**, fine detail lost | each output averages over more pixels |
| Median kernel size | removes **larger** salt-and-pepper clusters; corners get rounded; edges stay sharper than with a mean | median ignores outliers up to half the window |
| Sharpening weight α (in $I + \alpha(I - \text{blur})$) | stronger edges, but **noise and halos grow** too | the detail layer contains the noise as well |
| Threshold T (`THRESH_BINARY`: pixel > T → 255) | **fewer** foreground pixels | fewer pixels exceed T (reverse for `BINARY_INV`) |
| Structuring element size | erosion removes **more**, dilation grows **more**; opening removes **bigger** specks; closing fills **bigger** holes and gaps | the element must fit inside / outside the shape |
| Erosion / dilation iterations | same as a bigger element | repeated application |
| Connectivity 4 → 8 | **same or fewer** components (diagonal neighbours join) | more neighbours count as connected |
| Image resolution (resize up) | more pixels; same kernel now covers a **smaller** part of the scene | kernel size is in pixels |

## Week 2 · Edges, features, flow, robust fitting

| Parameter ↑ | Effect | Why |
|---|---|---|
| Canny **high** threshold | **fewer** edges start (fewer strong seeds) | only gradients above *high* start an edge |
| Canny **low** threshold | edges **break up** more (fewer weak continuations) | hysteresis follows edges only down to *low* |
| Blur before Canny / Gaussian σ | **fewer**, smoother edges; small details and noise vanish | gradients of fine detail are smoothed away |
| Sobel `ksize` | smoother gradient, **larger** response values | bigger kernel, more smoothing and larger weights |
| Harris *k* | $R = \det M - k\,\mathrm{tr}^2$ gets **smaller** → **fewer** corners | the trace penalty grows |
| Harris / Shi-Tomasi threshold (`qualityLevel`) | **fewer** corners | stricter cut on the response |
| Harris window (`blockSize`) | smoother response, fewer and **less precisely located** corners | sums gradients over a bigger area |
| `minDistance` (goodFeaturesToTrack) | **fewer** corners, more spread out | nearby corners are suppressed |
| Ratio-test threshold (0.6 → 0.8) | **more** matches, but **more wrong ones** | a weaker "best is clearly better than 2nd" requirement |
| SIFT octaves / scales | finds features over a **wider range of sizes** (slower) | more of scale space searched |
| RANSAC inlier threshold (px) | **more** inliers, including wrong ones; the model gets less precise | the band around the model is wider |
| Outlier ratio *e* | **more** RANSAC iterations needed | $N = \frac{\log(1-p)}{\log(1-(1-e)^s)}$: all-inlier samples get rarer |
| Sample size *s* (line 2, homography 4, F 8) | **more** iterations needed | $(1-e)^s$ shrinks with s |
| Confidence *p* (0.99 → 0.999) | **more** iterations needed | $\log(1-p)$ grows in magnitude |
| Hough bin size (ρ or θ step) | **coarser** lines; votes concentrate (robust), precision drops | more points fall into the same bin |
| Hough vote threshold | **fewer** lines detected | a line needs more supporting edge pixels |
| HoughCircles `param2` | **fewer** circles (fewer false ones) | accumulator threshold for centres |
| HoughCircles `minDist` | **fewer** circles | centres closer than this are merged |
| Lucas-Kanade window size | handles **larger motion** and less aperture problem, but **blurs motion boundaries** | more pixels in the least-squares system |
| LK pyramid levels | can track **larger** motions | motion is small at coarse levels |
| Motion between frames | LK **fails** without a pyramid (small-motion assumption broken) | first-order Taylor approximation only holds for small shifts |

## Week 3 · Stereo

| Parameter ↑ | Effect | Why |
|---|---|---|
| Baseline B (true, physical) | **larger disparity** at the same depth → **better depth precision**; harder matching (more occlusion, views differ more) | $d = fB/Z$ |
| Baseline B **used in software** (wrong, too large) | computed depths **too large** | $Z = fB/d$: B in the numerator |
| Focal length f (px) | larger disparity, better precision, **narrower** field of view | $d = fB/Z$ |
| Depth Z | **smaller** disparity; depth error grows **quadratically** | $\Delta Z \approx \frac{Z^2}{fB}\Delta d$ |
| Disparity d | **closer** point | $Z = fB/d$ |
| Matching window size | **smoother** disparity, fewer errors in low texture; **blurred depth edges** (foreground "fattening") and slower | more pixels averaged per decision |
| `numDisparities` (max disparity) | **closer** objects can be matched; slower | minimum measurable depth $= fB/d_{max}$ |
| `uniquenessRatio` | **more** pixels rejected as ambiguous (more holes, fewer errors) | best cost must beat the 2nd best by more |
| Smoothness λ (or SGBM P1, P2) | smoother disparity map; small **real** depth jumps get flattened | jumps cost more |
| Texture in the scene | matching gets **easier** | windows become distinctive |

## Week 4 · Camera, calibration, epipolar geometry

| Parameter ↑ | Effect | Why |
|---|---|---|
| Focal length (zoom) | **bigger** image of the same object, **narrower** FOV; $f_x, f_y$ grow; R, t unchanged | intrinsic |
| Image downscaled by s | $f_x, f_y, c_x, c_y$ all **× s** | pixels are counted at the new resolution |
| Number and spread of calibration views | **better**, more stable K and distortion | more constraints, the whole image is covered |
| Radial distortion $k_1$ magnitude | straight lines bend more toward the edges (barrel: $k_1 < 0$, pincushion: $k_1 > 0$) | effect grows with $r^2$ |
| Pixel noise in point matches | F / E / H less accurate; **normalising** coordinates first helps | conditioning of the DLT |
| Baseline between the two views | epipolar geometry **better conditioned**; at $t = 0$, E = 0 (use a homography) | no translation means no parallax |

## Week 5 · Point-cloud registration

| Parameter ↑ | Effect | Why |
|---|---|---|
| ICP max correspondence distance | converges from **farther** away, but **more wrong pairs** (less precise) | more points are paired |
| Initial misalignment | ICP more likely to stop in a **local minimum** | ICP is local: nearest neighbours are wrong when far off |
| Voxel size (downsampling) | **fewer** points: faster, less detail | one point per voxel |
| Normal / FPFH search radius | **smoother**, more global descriptors; too large blurs distinct shapes | more neighbours |
| Global RANSAC iterations | more likely to find the right coarse pose | more hypotheses tested |
| Noise / outliers in correspondences | Kabsch (least squares) gets **pulled off**; RANSAC + Kabsch keeps working | least squares is not robust |
| Fitness | **better** (more overlap explained) | inliers / points in the source |
| Inlier RMSE | **worse** (inliers further apart) | mean distance of the inlier pairs |

## Week 6 · Clustering and regression

| Parameter ↑ | Effect | Why |
|---|---|---|
| k in k-means | distortion (inertia) **always decreases**; choose k at the elbow / maximum silhouette | more centres = shorter distances |
| DBSCAN ε | **fewer, larger** clusters, **fewer** noise points; too big merges everything | more neighbours within reach |
| DBSCAN MinPts | **more** noise points, fewer core points, clusters split or vanish | harder to be a core point |
| Mean-shift bandwidth | **fewer** clusters (modes merge); too small gives many tiny clusters | wider kernel, smoother density |
| Polynomial degree | **training** MSE always ↓; **test** MSE falls, then **rises** (overfitting) | more flexibility fits the noise |
| Noise in y | MSE ↑; the fit itself unbiased | noise adds variance |
| Outliers | least-squares line **pulled** toward them; use RANSAC | squared error weights them heavily |

## Week 7 · State estimation

| Parameter ↑ | Effect | Why |
|---|---|---|
| Process noise Q | prediction trusted **less** → K ↑ → estimate **follows measurements** more (noisier, less lag); P stays larger | P⁻ = FPFᵀ + Q grows |
| Measurement noise R | K ↓ → **trust the prediction**, smoother but **lags** behind real changes | $K = P^-/(P^- + R)$ |
| Initial uncertainty P₀ | the first measurements **dominate** the estimate | K starts near 1 |
| Time without measurements | P **grows** every predict step; the estimate follows the motion model only | no update step to shrink it |
| Each update | P **shrinks** (never grows): $P = (1-K)P^-$ | information is added |
| Each predict (motion) | variance **grows**; histogram belief gets **flatter** | convolution with motion noise |
| Number of particles | better approximation of the belief, slower | more samples |
| Histogram cell size | coarser belief, faster; ↓: more precise, more cells to update | discretisation |
| Correlation P_pv (position–velocity) | a position measurement **corrects the velocity more** | $K = P H^\top S^{-1}$ |

## Week 8 · Classification, PCA, detection

| Parameter ↑ | Effect | Why |
|---|---|---|
| k in k-NN | **smoother** decision boundary, less sensitive to noise; too large ignores local structure. k = 1 → overfits | more neighbours vote |
| SVM C (sklearn) | **narrower** margin, fewer training errors, more overfitting; ↓ C: wider, softer margin | penalty on margin violations |
| RBF γ | **more wiggly** boundary (overfitting); ↓ γ: smoother | kernel width shrinks |
| PCA components kept | explained variance **↑** (monotone, 100% at all), reconstruction error ↓ | each adds the next-largest variance |
| Feature scale (unscaled feature with big range) | it **dominates** PCA and k-NN distances; standardise first | distances / variances are scale dependent |
| NMS IoU threshold | **fewer** boxes suppressed → **more boxes kept** (more duplicates) | a box is removed only if IoU > threshold |
| Detection score threshold | **fewer** detections (fewer false positives, more misses) | stricter cut |
| IoU needed for a true positive | **fewer** true positives | stricter match to the ground truth |
| Sliding-window stride | **fewer** windows: faster, worse localisation | positions further apart |
| Object **smaller** than the window | **upsample** the image (pyramid level > 1×) | object must reach the window size |
| Object **larger** than the window | **downsample** the image | same reason |

## Weeks 9–10 · Visual odometry and SLAM

| Parameter ↑ | Effect | Why |
|---|---|---|
| Distance travelled (VO only) | **drift** grows | errors compound in $C_n = T_n\cdots T_1C_0$ |
| Loop closures | drift **reduced** over the loop; the discrepancy is spread over the edges | another relative constraint |
| Weight (1/variance) of a measurement | solution **pulled toward** it | $x = (A^\top WA)^{-1}A^\top Wb$ |
| Keyframe spacing | **larger baseline**: better triangulation, but less overlap (tracking can be lost) | parallax vs overlap |
| LM damping λ | behaves like **gradient descent** (small, safe steps); ↓ λ: like **Gauss-Newton** (fast near the minimum) | $(J^\top J + \lambda I)\Delta = -J^\top f$ |
| Number of BA cameras / points | bigger problem, but the Jacobian stays **sparse** | each residual touches one pose and one point |
| Image noise in PnP | pose less accurate; RANSAC (`solvePnPRansac`) removes outliers | – |
| Monocular camera | translation and map known only **up to scale**; a stereo baseline, IMU or known size fixes it | E gives t up to scale |

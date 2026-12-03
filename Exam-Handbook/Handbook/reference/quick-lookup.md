# Quick lookup by API / symptom

[Start](../README.md) · [Code cookbook](cookbook.md) · [Formula sheet](formulas.md) · [Glossary](glossary.md)

| Look for | First thing to check |
| --- | --- |
| `cv2.imread` gives `None` | Path relative to terminal directory, extraction, extension, read mode. |
| Colors reversed | [BGR vs RGB](../topics/01-image-processing.md#coordinates-color-and-dtypes); do not swap a second time on write. |
| Negative derivative appears bright or wrong | Work in signed/float, not `uint8`; check kernel flip in [filtering](../topics/01-image-processing.md#filtering). |
| Kernel border answers differ | Which pixels are padded, what border rule, and which anchor? Try [filter math](../examples/07_filter_math.py). |
| `findContours` finds the background | Invert mask; desired objects must be nonzero. See [segmentation](../topics/01-image-processing.md#segmentation-and-counting). |
| `connectedComponentsWithStats` gives one extra label | Label 0 is background. Distinguish 4-connectivity from 8-connectivity. |
| `Canny` accepts weak pixels inconsistently | Edge hysteresis; weak pixels must link to strong seeds. See [edges](../topics/02-features-and-motion.md#edges-and-hough-voting). |
| `HoughLines` theta seems 90° off | Returned angle is the normal, not the tangent. Check whether output is standard or probabilistic Hough. |
| `BFMatcher` finds many poor matches | L2 vs Hamming, duplicate patterns, ratio/mutual matching, then [geometric verification](../topics/02-features-and-motion.md#descriptor-matching). |
| `calcOpticalFlowPyrLK` sends some points far away | Use status mask, forward–backward check; report new minus old. See [flow](../topics/02-features-and-motion.md#optical-flow). |
| RANSAC always misses | Threshold units, degenerate minimal samples, probability that all sampled points are inliers. See [RANSAC](../topics/03-robust-fitting.md#ransac-loop). |
| `matchTemplate` matches a dark patch instead | Minimum for SQDIFF, maximum for correlation, and beware a flat template. See [template matching](../topics/04-stereo-vision.md#template-matching-find-a-known-patch). |
| Stereo gives depths off by 16× | Divide fixed-point disparity by 16 before depth; remove invalid values; inspect units. See [stereo](../topics/04-stereo-vision.md#local-and-global-correspondence). |
| `HoughCircles` / `HoughLines` returns `None` | Nothing passed the vote threshold: lower `param2` / `threshold`; answer "0 detected" if the question fixes the parameters. Count with `0 if x is None else len(x)`. |
| `cornerHarris` count differs from the expected value | Input must be `float32` grayscale; `blockSize, ksize, k` (instructor: `2, 3, 0.04`); threshold relative to `dst.max()`; count **pixels**, not corners. See [cookbook](cookbook.md#edges-hough-and-corners). |
| `findFundamentalMat` returns `None` or a 9×3 array | Too few/degenerate points (< 8, or a plane); 7-point can return up to 3 stacked solutions. Check `F.shape == (3, 3)`. |
| Epipolar line answers look transposed | OpenCV uses `x2ᵀFx1 = 0`; the slides use `xᵀFx'=0`. See [conventions](../topics/05-calibration-epipolar.md#fundamental-and-essential-matrices). |
| `computeCorrespondEpilines` lines in the wrong image | `whichImage=1` means the points are from image 1 and the lines are in image 2. |
| `recoverPose` translation has norm 1 | Monocular scale is unknown; t is a unit direction. See [VO](../topics/10-visual-odometry-slam.md#relative-pose-details). |
| `solvePnP` "position" looks wrong | `tvec` is world→camera; camera position is `-R.T @ tvec`. See [cookbook](cookbook.md#visual-odometry-and-pose). |
| `calibrateCamera` fails / huge RMS | Pattern size is **inner corners** `(cols, rows)`; image size is `(w, h)`; enough varied views; corner order consistent. |
| `cv2.imshow` errors / does nothing | The exam venv has headless OpenCV; show with matplotlib (`plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))`) or `cv2.imwrite`. |
| Open3D reads 0 points | Wrong path or extension; `print(pcd)`; try `python examples/17_point_clouds.py info file`. |
| ICP fitness high but alignment wrong | Local minimum: run global FPFH+RANSAC first and start ICP from its transform. See [registration](../topics/06-point-cloud-registration.md#choose-global-vs-local). |
| Rotation from SVD has `det = -1` | Reflection: flip the last row of `Vᵀ`. See [Kabsch](../topics/06-point-cloud-registration.md#kabsch--procrustes-correct-form). |
| k-means answer changes between runs | Fix `random_state` and `n_init`; use the seed and init the question gives. |
| DBSCAN cluster count includes noise | Label `-1` is noise: `len(set(labels)) - (1 if -1 in labels else 0)`. |
| PCA component count for 95% | `np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1`, or `PCA(n_components=0.95)`. Standardize only if asked. |
| SVM accuracy differs from expected | Same split (`test_size`, `random_state`), same kernel/C/gamma, scaler fitted on train only, test score not train score. |
| Kalman estimate jumps or freezes | P, Q, R are **variances**; correct state order; predict every frame, update only with a measurement; `FPFᵀ`, not `FP`. |
| Histogram filter doesn't sum to 1 | Normalise after the measurement update; check the roll direction (`np.roll(p, +1)` moves mass right). |
| `scipy.ndimage.filters` deprecation warning | Use `scipy.ndimage.convolve1d` directly (same function). |
| Need a quick number | [`examples/18_calculators.py`](../examples/18_calculators.py): ransac, depth, fuse, kf, hist, wls, iou, nms, project, epiline, dof. |


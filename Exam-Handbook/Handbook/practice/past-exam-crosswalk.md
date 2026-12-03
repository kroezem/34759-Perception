# Past-exam crosswalk · 2020 and 2021

[Start](../README.md) · [Current official sample](official-sample.md) · [Runnable numerical recipes](../examples/16_past_exam_recipes.py)

**Source:** two older marked/annotated exam PDFs and a 2020 solution notebook supplied for study. Use them for question patterns, not as the current format or a verified answer key. The 2026 instructor announcement and official sample take priority. The old PDFs refer to separate exam datasets; those files were not in the three supplied attachments.

## Find the method under exam pressure

| Old question pattern | Go to | Sanity check |
| --- | --- | --- |
| Convolve with a one-hot kernel; compare two symmetric kernels | [Filter math](../topics/01-image-processing.md#filtering) | Convolution flips both axes; a bottom-center impulse shifts content down under the standard centered convolution convention. A normalized sum alone does not make convolution and correlation identical. |
| Count Hough lines or Harris response pixels above a threshold | [Edges and corners](../topics/02-features-and-motion.md#edges-and-hough-voting), `hough` or `harris` below | Hough rho in pixels, theta in radians; count detector outputs. For Harris, count pixels in the raw response when asked, not labeled groups, and retain the specified image normalization/dtype. |
| Report the horizontal motion of the furthest tracked point | [Optical flow](../topics/02-features-and-motion.md#optical-flow), `lk` below | Filter failed tracks, subtract old from new, distinguish greatest signed dx from greatest absolute horizontal displacement. |
| Find the best shift using sum of absolute differences | [Stereo matching](../topics/04-stereo-vision.md#template-matching-find-a-known-patch) and [Week 3](../../Weekly-Projects/Week-03/solution.md) | Subtract in a signed type, then sum absolute values. A smaller score is better. |
| Compute epipolar-line coefficients from matched SIFT points | [Calibration](../topics/05-calibration-epipolar.md#fundamental-and-essential-matrices), `epilines` below | Match the right indices to the right image. Normalize line scale; multiplying all three coefficients by -1 represents the same line. When reporting raw means, use the requested convention and check if opposing signs cancel. |
| RANSAC trial count or choose between global registration and ICP | [RANSAC](../topics/03-robust-fitting.md#ransac-loop), [registration](../topics/06-point-cloud-registration.md#choose-global-vs-local) | In the stated approximation, fixed inlier ratio/confidence/sample size means doubling the dataset does not change trial count. |
| Elbow, components for 95% of variance, then inertia after PCA | [Clustering](../topics/07-clustering-regression.md), [PCA](../topics/09-classification-pca.md#pca-which-eigenvector), `pca-kmeans` below | Choose k from the elbow on the requested features. Refit k-means on the **transformed** samples for PCA-space inertia. Do not standardize or whiten unless the question asks. |
| Get slope/intercept or linear SVM accuracy from files | [Regression](official-sample.md), [classifiers](../topics/09-classification-pca.md#fit-features-and-choose-classifiers) | Use the requested split, seed, kernel, and preprocessing. Don't report a training score when asked for held-out accuracy. |
| Do a predict-only or update-only Kalman step from given matrices | [Kalman equations](../topics/08-state-estimation.md#matrix-kalman), [numeric recipe](../examples/16_past_exam_recipes.py) | Match state order, preserve off-diagonal terms, and don't add Q if the question says none. Use FPFᵀ, not FP. |
| Output final camera position and axis-angle orientation | [VO/SLAM](../topics/10-visual-odometry-slam.md), [KITTI starter](../../Weekly-Projects/Week-09/solution.md) | If the pose maps world into camera, invert to get camera in world. Translation vector is not in general camera position. Rodrigues returns a rotation vector (axis times angle), not three Euler angles. |

## Three traps in the notes

- **Harris:** the usual corner score uses the local second-moment/structure tensor of first-gradient products, **not** the Hessian of image intensity, even though trace/determinant or eigenvalues occur in both contexts.
- **Rectified stereo:** parallel epipolar lines meet at a point at infinity in projective geometry. Lack of a finite epipole isn't the same as lack of an epipole.
- **Don't reuse an old result.** Some cells in the supplied answer notebook print a constant even when no detector result exists, and one substitutes blank images in the optical-flow exercise. The 2020 and 2021 files also show different selected values for some numerical questions. The recipes here read real inputs, report their computed output, and stop on missing data.

## Rehearse locally

From the `Handbook/` folder:

```sh
python examples/16_past_exam_recipes.py
python examples/16_past_exam_recipes.py hough /path/to/image.png --theta .0017 --votes 200 --canny 100 200
python examples/16_past_exam_recipes.py harris /path/to/image.png --threshold .01
python examples/16_past_exam_recipes.py lk /path/to/frame1.png /path/to/frame2.png
python examples/16_past_exam_recipes.py epilines /path/to/left.png /path/to/right.png --top 2000
python examples/16_past_exam_recipes.py pca-kmeans /path/to/clusters.txt --k 5
python examples/16_past_exam_recipes.py svm /path/to/svm_x.txt /path/to/svm_y.txt --kernel linear --seed 1337 --test-size .3
```

The no-argument test uses controlled synthetic inputs. The example numbers in the commands reproduce old styles, not prescriptions for future questions.

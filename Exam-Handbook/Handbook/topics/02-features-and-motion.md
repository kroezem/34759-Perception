# 02 · Edges, features, matching and optical flow

[Start](../README.md) · [Day index](../reference/day-index.md) · [Edges and Hough example](../examples/02_edges_hough.py) · [Matching and flow example](../examples/03_features_flow.py)

**Source:** Day 3, Lecture 3 PDF pp. 5–16 (edges), 18–37 (features), 38–39 (flow), 44–49 (Hough), 57–68 (learned correspondence); Week 2 Exercises 1–4.

## Edges and Hough voting

- Sobel estimates signed gradients `Ix, Iy`; magnitude is `hypot(Ix, Iy)`. The gradient points **across** an edge, not along its tangent. For example, intensity changing left-to-right yields a strong horizontal gradient and a vertical edge.
- Gaussian pre-smoothing reduces noise amplified by derivatives. Laplacian of Gaussian uses second-derivative zero crossings; Canny uses smoothed gradients, nonmaximum suppression, and double thresholds with hysteresis.
- **Canny:** a strong response can seed an edge; intermediate responses typically survive only if connected to a strong response. Raising the high threshold can reduce seeds and lose true edges; lowering the low threshold can bridge gaps or admit noisy links. It takes an 8-bit image in the usual workflow; grayscale is the safe input.
- **Line Hough:** `rho = x*cos(theta) + y*sin(theta)`. Each edge pixel votes along a curve in parameter space; a peak corresponds to a line. Theta is the **normal angle**. For vertical `x=30`, use `rho=30, theta=0`; for horizontal `y=20`, use `rho=20, theta=pi/2`. Finer bins increase resolution but can split votes.
- `HoughLines` yields `rho,theta`; `HoughLinesP` yields segments `x1,y1,x2,y2` and adds minimum length and maximum gap controls. Either can return `None`. `HoughCircles(..., HOUGH_GRADIENT)` takes a gray image; use radius bounds, min center spacing, and tune accumulator threshold (higher usually means fewer circle detections).
- **Choose:** Hough is good for finding multiple lines or circles in an edge map even if partially broken. Use [RANSAC](03-robust-fitting.md) to fit a particular model to noisy points/correspondences with outliers.

## Corners and scale

Harris forms a local structure tensor from sums of `Ix²`, `Iy²`, `Ix*Iy`. Both eigenvalues small means flat; one large means edge; both large means corner. Its score is `det(M) - k*trace(M)^2`. Shi–Tomasi scores the smaller eigenvalue, exposed as `goodFeaturesToTrack`. Harris is not inherently scale-invariant: look across scale or use a scale-space detector if objects change size.

SIFT uses Difference-of-Gaussians extrema in scale space, assigns orientation, then describes normalized local gradient histograms. DoG approximates the scale-normalized Laplacian up to a constant for nearby scales. ORB uses an oriented FAST detector plus rotated BRIEF-style binary descriptors. It is often cheaper; do not score its binary descriptors with the SIFT distance.

## Descriptor matching

1. Detect and describe on both images with compatible methods. Guard if either descriptor array is `None`.
2. **SIFT → L2. ORB → Hamming** for default ORB; use Hamming2 for ORB `WTA_K=3` or `4`.
3. k-NN ratio: accept nearest match when `d1 < ratio*d2`; ignore groups with fewer than two candidates. This rejects ambiguous descriptors. Cross-check instead requires the best match to be mutual. Neither guarantees geometry.
4. Use `queryIdx` into first-image keypoints and `trainIdx` into second-image keypoints. Use geometric verification, e.g. homography RANSAC for a planar target or pure camera rotation. Verify the inlier fraction and projected corners, not only the raw match count.

**Learned choices:** SuperPoint detects/describes sparse points; LightGlue filters/matches sparse features; LoFTR obtains correspondence without a separate keypoint detector; RAFT estimates dense flow. Repeated patterns, textureless regions, illumination and viewpoint can still cause failures. Use geometric constraints to verify matches regardless of their source. These notes explain method selection without requiring pretrained weights or internet access.

## Optical flow

- Flow is apparent image motion, not necessarily true scene velocity. Occlusion, illumination changes, and aperture ambiguity can violate the assumptions. A straight edge constrains motion only along the intensity gradient (normal component).
- Lucas–Kanade assumes brightness constancy and approximately constant displacement in a local window. The linearized constraint is `Ix*u + Iy*v + It = 0`. Use well-conditioned corners; pyramids help with displacement.
- **Sparse:** `goodFeaturesToTrack` → `calcOpticalFlowPyrLK` → retain only `status==1`. Optionally reject by forward–backward error. The displacement is **new minus old**. Select nontrivial motion by vector norm after checking validity.
- **Dense:** Farneback returns `(H,W,2)` with horizontal `dx` in channel 0, vertical `dy` in channel 1, in pixels per frame pair. Use `cartToPolar` for magnitude and angle; convert angle to standard OpenCV HSV hue scale for visualization. Robustly summarize the region of interest, not a whole mostly static image.

**Run:** `python examples/02_edges_hough.py` and `python examples/03_features_flow.py`.

## Theory checklist

Formulas: [formula sheet §2](../reference/formulas.md#2-edges-features-and-optical-flow). Learned methods (SuperPoint, LightGlue, LoFTR, RAFT, learned edges): [topic 11](11-learned-methods.md). Slide quizzes: [practice](../practice/slide-quizzes.md#week-2-edges-features-fitting).

- **Edge** = a sharp change in intensity; found where the first derivative has an extremum (or the second derivative a zero crossing). The **gradient** points in the direction of most rapid intensity change (across the edge); magnitude = edge strength.
- Derivatives amplify noise → **smooth first** (Gaussian). Derivative of Gaussian, Laplacian of Gaussian (LoG: zero crossings).
- **Canny** (a "complex system"): noise reduction → gradient → non-maximum suppression (thin edges) → double threshold → edge tracking by hysteresis. Thresholds too low → texture/noise become edges, long false contours. Too high → low-contrast boundaries disappear, contours fragment. **Lowering both thresholds → more weak edges and more noise.** The Gaussian scale sets detail before thresholding.
- **Feature pipeline:** detection (find repeatable, prominent points) → description (a distinctive "fingerprint") → matching (correspondences across images).
- **Harris:** corners are good features; lines are not, because along an edge the patch looks the same (aperture). Harris distinguishes flat/edge/corner using the eigenvalues of the structure tensor M. The response is **rotation invariant** but **not scale invariant**.
- **Scale space** (Lindeberg): detect across octaves of Gaussian blur and pick the scale where the response peaks, so the same feature reappears after resizing. Slide quiz: the same corner now looks twice as large → **a scale-space detector is needed**.
- **DoG** (difference of Gaussians) approximates the scale-normalised LoG; SIFT detects extrema in the DoG scale space (compared with neighbours in space and in adjacent scales; groups of 3 scales per octave; slide: 4 octaves).
- **SIFT** (Lowe 2004): invariant to translation, scale, rotation; robust to illumination and moderate 3D viewpoint change. Orientation from a **36-bin** gradient-orientation histogram (10° per bin). Descriptor: 16×16 region → 4×4 cells × **8 bins = 128** values, Gaussian weighted. Matching: Euclidean (L2) distance; brute force is expensive (1000 features × 128 dims), so Lowe used **kd-trees** (split the space in half recursively, descend the tree to search).
- **Other descriptors:** SURF, BRISK, FREAK, MSER, ORB (FAST keypoints + rotated BRIEF, binary → Hamming distance), patches.
- **Correspondence chain (slide):** 1 candidate (nearest descriptor) → 2 **ratio check** (best clearly better than second best) → 3 **mutual check** (agree both directions) → 4 **geometry** (fit with RANSAC and count inliers).
- **Feature applications:** motion estimation, localisation, mapping, photogrammetry, image retrieval, object detection/recognition, autonomous driving.
- **Optical flow** = apparent motion due to relative motion of observer/objects. **Sparse LK** assumes small/bounded displacement and constant displacement within the window, then solves normal equations by least squares. **Dense Farnebäck** computes flow for every pixel (polynomial expansion; pyramid implementation). LK fails on pure edges (aperture problem: only the normal component is observable) and on large uniform areas. Fix large motion with **pyramids**/iterative warping (estimate, warp, repeat).

---
title: Edges, features, matching & optical flow
nav_title: "02 · Edges, features & flow"
section: Topics
decks: [w02]
order: 2
summary: "Week 2, first half. Image derivatives and gradients (Sobel, Prewitt, Scharr, Roberts), smoothing and the Laplacian of Gaussian, Canny; Harris corners, scale space and DoG, SIFT (orientation histogram, 128-D descriptor, kd-tree matching), ORB; ratio test, cross-check and geometric verification; Lucas-Kanade and Farneback optical flow; learned replacements (SuperPoint, LightGlue, LoFTR, RAFT)."
keywords: "week 2 edge detection gradient magnitude orientation sobel prewitt scharr roberts laplacian of gaussian LoG canny hysteresis non-maximum suppression harris corner structure tensor second moment matrix hessian determinant of hessian shi-tomasi goodFeaturesToTrack scale space octave difference of gaussians DoG SIFT 128 descriptor 36 bins kd-tree ORB BRIEF FAST hamming L2 BFMatcher knnMatch ratio test lowe cross check homography findHomography optical flow lucas kanade farneback calcOpticalFlowPyrLK superpoint lightglue loftr raft learned edges"
---

::: tip How to use this page
This page covers slides 2–39 and 56–68 of the Week 2 deck. The rest of that deck (fitting: least squares, Hough, RANSAC, slides 40–55) is on **[03 · Robust fitting](03-robust-fitting.html)**. For calculations, jump to **[Which recipe?](#which-recipe-for-which-question)**.
:::

## At a glance

The lecture follows one question (slides 3–4): **how does a system turn pixels into a geometrically consistent interpretation?** The pipeline is

**image → edges / keypoints (stable structure) → feature matching (candidate matches) → geometric verification (Hough or RANSAC) → pose or map**

| Step | Classical method | What it gives | Learned replacement (slides 56–67) |
|---|---|---|---|
| Find intensity changes | Sobel, LoG, **Canny** | edge map | learned edge detector (boundary probability) |
| Find repeatable points | **Harris**, Shi-Tomasi, **DoG** (scale space) | keypoints $(x, y)$ (+ scale, angle) | **SuperPoint** |
| Describe each point | **SIFT** (128 floats), ORB (256 bits) | a descriptor vector per keypoint | **SuperPoint** descriptors |
| Match across images | nearest neighbour + **ratio test** + **cross-check** | candidate pairs | **LightGlue** (or **LoFTR**, no detector at all) |
| Verify with geometry | **RANSAC** (homography, F, E) | inliers + model | still RANSAC |
| Track motion | **Lucas-Kanade** (sparse), **Farneback** (dense) | flow vectors $(u, v)$ | **RAFT** |

![Slide 4: the perception pipeline used throughout the lecture.](slide:w02/4)

![Slide 3: learning outcomes.](slide:w02/3)

---

## Edges

::: term Edge | edges
A place in the image where the **intensity changes sharply** (slide 6): object boundaries, surface-orientation changes, shadows, texture. Along a scanline across an edge, the intensity function has a steep step, and its **first derivative has an extremum** (a peak or a dip) there. The **second derivative has a zero crossing** there.
:::

::: term Image derivative | derivative of an image | finite difference
The continuous derivative is $f'(x) = \lim_{h\to0}\frac{f(x+h)-f(x)}{h}$. Pixels are discrete, so $h = 1$ pixel: $\frac{\partial f}{\partial x} \approx f(x+1, y) - f(x, y)$ (slide 8). As a filter this is the 1D kernel $[-1, 1]$ (or with a centre tap, $[0, -1, 1]$); the symmetric **central difference** $[-1, 0, 1]$ gives $f(x+1) - f(x-1)$.
:::

::: term Image gradient | gradient | gradient magnitude | gradient orientation
The vector of the two partial derivatives, $\nabla f = \left[\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}\right]$, which **points in the direction of most rapid intensity increase** (slide 7): from dark to bright, **across** the edge (perpendicular to it). Its **magnitude** $\Vert\nabla f\Vert = \sqrt{(\partial f/\partial x)^2 + (\partial f/\partial y)^2}$ is the edge strength. Its **orientation** $\theta = \tan^{-1}\!\left(\frac{\partial f/\partial y}{\partial f/\partial x}\right)$ (slide 9) is the gradient direction; the edge itself runs at $\theta + 90°$.
:::

![The gradient points across the edge, from dark to bright; the edge runs perpendicular to it.](diagram:ef_gradient_edge.png)

![Slide 7: the gradient for a vertical edge, a horizontal edge, and a diagonal one.](slide:w02/7)

![Slide 8: the derivative as a 1D filter.](slide:w02/8)

![Slide 9: orientation and magnitude.](slide:w02/9)

::: example Tiny worked example: 1D derivative filter (slide 8's row)
Row of pixels: `10 20 10 200 210 250 250`. With $f(x+1) - f(x)$: `10, −10, 190, 10, 40, 0`. The big value **190** is between the 3rd and 4th pixel: that's the edge. The small wiggles (10, −10, 40) are noise and texture.
:::

### Sobel and the other derivative kernels

::: term Sobel | Sobel operator | Sobel filter
A 3×3 derivative kernel that combines a central difference in one direction with a $[1, 2, 1]$ smoothing in the other (slide 10):
$$g_x = \begin{bmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{bmatrix} * I \qquad g_y = \begin{bmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{bmatrix} * I$$
Magnitude $g = \sqrt{g_x^2 + g_y^2}$, orientation $\Theta = \tan^{-1}(g_y/g_x)$ (use `atan2(gy, gx)` to get the right quadrant). In OpenCV: `cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)` for $g_x$; use a float output type or the negative values are clipped to 0.
:::

::: term Derivative filters | Prewitt | Scharr | Roberts
Other derivative kernels (slide 11). **Prewitt**: like Sobel but with $[1, 1, 1]$ instead of $[1, 2, 1]$ (no centre weighting). **Scharr**: $[3, 10, 3]$ weights, more accurate gradient direction. **Roberts**: 2×2 diagonal differences $\begin{bmatrix}0&1\\-1&0\end{bmatrix}$, $\begin{bmatrix}1&0\\0&-1\end{bmatrix}$, very small and very noise-sensitive. The sign convention (whether +1 is on the left or right) only flips the sign of the result, not the magnitude.
:::

::: vars Every symbol on the Sobel slide
| Symbol | Meaning |
|---|---|
| $I$ | the grey-level image |
| $*$ | convolution (in practice OpenCV applies the kernel as a sliding weighted sum) |
| $g_x$ | horizontal derivative: positive where the image gets **brighter to the right** |
| $g_y$ | vertical derivative: positive where the image gets **brighter further down** (image y points down) |
| $g$ | gradient magnitude = edge strength |
| $\Theta$ | gradient orientation, in radians or degrees, measured from the +x axis |
:::

![Slide 10: Sobel kernels, magnitude and orientation.](slide:w02/10)

![Slide 11: Sobel, Scharr, Prewitt, Roberts.](slide:w02/11)

::: example Tiny worked example: Sobel at one pixel
3×3 neighbourhood $\begin{bmatrix}10&10&80\\10&10&80\\10&10&80\end{bmatrix}$ (dark left, bright right).
- $g_x = (-1)(10) + 0 + (1)(80) + (-2)(10) + 0 + (2)(80) + (-1)(10) + 0 + (1)(80) = 70 + 140 + 70 = 280$
- $g_y = (-1)(10) + (-2)(10) + (-1)(80) + 0 + (1)(10) + (2)(10) + (1)(80) = 0$
- Magnitude $= 280$, orientation $= \text{atan2}(0, 280) = 0°$: the gradient points right, so the edge is **vertical**.
:::

::: example Tiny worked example: magnitude and angle
$g_x = 3$, $g_y = 4$: magnitude $\sqrt{9 + 16} = 5$; orientation $\tan^{-1}(4/3) = 53.1°$ (pointing right and **down**, because y grows downward in images).
:::

### Smoothing first: noise and the Laplacian of Gaussian

::: term Gaussian smoothing | Gaussian blur | Gaussian filter
Convolving the image with a Gaussian kernel $h_\sigma(x) \propto e^{-x^2/2\sigma^2}$, which averages each pixel with its neighbours. Derivatives **amplify noise** (slide 12), so you smooth first: $\frac{d}{dx}(h * f)$. Larger $\sigma$ = more blur = less noise **and** less fine detail. Because convolution is associative, $\frac{d}{dx}(h * f) = (\frac{d}{dx}h) * f$: you can filter once with the "derivative of Gaussian" kernel.
:::

::: term Laplacian of Gaussian | LoG | Laplacian
The **second** derivative of the smoothed image, $\frac{\partial^2}{\partial x^2}(h * f)$ (in 2D: $\nabla^2(h*f) = \frac{\partial^2}{\partial x^2} + \frac{\partial^2}{\partial y^2}$) (slide 13). Edges are where it **crosses zero** (between a positive and a negative lobe). It has no direction (isotropic). The kernel looks like an upside-down "Mexican hat". Also used as a **blob** detector across scales; the [[Difference of Gaussians]] approximates it.
:::

![Derivatives amplify noise: smooth first, then differentiate. The LoG marks the edge as a zero crossing.](diagram:ef_edge_profile.png)

![Slide 12: preprocessing for edge detection.](slide:w02/12)

![Slide 13: Laplacian of Gaussian.](slide:w02/13)

### Canny

::: term Canny | Canny edge detector
A multi-stage edge detector (slide 14), "an example of a complex system":
1. **Noise reduction**: Gaussian smoothing.
2. **Gradient calculation**: Sobel $g_x, g_y$ → magnitude and direction.
3. **[[Non-maximum suppression]]**: thin the edges to 1 pixel by keeping only local maxima along the gradient direction.
4. **Double threshold**: pixels above `high` are **strong**; between `low` and `high` are **weak**; below `low` are discarded.
5. **Edge tracking by [[hysteresis]]**: weak pixels survive only if they **connect** to a strong pixel.

OpenCV: `edges = cv2.Canny(gray_uint8, low, high)` returns 255 at edges, 0 elsewhere (8-bit input). Canny is fast, deterministic and training-free.
:::

::: term Non-maximum suppression | NMS
Keeping a pixel only if its value is the largest among its neighbours **along the gradient direction**; otherwise set it to 0. In Canny it turns thick ridges of gradient magnitude into 1-pixel-wide edges. (The same name is used in object detection for removing overlapping boxes.)
:::

::: term Hysteresis | edge tracking by hysteresis | double threshold
Using **two** thresholds instead of one. Strong pixels (≥ high) start edges; weak pixels (between low and high) are kept only if connected to a strong one. This keeps long edges continuous through faint stretches without accepting isolated noise.
:::

![Hysteresis: the weak run on the left touches a strong seed, so it is kept; the weak run on the right does not, so it is removed.](diagram:ef_canny_hysteresis.png)

![Slide 14: Canny's five steps.](slide:w02/14)

![Slide 15: Canny parameters change the error pattern.](slide:w02/15)

::: exam Canny parameter effects (slide 15) and the slide 16 quiz
| Setting | Effect |
|---|---|
| Thresholds **too low** | texture and sensor noise become edges; long false contours |
| Useful range | strong boundaries remain connected; weak edges survive only when supported |
| Thresholds **too high** | low-contrast boundaries disappear; contours become fragmented |
| Larger Gaussian $\sigma$ | less detail and noise **before** thresholds act |

**Slide 16:** "What happens when both thresholds are lowered?" → **B: more weak edges and more noise.**
:::

![Slide 16: check your understanding.](slide:w02/16)

@@recipe sobel_gradient.py

---

## Features: detection, description, matching

![Slide 18: the three steps.](slide:w02/18)

::: term Feature detection | keypoint | interest point | keypoints
Finding the most **"prominent" points (areas)** in an image: the ones likely to be detected **again in other images** of the same scene (slide 18). A good keypoint is **repeatable** (found again under viewpoint, scale, rotation and lighting change) and **well localised**. In OpenCV a `cv2.KeyPoint` has `.pt` (x, y), `.size` (scale), `.angle` (orientation) and `.response` (strength).
:::

::: term Feature description | descriptors
Creating a **"unique" fingerprint** for each keypoint (slide 18): a vector computed from the patch around it, so that the same physical point in two images gets similar vectors and different points get different vectors. (For 3D point clouds, see [[Feature descriptor]].)
:::

::: term Feature matching | matching
Finding **correspondences** among different images (slide 18) by comparing descriptors: for each descriptor in image 1, the closest descriptor in image 2. Raw matches always contain wrong ones (outliers), so they are filtered (ratio test, cross-check) and then verified geometrically ([[RANSAC]]).
:::

![Slide 19: features in a 3D RGB-D viewer.](slide:w02/19)

### Harris corners

::: term Harris corner detector | Harris | cornerHarris | Harris corner
Slides 20–22. Slide a small window over the image and ask how much the content changes when the window is shifted a little:
- **flat region**: no change in any direction;
- **edge**: no change **along** the edge direction;
- **corner**: significant change in **all** directions.

This is captured by the 2×2 [[structure tensor]] $M$. Its eigenvalues $\lambda_1, \lambda_2$ say which case you have (both small → flat; one large → edge; both large → corner). Instead of computing eigenvalues, Harris scores
$$R = \det M - k\,(\operatorname{trace} M)^2 = \lambda_1\lambda_2 - k(\lambda_1 + \lambda_2)^2, \quad k \approx 0.04\text{–}0.06$$
$R > 0$ large → corner; $R < 0$ → edge; $|R|$ small → flat. Harris is **rotation invariant** (the ellipse rotates but its eigenvalues don't change, slide 21) but **not scale invariant**.
:::

::: steps Harris corner detection, step by step (what cv2.cornerHarris does)
1. **Greyscale, as float.** `gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`, then `np.float32(gray)`. Harris works on intensity only.
2. **Image derivatives at every pixel.** $I_x = \partial I/\partial x$, $I_y = \partial I/\partial y$. OpenCV uses a **Sobel** filter of size `ksize` (3 → the 3×3 Sobel). The original Harris paper used a simple difference filter. These are plain derivatives, **not** an edge detector: there's no thresholding, no Canny.
3. **Products of derivatives at every pixel.** $I_x^2$, $I_y^2$, $I_xI_y$: three new images.
4. **Sum each product over a window** around every pixel (`blockSize` × `blockSize`, e.g. 2×2 or 3×3; box or Gaussian weights $w$):
   $$M = \begin{bmatrix}\sum w I_x^2 & \sum w I_xI_y\\ \sum w I_xI_y & \sum w I_y^2\end{bmatrix}$$
   This 2×2 matrix is the [[structure tensor]], one per pixel.
5. **Response per pixel**, no eigenvalue computation needed:
   $\det M = M_{11}M_{22} - M_{12}^2$, $\operatorname{trace} M = M_{11} + M_{22}$, then $R = \det M - k(\operatorname{trace} M)^2$ with `k` = 0.04–0.06. **This R image is what `cv2.cornerHarris` returns**: same size as the input, float32.
6. **Classify by R.** Large positive → **corner**. Negative → **edge**. Near 0 → **flat**.
7. **Threshold.** Keep pixels with $R >$ T. The exam wording decides T: "values above 0.01" means `dst > 0.01` (absolute); "above 1% of the maximum" means `dst > 0.01 * dst.max()` (relative).
8. **(Optional) Non-maximum suppression.** Keep only local maxima of R, so one corner gives one point instead of a blob. `cornerHarris` does **not** do this; `goodFeaturesToTrack(..., useHarrisDetector=True)` does, through `minDistance`.

Parameter mapping: `cv2.cornerHarris(src, blockSize, ksize, k)` = (window of step 4, Sobel size of step 2, k of step 5).
:::

::: term Structure tensor | second moment matrix | M matrix
For a window $W$ with weights $w$ (box or Gaussian) and image gradients $I_x, I_y$:
$$M = \sum_{(x,y)\in W} w(x,y)\begin{bmatrix} I_x^2 & I_xI_y \\ I_xI_y & I_y^2\end{bmatrix}$$
It describes how the gradients in the window are distributed. Think of it as an ellipse: the long axis is the direction of **slowest** change, the short axis the direction of **fastest** change, with axis lengths $\lambda_{\max}^{-1/2}$ and $\lambda_{\min}^{-1/2}$ (slide 21). The same matrix is $A^\top A$ in [[Lucas-Kanade]].
:::

::: term Hessian | Hessian matrix | second derivative matrix
The 2×2 matrix of **second** derivatives of a function. For an image $I(x, y)$:
$$H = \begin{bmatrix} I_{xx} & I_{xy} \\ I_{xy} & I_{yy}\end{bmatrix}$$
It describes **curvature**: how fast the slope itself changes. Its eigenvalues are the curvatures along the two principal directions. Where it shows up in this course:
- **Laplacian** $\nabla^2 I = I_{xx} + I_{yy}$ is the **trace** of the Hessian, so the [[Laplacian of Gaussian]] and DoG are Hessian-based (blobs, zero crossings at edges).
- **SURF** detects keypoints with the **determinant of the Hessian** (table below).
- **Optimisation** (Week 10): Gauss-Newton replaces the true Hessian of the cost with $J^\top J$.
:::

::: exam Harris: structure tensor or Hessian?
**Strictly, Harris uses the [[structure tensor]] $M$ (products of FIRST derivatives $I_x^2, I_xI_y, I_y^2$), not the image Hessian (SECOND derivatives $I_{xx}, I_{xy}, I_{yy}$).** The slides only say "eigenvalues" and never use the word Hessian.

**Why it is still called a Hessian:** Harris measures the change $E(u, v) = \sum_W w\,[I(x+u, y+v) - I(x, y)]^2$ when the window shifts by $(u, v)$. A first-order Taylor expansion gives
$$E(u, v) \approx \begin{bmatrix}u & v\end{bmatrix} M \begin{bmatrix}u\\ v\end{bmatrix}$$
so $M$ is (half) the **Hessian of the error surface $E(u, v)$**: the curvature of "how different the shifted window looks". It is not the Hessian of the image. Exam papers often word this loosely as "Harris uses the eigenvalues of the Hessian", and the intended answer is **Correct**. Answer Wrong only if the statement explicitly says the **second derivatives of the image** ($I_{xx}, I_{yy}$).

| | Structure tensor $M$ (Harris, Shi-Tomasi, Lucas-Kanade) | Image Hessian $H$ (LoG/DoG, SURF) |
|---|---|---|
| Built from | **first** derivatives, squared and summed over a window | **second** derivatives at a point |
| Eigenvalues mean | amount of intensity **change** in two directions | **curvature** of the intensity in two directions |
| Sign | always ≥ 0 (positive semi-definite) | can be negative |
| On a straight step edge | **one large** eigenvalue (gradient is large) | ≈ 0 at the edge centre (the 2nd derivative crosses zero there) |
:::

::: exam Does Harris detect edges, or only corners?
**Both: it classifies all three cases** (slide 21: "Harris can **discriminate** among edge, flat and corners"). It is *named* a corner detector because corners are the points you keep. But the same response separates every case:

| Eigenvalues of $M$ | Response $R$ | Classified as |
|---|---|---|
| $\lambda_1 \approx \lambda_2$, both **large** | large **positive** | **corner** |
| $\lambda_1 \gg \lambda_2$ **or** $\lambda_2 \gg \lambda_1$ (one large, one small) | **negative** | **edge** (either order: the labels 1 and 2 are arbitrary) |
| both small | $\lvert R\rvert$ small | **flat** |

So "corners score high, edges and flat score low" is half right. Edges score **negative**, which is a distinct signal from flat (≈ 0), so Harris *can* be used to detect edges. A statement like "Harris is used to detect edges" is **Correct** in this course. "$\lambda_1 \gg \lambda_2$ is a corner" is **Wrong**: that is an edge.
:::

::: term Shi-Tomasi | good features to track | goodFeaturesToTrack | minimum eigenvalue
A variant of Harris that scores a window by its **smaller eigenvalue** $\min(\lambda_1, \lambda_2)$: a corner if even the weaker direction has strong change. `cv2.goodFeaturesToTrack(gray, maxCorners, qualityLevel, minDistance)` returns up to `maxCorners` points (shape (N, 1, 2)) whose score is at least `qualityLevel` × the best score and at least `minDistance` pixels apart. Used to pick points for [[Lucas-Kanade]] tracking.
:::

::: vars Every symbol in Harris
| Symbol | Meaning |
|---|---|
| $I_x, I_y$ | image derivatives at each pixel in the window (e.g. Sobel) |
| $w(x, y)$ | window weight: 1 inside a box, or a Gaussian |
| $M$ | 2×2 structure tensor, summed over the window |
| $\lambda_1, \lambda_2$ | eigenvalues of $M$: the "amount of change" in the two principal directions |
| $\det M = \lambda_1\lambda_2$ | product of eigenvalues = $M_{11}M_{22} - M_{12}^2$ |
| $\operatorname{trace} M = \lambda_1 + \lambda_2$ | sum = $M_{11} + M_{22}$ |
| $k$ | sensitivity constant, 0.04–0.06 (`cv2.cornerHarris(gray, blockSize, ksize, k)`) |
| $R$ | corner response |
:::

![The eigenvalue plane: Harris R separates flat, edge and corner.](diagram:ef_harris_regions.png)

![Slide 20: flat, edge, corner.](slide:w02/20)

![Slide 21: rotation does not change the eigenvalues.](slide:w02/21)

![Slide 22: so how are these eigenvalues useful? The Harris response in a real image.](slide:w02/22)

::: example Tiny worked example: Harris R by hand
Sums over a window: $\sum I_x^2 = 400$, $\sum I_y^2 = 400$, $\sum I_xI_y = 100$. So $M = \begin{bmatrix}400&100\\100&400\end{bmatrix}$.
- $\det M = 400\cdot400 - 100^2 = 150\,000$; $\operatorname{trace} M = 800$.
- $R = 150\,000 - 0.04\cdot800^2 = 150\,000 - 25\,600 = 124\,400 > 0$ → **corner**.
- Eigenvalues: 300 and 500 (both large).

Edge case: $M = \begin{bmatrix}900&0\\0&0\end{bmatrix}$: $\det = 0$, trace $= 900$, $R = -0.04\cdot 810\,000 = -32\,400 < 0$ → **edge**.
:::

::: why Why are corners good features and lines not? (slide 20)
Along a line every patch looks the same, so a patch on a line can slide along it without changing: its position along the line is **ambiguous**. That is the [[aperture problem]] again. A corner changes whichever way you move, so it can be localised in both x and y.
:::

@@recipe harris_corners.py

### Scale space and Difference of Gaussians

::: term Scale space | scale-space | octave | octaves
Slides 23–24 (Lindeberg). Corners are not very descriptive on their own (a roof and your desk both have corners), and a corner seen twice as large is not found by a fixed-size detector. A **scale-space** detector builds a stack of images with increasing Gaussian blur $\sigma, k\sigma, k^2\sigma, \ldots$ (one **octave**); then halves the image size and repeats (the next octave). It searches the response across all blur levels and keeps the **scale where the point is strongest**. The same physical feature can then be found again after resizing, and its scale is known.
:::

::: term Difference of Gaussians | DoG
Subtracting two neighbouring blur levels of the scale space: $D(x, y, \sigma) = L(x, y, k\sigma) - L(x, y, \sigma)$, where $L = G_\sigma * I$ (slide 26). DoG is a cheap approximation of the scale-normalised [[Laplacian of Gaussian]]: it responds strongly to **blobs** and corners of the matching size. SIFT detects keypoints as **extrema** (maxima or minima) of the DoG over space **and** scale.
:::

![Slide 24: octaves with different blur levels.](slide:w02/24)

![Slide 26: difference of Gaussians.](slide:w02/26)

::: exam Slide 25 quiz: the same corner now appears twice as large
→ **B: a scale-space detector is needed.** Harris at the original scale uses a fixed window and may miss it; scale space searches all blur levels and returns the point at its new size.
:::

![Slide 25.](slide:w02/25)

![Slide 23: scale-space theory.](slide:w02/23)

### SIFT

::: term SIFT | scale invariant feature transform
Lowe (2004), "the mother of features" (slide 27, >76 000 citations). It does **detection, description and matching** (slide 28), and is robust to changes in **translation, scale, rotation, 3D viewpoint (moderate) and illumination**.
- **Detection** (slide 29): DoG on scale space; keep only points that are the max or min of their neighbourhood (26 neighbours: 8 in the same level, 9 above, 9 below); all octaves are searched (slide: groups of 3, 2 sets of points per octave, 4 octaves → 8 sets of points).
- **Orientation** (slide 30): from gradients of the blurred image $L$, with magnitude $m(x,y) = \sqrt{(L(x+1,y)-L(x-1,y))^2 + (L(x,y+1)-L(x,y-1))^2}$ and angle $\theta(x,y) = \tan^{-1}\frac{L(x,y+1)-L(x,y-1)}{L(x+1,y)-L(x-1,y)}$. Build a histogram of orientations with **36 bins (every 10°)**; the peak is the keypoint's orientation (other peaks above 80% give extra keypoints). Measuring the patch relative to this angle makes SIFT **rotation invariant**.
- **Descriptor / fingerprint** (slide 31): take a **16×16** area around the keypoint, split it into **4×4 cells** of 4×4 pixels, make an **8-bin** orientation histogram per cell: $4\cdot4\cdot8 = $ **128 values**. Values are weighted by a Gaussian for proximity to the centre, then normalised (illumination robustness).
- **Matching** (slides 32–33): Euclidean (L2) distance between 128-D vectors, $d(p, q) = \sqrt{\sum_i (p_i - q_i)^2}$; all-to-all comparison is expensive (≈1000 features × 1000 × 128), so Lowe used **[[k-d tree|kd-trees]]**.
:::

![Slide 30: orientation from a 36-bin histogram.](slide:w02/30)

![Slide 31: the 128-value fingerprint.](slide:w02/31)

![Slide 32: all-to-all Euclidean matching.](slide:w02/32)

![Slide 33: kd-trees for matching.](slide:w02/33)

::: example Tiny worked example: SIFT numbers
- Orientation bins: 360° / 36 = **10° each**. A gradient at 47° falls in bin 4 (40°–50°, counting from 0).
- Descriptor length: 16×16 pixels → 4×4 cells → 16 cells × 8 bins = **128**.
- Brute-force matching: 1000 × 1000 pairs × 128 differences = 128 million subtractions per image pair.
:::

::: steps SIFT, step by step (what uses DoG and what uses gradients)
1. **Scale space** (DETECTION). Blur the grey image with Gaussians σ, kσ, k²σ, … (one octave). Halve the image size and repeat for the next octaves.
2. **Difference of Gaussians** (DETECTION). Subtract neighbouring blur levels: $D = L(k\sigma) - L(\sigma)$.
3. **Extrema** (DETECTION). A pixel is a keypoint candidate if it is larger or smaller than all **26** neighbours: 8 in its own DoG level, 9 above, 9 below. That gives position (x, y) **and** scale σ.
4. **Filter** (DETECTION). Drop low-contrast points and points on edges.
5. **Orientation** (uses GRADIENTS). Compute gradient magnitude and angle around the keypoint in the blurred image L. Build a **36-bin** (10° each) histogram; the peak is the keypoint's angle. Peaks above 80% create extra keypoints. This makes SIFT **rotation invariant**.
6. **Descriptor** (uses GRADIENTS). Take a 16×16 patch, rotated to the keypoint angle and sized to its scale. Split it into 4×4 cells. Per cell, build an **8-bin** gradient-orientation histogram. Concatenate: 4 · 4 · 8 = **128 values**. Normalise.
7. **Matching**. Use the L2 distance between 128-D descriptors, with nearest neighbour via a kd-tree / best-bin-first. Accept a match only if $d_1 < 0.75\, d_2$ (**ratio test**).

**Exam summary:** detection = **DoG**; orientation and description = **gradients**; descriptor = **128** values (SURF = 64); matching = Euclidean distance + ratio test.
:::

::: steps kd-tree (slide 33)
**Build:** split the set of descriptors in half along one dimension (e.g. at the median), then split each half again along another dimension, and so on.
**Search:** start at the root; at each node ask "is my query on side 1 or side 2?" and go down that branch; continue until you reach a leaf (a feature). (Exact search also backtracks to check neighbouring cells; approximate search, as in FLANN, stops early.)
:::

![Slides 27–29: SIFT detection, description, matching.](slide:w02/29)

![Slide 27.](slide:w02/27)

![Slide 28.](slide:w02/28)

### Other features: ORB and friends

::: term ORB | oriented FAST and rotated BRIEF | BRIEF | FAST
A fast free alternative to SIFT: **FAST** corner detection (a pixel is a corner if a contiguous arc of pixels on a circle around it are all brighter or darker) plus an orientation, plus **rotated BRIEF**: a **binary** descriptor of 256 bits, each bit the result of one brightness comparison between two pixels in the patch. Compare binary descriptors with the **[[Hamming distance]]**, not L2. `cv2.ORB_create(nfeatures)`; the descriptor array is `uint8` of shape (N, 32) (32 bytes = 256 bits).
:::

::: term Hamming distance
The number of bit positions in which two binary strings differ. Example: `10110` vs `10011` differ in 2 positions → distance 2. Used for binary descriptors (ORB, BRIEF, BRISK, FREAK): `cv2.BFMatcher(cv2.NORM_HAMMING)`. It is computed with XOR + bit count, which is much faster than L2.
:::

::: trap Use the right distance
SIFT/SURF → `cv2.NORM_L2`. ORB/BRISK/BRIEF → `cv2.NORM_HAMMING`. The Week 2 exercise used `cv2.BFMatcher()` (default L2) for ORB too; it runs but compares bytes as numbers, which is wrong in principle and gives worse matches.
:::

![Slide 34: many features (SIFT, SURF, BRISK, FREAK, MSER, ORB, patches).](slide:w02/34)

| Feature | Detector | Descriptor | Size | Distance | Invariant to |
|---|---|---|---|---|---|
| SIFT | DoG extrema | gradient histograms | 128 floats | L2 | scale, rotation, illumination, some viewpoint |
| SURF | Hessian (box filters) | Haar responses | 64 floats | L2 | scale, rotation; faster than SIFT |
| ORB | FAST + orientation | rotated BRIEF | 256 bits | Hamming | rotation; scale via a pyramid; very fast |
| BRISK / FREAK | FAST-like | binary sampling patterns | 512 bits | Hamming | rotation, scale |
| MSER | stable intensity regions (blobs) | (region, not a descriptor) | – | – | affine changes |

### Matching and rejecting bad matches

::: term Ratio test | Lowe's ratio test | Lowe ratio
For each query descriptor, find its **two** nearest neighbours with distances $d_1 \le d_2$. Accept the best match only if $d_1 < r\cdot d_2$ with $r \approx 0.7$–$0.8$ (Lowe: 0.8; OpenCV tutorials: 0.75). If the best is **not clearly better than the second best**, the feature is ambiguous (e.g. a repeated pattern) and is rejected (slide 35). In OpenCV: `knnMatch(des1, des2, k=2)` and then filter the pairs.
:::

::: term Cross-check | mutual check | crossCheck
Keep a match $(i, j)$ only if $j$ is $i$'s best match **and** $i$ is $j$'s best match ("agreement in both directions", slide 35). `cv2.BFMatcher(norm, crossCheck=True).match(des1, des2)`. (Cannot be combined with `knnMatch(k=2)` in OpenCV.)
:::

::: term Homography | findHomography
A 3×3 matrix $H$ (8 degrees of freedom, defined up to scale) mapping points of one image to another: $\lambda[x'\ y'\ 1]^\top = H[x\ y\ 1]^\top$. It is the exact relationship when the scene is a **plane** or when the camera only **rotates**. Needs **4** point pairs minimum. `H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thresh_px)`; `mask` marks the inliers (`mask.sum()` = number of inliers).
:::

![Ratio test: keep the match when the best is clearly better than the runner-up.](diagram:ef_ratio_test.png)

![Slide 35: candidate → ratio check → mutual check → geometry.](slide:w02/35)

::: steps The matching chain (slide 35)
1. **Candidate**: find the nearest descriptors (brute force or kd-tree / FLANN).
2. **Ratio check**: reject ambiguous ones, $d_1 < 0.75\,d_2$.
3. **Mutual check**: require agreement in both directions.
4. **Geometry**: fit a model (homography, fundamental / essential matrix) with [[RANSAC]] and **count the inliers**.

Report: tentative matches, inlier count, inlier ratio and visual plausibility (slide 66).
:::

::: trap queryIdx and trainIdx
`m.queryIdx` indexes the keypoints of the **first** argument of `match(des1, des2)`; `m.trainIdx` indexes the **second**. Swap them and every coordinate is wrong. `m.distance` is the descriptor distance (smaller = more similar). Sort with `sorted(matches, key=lambda m: m.distance)`.
:::

::: example Tiny worked example: ratio test
Query A: $d_1 = 120$, $d_2 = 300$ → $120/300 = 0.40 < 0.75$ → keep. Query B: $d_1 = 210$, $d_2 = 240$ → $0.875$ → reject. Query C: $d_1 = 50$, $d_2 = 60$ → $0.83$ → reject, even though 50 is a small distance: what matters is how distinctive it is.
:::

![Slide 36: applications of features.](slide:w02/36)

![Slide 37: what did we learn?](slide:w02/37)

### Recipe: detect, describe, match, verify

@@recipe feature_matching.py

---

## Optical flow (slides 38–39)

[[Optical flow]] is the **apparent motion of objects due to the relative motion of the observer and the objects** (slide 39). The full theory ([[brightness constancy]], the equation $I_xu + I_yv + I_t = 0$, the 25-equation [[Lucas-Kanade]] system, the [[aperture problem]]) is in [chapter 10](10-visual-odometry-slam.html#tracking-features-between-frames-slides-9-12); the Week 2 slide adds:

::: term Sparse optical flow | sparse flow
Flow computed only at **selected points** (usually corners from [[Shi-Tomasi]]). Original Lucas-Kanade: assume the displacement is **small and bounded** and **homogeneous** (constant inside the window), form the normal equations for all pixels in the window, and solve by linear least squares (slide 39). `p1, status, err = cv2.calcOpticalFlowPyrLK(img1, img2, p0, None, winSize=(21,21), maxLevel=3)`. `status[i] == 1` means point i was found; **drop the others**.
:::

::: term Dense optical flow | Farneback | Gunnar Farneback | calcOpticalFlowFarneback
Flow for **every pixel**. Farnebäck approximates each neighbourhood by a quadratic polynomial and estimates the displacement from how the polynomial moves, on an image **pyramid** (slide 39). `flow = cv2.calcOpticalFlowFarneback(f1, f2, None, 0.5, 3, 15, 3, 5, 1.2, 0)` returns an (H, W, 2) array: `flow[y, x] = (dx, dy)`. Use `cv2.cartToPolar(flow[...,0], flow[...,1])` for magnitude and angle.
:::

::: term Image pyramid | pyramid
The image repeatedly downsampled by 2 (level 0 = full size). Large motions become small at coarse levels, so LK solves at the top level and refines going down (`maxLevel=3` = 4 levels). Fixes LK's small-motion assumption.
:::

![The aperture problem: through a small window, only the motion across the edge can be measured.](diagram:ef_aperture.png)

![Slide 39: sparse (Lucas-Kanade) vs dense (Farneback).](slide:w02/39)

::: example Tiny worked example: Lucas-Kanade by hand (5 pixels)
| pixel | $I_x$ | $I_y$ | $I_t$ |
|---|---|---|---|
| 1 | 1 | 0 | −1 |
| 2 | 2 | 1 | −2.5 |
| 3 | 0 | 2 | −1 |
| 4 | 1 | 1 | −1.5 |
| 5 | 3 | 1 | −3.5 |

Each pixel gives one equation $I_x u + I_y v = -I_t$, so $A$ has rows $[I_x\ I_y]$ and $b = -I_t$.
- $A^\top A = \begin{bmatrix}\sum I_x^2 & \sum I_xI_y\\ \sum I_xI_y & \sum I_y^2\end{bmatrix} = \begin{bmatrix}15 & 6\\ 6 & 7\end{bmatrix}$
- $A^\top b = -\begin{bmatrix}\sum I_xI_t\\ \sum I_yI_t\end{bmatrix} = \begin{bmatrix}1 + 5 + 0 + 1.5 + 10.5\\ 0 + 2.5 + 2 + 1.5 + 3.5\end{bmatrix} = \begin{bmatrix}18\\ 9.5\end{bmatrix}$
- 2×2 inverse: $\det = 15\cdot7 - 6\cdot6 = 69$; $u = (7\cdot18 - 6\cdot9.5)/69 = 69/69 = 1$; $v = (15\cdot9.5 - 6\cdot18)/69 = 34.5/69 = 0.5$.
- **$(u, v) = (1, 0.5)$**. Check pixel 2: $2\cdot1 + 1\cdot0.5 - 2.5 = 0$ ✓. Both eigenvalues of $A^\top A$ (3.8 and 18.2) are well above 0, so the window is not an edge and the solution is stable.
:::

::: steps Sparse optical flow, step by step (goodFeaturesToTrack + calcOpticalFlowPyrLK)
1. **Grey images** `g1` (first) and `g2` (second), same size.
2. **Points to track** in the FIRST image: `p0 = cv2.goodFeaturesToTrack(g1, maxCorners, qualityLevel, minDistance)`. This is Shi-Tomasi: corner score = min eigenvalue of M; keep ≥ `qualityLevel` × best score, ≥ `minDistance` px apart, at most `maxCorners`. Shape (N, 1, 2), float32, as (x, y).
3. **Pyramid.** Both images are downsampled by 2 repeatedly (`maxLevel`, default 3), so big motions become small at the coarse levels.
4. **Lucas-Kanade per point, per level.** In the window around the point (`winSize`, default 15×15), solve $A^\top A\,[u, v]^\top = -A^\top I_t$. Rows of A = $[I_x, I_y]$ per pixel. Start at the coarsest level, then refine the estimate on each finer level.
5. **Output.** `p1, st, err = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None)`. `p1` = new positions (N, 1, 2); `st` = 1 if tracked, 0 if lost.
6. **Displacement** of tracked points: `d = p1[st == 1] - p0[st == 1]` (new − old), giving (dx, dy) per point.
7. **Answer the question asked.** Max horizontal movement = `np.max(np.abs(d[:, 0]))`. Max total movement = `np.max(np.linalg.norm(d, axis=1))`. Image y grows **down**, so dy < 0 means the point moved up.
:::

::: trap Flow direction and sign
Displacement = **new − old** position. Image y grows **downward**, so a negative $dy$ means the point moved **up**. The Week 2 exercise draws only points that moved more than 10 pixels: compute the length $\sqrt{dx^2 + dy^2}$ first, then threshold.
:::

### Recipe: Lucas-Kanade by hand, sparse and dense flow

@@recipe optical_flow_lk.py

---

## Learned features and matching (slides 56–68)

The learned methods replace one block of the classical pipeline each, but **geometry still verifies** the result (slide 65: "learning proposes, geometry verifies").

![Slide 57: classical pipeline vs learning-based pipeline.](slide:w02/57)

::: term Learned edge detector | learned edges | learned boundaries
A network trained to output a **boundary probability per pixel** (slide 58). Training decides which image structures matter, and multi-scale features can **suppress texture edges** that Canny would report. Needs training data, compute depends on the model, and performance can change under **domain shift** (new sensor or scene), so validate on the target sensor (slide 59).
:::

::: term SuperPoint
One network that predicts **both keypoints and descriptors** from the full image (slide 60): a keypoint score map and a descriptor map. Training: (1) **synthetic pre-training** on simple shapes with unambiguous corner labels; (2) **homographic adaptation**: warp real images with random homographies and require keypoints to be repeatable, which creates labels without manual annotation; (3) joint prediction. Same objective as SIFT: repeatable locations and discriminative descriptors.
:::

::: term Homographic adaptation
Self-supervised labelling for SuperPoint: apply many random homographies to an unlabelled image, detect on each warped copy, warp the detections back and aggregate them. Points found consistently become the training targets (repeatability without manual labels).
:::

::: term LightGlue
A learned **matcher** (slide 61) that replaces nearest-neighbour matching plus hand-tuned filtering (ratio test). Input: two sets of keypoints and descriptors. **Self-attention** adds context within each image; **cross-attention** exchanges information between the images; it predicts correspondences **and which points have no match**. **Adaptive computation** stops early on easy image pairs. It can match SIFT or learned features (e.g. SuperPoint).
:::

::: term Self-attention | cross-attention | attention
Transformer operations. **Self-attention**: every feature updates itself using all other features **in the same image** (context). **Cross-attention**: every feature updates itself using the features **of the other image** (where might my match be?).
:::

::: term LoFTR | detector-free matching
Detector-free local feature matching with transformers (slide 62). Instead of "detect, describe, then match", it **matches coarsely on dense feature maps, then refines**, using self- and cross-attention. It finds correspondences where explicit detectors struggle: **low texture, repeated patterns, difficult viewpoint change**. Typical failure: occlusion or weak calibration (slide 67).
:::

::: exam Learned methods: what goes in, what comes out
| Method | Input | Output | Replaces |
|---|---|---|---|
| **SuperPoint** | one **image** | keypoints **+** descriptors | the detector and descriptor (Harris/SIFT) |
| **LightGlue** | two **sets of keypoints + descriptors** (from SuperPoint **or SIFT**, or others) | matches **+ which points have no match** | nearest neighbour + ratio test |
| **LoFTR** | two **images** (no keypoints, no detector) | matches, coarse → fine on dense feature maps | detector + descriptor + matcher together |
| **RAFT** | two **images** | a **dense** flow vector for every pixel | Lucas–Kanade / Farneback |

Quick test: "already have SIFT keypoints and descriptors, want matches" → **LightGlue**. "No keypoints, give me matches from the raw images" → **LoFTR**. "Need keypoints and descriptors" → **SuperPoint**.
:::

::: term RAFT
Recurrent All-pairs Field Transforms: **learned dense optical flow** (slide 63). Extract a feature vector for every pixel, compare **all pairs** of feature locations, store the similarities in **correlation volumes**, and **iteratively refine** one dense flow field. Lucas-Kanade starts from brightness constancy and small motion; RAFT learns features and motion priors from data. Typical failure: large motion or unseen imagery.
:::

![Slide 58: fixed vs learned edge detection.](slide:w02/58)

![Slide 59: Canny vs learned detector.](slide:w02/59)

![Slide 60: SuperPoint.](slide:w02/60)

![Slide 61: LightGlue.](slide:w02/61)

![Slide 62: LoFTR.](slide:w02/62)

![Slide 63: RAFT.](slide:w02/63)

![Slide 64: sparse, detector-free and dense correspondence.](slide:w02/64)

![Slide 65: learning proposes, geometry verifies.](slide:w02/65)

![Slide 66: exercise, choose and defend a pipeline.](slide:w02/66)

![Slide 67: method selection and failure modes.](slide:w02/67)

::: exam Canny vs learned edge detector (slide 59)
| Criterion | Canny | Learned detector | Teaching point |
|---|---|---|---|
| Training data | none | usually required | classical methods start immediately |
| Semantic boundaries | limited | often stronger | learning can suppress texture edges |
| Domain shift | predictable parameters | performance may change | validate on the target sensor |
| Compute | low | model dependent | Canny remains useful on constrained systems |
:::

::: exam Sparse vs detector-free vs dense (slide 64)
- **Sparse keypoints** (SuperPoint + LightGlue): selected locations; efficient for pose and mapping.
- **Detector-free** (LoFTR): correspondences without a separate detector; useful in weakly textured scenes.
- **Dense optical flow** (RAFT): a displacement for nearly every pixel; useful for motion and temporal propagation.
:::

::: exam Method selection and typical failures (slide 67)
| Task | Classical | Learned | Geometry check | Typical failure |
|---|---|---|---|---|
| Object boundaries | Canny | learned edge detector | contour or shape model | texture, blur, domain shift |
| Sparse keypoints | Harris and SIFT | SuperPoint | repeatability across views | low texture or large viewpoint change |
| Sparse matching | nearest neighbour + ratio test | LightGlue | epipolar model with RANSAC | repeated patterns |
| Detector-free matching | dense descriptor search | LoFTR | epipolar model with RANSAC | occlusion or weak calibration |
| Dense motion | variational optical flow | RAFT | temporal or scene constraints | large motion or unseen imagery |
:::

::: trap A learned matcher's confidence is not a geometric check
LightGlue and LoFTR output **candidate matches with confidence scores**. A high confidence means the **appearance** looks alike, not that the match agrees with the camera geometry. On **repeated patterns** (facades, fences, tiles), a wrong repetition can look exactly as good. Note the "Geometry check" column above: every learned matcher is **still followed by a robust model fit** (RANSAC on F, E or a homography), and only the **inliers** of that model count as verified.

- Wrong fix: raise the confidence threshold and treat the survivors as inliers. Confidence ≠ geometry.
- Wrong fix: switch to a different learned matcher and trust its output directly. It still needs the geometry check.
- Right fix: fit the two-view model robustly (RANSAC) and keep the consistent subset.
:::

![Slide 68: learning summary.](slide:w02/68)

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| A small pixel grid / a kernel | $g_x$, $g_y$, magnitude, orientation, filtered value | [Sobel recipe](#sobel-and-the-other-derivative-kernels) |
| An image + Canny thresholds | number of edge pixels, effect of changing thresholds | [Sobel recipe](#sobel-and-the-other-derivative-kernels) |
| $\sum I_x^2$, $\sum I_y^2$, $\sum I_xI_y$ or a patch | Harris R, corner / edge / flat, eigenvalues | [Harris recipe](#harris-corners) |
| Two images | number of keypoints, matches, inliers, H | [matching recipe](#recipe-detect-describe-match-verify) |
| $I_x, I_y, I_t$ in a window | flow $(u, v)$ | [LK recipe](#recipe-lucas-kanade-by-hand-sparse-and-dense-flow) |
| Two frames | tracked points, mean flow, points moving > d px | [LK recipe](#recipe-lucas-kanade-by-hand-sparse-and-dense-flow) |
| Edge image / points | lines (ρ, θ), circles | [Hough recipe](03-robust-fitting.html#hough-transform) |

---

## Theory checklist

- [ ] Edge = sharp intensity change = extremum of the first derivative = zero crossing of the second.
- [ ] Gradient $[\partial f/\partial x, \partial f/\partial y]$ points across the edge, dark → bright; magnitude $\sqrt{g_x^2+g_y^2}$, orientation $\tan^{-1}(g_y/g_x)$.
- [ ] Sobel kernels by heart; Prewitt (1,1,1), Scharr (3,10,3), Roberts (2×2 diagonal).
- [ ] Derivatives amplify noise → smooth first. LoG: edges at zero crossings.
- [ ] Canny: smoothing → gradient → non-maximum suppression → double threshold → hysteresis. Lower thresholds → more edges and noise.
- [ ] Detection (repeatable points) → description (fingerprint) → matching (correspondences).
- [ ] Harris: structure tensor $M$; flat / edge / corner from eigenvalues; $R = \det M - k\,\mathrm{tr}(M)^2$; rotation invariant, **not** scale invariant. Shi-Tomasi = min eigenvalue.
- [ ] Scale space: octaves and blur levels; pick the scale where the response is strongest. DoG ≈ LoG.
- [ ] SIFT: DoG extrema; 36-bin orientation histogram (10°); 16×16 → 4×4 cells × 8 bins = 128; L2; kd-tree. Invariant to translation, scale, rotation, illumination, moderate viewpoint.
- [ ] ORB: FAST + rotated BRIEF, binary, Hamming.
- [ ] Matching chain: candidate → ratio test → mutual check → RANSAC geometry.
- [ ] Sparse LK (small, constant motion in a window; least squares) vs dense Farneback (pyramid; every pixel). Aperture problem.
- [ ] SuperPoint (keypoints + descriptors; homographic adaptation), LightGlue (attention matcher), LoFTR (detector-free), RAFT (dense flow, correlation volumes). Learning proposes, geometry verifies.

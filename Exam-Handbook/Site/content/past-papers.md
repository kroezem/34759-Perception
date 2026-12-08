---
title: "Every past exam question, answered (2020, 2021, DTU sample, announcement)"
nav_title: "Past papers Q&A"
section: Previous questions
order: 1
search_kind: question
summary: "Every question from the 2020 exam, the 2021 exam, the DTU sample paper and the exam announcement, grouped by topic with repeats merged. Each has the marked answer for every statement or option, why, and for Python questions the exact steps and the recipe to run. Search finds these as <b>mock Q</b> results."
keywords: "past paper previous exam 2020 2021 sample announcement answers solutions repeat question bank answer key"
---

::: tip How to use this page
Questions are grouped by **topic**, and repeats are merged: "Asked in" lists every paper that used it. The 2020 and 2021 papers are the same exam (2021 split the 2020 Correct/Wrong grids into single-choice items), so most topics show both. Answers follow the **corrected** markings on the annotated papers (red/green marks, not the original blue ticks). Where the paper's answer differs from the strict textbook definition, both are given: **answer as the paper did**.
:::

::: trap Two rules that cost points on the mocks
1. **"After step N"** in a Python question means print the value right after that line, not at the end.
2. **Never leave a question blank.** A wrong answer gives 0, the same as a blank.
:::

## Week 1 · Image processing

### RGB colour space

*Asked in: DTU sample Q1 (grid).*

| Statement | Answer | Why |
|---|:---:|---|
| The RGB colour space can describe grey shades | ✅ **Correct** | grey = equal R, G, B (e.g. (128, 128, 128)) |
| The RGB colour space encodes light intensity explicitly | ❌ **Wrong** | intensity is spread over all three channels; HSV's V and Lab's L store it explicitly |
| The RGB colour space defines each colour based on 3 values | ✅ **Correct** | one value per channel |

### Output of a linear smoothing filter

*Asked in: 2020 Q2, 2021 Q2.*

**Answer: Average of pixels.** A linear smoothing filter is a (weighted) mean of the window. Median, maximum and minimum are **non-linear** (they sort the window). See [linear filters](01-image-processing.html#linear-filtering).

### Filters based on ranking pixel values

*Asked in: 2020 Q3, 2021 Q4.*

**Answer: Non-linear smoothing filters.** Ranking = sorting the window: median, min, max (order-statistic filters). Linear smoothing filters and sharpening filters are weighted sums, not rankings.

### Convolving with an off-centre impulse kernel

*Asked in: 2020 Q1, 2021 Q3.*

$$w = \begin{bmatrix}0&0&0\\0&0&0\\0&1&0\end{bmatrix}$$

**Answer: The image will be shifted downwards by 1 pixel.**

Step by step:
1. Convolution **flips** the kernel 180° before sliding it. The 1 that sits **below** the centre ends up **above** the centre.
2. A correlation kernel with a 1 above the centre copies the pixel **above**: out(r, c) = in(r − 1, c).
3. Every output pixel takes the value from one row up, so the picture content moves **down** one row.

(With **correlation** the same kernel shifts the image **up**. Identity kernel, 1 at the centre: image unchanged.)

### Convolution vs correlation with a symmetric kernel

*Asked in: 2020 Q4, 2021 Q5.*

$$w = \begin{bmatrix}0.2&0&0.2\\0&0.2&0\\0.2&0&0.2\end{bmatrix}$$

**Answer: The results will be identical because the kernel is symmetric.** Convolution = correlation with the kernel rotated 180°. This kernel looks the same after a 180° rotation, so both operations give the same output. The elements do sum to 1, but that is **not** the reason (a non-symmetric kernel summing to 1 still gives different results).

### Can we perform correlation using convolution?

*Asked in: 2020 Q5, 2021 Q6, DTU sample Q2.*

**Answer: Yes, by modifying (tweaking) the kernel.** Correlating with $w$ is the same as convolving with $w$ rotated by 180°, and vice versa. The 2021 paper's printed tick (D) is crossed out in red on the annotated copy; all three papers agree on "yes, modify the kernel".

### Otsu threshold, opening, connected components (Python)

*Asked in: exam announcement Q6.*

```python
import numpy as np
import cv2

rs = np.random.RandomState(2026)
img = np.full((100, 100), 60.0)
img[20:60, 30:80] = 170
img = np.clip(img + rs.normal(0, 25, img.shape), 0, 255).astype(np.uint8)

# step 1: Otsu
t, bw = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print("Otsu threshold", t, "foreground pixels AFTER STEP 1:", np.count_nonzero(bw))   # 2106

# step 2: opening with a 3x3 square
opened = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
print("pixels after opening (NOT what is asked):", np.count_nonzero(opened))          # 1970

# step 3: 8-connected components, background excluded
n, labels = cv2.connectedComponents(opened, connectivity=8)
print("components after step 3:", n - 1)                                              # 1
```

**Answer: 2106 pixels; 1 component.** Traps in the options:
- **121 components** is the count *before* the opening: the Otsu mask is full of isolated noise specks, and the opening removes them.
- **1970 pixels** (closest wrong option: 1943) is the count *after* the opening. The question asks for the count after **step 1**.
- `connectedComponents` counts the background as label 0, so subtract 1.

Recipe: [threshold, morphology, count](code-01-image-processing.html#r-threshold-morphology-count).

## Week 2 · Features, Harris, SIFT, Hough, optical flow

### Harris detector (true/false grid)

*Asked in: 2020 Q6 (grid), 2021 Q7.1 and Q7.2 (single choice).*

| Statement | Answer | Why |
|---|:---:|---|
| The Harris detector is used to detect **corners** | ✅ **Correct** | its purpose; R large positive |
| The Harris detector is used to detect **edges** | ✅ **Correct** (in the true/false grid) | R < 0 marks an edge, so it does discriminate edges |
| Harris uses the eigenvalues of the **Hessian** matrix of the image | ✅ **Correct** (as the paper marks it) | strictly the structure tensor M; the course calls it the Hessian ([why](02-edges-features-flow.html#harris-corners)) |
| λ1 ≫ λ2 → edge | ✅ **Correct** | one strong direction of change |
| λ2 ≫ λ1 → edge | ✅ **Correct** | the labels 1 and 2 are arbitrary |
| λ1 ≫ λ2 → corner | ❌ **Wrong** | that is an edge |
| λ1 ≈ λ2 and both large → corner | ✅ **Correct** | change in every direction |

**2021 Q7.1 (single choice: DoG / corners / edges):** answer **"used to detect corners"**. When only one option may be right, pick corners. "Uses the difference of Gaussians" is SIFT, not Harris.

**2021 Q7.2 (single choice):** answer **"λ1 ≈ λ2 and large are considered corners"**. "λ1 ≫ λ2 are slopes" (made-up word) and "λ2 ≫ λ1 are corners" (that's an edge) are wrong.

### Harris: which gradient filter?

*Asked in: DTU sample Q3.*

**Answer: The original Harris detector uses a [−2 −1 0 1 2] filter.** That is the key's answer. The other options are wrong because Harris does not run an *edge detector*: there's no Sobel edge map and no Canny, just raw derivatives in the structure tensor. (OpenCV's `cornerHarris` happens to use Sobel *derivatives* internally, but the question is about the detector "using Sobel edge detection".)

### Harris corner count (Python)

*Asked in: 2020 Q10, 2021 Q11. Same books image, same parameters.*

Steps:
1. `img = cv2.imread(path)`, then `gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`. Don't resize.
2. `dst = cv2.cornerHarris(np.float32(gray), blockSize=2, ksize=3, k=0.04)`. The output has one response value per pixel.
3. `count = np.sum(dst > 0.01)`. This is an **absolute** threshold, not `0.01 * dst.max()`.

**Marked answers: 2020 → 158 (B); 2021 → 188 (C).** The two papers mark different values for the same task. Run it and pick the option closest to your count. Grey conversion matters: `IMREAD_GRAYSCALE` and `cvtColor` can differ slightly. Recipe: [Harris corners](code-02-edges-features-flow.html#r-harris-corners).

### SIFT

*Asked in: 2020 Q7 (grid), 2021 Q8.1 and Q8.2.*

| Statement | Answer | Why |
|---|:---:|---|
| The **detection** is based on the Difference of Gaussians | ✅ **Correct** | keypoints = extrema of DoG over space and scale |
| The **detection** is based on the gradient of the image | ❌ **Wrong** | gradients are used for orientation and description, not detection |
| The **description** is based on the Difference of Gaussians | ❌ **Wrong** | |
| The **description** is based on the gradient of the image | ✅ **Correct** | 4×4 cells × 8-bin gradient-orientation histograms |
| The fingerprint (descriptor) is a vector of **64** values | ❌ **Wrong** | 64 is SURF |
| The fingerprint (descriptor) is a vector of **128** values | ✅ **Correct** | 4 · 4 · 8 = 128 |
| (2021) In the original paper, matching used the k-NN algorithm | ❌ not the marked answer | Lowe used approximate nearest neighbour (best-bin-first kd-tree) + ratio test |

2021 Q8.1 → **detection based on DoG**. 2021 Q8.2 → **description based on the gradient**.

### Hough transform (true/false grid)

*Asked in: 2020 Q8 (grid), 2021 Q9.1 and Q9.2.*

| Statement | Answer | Why |
|---|:---:|---|
| The Hough transform can be used to detect **lines** | ✅ **Correct** | (ρ, θ) accumulator |
| The Hough transform can be used to detect **circles** | ✅ **Correct** | (a, b, r) accumulator; `cv2.HoughCircles` |
| The Hough transform is a **model fitting** algorithm | ✅ **Correct** | fitting by voting |
| (2021) The Hough transform is a **classification** algorithm | ❌ **Wrong** | |
| The Hough transform is only used in Computer Vision | ❌ **Wrong** | e.g. it was invented for bubble-chamber physics; used in other signals too |
| Hough transform can't handle outliers | ❌ **Wrong** | outliers vote randomly and don't form a peak |
| RANSAC should be used instead of Hough when the dimension of the feature is high | ✅ **Correct** | the accumulator grows exponentially with the number of parameters |

2021 Q9.1 → **can be used to detect lines**. 2021 Q9.2 → **RANSAC as the alternative when the dimension is high**.

### Hough: the common cell of two points (by hand)

*Asked in: exam announcement Q1.*

Points (2, 2) and (4, 0), with ρ = x cos θ + y sin θ. Compute ρ for **both** points at each option's θ. The right cell is the one where they agree:

| θ | ρ for (2, 2) | ρ for (4, 0) | Same? |
|---|---|---|---|
| 0° | 2·1 + 2·0 = **2** | 4·1 + 0 = **4** | no |
| **45°** | 2·0.707 + 2·0.707 = **2.83** | 4·0.707 + 0 = **2.83** | **yes** |
| 135° | 2·(−0.707) + 2·0.707 = **0** | 4·(−0.707) + 0 = **−2.83** | no |

**Answer: θ = 45°, ρ ≈ 2.83.** Check: both points lie on x + y = 4, whose normal is at 45° and whose distance from the origin is 4/√2 = 2.83. Calculator: [Hough vote](calculators.html#c-hough).

### Hough lines count (Python)

*Asked in: 2020 Q9, 2021 Q10.*

Steps:
1. `gray = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2GRAY)`. Don't resize.
2. `edges = cv2.Canny(gray, threshold1=100, threshold2=200)`.
3. `lines = cv2.HoughLines(edges, rho=1, theta=0.0017, threshold=200)`. θ is in **radians** (0.0017 rad ≈ 0.1°).
4. `n = 0 if lines is None else len(lines)`. `lines` has shape (N, 1, 2), with one (ρ, θ) per line.

**Marked answer: 32 (B)** on both papers. Recipe: [Hough lines and circles](code-03-robust-fitting.html#r-hough-lines-circles).

### Hough circles count (Python)

*Asked in: DTU sample Q4 (`circles.jpg`).*

Steps:
1. `gray = cv2.cvtColor(cv2.imread("circles.jpg"), cv2.COLOR_BGR2GRAY)`. Don't resize.
2. `edges = cv2.Canny(gray, 100, 200)`.
3. `c = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, dp=1, minDist=20, param1=50, param2=30, minRadius=10, maxRadius=50)`.
4. Count = `c.shape[1]`. The output shape is (1, N, 3), with one (x, y, r) per circle. `len(c)` is always 1, so it's the wrong count.

**Answer: 313 (C).** 312 or 314 is normal OpenCV version drift; pick the closest option.

### Sparse optical flow: maximum x movement (Python)

*Asked in: 2020 Q11, 2021 Q12.*

Steps:
1. Load both images and convert to grey: `g1`, `g2`.
2. `p0 = cv2.goodFeaturesToTrack(g1, maxCorners=100, qualityLevel=0.3, minDistance=7)`. Shape is (N, 1, 2) as (x, y).
3. `p1, st, err = cv2.calcOpticalFlowPyrLK(g1, g2, p0, None)`.
4. Keep the tracked points: `good0 = p0[st == 1]`, `good1 = p1[st == 1]`.
5. `dx = good1[:, 0] - good0[:, 0]`, which is new − old x.
6. Answer = `np.max(np.abs(dx))`, the largest **horizontal** movement in pixels.

**Marked answer: ~15.5 (A)** on both papers. Recipe: [Lucas-Kanade](code-02-edges-features-flow.html#r-optical-flow-lk).

## Week 3 · Robust fitting

### RANSAC number of iterations

*Asked in: 2020 Q19 (grid), 2021 Q19.1 and Q19.2.*

$k = \dfrac{\log(1-p)}{\log(1-w^2)}$, with p = 0.98 and w = 0.75:
1. $w^2 = 0.5625$, so $1 - w^2 = 0.4375$.
2. $\log(1 - 0.98) = \log 0.02 = -3.912$, and $\log 0.4375 = -0.8267$.
3. $k = 3.912 / 0.8267 = 4.73$. **Round up** to an integer: **k = 5**.

| Statement | Answer |
|---|:---:|
| k = 3 | ❌ Wrong |
| **k = 5** | ✅ **Correct** |
| k = 14 | ❌ Wrong |
| k = 64 | ❌ Wrong |
| Twice the dataset → half the iterations | ❌ Wrong |
| **Twice the dataset → the same number of iterations** | ✅ **Correct**: k depends only on p, w and the sample size (2 here), not on the number of points |
| Twice the dataset → double the iterations | ❌ Wrong |

Calculator: [RANSAC iterations](calculators.html#c-ransac).

### Fitting a ground plane with 30% outliers

*Asked in: exam announcement Q3.*

**Answer: RANSAC with 3 random points, keep the plane with the most inliers, then refit with least squares on the inliers.**
- Least squares on all points is wrong: outliers don't "average out", and squared errors let them dominate.
- PCA on all points is wrong: it's total least squares, so it's equally pulled by the obstacles.

## Week 4 · Stereo vision

### Stereo baseline (grid)

*Asked in: exam announcement Q2.*

| Statement | Answer | Why |
|---|:---:|---|
| At a fixed depth, a larger baseline gives a larger disparity, so a 1-pixel matching error causes a smaller depth error | ✅ **Correct** | $d = fB/Z$; $\Delta Z \approx \frac{Z^2}{fB}\Delta d$ |
| A very distant point has a disparity close to zero | ✅ **Correct** | $Z \to \infty \Rightarrow d \to 0$ |
| A larger baseline makes matching easier, because the views look more alike and there are fewer occlusions | ❌ **Wrong** | the opposite: views differ **more**, **more** occlusion |

### Rectified stereo (grid)

*Asked in: 2020 Q13 (grid), 2021 Q13.1 and Q13.2.*

| Statement | Answer | Why |
|---|:---:|---|
| Epipolar geometry can describe both unrectified and rectified stereo | ✅ **Correct** | rectified is a special case |
| The rectified case is computationally simpler | ✅ **Correct** | 1D search along a row |
| (2021) The rectified case is more computationally demanding | ❌ **Wrong** | |
| We can obtain rectified pairs in practice by physically mounting the two sensors on a common plane | ❌ **Wrong** | mounting is never perfect; rectify in software |
| (2021) Mounting on a common plane gives a system that needs no further rectification | ❌ **Wrong** | same reason |
| (2021) In rectified stereo, some epipolar lines are not parallel | ❌ **Wrong** | **all** are parallel (horizontal) |
| Epipoles do not exist in rectified stereo, because all epipolar lines are parallel | ✅ **Exam answer: Correct** (2020 marking) | **Strictly false:** the epipoles exist **at infinity** (slides W3·30, W4·5; e = (1, 0, 0)). The examiner reads "at infinity" as "no epipole in the image". For this exact sentence click Correct; for "the epipoles are at infinity" also click Correct |
| The disparity of a point grows with its depth | ❌ **Wrong** | it **shrinks**: $d = fB/Z$ |
| We cannot obtain depth from stereo without knowing f and the baseline | ✅ **Correct** | $Z = fB/d$ |

2021 Q13.1 → **epipolar geometry describes both cases**. 2021 Q13.2 → **cannot get depth without f and baseline**.

### Stereo correspondence algorithms (grid)

*Asked in: 2020 Q14 (grid), 2021 Q14.*

| Statement | Answer | Why |
|---|:---:|---|
| Local algorithms typically produce inferior disparity maps compared to global algorithms | ✅ **Correct** | global methods enforce smoothness over the whole image |
| Bigger windows **always** give better disparity, at the expense of more computation | ❌ **Wrong** | "always": big windows blur depth edges |
| Bigger windows **always** give worse disparity, but computation is faster | ❌ **Wrong** | "always", and bigger is **slower** |
| **Smaller** windows are preferred for finer, more complicated texture | ✅ **Correct** | fine texture already gives a distinctive small patch |
| (2021) **Bigger** windows are preferred for finer texture | ❌ **Wrong** | |

### Which surface is hardest for stereo matching?

*Asked in: DTU sample Q5.*

**Answer: A flat black wall.** It has no texture, so every window looks the same and the matching cost has no clear minimum. Graffiti and old stone are richly textured, which is easy.

### Can convolution implement stereo (dis-)similarity?

*Asked in: 2020 Q15, 2021 Q15.*

**Answer: Yes, but with proper considerations for formulating the kernel.** That is the corrected marking on the annotated 2021 paper: B, "No, it is correlation", is the original tick and is crossed out. Template matching slides a patch without flipping it, which is correlation, and correlation = convolution with the flipped kernel. SAD and SSD can be computed with sliding-window (convolution) operations. Same logic as "correlation using convolution" above.

### SAD template matching on a 1D signal

*Asked in: 2020 Q12 (grid).*

Signal [47, 211, 38, 53, 204, 116, 152, 249, 143, 177], template [39, 55, 207]. Slide the template and compute SAD = Σ|a − b| at each position:

| Start | Triplet | SAD |
|---|---|---|
| 0 | [47, 211, 38] | 8 + 156 + 169 = 333 |
| 1 | [211, 38, 53] | 172 + 17 + 154 = 343 |
| **2** | **[38, 53, 204]** | **1 + 2 + 3 = 6** |
| 3 | [53, 204, 116] | 14 + 149 + 91 = 254 |
| 5 | [116, 152, 249] | 77 + 97 + 42 = 216 |

| Statement | Answer |
|---|:---:|
| Best triplet [47, 211, 38] | ❌ Wrong |
| Best triplet [116, 152, 249] | ❌ Wrong |
| **Best triplet [38, 53, 204]** | ✅ **Correct** |
| **SAD of the best match = 6** | ✅ **Correct** |
| SAD = 2 / 0 / 333 | ❌ Wrong (333 is the SAD at position 0) |

Calculator: [stereo / scanline matching](calculators.html#c-scan).

## Week 5 · Camera, calibration, epipolar geometry

### Monocular projection and calibration (grid)

*Asked in: 2020 Q16 (grid), 2021 Q16.1 and Q16.2.*

| Statement | Answer | Why |
|---|:---:|---|
| The projection matrix includes intrinsic parameters | ✅ **Correct** | P = K[R \| t] |
| The projection matrix includes extrinsic parameters | ✅ **Correct** | |
| The homography is used to project a point from 3D to 2D | ❌ **Wrong** | a homography maps **plane to plane** (2D → 2D); 3D → 2D is P |
| With a flat calibration pattern we can use the homography to calibrate | ✅ **Correct** | Zhang's method |
| Lens distortion is modelled as a polynomial | ✅ **Correct** | $1 + k_1r^2 + k_2r^4 + \dots$ |
| (2021) Lens distortion is modelled as a linear function | ❌ **Wrong** | |
| (2021) Barrel distortion cannot be corrected | ❌ **Wrong** | `cv2.undistort` |

2021 Q16.1 has two true options (intrinsic and extrinsic). The corrected marking is **"includes intrinsic parameters"**. 2021 Q16.2 → **flat pattern, use the homography**.

### Stereo projection, E, F and epipoles (grid)

*Asked in: 2020 Q17 (grid), 2021 Q17.1 and Q17.2.*

| Statement | Answer | Why |
|---|:---:|---|
| The fundamental matrix describes only extrinsic parameters | ❌ **Wrong** | F = K₂⁻ᵀ E K₁⁻¹ also contains the intrinsics |
| The essential matrix contains only extrinsic parameters | ✅ **Correct** | E = [t]× R |
| The camera matrix can be calculated from the fundamental matrix | ✅ **Correct** | up to a projective ambiguity; 2021's "**cannot** be calculated" is wrong |
| The fundamental matrix projects image points from one image to the other | ✅ **Correct as the papers mark it** | strictly F maps a point to its epipolar **line**. 2021 Q17.2 marks this option (the other two are crossed out) |
| The epipoles are at the intersection of the epipolar lines | ✅ **Correct** | every epipolar line passes through the epipole |
| The epipoles are at the intersection of the baseline with the image planes | ✅ **Correct** | definition |
| (2021) The epipoles cannot be on the baseline | ❌ **Wrong** | they are always on it |
| (2021) The epipoles are always between the two cameras | ❌ **Wrong** | |

2021 Q17.1 → **E contains only extrinsic parameters**. 2021 Q17.2 → **F projects image points from one image to the other**.

### Average epipolar lines (Python)

*Asked in: 2020 Q18, 2021 Q18.*

Steps:
1. Load both images in grey.
2. `sift = cv2.SIFT_create()`, then `kp1, d1 = sift.detectAndCompute(left, None)`, and the same for right.
3. Match with `cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(d1, d2)`. Sort by `m.distance` and keep the first **2000**.
4. Build `pts1` and `pts2` (N×2 float32) from `kp1[m.queryIdx].pt` and `kp2[m.trainIdx].pt`.
5. `F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC)`.
6. Lines in the left image: `cv2.computeCorrespondEpilines(pts2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)`. Lines in the right image use `pts1` with `1`.
7. Average each set: `lines.mean(axis=0)` gives (a, b, c) for ax + by + c = 0, normalised so a² + b² = 1.

**Marked answer: B**, [−0.067, 0.998, −127] and [0.070, −0.997, 125]. How to pick:
- **Compare a and b, not c.** c depends on the image size.
- **Ignore the overall sign.** (a, b, c) and (−a, −b, −c) are the same line, because multiplying ax + by + c = 0 by −1 leaves the same points.
- **Rectified-looking pair:** a ≈ 0 and b ≈ ±1, so the lines are nearly horizontal.
- **Option C is impossible:** b ≈ 1.8 can't come from a line normalised so a² + b² = 1.

Recipe: [fundamental matrix](code-05-camera-calibration-epipolar.html#r-fundamental-matrix).

## Week 6 · Point-cloud registration

### ICP (grid)

*Asked in: 2020 Q20 (grid), 2021 Q20.1 and Q20.2.*

| Statement | Answer | Why |
|---|:---:|---|
| ICP is a deterministic algorithm | ✅ **Correct** | same start → same result, no random sampling |
| ICP is guaranteed to converge no matter the initial pose | ❌ **Wrong** | local method; needs a rough initial alignment |
| ICP is one of the underlying algorithms for implementing Kabsch | ❌ **Wrong** | the reverse: ICP **uses** Kabsch at every iteration |
| In ICP all intermediate transformations are applied to the same one of the two clouds | ✅ **Correct** | the source moves, the target stays put |
| ICP could employ spin images or FPFH to find the intermediate transformations | ❌ **Wrong** | those are **global**-alignment descriptors; ICP uses nearest neighbours |
| ICP is not particularly robust to outliers | ✅ **Correct** | nearest-neighbour pairs + least squares |
| When using ICP, one needs to choose either the Kabsch algorithm or the Procrustes analysis | ✅ **Correct** (2020 marking) | every iteration needs a rigid-alignment solver; Kabsch **is** orthogonal Procrustes |
| (2021) One may only use Kabsch and not Procrustes | ❌ **Wrong** | they are the same method |

2021 Q20.1 → **not particularly robust to outliers**. 2021 Q20.2 → **ICP is deterministic**.

### Local or global alignment first?

*Asked in: 2020 Q21, 2021 Q21.* "Local alignment usually takes place first, and global second" → **Wrong**. **Global first** (features + RANSAC give a rough pose), then **local** (ICP refines it).

### Kabsch in local and global alignment

*Asked in: 2020 Q22, 2021 Q22.* **Answer: Yes, the Kabsch algorithm is used in both cases.** Global: inside RANSAC, for every 3-correspondence hypothesis. Local: inside every ICP iteration. Steps: [Kabsch, step by step](06-point-cloud-registration.html#kabsch-algorithm-procrustes-analysis).

## Week 7 · Clustering and regression

### K-means elbow, PCA 95%, inertia (Python, dataset)

*Asked in: 2020 Q23 (grid), 2021 Q23.1–23.3. Needs the exam's dataset, which isn't available locally.*

Steps:
1. Load the data with the provided guideline code. Scale it if the guideline says so.
2. **Elbow:** for K = 1…10, `KMeans(n_clusters=K, n_init=10, random_state=…).fit(X).inertia_`. Plot inertia vs K and pick the "knee", where adding clusters stops helping much.
3. **PCA 95%:** `PCA().fit(X)`, then `np.cumsum(pca.explained_variance_ratio_)`. The answer is the first index where it reaches ≥ 0.95, **+ 1** (indices start at 0).
4. **Inertia on the PCA data:** `Xp = PCA(n_components=n95).fit_transform(X)`, then `KMeans(n_clusters=K).fit(Xp).inertia_`.

**Marked answers:**
- **K = 5.** The 2020 paper also accepted 6; its header has a full-marks tick with both 5 and 6 ticked.
- **6 components.**
- **Inertia:** 3000–4000 (2021, corrected). On 2020, all three given ranges were marked Wrong.

Recipes: [k-means](code-07-clustering-regression.html#r-kmeans-by-hand), [PCA](code-09-classification-pca-detection.html#r-pca-by-hand).

### Linear regression y = ax + b (Python)

*Asked in: 2020 Q24 (grid), 2021 Q24, DTU sample Q6 (`lr_x.txt`, `lr_y.txt`).*

Steps:
1. `x = np.loadtxt("lr_x.txt")` and `y = np.loadtxt("lr_y.txt")`.
2. `m = LinearRegression().fit(x.reshape(-1, 1), y)`. sklearn needs a 2D X.
3. `a = m.coef_[0]` and `b = m.intercept_`. Or `a, b = np.polyfit(x, y, 1)`, which gives the same values.

**Answer: a = 0.55, b = 19.86** (0.5459 and 19.856). In the 2020 grid, a = 0.55 and b = 19.86 are Correct and the other four are Wrong. Recipe: [regression](code-07-clustering-regression.html#r-regression-fit).

### DBSCAN noise points

*Asked in: 2020 Q25 ("needs to assign some points as noise"), 2021 Q25 ("needs to **always** have some points assigned as noise").*

- **2020 → Correct (as marked).** DBSCAN's model includes a noise category.
- **2021 → Wrong.** "Always" is false: if every point is a core point or reachable from one, there is no noise.

Read the wording: "always" makes it Wrong.

## Week 8 · State estimation

### Histogram and Kalman filters (grid)

*Asked in: 2020 Q26 (grid), 2021 Q26.1 and Q26.2.*

| Statement | Answer | Why |
|---|:---:|---|
| Histogram filter concerns **discrete** states | ✅ **Correct** | a grid of cells |
| Kalman filter concerns discrete states | ❌ **Wrong** | continuous |
| Histogram filter concerns **unimodal** distributions | ❌ **Wrong** | any shape, including multimodal |
| Kalman filter concerns **unimodal** distributions | ✅ **Correct** | one Gaussian |
| (2021) Kalman filter concerns multimodal distributions | ❌ **Wrong** | |
| Histogram filter: measurement = Bayes rule, movement = convolution | ✅ **Correct** | |
| (2021) Histogram filter: measurement = convolution, movement = Bayes rule | ❌ **Wrong** | swapped |
| Kalman: variance is higher after **measurement** | ❌ **Wrong** | the update shrinks it |
| Kalman: variance is higher after **movement** (prediction) | ✅ **Correct** | prediction adds uncertainty |

2021 Q26.1 → **discrete states**. 2021 Q26.2 → **variance higher after movement**.

### 1D Kalman update

*Asked in: exam announcement Q4.* x⁻ = 10, P⁻ = 4, z = 14, R = 12.
1. $K = P^-/(P^- + R) = 4/16 = 0.25$.
2. $x = x^- + K(z - x^-) = 10 + 0.25 \cdot 4 = 11$.
3. $P = (1 - K)P^- = 0.75 \cdot 4 = 3$.

**Answer: x = 11, P = 3.** P = 16 is the trap: that's P⁻ + R, an addition like in prediction. An update never increases P. Calculator: [Kalman 1D](calculators.html#c-kalman).

### Kalman prediction, 4D constant velocity

*Asked in: 2020 Q27, 2021 Q27.* State (x, x′, y, y′) = (3, 0.5, 2, 0.33), dt = 1, u = 0, Q = 0,

$$P = \begin{bmatrix}5&1&0&0\\1&2&0&0\\0&0&5&1\\0&0&1&2\end{bmatrix},\quad F = \begin{bmatrix}1&1&0&0\\0&1&0&0\\0&0&1&1\\0&0&0&1\end{bmatrix}$$

1. **State:** $x^- = Fx$: x = 3 + 0.5 = **3.5**, y = 2 + 0.33 = **2.33**. The velocities are unchanged.
2. **Covariance:** $P^- = FPF^\top$, one 2×2 block at a time with $F_b = \begin{bmatrix}1&1\\0&1\end{bmatrix}$:
   - $F_bP_b = \begin{bmatrix}5+1 & 1+2\\ 1 & 2\end{bmatrix} = \begin{bmatrix}6&3\\1&2\end{bmatrix}$
   - $(F_bP_b)F_b^\top = \begin{bmatrix}6+3 & 3\\ 1+2 & 2\end{bmatrix} = \begin{bmatrix}9&3\\3&2\end{bmatrix}$

**Answer: C**, x = (3.5, 0.5, 2.33, 0.33) with blocks [[9, 3], [3, 2]]. Calculator: [Kalman matrix](calculators.html#c-kf).

### Kalman update, 4D constant velocity

*Asked in: 2020 Q28, 2021 Q28.* Predicted x⁻ = (5, 0.5, 7, 0.8), measurement z = (4.8, 7.1), R = [[0.2, 0.2], [0.2, 0.2]], and P⁻ exactly as printed:

$$P^- = \begin{bmatrix}0.2&0&0&0\\0.2&0.1&0&0\\0&0&0.2&0\\0&0&0.2&0.1\end{bmatrix},\quad H = \begin{bmatrix}1&0&0&0\\0&0&1&0\end{bmatrix}$$

1. **Innovation:** $y = z - Hx^- = (4.8 - 5,\ 7.1 - 7) = (-0.2,\ 0.1)$.
2. **S** $= HP^-H^\top + R = \begin{bmatrix}0.2&0\\0&0.2\end{bmatrix} + \begin{bmatrix}0.2&0.2\\0.2&0.2\end{bmatrix} = \begin{bmatrix}0.4&0.2\\0.2&0.4\end{bmatrix}$.
3. $S^{-1} = \frac{1}{0.12}\begin{bmatrix}0.4&-0.2\\-0.2&0.4\end{bmatrix} = \begin{bmatrix}3.333&-1.667\\-1.667&3.333\end{bmatrix}$.
4. $P^-H^\top$ is columns 1 and 3 of $P^-$: rows (0.2, 0), (0.2, 0), (0, 0.2), (0, 0.2).
5. $K = P^-H^\top S^{-1}$ has rows (0.667, −0.333), (0.667, −0.333), (−0.333, 0.667), (−0.333, 0.667).
6. $Ky = (-0.167, -0.167, 0.133, 0.133)$, so $x = x^- + Ky = (4.833, 0.333, 7.133, 0.933)$.

**Answer: A.** Calculator: [Kalman matrix](calculators.html#c-kf). Paste P⁻ and R as printed.

## Week 9 · Classification and PCA

### SVM (Python, dataset)

*Asked in: 2020 Q29 (grid), 2021 Q29.1 and Q29.2. Needs the exam's archive.*

Steps:
1. Read the provided code. The training share is in `train_test_split(..., test_size=0.3)`, which means **70%** is used for training.
2. Run the SVM exactly as instructed (`SVC(...)`, `.fit(X_train, y_train)`, `.score(X_test, y_test)`) and report that accuracy.

**Marked answers:**
- Training proportion **70%** on both papers.
- Accuracy **0.92** on 2020 (full-marks tick), **0.96** on 2021.

The archives differ, so run the code you're given. Recipe: [SVM](code-09-classification-pca-detection.html#r-svm-classify).

### k-NN training vs inference time

*Asked in: 2020 Q30, 2021 Q30.* "k-NN requires approximately similar time for training and testing" → **Wrong**. k-NN is **lazy**: training only stores the data, which is almost instant. Every prediction computes distances to all training points, which is slow. (The 2021 copy's original tick "Correct" is crossed out in red.)

## Week 10 · Visual odometry and SLAM

### Visual odometry (grid)

*Asked in: 2020 Q31 (grid), 2021 Q31.1 and Q31.2.*

| Statement | Answer | Why |
|---|:---:|---|
| 3D-to-3D methods are less accurate than 3D-to-2D | ✅ **Correct** | 3D-3D triangulates in **both** frames (two sources of 3D error); 3D-2D only one; 2D-2D none |
| The axis-angle representation suffers from gimbal lock | ❌ **Wrong** | gimbal lock is an **Euler-angle** problem |
| VO can only be performed frame to frame | ❌ **Wrong** | also keyframes / sliding windows |
| 3D-to-3D uses the image coordinates of the current frame and the 3D position of the previous frame | ❌ **Wrong** | that describes **3D-to-2D** (PnP) |
| 2D-to-2D methods are "accurate up to scale" | ✅ **Correct** | E gives t only up to scale |
| 3D-to-2D methods use the PnP solutions | ✅ **Correct** | |
| 2D-to-2D methods are equivalent to calculating the **essential** matrix | ✅ **Correct** (2020 marking) | calibrated 2D-2D = E |
| (2021) 2D-to-2D methods are equivalent to calculating the **fundamental** matrix | ❌ **Wrong** | essential, not fundamental |

2021 Q31.1 → **3D-3D less accurate than 3D-2D**. 2021 Q31.2 → **2D-2D accurate up to scale**.

### Quaternions vs Euler angles

*Asked in: exam announcement Q5.* **Answer: Quaternions avoid gimbal lock and give smooth interpolation (slerp).**
- "Fewer numbers" is wrong: a quaternion has 4, Euler angles have 3.
- "Euler angles can only rotate about one axis at a time" is wrong: they compose three axis rotations into one rotation.

### Stereo VO final pose (Python, dataset)

*Asked in: 2020 Q32, 2021 Q32. Needs the image sequence.*

Steps (the pipeline printed in the question):
1. Frames k−2 and k−1: match left↔right, then triangulate with `M_left` and `M_rght` (`cv2.triangulatePoints`, then divide by w).
2. For each new frame k: match its features with frame k−1, which gives 3D points (from k−1) paired with 2D points (in k).
3. `ok, rvec, tvec, inl = cv2.solvePnPRansac(pts3d, pts2d, K, None)`, which gives the camera pose relative to k−1.
4. Chain the poses: T_world ← T_world · inv([R | t]), with R from `cv2.Rodrigues(rvec)`.
5. Triangulate the new matches for the next iteration.
6. Report the final position (x, y, z) and orientation as an **axis-angle** vector, i.e. the rvec of the accumulated R.

**Marked answer: D**, position (−7.908, 0.184, 7.727) and rotation (0.040, 1.996, 0.471). That's the corrected marking on 2021; the original tick C is crossed out. Recipes: [PnP](code-10-visual-odometry-slam.html#r-pnp-camera-center), [VO accumulate](code-10-visual-odometry-slam.html#r-vo-accumulate).

### Non-linear least squares for SLAM

*Asked in: 2020 Q33 (grid), 2021 Q33.*

| Statement | Answer | Why |
|---|:---:|---|
| Gauss-Newton suffers from overshooting | ✅ **Correct** | full step from a quadratic model, no damping |
| (2021) Gauss-Newton does **not** suffer from overshooting | ❌ **Wrong** | |
| Gradient descent suffers from slow convergence | ✅ **Correct** | small steps, zig-zag |
| (2021) Levenberg-Marquardt suffers from slow convergence | ❌ **Wrong** | it behaves like Gauss-Newton near the minimum |
| Levenberg-Marquardt is a combination of Gauss-Newton and gradient descent | ✅ **Correct** | $(J^\top J + \lambda I)\Delta = -J^\top f$: small λ → GN, large λ → GD |
| Levenberg-Marquardt suffers from all the above | ❌ **Wrong** | it fixes both |

2021 Q33 → **LM is a combination of Gauss-Newton and gradient descent**.

### SLAM as a graph

*Asked in: 2020 Q34 (grid), 2021 Q34.*

| Statement | Answer | Why |
|---|:---:|---|
| SLAM is concerned solely with the position of a camera | ❌ **Wrong** | localisation **and** mapping |
| SLAM is a graph: nodes = poses / landmarks, edges = observations / odometry | ✅ **Correct** | |
| The goal of SLAM is to satisfy all the constraints in the pose graph | ✅ **Correct** | best fit to all edges (least squares) |
| (2021) The goal is to satisfy **only the pose nodes** | ❌ **Wrong** | constraints are edges, and landmarks count too |

2021 Q34 → **nodes = poses / landmarks, edges = observations / odometry**.

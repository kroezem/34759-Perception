---
title: Calculators
nav_title: "Calculators"
section: Exam tools
order: 1
search_kind: calc
summary: "Type the numbers from the question, get the answer with every intermediate step. 40 calculators, grouped by week. Everything updates as you type and runs offline in this page."
keywords: "calculator calculate compute by hand step by step intermediate convolution correlation filter kernel padding border median erosion dilation opening closing connected components otsu threshold colour hsv gray gaussian kernel harris structure tensor lucas kanade optical flow descriptor hamming ratio test cross check ransac inliers hough accumulator stereo disparity depth sad ssd ncc camera projection intrinsics extrinsics rotation euler quaternion rodrigues essential fundamental epipolar line epipole homography dlt triangulation kabsch icp k-means dbscan mean shift polynomial regression kalman histogram filter particle filter knn confusion matrix precision recall f1 average precision pca sliding window pyramid conv output pose chain odometry pose graph weighted least squares matrix inverse eigenvalues svd null space"
---

::: tip How to use
Every box recomputes as you type and shows the **intermediate values**, not just the answer, so you can check them against your own working and against the options. Matrices and lists: one row per line, or rows separated by `;`. Python `[[1, 2], [3, 4]]`, `np.array(...)` and lists of tuples `[(1, 2), (3, 4)]` can be **pasted directly** from the question. Any number can be an expression: `1/9`, `sqrt(2)/2`, `cos(30*deg)`, `pi/4`, `2^3`. Row/column numbers start at **0** unless a box says otherwise. Nothing is sent anywhere.
:::

::: why When to use a calculator and when to use Python
**Calculator:** the question gives a handful of numbers (a 5×5 patch, three matches, a K matrix, some points). **Python recipe:** the question gives an image file or asks you to run OpenCV on a whole image. The calculators reproduce OpenCV's conventions (border modes, rounding, scaling) and say so where it matters.
:::

| Question gives you… | Calculator |
|---|---|
| a small image + a kernel / "apply a 3×3 mean / Sobel / median" | [Filter a small image](#filter-small-image-calc) |
| a binary grid, "after opening", "how many objects" | [Morphology + components](#morphology-components-calc) |
| a histogram / pixel values, "Otsu" | [Otsu threshold](#otsu-calc) |
| a patch, Ix/Iy, or M; "Harris response", "corner or edge" | [Harris](#harris-calc) |
| two small frames / Ix, Iy, It; "flow vector" | [Lucas–Kanade](#lucas-kanade-calc) |
| descriptor vectors / bit strings; "which matches survive" | [Descriptor matching](#descriptor-matching-calc) |
| points + threshold; "inliers of the line through…" | [RANSAC line](#ransac-line-calc) |
| f, B, x_L, x_R; "3D point", "depth error" | [Rectified stereo](#stereo-3d-calc) |
| two image rows; "disparity by SAD" | [Scanline search](#scanline-disparity-calc) |
| K, R, t, a 3D point; "which pixel" | [Camera projection](#camera-projection-calc) |
| Euler angles / quaternion / R | [Rotations](#rotation-calc) |
| K, R, t or F and a point; "epipolar line", "epipole" | [Epipolar geometry](#epipolar-calc) |
| H, or 4 point pairs | [Homography](#homography-calc) |
| two P matrices + a match | [Triangulation](#triangulation-calc) |
| two point sets; "R and t", "after one ICP iteration" | [Kabsch / ICP](#kabsch-icp-calc) |
| points + initial centroids / ε, minPts | [k-means](#kmeans-calc), [DBSCAN](#dbscan-calc) |
| F, H, Q, R, measurements | [Matrix Kalman](#kalman-matrix-calc) |
| a map of colours + sense/move steps | [Histogram filter](#histogram-filter-map-calc) |
| training points with labels + a query | [k-NN](#knn-calc) |
| TP/FP/FN, label lists, detections with scores | [Metrics](#metrics-calc), [Average precision](#average-precision-calc) |
| relative motions / odometry + loop closure | [Pose chain](#pose-chain-calc), [Pose graph](#pose-graph-calc) |
| any matrix: inverse, eigen, SVD, null space | [Matrix workbench](#matrix-workbench-calc) |

<div class="calc-grid">

<div class="calc-group">Week 1 · Image processing</div>

<section class="calc calc-wide" id="c-conv"><h2 id="filter-small-image-calc">Filter a small image: correlation, convolution, median, erode / dilate</h2>
<p class="calc-theory"><a href="01-image-processing.html#linear-filtering">Theory</a> · <a href="01-image-processing.html#cross-correlation-vs-convolution">correlation vs convolution</a> · <a href="01-image-processing.html#non-linear-filters">median / min / max</a></p>
<p class="calc-use">Use for: "apply this 3×3 kernel to the image", "value at pixel (r, c) after filtering", "mean / Gaussian / Sobel / Laplacian / sharpening filter on a small array", "median filter", "grey erosion / dilation", "zero padding vs reflect", "cv2.filter2D output", "convolution flips the kernel".</p>
<div class="kf-top">
<label>Preset kernel (fills kernel, scale, operation)<select data-k="preset">
<option value="">— keep my values —</option>
<option value="box3">3×3 mean (box) filter</option><option value="gauss3">3×3 Gaussian [1 2 1]ᵀ[1 2 1]/16</option>
<option value="sobelx">Sobel x (d/dx)</option><option value="sobely">Sobel y (d/dy)</option>
<option value="prewittx">Prewitt x</option><option value="lap4">Laplacian (4-neighbour)</option><option value="lap8">Laplacian (8-neighbour)</option>
<option value="sharpen">Sharpen [0 −1 0; −1 5 −1; 0 −1 0]</option>
<option value="median3">3×3 median</option><option value="erode3">3×3 erosion (min)</option><option value="dilate3">3×3 dilation (max)</option>
</select></label>
<label>Operation<select data-k="op">
<option value="corr">correlation (cv2.filter2D, Sobel, blur: NO flip)</option>
<option value="conv">convolution (flip kernel 180°: scipy convolve, textbook)</option>
<option value="median">median of the window</option>
<option value="min">min under kernel ≠ 0 (erosion)</option>
<option value="max">max under kernel ≠ 0 (dilation)</option>
</select></label>
<label>Border<select data-k="border">
<option value="reflect101">reflect101: dcb|abcd|cba (OpenCV default)</option>
<option value="zero">zero padding (constant 0)</option>
<option value="replicate">replicate: aaa|abcd|ddd (medianBlur)</option>
<option value="reflect">reflect: cba|abcd|dcb (scipy default)</option>
<option value="ignore">ignore outside pixels (OpenCV erode/dilate)</option>
<option value="valid">valid only: no padding, output shrinks</option>
</select></label>
<label>Output type<select data-k="u8"><option value="float">float (exact)</option><option value="u8">uint8: round half to even, clip 0..255 (OpenCV on uint8)</option></select></label>
<label>Explain pixel "row col"<input data-k="pix" value="2 2"></label>
<label>Multiply kernel by (scale)<input data-k="scale" value="1/9"></label>
</div>
<div class="kf-grid">
<label>Image (one row per line)<textarea data-k="img" rows="6">10 10 10 80 80
10 10 10 80 80
10 10 10 80 80
10 10 80 80 80
10 80 80 80 80</textarea></label>
<label>Kernel (odd size)<textarea data-k="K" rows="4">1 1 1
1 1 1
1 1 1</textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-gauss"><h2 id="gaussian-kernel-calc">Gaussian kernel weights</h2>
<p class="calc-theory"><a href="01-image-processing.html#linear-filtering">Theory</a> · <span class="math-inline">g(x) \propto e^{-x^2/2\sigma^2}</span>, normalised to sum 1</p>
<p class="calc-use">Use for: "GaussianBlur(img, (5, 5), 0)", "what σ does OpenCV use when sigma = 0", "weights of a 3×3 / 5×5 Gaussian kernel", "getGaussianKernel".</p>
<label>ksize (odd)<input data-k="k" value="5"></label>
<label>σ (0 or blank = OpenCV automatic)<input data-k="s" value="0"></label>
<output></output></section>

<section class="calc calc-wide" id="c-morph"><h2 id="morphology-components-calc">Binary morphology + connected components</h2>
<p class="calc-theory"><a href="01-image-processing.html#morphology">Theory</a> · <a href="01-image-processing.html#connected-components-analysis">components</a> · erosion = all under the element are 1; dilation = any is 1</p>
<p class="calc-use">Use for: "binary image after erosion / dilation / opening / closing", "how many connected components (4 vs 8 connectivity)", "area and centroid of each blob", "number of objects after opening with a 3×3 cross", "morphological gradient, top hat".</p>
<div class="kf-top">
<label>Operation<select data-k="op"><option value="none">none (just count components)</option><option value="erode">erode</option><option value="dilate">dilate</option><option value="open" selected>open (erode → dilate)</option><option value="close">close (dilate → erode)</option><option value="gradient">gradient (dilate − erode)</option><option value="tophat">top hat (A − open)</option><option value="blackhat">black hat (close − A)</option></select></label>
<label>Structuring element<select data-k="se"><option value="sq3">3×3 square (cv2.MORPH_RECT)</option><option value="cross3">3×3 cross (MORPH_CROSS)</option><option value="sq5">5×5 square</option><option value="h3">1×3 horizontal</option><option value="v3">3×1 vertical</option><option value="custom">custom (box below)</option></select></label>
<label>Iterations<input data-k="it" value="1"></label>
<label>Border<select data-k="border"><option value="opencv">OpenCV: outside ignored</option><option value="zero">textbook: outside = 0</option></select></label>
<label>Connectivity for labels<select data-k="conn"><option value="8">8-connectivity (OpenCV default)</option><option value="4">4-connectivity</option></select></label>
</div>
<div class="kf-grid">
<label>Binary image: 0/1, or . and #, or 0/255<textarea data-k="img" rows="8">00000000
01100110
01100110
00000000
00011100
01011100
00011100
00000001</textarea></label>
<label>Custom element (if chosen)<textarea data-k="custom" rows="3">010
111
010</textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-otsu"><h2 id="otsu-calc">Otsu threshold, step by step</h2>
<p class="calc-theory"><a href="01-image-processing.html#non-linear-filters">Theory</a> · maximise <span class="math-inline">\sigma_B^2 = w_0 w_1 (\mu_0 - \mu_1)^2</span></p>
<p class="calc-use">Use for: "Otsu's threshold for this histogram / these pixel values", "between-class variance", "how many pixels are foreground after Otsu", "within-class variance".</p>
<label>Input<select data-k="mode"><option value="values">pixel values (any shape)</option><option value="hist">histogram counts</option></select></label>
<label>Values or counts<textarea data-k="data" rows="4">2 3 3 2 8
3 2 9 8 9
2 8 9 9 8</textarea></label>
<label>Grey levels for the counts (blank = 0, 1, 2, …)<input data-k="levels" value=""></label>
<output></output></section>

<section class="calc" id="c-color"><h2 id="colour-conversion-calc">Colour conversion: gray, HSV, YCrCb, Lab</h2>
<p class="calc-theory"><a href="01-image-processing.html#colour">Theory</a> · gray = 0.299R + 0.587G + 0.114B</p>
<p class="calc-use">Use for: "convert this pixel to grayscale / HSV", "OpenCV hue value of red / green", "cvtColor BGR2HSV result", "which colour space separates intensity".</p>
<label>Order of the numbers<select data-k="order"><option value="rgb">R G B</option><option value="bgr">B G R (as cv2.imread gives)</option></select></label>
<label>Colours, one per line<textarea data-k="c" rows="3">255 0 0
30 120 200
128 128 128</textarea></label>
<output></output></section>

<section class="calc" id="c-depth"><h2 id="depth-from-disparity-calc">Depth from disparity</h2>
<p class="calc-theory"><a href="04-stereo-vision.html#depth-from-disparity">Theory</a> · <span class="math-inline">Z = fB/d</span>, <span class="math-inline">d = x_L - x_R</span></p>
<p class="calc-use">Use for: "depth of the point given f, B and the disparity", "Z = fB/d", "what happens to depth if the disparity is 1 px off".</p>
<label>f (pixels)<input data-k="f" value="720"></label>
<label>B (metres)<input data-k="B" value="0.12"></label>
<label>x_L (px)<input data-k="xl" value="412"></label>
<label>x_R (px)<input data-k="xr" value="394"></label>
<label>or disparity d directly (overrides)<input data-k="d" value=""></label>
<output></output></section>

<div class="calc-group">Week 2 · Edges, features, flow, robust fitting</div>

<section class="calc calc-wide" id="c-harris"><h2 id="harris-calc">Harris / structure tensor: corner, edge or flat?</h2>
<p class="calc-theory"><a href="02-edges-features-flow.html#harris-corners">Theory</a> · <span class="math-inline">M = \sum \begin{bmatrix} I_x^2 & I_xI_y \\ I_xI_y & I_y^2\end{bmatrix}</span>, <span class="math-inline">R = \det M - k\,(\mathrm{tr}\,M)^2</span></p>
<p class="calc-use">Use for: "compute the Harris response for this patch", "structure tensor / second-moment matrix", "eigenvalues of M", "is the centre a corner, an edge or flat", "Shi-Tomasi score", "given Ix and Iy compute R".</p>
<div class="kf-top">
<label>Input<select data-k="mode"><option value="patch">image patch (gradients computed)</option><option value="grads">Ix and Iy given</option><option value="M">M given directly</option></select></label>
<label>Derivative kernel<select data-k="deriv"><option value="sobel">Sobel 3×3 (cv2.Sobel / cornerHarris)</option><option value="central">central difference [−1 0 1]</option><option value="central2">central difference [−1 0 1]/2 (np.gradient)</option><option value="prewitt">Prewitt</option></select></label>
<label>Border for the gradients<select data-k="border"><option value="valid">interior pixels only</option><option value="reflect101">reflect101 (OpenCV, full patch)</option></select></label>
<label>k<input data-k="k" value="0.04"></label>
<label>Corner if R &gt;<input data-k="thr" value="0"></label>
<label>blockSize (for the OpenCV scale note)<input data-k="bs" value="3"></label>
<label>Image type (OpenCV scale note)<select data-k="u8"><option value="u8">uint8</option><option value="f">float32</option></select></label>
</div>
<div class="kf-grid">
<label>Patch<textarea data-k="img" rows="5">10 10 10 10 10
10 10 10 10 10
10 10 50 50 50
10 10 50 50 50
10 10 50 50 50</textarea></label>
<label>Ix (if given)<textarea data-k="Ix" rows="3">0 40 0
0 40 0
0 40 0</textarea></label>
<label>Iy (if given)<textarea data-k="Iy" rows="3">0 0 0
0 0 0
0 0 0</textarea></label>
<label>M (if given)<textarea data-k="M" rows="2">400 0
0 380</textarea></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-lk"><h2 id="lucas-kanade-calc">Lucas–Kanade optical flow by hand</h2>
<p class="calc-theory"><a href="02-edges-features-flow.html#optical-flow-slides-38-39">Theory</a> · <span class="math-inline">I_x u + I_y v + I_t = 0</span>, <span class="math-inline">[u,v]^\top = (A^\top A)^{-1}A^\top b</span></p>
<p class="calc-use">Use for: "estimate the flow (u, v) in this window", "brightness constancy", "AᵀA matrix", "aperture problem: is the flow determined", "given Ix, Iy, It".</p>
<div class="kf-top">
<label>Input<select data-k="mode"><option value="frames">two small frames</option><option value="derivs">Ix, Iy, It lists</option></select></label>
<label>Spatial derivative<select data-k="deriv"><option value="central2">central (I(x+1) − I(x−1))/2</option><option value="central">central, not halved</option><option value="sobel">Sobel</option></select></label>
<label>Ix, Iy from<select data-k="avg"><option value="first">frame 1</option><option value="avg">average of both frames</option></select></label>
</div>
<div class="kf-grid">
<label>Frame 1<textarea data-k="I1" rows="5">10 20 30 40 50
12 22 32 42 52
14 24 34 44 54
16 26 36 46 56
18 28 38 48 58</textarea></label>
<label>Frame 2<textarea data-k="I2" rows="5">0 10 20 30 40
2 12 22 32 42
4 14 24 34 44
6 16 26 36 46
8 18 28 38 48</textarea></label>
<label>Ix (list)<input data-k="Ix" value="1 2 0 1"></label>
<label>Iy (list)<input data-k="Iy" value="0 1 2 1"></label>
<label>It (list)<input data-k="It" value="-2 -3 -2 -2"></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-desc"><h2 id="descriptor-matching-calc">Descriptor matching: distances, ratio test, cross-check</h2>
<p class="calc-theory"><a href="02-edges-features-flow.html#matching-and-rejecting-bad-matches">Theory</a> · keep if <span class="math-inline">d_1 &lt; r\, d_2</span>; cross-check keeps mutual nearest neighbours</p>
<p class="calc-use">Use for: "which descriptors match", "Hamming distance between binary descriptors (ORB, BRIEF)", "L2 distance (SIFT)", "how many matches survive Lowe's ratio test", "BFMatcher crossCheck=True".</p>
<div class="kf-top">
<label>Distance<select data-k="metric"><option value="l2">L2 / Euclidean (SIFT, NORM_L2)</option><option value="hamming">Hamming (ORB, BRIEF: bits or bytes)</option><option value="l1">L1</option><option value="l2sq">squared L2</option></select></label>
<label>Ratio threshold<input data-k="t" value="0.75"></label>
</div>
<div class="kf-grid">
<label>Image 1 descriptors (optional "name:" prefix)<textarea data-k="A" rows="4">a1: 1 0 3 2
a2: 5 5 1 0
a3: 0 4 4 4</textarea></label>
<label>Image 2 descriptors<textarea data-k="B" rows="4">b1: 5 4 1 1
b2: 1 1 3 2
b3: 0 4 3 4
b4: 1 0 4 3</textarea></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-rfit"><h2 id="ransac-line-calc">RANSAC line: inliers for every pair of points, refit</h2>
<p class="calc-theory"><a href="03-robust-fitting.html#ransac">Theory</a> · inlier if distance ≤ t</p>
<p class="calc-use">Use for: "the line through points i and j: how many inliers", "best RANSAC model", "which points are outliers", "inlier threshold", "refit with least squares on the inliers".</p>
<div class="kf-top">
<label>Distance<select data-k="dist"><option value="perp">perpendicular (standard)</option><option value="vertical">vertical |y − ŷ|</option></select></label>
<label>Threshold t<input data-k="t" value="0.5"></label>
<label>Pairs to test "i j" per line, 1-based (blank = all pairs)<textarea data-k="pairs" rows="2"></textarea></label>
</div>
<label>Points "x y"<textarea data-k="P" rows="5">0 0.1
1 1.0
2 2.1
3 2.9
4 4.2
1 3.5
3 0.5</textarea></label>
<output></output></section>

<section class="calc" id="c-ratio"><h2 id="ratio-test-calc">Ratio test</h2>
<p class="calc-theory"><a href="02-edges-features-flow.html#matching-and-rejecting-bad-matches">Theory</a> · keep if best / second-best &lt; threshold</p>
<p class="calc-use">Use for: "ratio test with threshold 0.75 on these distance pairs".</p>
<label>pairs "best second", one per line<textarea data-k="M" rows="4">2 8
5 8
6 8
4 5</textarea></label>
<label>threshold<input data-k="t" value="0.75"></label>
<output></output></section>

<section class="calc" id="c-houghv"><h2 id="hough-voting-calc">Hough voting for many points</h2>
<p class="calc-theory"><a href="03-robust-fitting.html#hough-transform">Theory</a> · each point votes for <span class="math-inline">\rho = x\cos\theta + y\sin\theta</span> at every θ</p>
<p class="calc-use">Use for: "fill the Hough accumulator", "which (ρ, θ) bin gets the most votes", "how many points vote for the line", "θ step of 45°".</p>
<label>Points "x y"<textarea data-k="P" rows="4">1 1
2 2
3 3
3 1</textarea></label>
<label>θ step (°)<input data-k="dth" value="45"></label>
<label>ρ resolution<input data-k="drho" value="1"></label>
<output></output></section>

<section class="calc" id="c-hough"><h2 id="hough-calc">Hough line through points</h2>
<p class="calc-theory"><a href="03-robust-fitting.html#hough-transform">Theory</a> · <span class="math-inline">\rho = x\cos\theta + y\sin\theta</span>, <span class="math-inline">\theta \in [0°, 180°)</span></p>
<p class="calc-use">Use for: "ρ and θ of the line through two points", "ρ for a point at several θ".</p>
<label>point 1 "x y"<input data-k="a" value="1 3"></label>
<label>point 2 "x y" (blank: list ρ for some θ)<input data-k="b" value="5 1"></label>
<output></output></section>
<section class="calc" id="c-ransac"><h2 id="ransac-iterations-calc">RANSAC iterations</h2>
<p class="calc-theory"><a href="03-robust-fitting.html#ransac">Theory</a> · <span class="math-inline">N = \dfrac{\log(1-p)}{\log(1-w^s)}</span></p>
<p class="calc-use">Use for: "how many RANSAC iterations for 99% confidence", "inlier ratio, sample size".</p>
<label>p (success probability)<input data-k="p" value="0.99"></label>
<label>w (inlier fraction)<input data-k="w" value="0.5"></label>
<label>s (sample size: line 2, homography 4, F 8, 3D rigid 3)<input data-k="s" value="2"></label>
<output></output></section>

<div class="calc-group">Week 3 · Stereo</div>

<section class="calc calc-wide" id="c-stereo"><h2 id="stereo-3d-calc">Rectified stereo: 3D points, depth error, depth range</h2>
<p class="calc-theory"><a href="04-stereo-vision.html#depth-from-disparity">Theory</a> · <span class="math-inline">Z = fB/d</span>, <span class="math-inline">X = (x_L - c_x)Z/f</span>, <span class="math-inline">\Delta Z \approx Z^2\Delta d/(fB)</span></p>
<p class="calc-use">Use for: "3D coordinates of the point", "depth uncertainty for a 1-pixel disparity error", "closest measurable depth with numDisparities = 64", "what disparity does an object at 5 m have".</p>
<div class="kf-top">
<label>f (px)<input data-k="f" value="700"></label><label>B (m)<input data-k="B" value="0.12"></label>
<label>c_x<input data-k="cx" value="320"></label><label>c_y<input data-k="cy" value="240"></label>
<label>Δd (px) for the error<input data-k="dd" value="1"></label>
<label>numDisparities (blank = skip)<input data-k="nd" value="64"></label><label>minDisparity<input data-k="md" value="0"></label>
<label>Depths to convert to disparity<input data-k="z" value="2 5 10"></label>
</div>
<label>Matches "x_L y x_R" (or "x_L x_R")<textarea data-k="m" rows="3">400 260 358
350 200 340</textarea></label>
<output></output></section>

<section class="calc calc-wide" id="c-scan"><h2 id="scanline-disparity-calc">Scanline disparity search: SAD, SSD, NCC for every d</h2>
<p class="calc-theory"><a href="04-stereo-vision.html#local-window-methods">Theory</a> · compare the left window with right windows at x − d</p>
<p class="calc-use">Use for: "find the disparity of pixel x using a 3×3 / 1×3 window and SAD", "cost for each disparity", "winner takes all", "which d minimises SSD", "NCC best match".</p>
<div class="kf-top">
<label>Cost to pick the winner<select data-k="cost"><option value="sad">SAD</option><option value="ssd">SSD</option><option value="ncc">ZNCC (zero-mean NCC)</option><option value="nccraw">NCC without mean</option></select></label>
<label>Column numbering<select data-k="base"><option value="0">0-based (Python)</option><option value="1">1-based</option></select></label>
<label>Pixel column x (left image)<input data-k="x" value="6"></label>
<label>Pixel row y (multi-row images)<input data-k="y" value=""></label>
<label>Half window w (1 → 3 wide)<input data-k="w" value="1"></label>
<label>d from<input data-k="dmin" value="0"></label><label>d to<input data-k="dmax" value="5"></label>
<label>Search direction<select data-k="dir"><option value="L">left is reference: x_R = x_L − d</option><option value="R">right is reference: x_L = x_R + d</option></select></label>
<label>"f B" for depth (optional)<input data-k="fB" value=""></label>
</div>
<div class="kf-grid">
<label>Left row(s)<textarea data-k="L" rows="3">10 10 10 10 10 10 50 90 50 10 10 10</textarea></label>
<label>Right row(s)<textarea data-k="R" rows="3">10 10 10 50 90 50 10 10 10 10 10 10</textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-patch"><h2 id="patch-matching-calc">Patch matching: SAD, SSD, NCC</h2>
<p class="calc-theory"><a href="04-stereo-vision.html#local-window-methods">Theory</a> · one candidate per line: <code>x: values</code></p>
<p class="calc-use">Use for: "which candidate patch matches best by SAD / SSD / NCC", "disparity of the best match".</p>
<label>left patch values<input data-k="L" value="8 10 15"></label>
<label>left patch centre x<input data-k="xl" value="56"></label>
<label>right candidates (x: values; one per line)<textarea data-k="R" rows="3">47: 9 12 14
50: 8 11 15
53: 9 10 13</textarea></label>
<label>f (px), B (m) for depth (optional)<input data-k="fB" value="360 0.15"></label>
<output></output></section>

<div class="calc-group">Week 4 · Camera, calibration, epipolar geometry</div>

<section class="calc calc-wide" id="c-cam"><h2 id="camera-projection-calc">Camera projection: K, R, t → pixels (with distortion, back-projection)</h2>
<p class="calc-theory"><a href="05-camera-calibration-epipolar.html#the-full-chain-with-symbols">Theory</a> · <span class="math-inline">\tilde{x} = K[R\,|\,t]\tilde{X}</span>, <span class="math-inline">C = -R^\top t</span></p>
<p class="calc-use">Use for: "project the world point into the image", "pixel coordinates of X", "camera centre", "projection matrix P = K[R|t]", "reprojection error", "is the point in front of the camera", "apply radial distortion k1", "back-project pixel with known depth".</p>
<div class="kf-top">
<label>Rotation given as<select data-k="rmode"><option value="identity">identity (R = I)</option><option value="matrix">3×3 matrix</option><option value="zyx">Euler α β γ°, R = Rz·Ry·Rx</option><option value="xyz">Euler α β γ°, R = Rx·Ry·Rz</option><option value="rvec">Rodrigues vector (rad)</option></select></label>
<label>Angles / rotation vector<input data-k="ang" value="0 30 0"></label>
<label>Translation given as<select data-k="tmode"><option value="t">t (X_cam = R·X_world + t)</option><option value="C">C = camera centre in world</option></select></label>
<label>t or C<input data-k="t" value="0 0 2"></label>
<label>Distortion k1 k2 p1 p2 k3 (blank = none)<input data-k="dist" value=""></label>
</div>
<div class="kf-grid">
<label>K<textarea data-k="K" rows="3">800 0 320
0 800 240
0 0 1</textarea></label>
<label>R (if matrix)<textarea data-k="R" rows="3">1 0 0
0 1 0
0 0 1</textarea></label>
<label>World points "X Y Z"<textarea data-k="X" rows="3">0 0 0
0.5 0.2 1</textarea></label>
<label>Observed pixels "u v" (optional, same order)<textarea data-k="obs" rows="3"></textarea></label>
<label>Back-project "u v Z_cam" (optional)<textarea data-k="bp" rows="2">400 300 2</textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-proj"><h2 id="pinhole-projection-calc">Pinhole projection</h2>
<p class="calc-theory"><a href="05-camera-calibration-epipolar.html#camera-projection">Theory</a> · <span class="math-inline">u = f_x X/Z + c_x</span>, <span class="math-inline">v = f_y Y/Z + c_y</span> (point already in camera coordinates)</p>
<p class="calc-use">Use for: "pixel coordinates of a point already in the camera frame", "u = f X/Z + c_x".</p>
<label>f_x<input data-k="fx" value="800"></label><label>f_y<input data-k="fy" value="800"></label>
<label>c_x<input data-k="cx" value="320"></label><label>c_y<input data-k="cy" value="240"></label>
<label>X Y Z (camera frame)<input data-k="P" value="0.766 0 2.898"></label>
<output></output></section>

<section class="calc" id="c-rot"><h2 id="rotation-calc">Rotations: matrix, Euler, axis-angle, Rodrigues, quaternion</h2>
<p class="calc-theory"><a href="10-visual-odometry-slam.html#orientation-attitude-representations">Theory</a> · <span class="math-inline">\theta = \arccos\frac{\mathrm{tr}R - 1}{2}</span></p>
<p class="calc-use">Use for: "rotation matrix for 30° about z", "convert the quaternion to a rotation matrix", "rotation angle of R", "is this a valid rotation", "Euler angles of R", "cv2.Rodrigues", "scipy Rotation from_euler xyz vs XYZ".</p>
<label>Input<select data-k="mode"><option value="zyx">Euler α β γ (°), R = Rz(γ)Ry(β)Rx(α)</option><option value="xyz">Euler α β γ (°), R = Rx(α)Ry(β)Rz(γ)</option><option value="axis">axis + angle: ax ay az angle°</option><option value="rvec">rotation vector (rad)</option><option value="quat">quaternion w x y z</option><option value="matrix">3×3 matrix (box below)</option><option value="2d">2D angle θ°</option></select></label>
<label>Numbers<input data-k="vals" value="0 0 90"></label>
<label>Matrix (if chosen)<textarea data-k="R" rows="3">0 -1 0
1 0 0
0 0 1</textarea></label>
<label>Rotate this vector (optional)<input data-k="p" value="1 0 0"></label>
<output></output></section>

<section class="calc calc-wide" id="c-epi"><h2 id="epipolar-calc">Epipolar geometry: E, F, epipolar lines, epipoles, x₂ᵀFx₁</h2>
<p class="calc-theory"><a href="05-camera-calibration-epipolar.html#essential-vs-fundamental-matrix-e-vs-f-in-plain-words">Theory</a> · <span class="math-inline">E = [t]_\times R</span>, <span class="math-inline">F = K_2^{-\top} E K_1^{-1}</span>, <span class="math-inline">l_2 = F x_1</span></p>
<p class="calc-use">Use for: "compute the essential / fundamental matrix from K, R, t", "the epipolar line of x in the other image", "where is the epipole", "does x₂ satisfy the epipolar constraint", "distance of the point to its epipolar line", "rank of F".</p>
<div class="kf-top">
<label>Start from<select data-k="mode"><option value="Rt">K, R, t</option><option value="E">E (+ K)</option><option value="F">F (K optional → E)</option></select></label>
<label>t (camera 2: X₂ = R·X₁ + t)<input data-k="t" value="1 0 0"></label>
<label>Image width (for line endpoints)<input data-k="W" value="640"></label>
</div>
<div class="kf-grid">
<label>K₁<textarea data-k="K1" rows="3">500 0 320
0 500 240
0 0 1</textarea></label>
<label>K₂ (blank = K₁)<textarea data-k="K2" rows="3"></textarea></label>
<label>R<textarea data-k="R" rows="3">1 0 0
0 1 0
0 0 1</textarea></label>
<label>E (if given)<textarea data-k="E" rows="3"></textarea></label>
<label>F (if given)<textarea data-k="F" rows="3"></textarea></label>
<label>Points x₁ in image 1 "u v"<textarea data-k="x1" rows="2">400 300</textarea></label>
<label>Matching x₂ in image 2 (optional)<textarea data-k="x2" rows="2">250 300</textarea></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-homog"><h2 id="homography-calc">Homography: apply H, or estimate it from 4+ pairs (DLT)</h2>
<p class="calc-theory"><a href="05-camera-calibration-epipolar.html#calibration-with-a-planar-pattern-homographies-zhang-s-method">Theory</a> · <span class="math-inline">\tilde{x}' = H\tilde{x}</span>, divide by the third coordinate</p>
<p class="calc-use">Use for: "where does the point map under H", "compute the homography from these four correspondences", "cv2.findHomography result", "inverse mapping", "perspective transform of a corner".</p>
<div class="kf-top">
<label>Mode<select data-k="mode"><option value="apply">apply a given H</option><option value="estimate">estimate H from correspondences</option></select></label>
<label>Hartley normalisation (estimate)<select data-k="norm"><option value="yes">yes</option><option value="no">no</option></select></label>
</div>
<div class="kf-grid">
<label>H (if given)<textarea data-k="H" rows="3">1 0.2 10
0 1.1 5
0 0.001 1</textarea></label>
<label>Correspondences "x y x' y'"<textarea data-k="corr" rows="4">0 0 10 20
100 0 120 25
100 100 115 130
0 100 5 120</textarea></label>
<label>Points to map "x y"<textarea data-k="pts" rows="2">50 50</textarea></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-triang"><h2 id="triangulation-calc">Two-view triangulation (DLT)</h2>
<p class="calc-theory"><a href="05-camera-calibration-epipolar.html#the-full-chain-with-symbols">Theory</a> · four equations <span class="math-inline">u\,p_3^\top X - p_1^\top X = 0</span>, …; X = null vector</p>
<p class="calc-use">Use for: "triangulate the 3D point from two views", "cv2.triangulatePoints", "given P1, P2 and the matched pixels", "depth of the point in both cameras".</p>
<div class="kf-grid">
<label>P₁ (3×4)<textarea data-k="P1" rows="3">700 0 320 0
0 700 240 0
0 0 1 0</textarea></label>
<label>P₂ (3×4)<textarea data-k="P2" rows="3">700 0 320 -84
0 700 240 0
0 0 1 0</textarea></label>
<label>Matches "u₁ v₁ u₂ v₂"<textarea data-k="m" rows="3">400 260 358 260</textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-homline"><h2 id="homogeneous-lines-calc">Lines and points in homogeneous coordinates</h2>
<p class="calc-theory"><a href="05-camera-calibration-epipolar.html#epipolar-geometry-the-general-case-epipolar-deck">Theory</a> · line through 2 points = <span class="math-inline">x_1 \times x_2</span>, intersection = <span class="math-inline">l_1 \times l_2</span></p>
<p class="calc-use">Use for: "line through two points", "intersection of two lines", "distance from a point to a line", "is the point on the line", "convert to Hough ρ, θ".</p>
<label>Points "x y" (1 and 2 define a line; 3 = test point)<textarea data-k="P" rows="3">0 1
4 3
2 5</textarea></label>
<label>Lines "a b c" (ax + by + c = 0)<textarea data-k="L" rows="2">1 -1 0
1 1 -4</textarea></label>
<output></output></section>

<div class="calc-group">Week 5 · Point-cloud registration</div>

<section class="calc calc-wide" id="c-kabsch"><h2 id="kabsch-icp-calc">Kabsch (SVD) alignment and ICP iterations</h2>
<p class="calc-theory"><a href="06-point-cloud-registration.html#kabsch-algorithm-procrustes-analysis">Theory</a> · <a href="06-point-cloud-registration.html#icp-iterative-closest-point">ICP</a> · <span class="math-inline">H = \sum (p-\bar p)(q-\bar q)^\top = U\Sigma V^\top</span>, <span class="math-inline">R = VU^\top</span>, <span class="math-inline">t = \bar q - R\bar p</span></p>
<p class="calc-use">Use for: "find R and t aligning the source to the target", "rigid transform from correspondences", "result after one ICP iteration", "nearest-neighbour correspondences", "RMSE / fitness / inlier RMSE", "reflection case det = −1".</p>
<div class="kf-top">
<label>Correspondences<select data-k="mode"><option value="known">known: row i ↔ row i (Kabsch)</option><option value="icp">unknown: ICP with nearest neighbours</option></select></label>
<label>ICP iterations (max)<input data-k="it" value="10"></label>
<label>Max correspondence distance (fitness / ICP; blank = ∞)<input data-k="maxd" value=""></label>
</div>
<div class="kf-grid">
<label>Source P (2D or 3D)<textarea data-k="P" rows="4">0 0
1 0
0 2</textarea></label>
<label>Target Q<textarea data-k="Q" rows="4">1 1
1 2
-1 1</textarea></label>
</div>
<output></output></section>

<div class="calc-group">Week 6 · Clustering and regression</div>

<section class="calc calc-wide" id="c-kmeans"><h2 id="kmeans-calc">k-means, iteration by iteration</h2>
<p class="calc-theory"><a href="07-clustering-regression.html#k-means-slides-20-26">Theory</a> · assign to the nearest centroid, move each centroid to the mean</p>
<p class="calc-use">Use for: "run k-means from these initial centroids", "cluster assignment after the first iteration", "new centroid positions", "inertia / SSE", "silhouette score", "when does k-means converge".</p>
<div class="kf-top">
<label>k (used when no initial centroids)<input data-k="k" value="2"></label>
<label>Max iterations<input data-k="it" value="20"></label>
</div>
<div class="kf-grid">
<label>Points<textarea data-k="P" rows="6">1 1
1.5 2
3 4
5 7
3.5 5
4.5 5
3.5 4.5</textarea></label>
<label>Initial centroids (blank = first k points)<textarea data-k="C" rows="3">1 1
5 7</textarea></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-dbscan"><h2 id="dbscan-calc">DBSCAN: core, border, noise</h2>
<p class="calc-theory"><a href="07-clustering-regression.html#dbscan-slides-43-50">Theory</a> · core point: ≥ minPts neighbours within ε</p>
<p class="calc-use">Use for: "which points are core / border / noise", "how many clusters does DBSCAN find with eps and min_samples", "neighbourhood counts".</p>
<div class="kf-top">
<label>ε<input data-k="eps" value="1.5"></label>
<label>minPts / min_samples<input data-k="mp" value="3"></label>
<label>Does a point count itself?<select data-k="self"><option value="yes">yes (sklearn min_samples)</option><option value="no">no (only the others)</option></select></label>
<label>Distance<select data-k="metric"><option value="l2">Euclidean</option><option value="l1">Manhattan</option></select></label>
</div>
<label>Points<textarea data-k="P" rows="6">0 0
1 0
0 1
1 1
5 5
6 5
5 6
2.4 1
9 0</textarea></label>
<output></output></section>

<section class="calc" id="c-meanshift"><h2 id="mean-shift-calc">Mean shift</h2>
<p class="calc-theory"><a href="07-clustering-regression.html#mean-shift-slides-27-42">Theory</a> · move to the mean of the points within the bandwidth</p>
<p class="calc-use">Use for: "where does mean shift starting at x converge", "number of modes / clusters for bandwidth h", "one mean-shift step".</p>
<label>Points<textarea data-k="P" rows="4">1 1
2 1
1 2
6 6
7 6</textarea></label>
<label>Start points (blank = every point)<textarea data-k="S" rows="2">2 2</textarea></label>
<label>Bandwidth h<input data-k="h" value="2"></label>
<label>Kernel<select data-k="kern"><option value="flat">flat (within h)</option><option value="gauss">Gaussian</option></select></label>
<output></output></section>

<section class="calc" id="c-poly"><h2 id="polynomial-regression-calc">Polynomial regression (any degree), train / test MSE</h2>
<p class="calc-theory"><a href="07-clustering-regression.html#regression-slides-10-16">Theory</a> · least squares on <span class="math-inline">[1, x, x^2, \dots]</span></p>
<p class="calc-use">Use for: "fit a degree-2 polynomial", "np.polyfit coefficients", "training and test MSE", "R²", "predict y at x", "overfitting with higher degree".</p>
<label>Training points "x y"<textarea data-k="P" rows="4">0 1
1 2
2 5
3 10
4 17.5</textarea></label>
<label>Degree<input data-k="deg" value="2"></label>
<label>Test points "x y" (optional)<textarea data-k="test" rows="2">5 26</textarea></label>
<label>Predict at x =<input data-k="at" value="2.5"></label>
<output></output></section>

<section class="calc" id="c-line"><h2 id="least-squares-line-calc">Least-squares line, MSE</h2>
<p class="calc-theory"><a href="07-clustering-regression.html#regression-slides-10-16">Theory</a> · slope = Cov(x, y)/Var(x), intercept = ȳ − slope·x̄</p>
<p class="calc-use">Use for: "least-squares line through the points", "slope and intercept", "MSE of the fit".</p>
<label>points "x y", one per line<textarea data-k="P" rows="4">0 1
1 3
2 4
3 6</textarea></label>
<label>predict at x =<input data-k="x" value="4"></label>
<output></output></section>

<div class="calc-group">Week 7 · State estimation</div>

<section class="calc calc-wide" id="c-kf"><h2 id="kalman-matrix-calc">Matrix Kalman filter (2D, 4D, any size): every intermediate step</h2>
<p class="calc-theory"><a href="08-state-estimation.html#the-equations-slide-30">Theory</a> · predict: <span class="math-inline">x^- = Fx + u,\; P^- = FPF^\top + Q</span> · update: <span class="math-inline">y = z - Hx^-,\; S = HP^-H^\top + R,\; K = P^-H^\top S^{-1},\; x = x^- + Ky,\; P = (I - KH)P^-</span></p>
<p class="calc-use">Use for: "Kalman filter with state [x, y, vx, vy]", "compute P⁻, S, K", "constant-velocity model", "missing measurement", "Kalman gain matrix".</p>
<div class="kf-top">
<label>Model preset (fills the boxes below; then edit freely)<select data-k="preset">
<option value="">— keep my values —</option>
<option value="cv1">1D constant velocity, state [p, v], measure p</option>
<option value="cv2a">2D constant velocity, state [x, y, vx, vy], measure x, y</option>
<option value="cv2b">2D constant velocity, state [x, vx, y, vy], measure x, y</option>
<option value="ca1">1D constant acceleration, state [p, v, a], measure p</option>
<option value="rw2">2D position only (random walk), state [x, y], measure x, y</option>
</select></label>
<label>Δt (write <code>dt</code> in any matrix, e.g. <code>dt^2/2</code>)<input data-k="dt" value="1"></label>
<label>Order of steps<select data-k="order">
<option value="predict_first">predict, then update, for every measurement (slides)</option>
<option value="update_first">first measurement updates the given x, P; then predict + update</option>
</select></label>
<label>Extra predict-only steps after the last measurement<input data-k="extra" value="0"></label>
</div>
<div class="kf-grid">
<label>x (initial state mean, n numbers)<textarea data-k="x" rows="2">0 1</textarea></label>
<label>P (initial covariance, n×n; rows on new lines or ;)<textarea data-k="P" rows="4">1 0
0 1</textarea></label>
<label>F (state transition, n×n)<textarea data-k="F" rows="4">1 dt
0 1</textarea></label>
<label>Q (process noise, n×n; blank = 0)<textarea data-k="Q" rows="4">0 0
0 0</textarea></label>
<label>H (measurement matrix, m×n)<textarea data-k="H" rows="2">1 0</textarea></label>
<label>R (measurement noise, m×m; VARIANCES: std 0.3 → 0.09)<textarea data-k="R" rows="2">1</textarea></label>
<label>u (known increment added to Fx, n numbers; blank = 0)<textarea data-k="u" rows="2"></textarea></label>
<label>z: one measurement per line (m numbers); <code>nan</code> or <code>-</code> = missing → skip update<textarea data-k="z" rows="4">2</textarea></label>
</div>
<p class="calc-theory">Matrices accept <code>1 2; 3 4</code>, one row per line, Python <code>[[1, 2], [3, 4]]</code>, <code>np.array(...)</code>, <code>diag(1, 2)</code>, <code>I</code> (identity) or <code>0.5*I</code>. The default values are the handbook's worked example (answer x = [1.667, 1.333]).</p>
<output></output></section>
<section class="calc" id="c-kalman"><h2 id="kalman-1d-calc">1D Kalman / Gaussian filter</h2>
<p class="calc-theory"><a href="08-state-estimation.html#the-gaussian-1d-filter">Theory</a> · update: <span class="math-inline">K = P/(P+R)</span>, <span class="math-inline">x \leftarrow x + K(z-x)</span>, <span class="math-inline">P \leftarrow (1-K)P</span>; predict: <span class="math-inline">x \leftarrow x + u</span>, <span class="math-inline">P \leftarrow P + Q</span></p>
<p class="calc-use">Use for: "1D Kalman update: new mean and variance", "Gaussian measurement update / prediction".</p>
<label>x (mean)<input data-k="x" value="10"></label><label>P (variance)<input data-k="P" value="4"></label>
<label>z (measurement; blank = skip update)<input data-k="z" value="14"></label><label>R (measurement variance)<input data-k="R" value="12"></label>
<label>u (motion; blank = skip predict)<input data-k="u" value=""></label><label>Q (motion variance)<input data-k="Q" value=""></label>
<output></output></section>

<section class="calc calc-wide" id="c-hist2"><h2 id="histogram-filter-map-calc">Histogram filter with a map: sense, inexact move, sequences</h2>
<p class="calc-theory"><a href="08-state-estimation.html#histogram-filter-discrete-bayes-filter">Theory</a> · sense: × p_hit / p_miss, normalise; move: shift with exact / over / undershoot</p>
<p class="calc-use">Use for: "the robot senses red, then moves 1 to the right: belief", "p_hit = 0.6, p_miss = 0.2", "inexact motion 0.8 / 0.1 / 0.1", "which cell is most likely after the sequence", "cyclic world".</p>
<div class="kf-top">
<label>p_hit<input data-k="phit" value="0.6"></label><label>p_miss<input data-k="pmiss" value="0.2"></label>
<label>p_exact<input data-k="pex" value="0.8"></label><label>p_overshoot (+1)<input data-k="pov" value="0.1"></label><label>p_undershoot (−1)<input data-k="pun" value="0.1"></label>
<label>World<select data-k="cyc"><option value="cyclic">cyclic (wraps around)</option><option value="clamp">walls at the ends</option></select></label>
</div>
<div class="kf-grid">
<label>Map: one label per cell<input data-k="world" value="green red red green green"></label>
<label>Prior (blank = uniform)<input data-k="prior" value=""></label>
<label>Steps: "sense red", "move 1", or "like 0.1 0.6 …"<textarea data-k="steps" rows="4">sense red
move 1
sense green
move 1</textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-hist"><h2 id="histogram-filter-calc">Histogram filter: sense and move</h2>
<p class="calc-theory"><a href="08-state-estimation.html#histogram-filter-discrete-bayes-filter">Theory</a> · posterior ∝ prior × likelihood, then normalise; move = shift (cyclic)</p>
<p class="calc-use">Use for: "posterior after one measurement", "shift the belief by one cell".</p>
<label>prior<input data-k="p" value="0.2 0.2 0.2 0.2 0.2"></label>
<label>likelihood of the reading per cell (blank = skip)<input data-k="l" value="0.2 0.6 0.6 0.2 0.2"></label>
<label>then move right by (cells; blank = no move; cyclic)<input data-k="m" value=""></label>
<output></output></section>

<section class="calc calc-wide" id="c-particle"><h2 id="particle-filter-calc">Particle filter: weights, estimate, resampling</h2>
<p class="calc-theory"><a href="08-state-estimation.html#particle-filter-slide-32">Theory</a> · <span class="math-inline">w_i \propto w_i\, p(z\mid x_i)</span>, resample by the cumulative weights</p>
<p class="calc-use">Use for: "compute the particle weights for measurement z", "normalised weights", "weighted mean estimate", "effective sample size", "which particles survive systematic resampling", "distance to a landmark".</p>
<div class="kf-top">
<label>Measurement z<input data-k="z" value="2.0"></label>
<label>σ of the measurement<input data-k="s" value="0.5"></label>
<label>Landmark (blank = z measures the position directly)<input data-k="lm" value=""></label>
<label>Resampling<select data-k="rs"><option value="sys">systematic (u₀ given)</option><option value="multi">multinomial (random numbers given)</option><option value="none">none</option></select></label>
<label>u₀, or the random numbers<input data-k="u" value="0.1"></label>
</div>
<div class="kf-grid">
<label>Particles (one per line)<textarea data-k="P" rows="5">1.0
1.5
2.2
3.0
4.0</textarea></label>
<label>Prior weights (blank = equal)<input data-k="w" value=""></label>
</div>
<output></output></section>

<div class="calc-group">Week 8 · Classification, PCA, detection</div>

<section class="calc calc-wide" id="c-knn"><h2 id="knn-calc">k-nearest neighbours</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#k-nearest-neighbours-slides-23-26">Theory</a> · majority vote of the k closest training points</p>
<p class="calc-use">Use for: "classify the new point with k = 3", "distances to the training points", "majority vote", "tie", "effect of standardising the features", "Manhattan distance".</p>
<div class="kf-top">
<label>k<input data-k="k" value="3"></label>
<label>Distance<select data-k="metric"><option value="l2">Euclidean</option><option value="l1">Manhattan</option><option value="linf">Chebyshev (max)</option></select></label>
<label>Standardise features<select data-k="std"><option value="no">no</option><option value="yes">yes (z-score with training mean, std)</option></select></label>
</div>
<div class="kf-grid">
<label>Training "features… label"<textarea data-k="T" rows="6">1 1 A
2 1 A
1 2 A
5 5 B
6 5 B
5 6 B
3 3 B</textarea></label>
<label>Queries (features only)<textarea data-k="Q" rows="3">2 2
4 4</textarea></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-metrics"><h2 id="metrics-calc">Classification metrics: confusion matrix, precision, recall, F1</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#what-is-classification-slides-5-10">Theory</a> · P = TP/(TP+FP), R = TP/(TP+FN)</p>
<p class="calc-use">Use for: "precision and recall of the classifier", "confusion matrix from these labels", "accuracy", "F1 score", "specificity", "macro average".</p>
<div class="kf-top">
<label>Input<select data-k="mode"><option value="lists">true / predicted label lists</option><option value="counts">TP FP FN TN counts</option></select></label>
<label>TP<input data-k="tp" value="40"></label><label>FP<input data-k="fp" value="10"></label><label>FN<input data-k="fn" value="5"></label><label>TN<input data-k="tn" value="45"></label>
<label>Positive class (binary lists)<input data-k="pos" value="1"></label>
</div>
<div class="kf-grid">
<label>True labels<input data-k="yt" value="1 1 0 0 1 0 1 1 0 0"></label>
<label>Predicted labels<input data-k="yp" value="1 0 0 1 1 0 1 1 0 1"></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-ap"><h2 id="average-precision-calc">Detection: precision-recall table and average precision</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#object-detection-slides-38-41">Theory</a> · sort by score, accumulate TP/FP, AP = area under the interpolated PR curve</p>
<p class="calc-use">Use for: "compute AP for these detections", "precision and recall at each rank", "11-point interpolated AP", "match detections to ground-truth boxes with IoU ≥ 0.5", "mAP".</p>
<div class="kf-top">
<label>Input<select data-k="mode"><option value="labels">scores + TP/FP given</option><option value="boxes">boxes: match by IoU</option></select></label>
<label>Number of ground-truth objects (labels mode)<input data-k="ngt" value="4"></label>
<label>IoU threshold (boxes mode)<input data-k="iou" value="0.5"></label>
</div>
<div class="kf-grid">
<label>"score TP|FP" per line<textarea data-k="L" rows="5">0.95 TP
0.90 TP
0.80 FP
0.70 TP
0.60 FP
0.50 FP</textarea></label>
<label>Detections "score x1 y1 x2 y2"<textarea data-k="D" rows="4">0.9 0 0 10 10
0.8 1 1 11 11
0.7 20 20 30 30</textarea></label>
<label>Ground truth "x1 y1 x2 y2"<textarea data-k="G" rows="3">0 0 10 10
50 50 60 60</textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-iou"><h2 id="iou-and-nms-calc">IoU and NMS</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#object-detection-slides-38-41">Theory</a> · IoU = intersection / union; NMS keeps the best, drops IoU &gt; threshold</p>
<p class="calc-use">Use for: "IoU of two boxes", "which boxes survive non-maximum suppression".</p>
<label>box format<select data-k="fmt"><option value="corners">corners: x_min y_min x_max y_max</option><option value="xywh">x y w h</option></select></label>
<label>boxes, one per line (row 1 = ID 1)<textarea data-k="B" rows="5">0 0 4 4
1 0 5 4
8 0 12 4</textarea></label>
<label>scores (same order)<input data-k="S" value="0.9 0.8 0.7"></label>
<label>IoU threshold (suppress if &gt;)<input data-k="t" value="0.5"></label>
<output></output></section>

<section class="calc calc-wide" id="c-pcan"><h2 id="pca-nd-calc">PCA in any dimension: covariance, eigenvalues, explained variance, projections</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#dimensionality-reduction-and-pca-slides-12-17">Theory</a> · eigen-decomposition of the covariance matrix</p>
<p class="calc-use">Use for: "how many components explain 95% of the variance", "first principal component", "project the data onto PC1", "reconstruction error", "standardise before PCA", "PCA of 3D points (normal = smallest eigenvector)".</p>
<div class="kf-top">
<label>Covariance divisor<select data-k="div"><option value="n1">N − 1 (numpy cov, sklearn)</option><option value="n">N</option></select></label>
<label>Scaling<select data-k="std"><option value="no">centre only</option><option value="yes">standardise (z-score)</option></select></label>
<label>Components to keep k<input data-k="k" value="1"></label>
</div>
<div class="kf-grid">
<label>Data: one sample per row<textarea data-k="P" rows="6">2.5 2.4 1.0
0.5 0.7 0.9
2.2 2.9 1.1
1.9 2.2 1.0
3.1 3.0 1.2
2.3 2.7 0.8</textarea></label>
<label>New points to project (optional)<textarea data-k="Q" rows="2"></textarea></label>
</div>
<output></output></section>

<section class="calc" id="c-pca"><h2 id="pca-2d-calc">PCA of 2D points</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#dimensionality-reduction-and-pca-slides-12-17">Theory</a> · covariance (÷ N−1), eigenvalues, explained variance</p>
<p class="calc-use">Use for: "PCA of 2D points: eigenvalues, explained variance, PC1 direction".</p>
<label>points "x y", one per line<textarea data-k="P" rows="5">2 1
3 2
4 2
5 4
6 4</textarea></label>
<output></output></section>
<section class="calc" id="c-svm"><h2 id="hyperplane-side-calc">Side of a hyperplane (SVM)</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#support-vector-machines-slides-28-36">Theory</a> · <span class="math-inline">h(x) = w^\top x + b</span>, class = sgn(h), distance = |h|/‖w‖, margin = 2/‖w‖</p>
<p class="calc-use">Use for: "which side of the SVM hyperplane", "distance to the hyperplane", "margin 2/‖w‖".</p>
<label>w<input data-k="w" value="1 1"></label><label>b<input data-k="b" value="-3"></label>
<label>point x<input data-k="x" value="3 2"></label>
<output></output></section>

<section class="calc" id="c-sizes"><h2 id="window-pyramid-conv-calc">Sliding windows, image pyramid, conv layer sizes</h2>
<p class="calc-theory"><a href="09-classification-pca-detection.html#object-detection-slides-38-41">Theory</a> · positions = floor((W − w)/stride) + 1</p>
<p class="calc-use">Use for: "how many windows does the detector evaluate", "pyramid level to detect a large / small object", "output size of a convolution layer", "number of parameters of a conv layer".</p>
<label>Image W H<input data-k="img" value="640 480"></label>
<label>Window w h<input data-k="win" value="64 128"></label>
<label>Stride (x [y])<input data-k="stride" value="8"></label>
<label>Pyramid scale per level<input data-k="scale" value="2"></label><label>Levels<input data-k="levels" value="4"></label>
<label>Conv: input n, kernel k, padding p, stride s [dilation]<input data-k="conv" value="32 3 1 1"></label>
<label>Channels in, out<input data-k="ch" value="3 16"></label>
<output></output></section>

<div class="calc-group">Weeks 9–10 · Visual odometry, SLAM, optimisation</div>

<section class="calc calc-wide" id="c-chain"><h2 id="pose-chain-calc">Pose chain: compose relative motions (odometry / VO)</h2>
<p class="calc-theory"><a href="10-visual-odometry-slam.html#drift-what-happens-over-time">Theory</a> · <span class="math-inline">T_k = T_{k-1}\,\Delta T_k</span></p>
<p class="calc-use">Use for: "the robot moves 1 m forward then turns 90°: where is it", "concatenate the relative poses", "final pose after the VO steps", "drift / loop-closure error", "transform a point from the robot frame to the world frame", "inverse transform".</p>
<div class="kf-top">
<label>Mode<select data-k="mode"><option value="2d">2D: dx dy dθ° per line</option><option value="3d">3D: tx ty tz rx ry rz (°) per line</option><option value="mat">4×4 matrices, blank line between</option></select></label>
<label>Increments are in the<select data-k="frame"><option value="body">robot's current frame (odometry, VO)</option><option value="world">world frame</option></select></label>
<label>Start pose (2D "x y θ°", 3D "x y z rx ry rz"; blank = origin)<input data-k="start" value=""></label>
<label>Point in the final frame → world (optional)<input data-k="pt" value=""></label>
<label>Expected end position (optional, for drift)<input data-k="exp" value="0 0"></label>
</div>
<label>Motions<textarea data-k="T" rows="5">1 0 90
1 0 90
1 0 90
1 0 90</textarea></label>
<output></output></section>

<section class="calc calc-wide" id="c-wls"><h2 id="pose-graph-calc">Weighted least squares / 1D pose graph (odometry + loop closure)</h2>
<p class="calc-theory"><a href="10-visual-odometry-slam.html#1d-linear-slam-slides-18-25">Theory</a> · <span class="math-inline">x = (A^\top W A)^{-1}A^\top W b</span>, <span class="math-inline">W = \mathrm{diag}(1/\sigma^2)</span></p>
<p class="calc-use">Use for: "1D SLAM: odometry says x1 − x0 = 1, loop closure says …", "optimise the poses", "weighted least squares with variances", "information matrix AᵀWA", "which measurement pulls harder".</p>
<div class="kf-top">
<label>Mode<select data-k="mode"><option value="graph">pose-graph lines</option><option value="matrix">A, b, weights</option></select></label>
<label>A 3-number line means<select data-k="e3"><option value="abs">"i z σ" absolute (prior / anchor)</option><option value="rel">"i j z" relative (σ = 1)</option></select></label>
<label>Weights given as (matrix mode)<select data-k="wt"><option value="sigma">σ per row</option><option value="w">weights w = 1/σ² per row</option></select></label>
</div>
<div class="kf-grid">
<label>Graph: "i j z σ" (x_j − x_i = z) or "i z σ" (x_i = z)<textarea data-k="E" rows="6">0 0 0.01
0 1 1.0 0.1
1 2 1.1 0.1
2 3 0.9 0.1
0 3 2.7 0.05</textarea></label>
<label>A (matrix mode)<textarea data-k="A" rows="3">1 0
-1 1
0 1</textarea></label>
<label>b<input data-k="b" value="0 1 2.2"></label>
<label>σ or weights per row<input data-k="W" value="0.1 0.2 0.2"></label>
</div>
<output></output></section>

<section class="calc calc-wide" id="c-mat"><h2 id="matrix-workbench-calc">Matrix workbench: inverse, determinant, eigen, SVD, null space, solve</h2>
<p class="calc-theory">General linear algebra for any question that hands you a matrix</p>
<p class="calc-use">Use for: "eigenvalues of the covariance / structure tensor", "inverse of the matrix", "determinant", "rank of F", "null space of A (DLT)", "SVD", "solve Ax = b / least squares", "cross product", "skew-symmetric matrix [t]×", "is the matrix singular".</p>
<div class="kf-grid">
<label>A<textarea data-k="A" rows="4">4 1
2 3</textarea></label>
<label>B (optional: A·B, A ± B)<textarea data-k="B" rows="3"></textarea></label>
<label>b (optional: solve A·x = b)<input data-k="b" value=""></label>
</div>
<output></output></section>

</div>

<script src="static/calc.js"></script>

---
title: Least squares, Hough transform & RANSAC
nav_title: "03 · Robust fitting"
section: Topics
decks: [w02]
order: 3
summary: "Week 2, second half (slides 40–55). Fitting a model to data with outliers: least squares (closed form, RSS, vertical vs perpendicular residuals), the Hough transform (polar line form, accumulator, voting, circles), and RANSAC (algorithm, threshold, minimal sample, iteration formula, parameter failure modes), and when to use which."
keywords: "week 2 fitting least squares regression slope intercept RSS residual total least squares outliers robust estimation hough transform accumulator rho theta polar voting HoughLines HoughLinesP HoughCircles circle 3 parameters RANSAC random sample consensus iterations formula log(1-p) inlier ratio threshold delta minimal sample size refit consensus"
---

::: tip How to use this page
This is the fitting part of the Week 2 deck. RANSAC is used again for 3D point clouds ([chapter 06](06-point-cloud-registration.html)), homographies ([chapter 02](02-edges-features-flow.html#matching-and-rejecting-bad-matches)) and PnP ([chapter 10](10-visual-odometry-slam.html#3d-2d-perspective-n-point-pnp)). For numbers, go to **[Which recipe?](#which-recipe-for-which-question)**.
:::

## At a glance

You have measurements (points, matches) and want the **model** (a line, circle, plane, homography, pose) that explains them. Some measurements are **outliers**: they don't belong to the model at all. Three ways to fit (slide 41):

| Method | Idea | Good when | Bad when |
|---|---|---|---|
| **[[Least squares]]** | minimise the sum of squared residuals over **all** points | no (or very few) outliers; closed form, fast | any gross outlier: it pulls the fit |
| **[[Hough transform]]** | every point **votes** for all models it fits; find peaks in the vote grid | few parameters (≤ 3–4), several instances (many lines), broken edges | many parameters: the grid grows exponentially |
| **[[RANSAC]]** | fit to random **minimal** samples; keep the model with the most **inliers**; refit | minimal model easy to fit; high-dimensional models; up to ~50%+ outliers | very low inlier ratio (iterations explode); several models at once |

![Slide 41: fitting data to a model, handling outliers.](slide:w02/41)

![Slide 52: Hough vs RANSAC: both search for agreement among measurements that contain outliers.](slide:w02/52)

::: exam Hough vs RANSAC (slide 52)
| Hough transform | RANSAC |
|---|---|
| every measurement **votes in parameter space** | small random samples **generate hypotheses** |
| strong vote clusters reveal likely models | an inlier test scores each hypothesis |
| useful for a **limited, discretised** model space | useful when **minimal models are easy to fit** |

Least squares assumes most residuals are measurement noise; **outliers violate that assumption**.
:::

---

## Least squares

::: term Least squares | least-squares | ordinary least squares | OLS | linear regression
Choose the model parameters that **minimise the sum of squared residuals**. For a line $\hat y = \beta_0 + \beta_1 x$ (slide 43):
$$\text{RSS} = \sum_{i=1}^n (y_i - \hat y_i)^2 = \sum_{i=1}^n \big(y_i - (\beta_0 + \beta_1x_i)\big)^2$$
with the closed-form solution
$$\beta_1 = \frac{\sum_i (x_i - \bar x)(y_i - \bar y)}{\sum_i (x_i - \bar x)^2}, \qquad \beta_0 = \bar y - \beta_1\bar x.$$
For more parameters (multiple regression) it becomes the **normal equations** $\beta = (X^\top X)^{-1}X^\top y$, which needs a matrix inversion and becomes slow for very large data (slide 43). In code: `np.polyfit(x, y, 1)` (returns slope first!) or `np.linalg.lstsq`.
:::

::: term RSS | residuals | residual sum of squares
A **residual** is the difference between a measured value and the model's prediction, $y_i - \hat y_i$. **RSS** is the sum of their squares, the quantity least squares minimises. Squaring makes large residuals dominate: one outlier 10 units off counts as much as 100 points 1 unit off.
:::

::: term Total least squares | TLS | orthogonal regression | perpendicular distance
Fitting a line written as $ax + by + c = 0$ (with $a^2 + b^2 = 1$) by minimising the **perpendicular** distances $|ax_i + by_i + c|$ (slide 42: $E = \sum_i (ax_i + by_i + c)^2$). It treats x and y symmetrically and can represent **vertical lines** (where $y = mx + b$ fails). Solution: centre the points, take the SVD; the normal $(a, b)$ is the direction of **least** spread, and $c = -(a\bar x + b\bar y)$.
:::

::: vars Every symbol on slides 42–43
| Symbol | Meaning |
|---|---|
| $(x_i, y_i)$ | the $i$-th observed point, $i = 1..n$ |
| $\beta_0$ (or $b_0$) | intercept: $\hat y$ at $x = 0$ |
| $\beta_1$ (or $b_1$) | slope |
| $\hat y_i$ | the model's prediction at $x_i$ |
| $\bar x, \bar y$ | mean of the x values, mean of the y values |
| $a, b, c$ | implicit line $ax + by + c = 0$; if $a^2 + b^2 = 1$, $|ax_i + by_i + c|$ is the perpendicular distance |
| $E$ | the total squared error being minimised |
:::

![Vertical residuals (OLS) vs perpendicular distances (TLS), and how one outlier drags the least-squares line.](diagram:ef_ls_tls_outlier.png)

![Slide 42: point-to-line distance and the error E.](slide:w02/42)

![Slide 43: RSS and the closed-form slope and intercept.](slide:w02/43)

::: example Tiny worked example: least-squares line by hand
Points $x = [0, 1, 2, 3, 4]$, $y = [1, 3, 4, 6, 8]$.
- $\bar x = 2$, $\bar y = 22/5 = 4.4$.
- $x - \bar x = [-2, -1, 0, 1, 2]$; $y - \bar y = [-3.4, -1.4, -0.4, 1.6, 3.6]$.
- $\sum (x-\bar x)(y-\bar y) = 6.8 + 1.4 + 0 + 1.6 + 7.2 = 17$; $\sum (x-\bar x)^2 = 4 + 1 + 0 + 1 + 4 = 10$.
- $\beta_1 = 17/10 = 1.7$; $\beta_0 = 4.4 - 1.7\cdot2 = 1.0$. Line: $\hat y = 1 + 1.7x$.
- Predictions $[1, 2.7, 4.4, 6.1, 7.8]$; residuals $[0, 0.3, -0.4, -0.1, 0.2]$; RSS $= 0 + 0.09 + 0.16 + 0.01 + 0.04 = 0.30$.
:::

::: example Tiny worked example: perpendicular distance
Line $3x + 4y - 10 = 0$, point $(4, 2)$. $\sqrt{3^2 + 4^2} = 5$, so normalise: distance $= |3\cdot4 + 4\cdot2 - 10| / 5 = 10/5 = 2$.
:::

### Recipe: least-squares line

@@recipe least_squares_line.py

---

## Hough transform

::: term Hough transform | Hough | Hough voting
Fitting by **voting** (slide 44):
1. formulate the problem as a **bounded** one (choose a parameterisation with finite ranges);
2. create a **grid** of parameter values (the [[Hough accumulator|accumulator]]);
3. **each data point votes** on the grid for every parameter combination it is consistent with;
4. find **local maxima** in the grid and track them back to lines in the image.

Outliers vote too, but their votes are scattered, while the inliers' votes pile up in one cell. Multiple lines give multiple peaks. Input is usually an **edge map** (e.g. Canny output).
:::

::: term Polar line representation | rho theta | normal form of a line
$y = mx + b$ is **unbounded** ($m \to \infty$ for vertical lines), so Hough uses (slide 45)
$$x\cos\theta + y\sin\theta = \rho$$
where **$\rho$** is the perpendicular distance from the origin to the line and **$\theta$** the angle that perpendicular makes with the x-axis. $\theta \in [0°, 180°)$, $\rho \in [-D, D]$ with $D$ = image diagonal: bounded. A single image **point** $(x_0, y_0)$ corresponds to a **sinusoid** $\rho(\theta) = x_0\cos\theta + y_0\sin\theta$ in $(\theta, \rho)$ space; points on one line give sinusoids that **intersect in one point** $(\theta^*, \rho^*)$.
:::

::: term Hough accumulator | accumulator | accumulator array | vote grid
The 2D array $H[\rho, \theta]$ of vote counts (slide 46), with bin sizes $\Delta\rho$ (e.g. 1 px) and $\Delta\theta$ (e.g. 1°). Finer bins: more precise but votes split between neighbouring cells. Coarser bins: robust but less precise, and nearby lines merge. A **vote threshold** decides which peaks count as lines.
:::

::: vars Every symbol in the Hough line transform
| Symbol | Meaning |
|---|---|
| $(x, y)$ | an edge pixel in the image |
| $m, b$ | slope and intercept in $y = mx + b$ (slide 46's "Hough parameter space" uses these first) |
| $\rho$ | signed perpendicular distance from the image origin (top-left corner in OpenCV) to the line, in pixels |
| $\theta$ | angle of that perpendicular (the line's **normal**) from the x-axis |
| $H(\rho, \theta)$ | number of votes for the line $(\rho, \theta)$ |
:::

![Each image point becomes a sinusoid in (θ, ρ) space; collinear points' sinusoids cross in one cell.](diagram:ef_hough_duality.png)

![Slide 44: the Hough recipe.](slide:w02/44)

![Slide 45: the polar line form.](slide:w02/45)

![Slide 46: image space ↔ parameter space, and the accumulator.](slide:w02/46)

![Slide 47: populating the grid.](slide:w02/47)

![Slide 48: from the accumulator back to lines in the image.](slide:w02/48)

::: trap The sign in the line equation
Slide 45 writes $x\cos\theta - y\sin\theta = \rho$ (y measured **up** in its drawing); OpenCV and most textbooks use **$x\cos\theta + y\sin\theta = \rho$** with image y pointing **down**. Use whichever form the question states. In OpenCV's convention: $\theta = 0$ → vertical line $x = \rho$; $\theta = 90°$ → horizontal line $y = \rho$.
:::

::: example Tiny worked example: which (ρ, θ)?
- Vertical line $x = 30$: normal points along x → $\theta = 0°$, $\rho = 30$.
- Horizontal line $y = 20$: $\theta = 90°$, $\rho = 20$.
- The point $(3, 4)$ votes for $\rho = 3\cos\theta + 4\sin\theta$: at $\theta = 0°$ → 3; at 45° → $(3 + 4)\cdot0.707 = 4.95$; at 90° → 4.
- Line $x + y = 4$: normal $(1, 1)/\sqrt2$ → $\theta = 45°$, $\rho = 4/\sqrt2 = 2.83$.
:::

::: term Circle Hough transform | HoughCircles
A circle $(x - x_0)^2 + (y - y_0)^2 = r^2$ has **3 parameters** $(x_0, y_0, r)$, so the accumulator is 3D (slide 49). The complexity grows **exponentially** with the number of parameters (usually **up to 4** is advised); RANSAC handles higher-order models better. OpenCV's `cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp, minDist, param1, param2, minRadius, maxRadius)` uses the gradient direction to vote only along the normal (faster). `param1` = Canny high threshold, `param2` = accumulator threshold (**smaller → more circles, including false ones**), `minDist` = minimum distance between centres.
:::

![Slide 49: data not in a line, circles need 3 parameters.](slide:w02/49)

::: example Tiny worked example: grid size explosion
100 bins per parameter: a line (2 parameters) needs $100^2 = 10\,000$ cells; a circle (3) needs $10^6$; an ellipse (5) needs $10^{10}$. That's why Hough is limited to ≤ 3–4 parameters.
:::

::: trap OpenCV Hough output shapes
- `cv2.HoughLines(edges, rho_res, theta_res, threshold)` → `None` or shape **(N, 1, 2)** with `(rho, theta)`, theta in **radians**. Infinite lines.
- `cv2.HoughLinesP(edges, 1, np.pi/180, threshold, minLineLength, maxLineGap)` → `None` or **(N, 1, 4)** with segment end points `(x1, y1, x2, y2)`.
- `cv2.HoughCircles(...)` → `None` or **(1, N, 3)** with `(x, y, r)`. Count circles with `circles.shape[1]`.
- A thick line produces **two** nearly identical lines (Canny finds both sides). Check before counting.
:::

::: steps Hough line detection, step by step (what cv2.HoughLines does)
1. **Edge map.** Convert to grey, then run `cv2.Canny(gray, low, high)`. Only edge pixels vote.
2. **Accumulator.** Make a grid over θ ∈ [0, π) in steps of `theta` (radians) and ρ ∈ [−D, D] in steps of `rho` (pixels), all zeros. D is the image diagonal.
3. **Vote.** For **every edge pixel** (x, y) and **every** θ in the grid: compute ρ = x cos θ + y sin θ and add 1 to cell (ρ, θ). Each pixel draws one sinusoid in the grid.
4. **Peaks.** Keep every cell with votes ≥ `threshold` (a local maximum). Each kept cell = one line.
5. **Output.** An array of shape (N, 1, 2) holding (ρ, θ) per line, or `None`. **Count = `len(lines)`** (0 if `None`).

Bigger `threshold` → fewer lines. Finer `theta` or `rho` → votes spread over more cells, which changes the count.
:::

::: steps Hough circle detection, step by step (cv2.HoughCircles, HOUGH_GRADIENT)
1. **Grey image** (the exam may run Canny first and pass the edge map).
2. **Edges + gradient direction.** Internally, Canny runs with high threshold `param1` (low = param1/2), and Sobel gives the gradient direction at each edge pixel.
3. **Vote for centres.** Each edge pixel votes along its gradient direction, at every distance between `minRadius` and `maxRadius`. The centre of a circle lies along the normal of its edge.
4. **Centre candidates.** Keep accumulator cells with ≥ `param2` votes (smaller `param2` → more circles). `dp` is the accumulator resolution (1 = same as the image).
5. **Enforce `minDist`** between centres, keeping the stronger one.
6. **Radius.** For each centre, pick the radius supported by the most edge pixels.
7. **Output.** Shape (1, N, 3) holding (x, y, r), or `None`. **Count = `circles.shape[1]`**, not `len(circles)`, which is always 1.
:::

@@recipe hough_lines_circles.py

---

## RANSAC

[[RANSAC]] (RANdom SAmple Consensus) is defined fully in chapter 06; here is the Week 2 version for lines.

::: steps RANSAC algorithm (slides 50–51)
1. **Sample** (randomly) the minimal number of points required to fit the model (a line: 2).
2. **Solve** for the model parameters using only those samples (fit one hypothesis).
3. **Score**: measure every point's residual to the model and count the **inliers**: points within the threshold $\delta$.
4. **Repeat** 1–3 until the best model is found with high confidence (N iterations).
5. **Keep the best and refit** using **all inliers** of the strongest hypothesis (e.g. least squares on the inliers).

$\delta$ is the threshold beyond which a point is considered **not** to fit the model (slide 50). Three controls matter most: **the inlier threshold, the minimal sample size and the number of iterations** (slide 51).
:::

![A bad hypothesis (an outlier was sampled) gets few inliers; a good one gets many. RANSAC keeps the one with the most.](diagram:ef_ransac_line.png)

![Slide 50: the algorithm.](slide:w02/50)

![Slide 51: RANSAC as an operational loop.](slide:w02/51)

![Slide 55: select the models with the most inliers.](slide:w02/55)

### How many iterations?

::: term RANSAC iterations | number of iterations | RANSAC iteration formula
To be confident with probability $p$ that **at least one** of the $N$ random samples contains **only inliers**:
$$N = \frac{\log(1 - p)}{\log\big(1 - w^s\big)} \quad \text{(round up)}$$
**Derivation:** one sample of $s$ points is all-inlier with probability $w^s$; it fails with $1 - w^s$; all $N$ samples fail with $(1 - w^s)^N$. Set that equal to $1 - p$ and solve for $N$.
:::

::: vars Every symbol in the iteration formula
| Symbol | Meaning | Typical |
|---|---|---|
| $N$ | number of iterations (samples) needed | – |
| $p$ | desired probability of drawing at least one clean sample | 0.99 |
| $w$ | **inlier** ratio = fraction of points that are inliers ($w = 1 - e$, with $e$ the **outlier** ratio) | 0.5 |
| $s$ | **minimal sample size** of the model | line 2 |
:::

| Model | Minimal sample $s$ |
|---|---|
| 2D line | 2 |
| circle, plane, rigid 3D transform (Kabsch), P3P, 2D affine | 3 |
| homography | 4 |
| essential matrix | 5 |
| fundamental matrix | 7 (8 for the linear 8-point) |

![The iteration count explodes for large samples and low inlier ratios.](diagram:ef_ransac_iterations.png)

::: example Tiny worked example: N by hand
$p = 0.99$, 50% outliers ($w = 0.5$), line ($s = 2$): $w^s = 0.25$; $N = \log(0.01)/\log(0.75) = -4.605 / -0.2877 = 16.01$ → **17** (round **up**).
Same for a homography ($s = 4$): $w^s = 0.0625$; $N = -4.605/\log(0.9375) = -4.605/-0.0645 = 71.4$ → **72**.
With 30% outliers ($w = 0.7$), $s = 2$: $w^s = 0.49$; $N = -4.605/\log(0.51) = -4.605/-0.673 = 6.8$ → **7**.
:::

::: trap Inlier ratio vs outlier ratio
"20% outliers" means $w = 0.8$, not 0.2. Use natural log or log10, but the same in numerator and denominator. Always round **up**.
:::

### Parameter effects (slides 53–54)

::: exam RANSAC failure mechanisms (slide 53 and the slide 54 quiz)
| Setting | Failure mechanism |
|---|---|
| **Threshold too small** | correct matches fall outside the inlier band; the consensus set becomes too small (good models look bad) |
| (Threshold too large) | outliers count as inliers; wrong models get support and the refit is biased |
| **Too few iterations** | the algorithm may never draw an all-inlier minimal sample; a poor hypothesis can remain the best one tested |
| **Sample larger than necessary** | every extra point must also be an inlier, so the chance of drawing a clean sample ($w^s$) decreases |

Rule (slide 53): **use the smallest valid sample, enough iterations and a threshold matched to the measurement noise.**
:::

![Slide 53: RANSAC parameter effects.](slide:w02/53)

![Slide 54: check your understanding.](slide:w02/54)

::: tip Modern counterpart (slide 55)
Learned matches (SuperPoint + LightGlue, LoFTR) improve the **measurements** and raise the inlier ratio, which makes RANSAC need fewer iterations. RANSAC still **checks geometric consistency**.
:::

### Recipe: RANSAC line and the iteration table

@@recipe ransac_line.py

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| points $(x_i, y_i)$, no outliers | slope, intercept, RSS, predicted value | [least-squares recipe](#recipe-least-squares-line) |
| $p$, outlier ratio, model type | number of RANSAC iterations | [RANSAC recipe](#recipe-ransac-line-and-the-iteration-table) or the formula by hand |
| points with outliers | robust line, number of inliers | [RANSAC recipe](#recipe-ransac-line-and-the-iteration-table) |
| an image / edge map | lines (ρ, θ), segments, circles, count | [Hough recipe](#hough-transform) |
| a point and θ | ρ, or which line it votes for | by hand: $\rho = x\cos\theta + y\sin\theta$ |
| 3D point pairs with outliers | R, t, inliers | [RANSAC + Kabsch](06-point-cloud-registration.html#recipe-ransac-kabsch-on-pairs-with-outliers) |

---

## Theory checklist

- [ ] Three ways to fit: least squares (no outliers), Hough voting, RANSAC.
- [ ] Least squares: RSS $= \sum(y_i - \hat y_i)^2$; $\beta_1 = \sum(x-\bar x)(y-\bar y)/\sum(x-\bar x)^2$, $\beta_0 = \bar y - \beta_1\bar x$. Vertical residuals; one outlier has a huge influence. Multiple regression → normal equations, matrix inversion.
- [ ] Total least squares: perpendicular distance $|ax + by + c|$ with $a^2 + b^2 = 1$.
- [ ] Hough: bounded parameterisation $(\rho, \theta)$ → grid → every point votes → local maxima → lines. A point ↔ a sinusoid. Circle: 3 parameters; complexity grows exponentially (≤ 4 advised).
- [ ] RANSAC: sample minimal set → fit → count inliers within δ → repeat → refit on all inliers of the best.
- [ ] $N = \log(1-p)/\log(1-w^s)$, round up; $p = 0.99$, $w = 0.5$, $s = 2$ → 17.
- [ ] Threshold too small / too few iterations / sample larger than necessary: know each failure mechanism.
- [ ] Hough for a limited, discretised model space; RANSAC when minimal models are easy to fit and for higher-order models.

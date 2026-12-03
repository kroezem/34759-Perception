# 03 · Least squares, robust fitting and RANSAC

[Start](../README.md) · [Day index](../reference/day-index.md) · [Runnable model-fitting example](../examples/04_robust_fitting.py)

**Source:** Day 3, Lecture 3 PDF pp. 41–55. For line and circle voting, see [Hough](02-features-and-motion.md#edges-and-hough-voting).

## Pick the residual before the algorithm

- Ordinary least squares on `y = mx + b` minimizes **vertical** residuals. Use `np.linalg.lstsq` rather than explicitly inverting the normal equations. A vertical line cannot be represented this way.
- For points noisy in both coordinates, write a line `a*x + b*y + c = 0` with `hypot(a,b)=1`; absolute residual is point-to-line distance in coordinate units. Fit inliers by centering points and taking the smallest singular direction as the normal (total least squares).
- A fit to all points is reasonable with few outliers. Squaring large residuals gives a single gross outlier high influence.

## RANSAC loop

1. Sample a minimal subset (two **distinct** points for a line).
2. Fit a hypothesis, skip degenerate samples.
3. Compute a residual for each observation; inliers meet the threshold in the correct units.
4. Retain the strongest consensus; use residual error as a possible tiebreaker.
5. Refit using all inliers with an appropriate estimator, then recompute residuals for inspection.

**Iteration count:** for confidence `p`, inlier fraction `w`, and minimal sample size `s`, use `N = ceil(log(1-p)/log(1-w**s))` under the standard independent-draw approximation. With `p=.99, w=.5, s=2`, that is **17 trials**. For `s=4` at the same inlier rate, it rises to **72**. Handle zero success probability separately; 100% inliers needs one nondegenerate draw. A stricter threshold may reject real inliers; a looser one may accept wrong structures. Higher confidence or a lower inlier rate requires more trials. Refitting helps reduce noise but does not fix a systematically wrong model.

**Run:** `python examples/04_robust_fitting.py` demonstrates a near-vertical line with outliers and checks the geometric fit.

## Theory checklist

Formulas and the RANSAC N table: [formula sheet §3](../reference/formulas.md#3-fitting-and-ransac). Slide quiz: [RANSAC settings](../practice/slide-quizzes.md#week-2-edges-features-fitting).

- **Three ways to fit a line (slides):** least squares (no or few outliers), Hough voting, RANSAC.
- **Least squares closed form:** `β1 = Σ(xi−x̄)(yi−ȳ)/Σ(xi−x̄)²`, `β0 = ȳ − β1x̄`. Multiple regression becomes a normal-equation problem needing a matrix inversion, which gets expensive for large data. Squared residuals give gross outliers a large influence.
- **Hough transform:** bound the problem with polar `(ρ, θ)` (slope–intercept `m` is unbounded), build an accumulator grid, let every point vote, find local maxima, map back to lines. A circle needs 3 parameters (3D accumulator); cost grows **exponentially** with the number of parameters (≤ 4 advised). RANSAC handles higher-order models better.
- **Hough vs RANSAC (slide table):** Hough: every measurement votes in parameter space and vote clusters reveal models; good for a **limited, discretised model space**. RANSAC: small random samples generate hypotheses and an inlier test scores each; good when **minimal models are easy to fit**. Both look for agreement among measurements that contain outliers.
- **RANSAC algorithm:** 1) sample the minimal number of points, 2) fit the model, 3) score by the fraction of inliers within threshold δ; repeat until confident; **refit on all inliers** of the best hypothesis. Three controls: inlier threshold, minimal sample size, number of iterations.
- **Parameter failure modes (slide quiz):** *threshold too small*: correct matches fall outside the band and the consensus set becomes too small. *Too few iterations*: may never draw an all-inlier sample, so a poor hypothesis can stay the best. *Sample larger than necessary*: every extra point must also be an inlier, so the chance of a clean sample drops. Rule: smallest valid sample, enough iterations, threshold matched to the measurement noise.
- **Modern counterpart:** learned matches improve the measurements; RANSAC still checks geometric consistency.

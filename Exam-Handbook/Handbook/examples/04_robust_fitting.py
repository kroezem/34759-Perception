"""RANSAC + total least squares for a line; only needs NumPy."""
import math
import numpy as np


def trial_count(confidence, inlier_fraction, samples):
    if not (0 < confidence < 1 and 0 < inlier_fraction <= 1 and samples > 0):
        raise ValueError("Check confidence, inlier fraction, and sample size.")
    if inlier_fraction == 1:
        return 1
    # The chance of an all-inlier draw is w**samples. Require failure after N trials ≤
    # 1-confidence; log1p is stable when that draw probability is small.
    return math.ceil(math.log1p(-confidence) / math.log1p(-inlier_fraction**samples))


def fit_line_tls(points):
    # Total least squares minimizes perpendicular rather than vertical residuals. After
    # centering, the least-varying right singular vector is the line normal.
    center = points.mean(axis=0)
    _, _, directions = np.linalg.svd(points - center, full_matrices=False)
    normal = directions[-1]
    return normal, -normal @ center


def ransac_line(points, threshold=0.15, trials=100, seed=4):
    rng = np.random.default_rng(seed)
    best = None
    best_score = (-1, float("-inf"))
    # Sample two distinct indices for each line hypothesis. Duplicate coordinates cannot define
    # a direction, so skip that sample.
    for _ in range(trials):
        a, b = points[rng.choice(len(points), 2, replace=False)]
        dx, dy = b - a
        norm = np.hypot(dx, dy)
        if norm < 1e-12:
            continue
        # A unit normal makes the dot product a distance in the input units. Prefer more
        # inliers and break ties with lower inlier squared error.
        normal = np.array([-dy, dx]) / norm
        distance = np.abs((points - a) @ normal)
        mask = distance <= threshold
        score = (int(mask.sum()), -float(np.sum(distance[mask] ** 2)))
        if score > best_score:
            best, best_score = mask, score
    if best is None or best.sum() < 2:
        raise ValueError("No line consensus found.")
    # Refit to the entire consensus rather than retaining the noisy two-point estimate, then
    # recompute membership against the refined model.
    normal, offset = fit_line_tls(points[best])
    return normal, offset, np.abs(points @ normal + offset) <= threshold


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    near_vertical = np.column_stack((3 + rng.normal(0, .04, 65), rng.uniform(-5, 5, 65)))
    points = np.vstack((near_vertical, rng.uniform(-5, 5, (35, 2))))
    normal, offset, mask = ransac_line(points)
    # An implicit line handles vertical cases without an infinite slope. Set y=0 to recover this
    # example’s x intercept.
    x_at_y0 = -offset / normal[0]
    print(f"Line: x near {x_at_y0:.3f}, consensus {mask.sum()}/{len(mask)}")
    print("99% confidence, 50% inliers, samples 2 / 4:", trial_count(.99, .5, 2), trial_count(.99, .5, 4))
    assert abs(x_at_y0 - 3) < .05 and mask[:65].sum() >= 60
    assert (trial_count(.99, .5, 2), trial_count(.99, .5, 4)) == (17, 72)

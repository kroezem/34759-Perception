"""NumPy-only template matching and rectified SAD stereo, no OpenCV matching."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def locate_ssd(image, patch):
    # Use signed float before subtraction so e.g. uint8 0-255 does not wrap.
    a, b = np.asarray(image, dtype=np.float64), np.asarray(patch, dtype=np.float64)
    windows = sliding_window_view(a, b.shape)
    # Row-wise: don't allocate a huge H×W×h×w difference array.
    scores = np.stack([np.sum((row-b)**2, axis=(-2, -1)) for row in windows])
    # Argmin identifies a row/column in the response map; convert it to (x, y) for the returned
    # top-left coordinate.
    y, x = np.unravel_index(scores.argmin(), scores.shape)
    return (x, y), scores[y, x]


def window_sum(image, k):
    # An integral image with a zero leading border lets four cumulative sums recover every k × k
    # window sum by inclusion–exclusion.
    acc = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return acc[k:, k:] - acc[:-k, k:] - acc[k:, :-k] + acc[:-k, :-k]


def disparity_sad(left, right, max_disp=31, block=9):
    """Integer d=x_left-x_right; NaN outside shared valid search area."""
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.ndim != 2 or left.shape != right.shape:
        raise ValueError("Need equal-shape grayscale images.")
    h, w = left.shape
    if block < 1 or block % 2 == 0 or block > h or not 0 <= max_disp <= w-block:
        raise ValueError("Choose an odd block and valid disparity range.")
    # All disparity planes share the same left-image columns, starting at max_disp. At disparity
    # d, compare x_left to x_left-d on the same row.
    costs = []
    for d in range(max_disp+1):
        diff = np.abs(left[:, max_disp:] - right[:, max_disp-d:w-d])
        costs.append(window_sum(diff, block))
    # Stack on a new disparity axis and take the argmin along that axis. Disparities increment
    # by one, so the index is the disparity value.
    costs = np.stack(costs)
    best = costs.argmin(0)
    # Equal min costs are ambiguous. A production method also rejects near ties
    # and uses consistency checks; this version only demonstrates a baseline.
    unique = np.sum(costs == costs.min(0), axis=0) == 1
    # The score is attached to each window center. Leave borders as NaN rather than inventing
    # measurements for incomplete windows.
    r = block//2
    out = np.full((h,w), np.nan)
    out[r:h-r, max_disp+r:w-r] = np.where(unique, best, np.nan)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    left = rng.integers(10, 250, size=(100,160), dtype=np.uint8)
    right = np.zeros_like(left)
    right[:, :-12] = left[:, 12:]
    assert locate_ssd(left, left[25:38, 40:52]) == ((40,25),0)
    d = disparity_sad(left, right)
    print("Manual stereo median disparity:", np.nanmedian(d))
    assert np.nanmedian(d) == 12

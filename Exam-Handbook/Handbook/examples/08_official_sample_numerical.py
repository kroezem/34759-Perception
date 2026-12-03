"""Repeat the official sample exam's numerical workflows on local files."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


def circles(path, *, low=100, high=200):
    bgr = cv.imread(str(path), cv.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Image missing or not readable: {path}")
    gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, low, high)
    # Use the official recipe’s edge image and exact parameters here, even if a different
    # preprocessing recipe is preferable for other images.
    found = cv.HoughCircles(edges, method=cv.HOUGH_GRADIENT, dp=1, minDist=20,
                            param1=50, param2=30, minRadius=10, maxRadius=50)
    # Represent no detections with zero rows and three columns so len still measures the circle
    # count.
    return edges, np.empty((0, 3)) if found is None else found[0]


def linear_regression(x_file, y_file):
    x = np.loadtxt(x_file, dtype=float).reshape(-1)
    y = np.loadtxt(y_file, dtype=float).reshape(-1)
    if x.shape != y.shape or len(x) < 2:
        raise ValueError("Provide two same-length vectors.")
    # Each row [x_i, 1] models y_i = a*x_i+b. Solve directly by least squares rather than
    # inverting normal equations.
    design = np.column_stack((x, np.ones_like(x)))
    coeff, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    # If all x are equal, slope and intercept are not separately identifiable even if the solver
    # returns numbers.
    if rank != 2:
        raise ValueError("Design is rank deficient: slope and intercept are not unique.")
    return coeff  # [slope, intercept]


if __name__ == "__main__":
    # Resolve bundled data relative to the script, not the terminal directory. Known answer
    # checks apply only to that bundled data.
    default = Path(__file__).resolve().parents[1] / "data/sample-exam"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=default, help="Extracted folder containing images/ and regression/.")
    p.add_argument("--question", choices=["all", "circles", "regression"], default="all")
    args = p.parse_args()
    base = args.data.resolve()
    if args.question in ("all", "circles"):
        edge, detected = circles(base / "images/circles.jpg")
        print(f"Q4: {len(detected)} detections at image shape {edge.shape}; OpenCV {cv.__version__}")
        if base == default:
            assert edge.shape == (738, 945) and len(detected) > 0
    if args.question in ("all", "regression"):
        a, b = linear_regression(base / "regression/lr_x.txt", base / "regression/lr_y.txt")
        print(f"Q6: slope a={a:.8f}, intercept b={b:.8f}")
        if base == default:
            np.testing.assert_allclose([a,b], [.54587938, 19.85633731], atol=1e-6)

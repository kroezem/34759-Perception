"""Gradient directions, Canny, line segments, and circle centers."""
from pathlib import Path
import cv2 as cv
import numpy as np


def run():
    gray = np.zeros((220, 320), np.uint8)
    cv.line(gray, (33, 25), (33, 190), 255, 3)
    cv.line(gray, (55, 173), (178, 173), 235, 3)
    cv.circle(gray, (243, 81), 27, 245, 3)
    cv.circle(gray, (236, 154), 19, 255, 3)
    # Blur before differentiating to suppress noise. Signed Sobel derivatives give the x/y
    # gradient components; their Euclidean norm gives edge strength.
    smooth = cv.GaussianBlur(gray, (5, 5), 1.2)
    gx = cv.Sobel(smooth, cv.CV_32F, 1, 0)
    gy = cv.Sobel(smooth, cv.CV_32F, 0, 1)
    magnitude = np.hypot(gx, gy)
    # Canny uses two thresholds: high values seed edges, and lower responses survive when
    # connected to strong ones.
    edges = cv.Canny(smooth, 45, 130)
    # Standard Hough returns infinite lines in (rho, theta) bins; probabilistic Hough returns
    # endpoints and controls short segments and gaps in pixels.
    polar = cv.HoughLines(edges, 1, np.pi / 180, 95)
    segments = cv.HoughLinesP(edges, 1, np.pi / 180, 45, minLineLength=65, maxLineGap=8)
    # The circle accumulator sets center spacing and votes; constrain radii to the expected
    # pixel scale so unrelated shapes do not dominate.
    circles = cv.HoughCircles(smooth, cv.HOUGH_GRADIENT, 1, 43, param1=110, param2=20, minRadius=14, maxRadius=36)
    assert magnitude.max() > 0 and polar is not None and segments is not None and circles is not None
    circles = circles.reshape(-1, 3)
    # Check center localization with a small tolerance rather than asserting exact radius/vote
    # values, which depend on edges and library details.
    for expected in [(243, 81), (236, 154)]:
        assert np.min(np.linalg.norm(circles[:, :2] - expected, axis=1)) < 5
    output = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)
    for x1, y1, x2, y2 in segments.reshape(-1, 4):
        cv.line(output, (x1, y1), (x2, y2), (60, 220, 60), 1)
    for x, y, r in np.rint(circles).astype(int):
        cv.circle(output, (x, y), r, (0, 170, 255), 1)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    for name, image in [("edges", edges), ("shapes", output)]:
        assert cv.imwrite(str(out / f"02_{name}.png"), image)
    print(f"{len(polar)} Hough peaks, {len(segments)} segments; circles: {np.round(circles, 1)}")


if __name__ == "__main__":
    run()

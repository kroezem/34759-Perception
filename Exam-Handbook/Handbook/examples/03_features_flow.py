"""Harris, Shi–Tomasi, SIFT/ORB, homography, LK and Farneback."""
from pathlib import Path
import cv2 as cv
import numpy as np


def pattern():
    # Seed the drawing so the same textured image and expected correspondences are used each
    # run.
    rng = np.random.default_rng(16)
    img = np.zeros((320, 420), np.uint8)
    for _ in range(145):
        x, y = rng.integers([18, 18], [400, 300])
        radius = int(rng.integers(2, 10))
        col = int(rng.integers(60, 255))
        if rng.random() < .5:
            cv.circle(img, (x, y), radius, col, -1)
        else:
            cv.rectangle(img, (x-radius, y-radius), (x+radius, y+radius), col, -1)
    cv.putText(img, "PERCEPTION", (45, 172), cv.FONT_HERSHEY_SIMPLEX, 1.5, 230, 3)
    return img


def match(first, second, method, norm):
    # A keypoint supplies the image coordinate; its descriptor is the appearance vector. Match
    # descriptors first, then recover the coordinates by match indices.
    k1, d1 = method.detectAndCompute(first, None)
    k2, d2 = method.detectAndCompute(second, None)
    if d1 is None or d2 is None:
        raise ValueError("No descriptors; try a more textured crop.")
    pairs = cv.BFMatcher(norm).knnMatch(d1, d2, k=2)
    # Lowe's ratio rejects ambiguous matches: the closer of two neighbors should be
    # substantially better than the runner-up.
    good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .75*pair[1].distance]
    if len(good) < 4:
        raise ValueError("Need at least four matches for homography.")
    src = np.float32([k1[m.queryIdx].pt for m in good])
    dst = np.float32([k2[m.trainIdx].pt for m in good])
    # RANSAC estimates a planar mapping while rejecting correspondences over the 2.5 px
    # reprojection threshold. Four correspondences are necessary but must also constrain the
    # mapping.
    homography, inliers = cv.findHomography(src, dst, cv.RANSAC, 2.5)
    if homography is None:
        raise ValueError("No homography: matches may be degenerate.")
    return homography, int(inliers.sum()), len(good)


def run():
    first = pattern()
    # Generate a known (+7, -4) pixel shift; negative y means up in array/image coordinates.
    shift = np.float32([[1, 0, 7], [0, 1, -4]])
    second = cv.warpAffine(first, shift, first.shape[::-1])
    # Harris produces a response image; Shi–Tomasi supplies sparse well-conditioned (x, y)
    # corners for tracking.
    harris = cv.cornerHarris(np.float32(first), 2, 3, .04)
    corners = cv.goodFeaturesToTrack(first, 150, .02, 7)
    assert harris.max() > 0 and corners is not None
    # SIFT descriptors are floating-point (L2); ORB descriptors are binary (Hamming). The mapped
    # test point checks direction as well as accuracy.
    for name, method, norm in [("SIFT", cv.SIFT_create(), cv.NORM_L2), ("ORB", cv.ORB_create(800), cv.NORM_HAMMING)]:
        homography, n, total = match(first, second, method, norm)
        mapped = cv.perspectiveTransform(np.float32([[[200, 150]]]), homography).ravel()
        assert np.linalg.norm(mapped - (207, 146)) < 1 and n >= 15
        print(f"{name}: {n}/{total} geometric inliers, mapped center {mapped.round(2)}")
    # Pyramidal LK tracks only selected points and may lose some. Keep status == 1, then
    # calculate displacement as new minus old.
    tracked, status, _ = cv.calcOpticalFlowPyrLK(first, second, corners, None, winSize=(21,21), maxLevel=3)
    p0, p1 = corners[status.ravel() == 1, 0], tracked[status.ravel() == 1, 0]
    sparse = np.median(p1 - p0, axis=0)
    # Farneback has a displacement vector at every pixel. Restrict the summary to bright
    # textured foreground, where flow is better supported.
    dense = cv.calcOpticalFlowFarneback(first, second, None, .5, 3, 21, 3, 5, 1.2, 0)
    dense_local = np.median(dense[first > 100], axis=0)
    assert np.linalg.norm(sparse - (7, -4)) < .5 and dense.shape == (*first.shape, 2)
    assert np.linalg.norm(dense_local - (7, -4)) < 1
    print(f"True displacement (7,-4); sparse {sparse.round(2)}, dense {dense_local.round(2)}")
    output = cv.cvtColor(first, cv.COLOR_GRAY2BGR)
    for old, new in zip(np.rint(p0).astype(int), np.rint(p1).astype(int)):
        cv.arrowedLine(output, tuple(old), tuple(new), (0, 200, 255), 1, tipLength=.35)
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    assert cv.imwrite(str(out / "03_flow.png"), output)


if __name__ == "__main__":
    run()

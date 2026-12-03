"""Match a template and compute depth from a known rectified shift."""
from pathlib import Path
import cv2 as cv
import numpy as np


def locate(search, template, method=cv.TM_CCOEFF_NORMED):
    # Template response locations are patch top-left coordinates. SSD is smaller-is-better; the
    # correlation variants are larger-is-better.
    scores = cv.matchTemplate(search, template, method)
    min_value, max_value, min_xy, max_xy = cv.minMaxLoc(scores)
    if method in (cv.TM_SQDIFF, cv.TM_SQDIFF_NORMED):
        return min_xy, min_value
    return max_xy, max_value


def disparity_pixels(left, right, num_disparities=64, block=15, method="bm"):
    # BM selects local matches; SGBM adds penalties for changing disparity. P2 > P1 penalizes
    # larger jumps more strongly, and both scale with the block area here.
    if method == "bm":
        matcher = cv.StereoBM_create(numDisparities=num_disparities, blockSize=block)
    elif method == "sgbm":
        matcher = cv.StereoSGBM_create(minDisparity=0, numDisparities=num_disparities,
                                       blockSize=block, P1=8*block**2, P2=32*block**2,
                                       disp12MaxDiff=1, uniquenessRatio=8)
    else:
        raise ValueError(f"Unknown stereo method: {method}")
    # OpenCV stores disparities as fixed-point integers with four fractional bits. Divide by 16
    # before interpreting them as pixels.
    raw = matcher.compute(left, right)
    return raw.astype(np.float32) / 16


def backproject(d, fx, fy, cx, cy, baseline):
    # For a rectified stereo pair, Z = fx*baseline/d. Reject nonpositive/invalid disparities so
    # they are not converted into infinite or negative depths.
    y, x = np.indices(d.shape)
    valid = np.isfinite(d) & (d > 0)
    z = fx * baseline / d[valid]
    # Undo the intrinsic projection using the principal point and focal lengths: pixel offsets
    # multiplied by depth give camera-frame X and Y in baseline units.
    return np.column_stack(((x[valid] - cx)*z/fx, (y[valid] - cy)*z/fy, z))


def ply(path, xyz, limit=5000):
    # Decimate the visualization for a compact file. PLY expects one XYZ vertex per row under a
    # header recording the actual retained count.
    xyz = xyz[::max(1, int(np.ceil(len(xyz) / limit)))]
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(xyz)}\n"
              "property float x\nproperty float y\nproperty float z\nend_header")
    np.savetxt(path, xyz, fmt="%.5f", header=header, comments="")


def run():
    rng = np.random.default_rng(16)
    left = rng.integers(10, 245, (180, 300), dtype=np.uint8)
    left = cv.GaussianBlur(left, (3, 3), .6)
    d_true = 18
    right = np.zeros_like(left)
    right[:, :-d_true] = left[:, d_true:]  # x_right = x_left - d_true
    x, y = 110, 65
    template = left[y:y+24, x:x+29]
    for metric in [cv.TM_CCOEFF_NORMED, cv.TM_SQDIFF_NORMED]:
        xy, score = locate(left, template, metric)
        assert xy == (x, y)
        print(f"Template match: {xy}, metric={metric}, score={score:.3f}")

    out = Path("outputs")
    out.mkdir(exist_ok=True)
    for method, block in [("bm", 15), ("sgbm", 5)]:
        disparity = disparity_pixels(left, right, block=block, method=method)
        # Measure the interior so padding, occlusion and the left-side disparity search
        # border do not dominate the validation.
        sample = disparity[20:-20, 90:-30]
        estimate = np.median(sample[sample > 0])
        assert abs(estimate - d_true) < .3
        points = backproject(disparity, 720, 720, 150, 90, .12)
        assert abs(np.median(points[:, 2]) - 4.8) < .1
        print(f"{method}: median disparity {estimate:.2f} px → depth {np.median(points[:, 2]):.2f} m")
        preview = np.uint8(np.clip(disparity, 0, 30) * (255/30))
        assert cv.imwrite(str(out / f"05_disparity_{method}.png"), preview)
        if method == "sgbm":
            ply(out / "05_stereo.ply", points)


if __name__ == "__main__":
    run()

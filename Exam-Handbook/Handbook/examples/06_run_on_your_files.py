"""Run common vision tasks on an extracted dataset; see --help."""
import argparse
import importlib
from pathlib import Path
import cv2 as cv
import numpy as np


def read(path, mode):
    # Distinguish a missing/unextracted file from an existing image that OpenCV cannot decode.
    if not path.is_file():
        raise ValueError(f"No file at {path}; confirm the dataset has been unzipped.")
    image = cv.imread(str(path), mode)
    if image is None:
        raise ValueError(f"OpenCV could not decode {path}.")
    return image


def save(path, image):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv.imwrite(str(path), image):
        raise ValueError(f"Could not write {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Dispatch by task instead of treating unlike inputs and thresholds as interchangeable.
    sub = parser.add_subparsers(dest="task", required=True)
    p = sub.add_parser("template", help="Locate a patch, returns x, y (top-left).")
    p.add_argument("search", type=Path)
    p.add_argument("patch", type=Path)
    p.add_argument("--metric", choices=["ccoeff", "ccorr", "sqdiff"], default="ccoeff")
    p.add_argument("--output", type=Path)
    p = sub.add_parser("stereo", help="Compute disparity from a rectified stereo pair.")
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--method", choices=["bm", "sgbm"], default="sgbm")
    p.add_argument("--num-disparities", type=int, default=64)
    p.add_argument("--block", type=int, default=15)
    p.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    p.add_argument("--focal", type=float, help="Focal length in pixels.")
    p.add_argument("--baseline", type=float, help="Depth uses the same units as baseline.")
    p.add_argument("--output", type=Path, help="Write raw pixel disparities to an .npy file.")
    p = sub.add_parser("red-count", help="Count red components in a BGR image.")
    p.add_argument("image", type=Path)
    p.add_argument("--min-area", type=int, default=30)
    p.add_argument("--mask", type=Path)
    p = sub.add_parser("match", help="SIFT/ORB matches and planar homography support.")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--method", choices=["sift", "orb"], default="sift")
    p = sub.add_parser("flow", help="Median displacement between same-sized images.")
    p.add_argument("first", type=Path)
    p.add_argument("second", type=Path)
    p.add_argument("--method", choices=["lk", "farneback"], default="lk")
    p.add_argument("--min-motion", type=float, default=0.0, help="Keep vectors at or above this magnitude in pixels.")
    args = parser.parse_args()
    # Use the same tested example implementation instead of duplicating its matching rules in
    # the CLI.
    stereo = importlib.import_module("05_stereo")
    try:
        if args.task == "template":
            im = read(args.search, cv.IMREAD_GRAYSCALE)
            patch = read(args.patch, cv.IMREAD_GRAYSCALE)
            if any(a < b for a, b in zip(im.shape, patch.shape)):
                raise ValueError("The template must fit inside the search image.")
            metrics = {"ccoeff": cv.TM_CCOEFF_NORMED, "ccorr": cv.TM_CCORR_NORMED,
                       "sqdiff": cv.TM_SQDIFF_NORMED}
            # Normalized coefficient matching divides by variation in the patch; a
            # constant template is uninformative.
            if args.metric == "ccoeff" and patch.std() < 1e-6:
                raise ValueError("A constant patch is unsuitable for normalized coefficient matching.")
            (x, y), score = stereo.locate(im, patch, metrics[args.metric])
            print(f"x={x} y={y} score={score:.6f}  (top-left)")
            if args.output:
                vis = cv.cvtColor(im, cv.COLOR_GRAY2BGR)
                # Turn array (height, width) into OpenCV’s inclusive bottom-right
                # (x, y) rectangle coordinate.
                h, w = patch.shape
                cv.rectangle(vis, (x, y), (x+w-1, y+h-1), (30, 230, 15), 2)
                save(args.output, vis)
        elif args.task == "red-count":
            image_ops = importlib.import_module("01_image_processing")
            image = read(args.image, cv.IMREAD_COLOR)
            # Reuse the HSV seam handling and connected-component area filter; treat the
            # optional saved image as a mask, not a component label map.
            clean, _, kept, centers, _ = image_ops.separate_objects(image_ops.red_mask(image), args.min_area)
            print(f"Count: {len(kept)}; centers (x,y): {np.round(centers[kept], 2).tolist()}")
            if args.mask:
                save(args.mask, clean)
        elif args.task == "match":
            feature_ops = importlib.import_module("03_features_flow")
            a, b = [read(p, cv.IMREAD_GRAYSCALE) for p in (args.first, args.second)]
            # Choose distance by descriptor type; swapping Hamming and L2 for these
            # descriptors would change which matches are considered close.
            method, norm = (cv.SIFT_create(), cv.NORM_L2) if args.method == "sift" else (cv.ORB_create(1200), cv.NORM_HAMMING)
            homography, n, total = feature_ops.match(a, b, method, norm)
            print(f"{n}/{total} geometric inliers ({n/total:.1%}); H maps first → second:")
            print(homography)
        elif args.task == "flow":
            a, b = [read(p, cv.IMREAD_GRAYSCALE) for p in (args.first, args.second)]
            if a.shape != b.shape:
                raise ValueError("Both frames must have the same size.")
            if args.min_motion < 0:
                raise ValueError("Minimum motion must be nonnegative.")
            # Compare sparse successful corner tracks to dense per-pixel flow, using
            # displacement in px for both.
            if args.method == "lk":
                old = cv.goodFeaturesToTrack(a, 300, .02, 7)
                if old is None:
                    raise ValueError("No trackable corners found.")
                new, status, _ = cv.calcOpticalFlowPyrLK(a, b, old, None, winSize=(21,21), maxLevel=3)
                ok = status.ravel() == 1
                vectors = new[ok, 0] - old[ok, 0]
            else:
                vectors = cv.calcOpticalFlowFarneback(a, b, None, .5, 3, 21, 3, 5, 1.2, 0).reshape(-1, 2)
            # Reject nonfinite and little-motion vectors before taking a robust median;
            # the cutoff is Euclidean pixel motion, not per-axis motion.
            norm = np.linalg.norm(vectors, axis=1)
            vectors = vectors[np.isfinite(norm) & (norm >= args.min_motion)]
            if not len(vectors):
                raise ValueError("No finite vectors pass the motion threshold.")
            print(f"{len(vectors)} vectors; median (dx,dy) px: {np.median(vectors, axis=0).round(3)}")
        else:
            left = read(args.left, cv.IMREAD_GRAYSCALE)
            right = read(args.right, cv.IMREAD_GRAYSCALE)
            if left.shape != right.shape:
                raise ValueError("Rectified images must have the same size.")
            # OpenCV stereo requires search lengths divisible by 16; centered matching
            # windows use odd sizes. Rectification itself is still the caller’s
            # responsibility.
            if args.num_disparities <= 0 or args.num_disparities % 16:
                raise ValueError("Use a positive multiple of 16 for --num-disparities.")
            if args.block % 2 == 0 or args.block < (5 if args.method == "bm" else 1):
                raise ValueError("Use an odd block size (at least 5 for BM).")
            # Only convert disparity to depth if focal length and baseline are both
            # supplied; output depth inherits the baseline’s units.
            if (args.focal is None) != (args.baseline is None):
                raise ValueError("Supply both focal and baseline for metric depth.")
            if args.focal is not None and (args.focal <= 0 or args.baseline <= 0):
                raise ValueError("Focal length and baseline must be positive.")
            d = stereo.disparity_pixels(left, right, args.num_disparities, args.block, args.method)
            region = d
            if args.roi:
                x, y, w, h = args.roi
                if x < 0 or y < 0 or w <= 0 or h <= 0 or y+h > d.shape[0] or x+w > d.shape[1]:
                    raise ValueError("ROI must be inside the left image.")
                region = d[y:y+h, x:x+w]
            if args.output:
                args.output.parent.mkdir(exist_ok=True, parents=True)
                np.save(args.output, d)
            values = region[np.isfinite(region) & (region > 0)]
            if not values.size:
                raise ValueError("No positive disparities in the selected region.")
            med = np.median(values)
            print(f"Median disparity: {med:.4f} px from {values.size}/{region.size} samples.")
            if args.focal is not None:
                print(f"Depth at median disparity: {args.focal*args.baseline/med:.4f} (baseline units)")
    except (ValueError, cv.error) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()

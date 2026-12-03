"""Camera calibration, rectification and epipolar constraints."""
import argparse
from pathlib import Path
import cv2 as cv
import numpy as np


# Build one ordered grid of planar object points; columns and rows are counts of inner corners.
# Square size determines the units of recovered translations.
def board(columns, rows, square):
    q = np.zeros((columns * rows, 3), np.float32)
    q[:, :2] = np.mgrid[:columns, :rows].T.reshape(-1, 2) * square
    return q


# Use only images with detected checkerboard corners and consistent size because each accepted view
# contributes a matching 3D grid and 2D pixel array.
def detect(folder, dimensions, square):
    xyz = board(*dimensions, square)
    views, points, size = [], [], None
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
            continue
        img = cv.imread(str(p), cv.IMREAD_GRAYSCALE)
        if img is None:
            continue
        found, corners = cv.findChessboardCorners(img, tuple(dimensions))
        if not found:
            continue
        if size is not None and size != img.shape[::-1]:
            raise ValueError(f"Image resolution changed: {p}")
        size = img.shape[::-1]
        refined = cv.cornerSubPix(img, corners, (11,11), (-1,-1),
                                  (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, .001))
        views.append(xyz.copy())
        points.append(refined)
    if len(views) < 3:
        raise ValueError("Too few successful views; check inner corners and use diverse poses.")
    return views, points, size


# The skew-symmetric matrix implements [t]_x v = t × v, used to form the essential matrix from a
# calibrated relative pose.
def cross_matrix(t):
    x, y, z = np.asarray(t).ravel()
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


# Convert between normalized camera rays and pixel coordinates: F = K2^(-T) [t]_x R K1^(-1).
def pixel_fundamental(k1, k2, rotation, translation):
    return np.linalg.inv(k2).T @ cross_matrix(translation) @ rotation @ np.linalg.inv(k1)


# Obtain rectification rotations, shifted projection matrices and Q. Zero-disparity aligns principal
# points; alpha=0 trades cropping for valid pixels.
def rectify(K1, D1, K2, D2, size, R, T):
    R1, R2, P1, P2, Q, _, _ = cv.stereoRectify(K1, D1, K2, D2, size, R, T,
                                                flags=cv.CALIB_ZERO_DISPARITY, alpha=0)
    return R1, R2, P1, P2, Q


# Build inverse maps from each rectified output pixel to its original distorted source coordinate,
# then interpolate during remap.
def rectify_image(image, K, D, R, P):
    maps = cv.initUndistortRectifyMap(K, D, R, P, image.shape[:2][::-1], cv.CV_32FC1)
    return cv.remap(image, *maps, interpolation=cv.INTER_LINEAR)


def synthetic():
    size = (640, 480)
    k = np.array([[722.0, 0, 321], [0, 718, 241], [0, 0, 1]])
    d = np.array([-.10, .015, .001, -.0015, 0])
    rig_r, _ = cv.Rodrigues(np.array([.008, -.038, .014]))
    rig_t = np.array([[-.115, .002, .004]]).T
    q = board(6,7,.0336)
    rng = np.random.default_rng(2026)
    left, right = [], []
    # Use varying board tilt and depth so calibration can separate perspective, focal lengths,
    # and lens distortion.
    for _ in range(18):
        pose = rng.uniform([-.39, -.36, -.18], [.39, .36, .18])
        t = rng.uniform([-.16, -.13, .57], [.02, .02, 1.15]).reshape(3,1)
        rb, _ = cv.Rodrigues(pose)
        # Compose board-to-left with left-to-right. Both views observe the same physical
        # board in each pair.
        other_r, _ = cv.Rodrigues(rig_r @ rb)
        other_t = rig_r @ t + rig_t
        a, _ = cv.projectPoints(q, pose, t, k, d)
        b, _ = cv.projectPoints(q, other_r, other_t, k, d)
        left.append(a)
        right.append(b)
    objs = [q.copy() for _ in left]
    # Fit intrinsics independently, then keep them fixed while estimating the relative rig pose.
    rms1, k1, d1, _, _ = cv.calibrateCamera(objs,left,size,None,None)
    rms2, k2, d2, _, _ = cv.calibrateCamera(objs,right,size,None,None)
    rms, k1, d1, k2, d2, r, t, e, f = cv.stereoCalibrate(
        objs, left, right, k1, d1, k2, d2, size, flags=cv.CALIB_FIX_INTRINSIC)
    r1, r2, p1, p2, Q = rectify(k1,d1,k2,d2,size,r,t)
    a = cv.undistortPoints(left[0], k1,d1,R=r1,P=p1).reshape(-1,2)
    b = cv.undistortPoints(right[0], k2,d2,R=r2,P=p2).reshape(-1,2)
    # Corresponding rows should agree after rectification. Also validate the unrectified
    # epipolar equation by measuring pixel-to-line distances.
    row_error = np.max(np.abs(a[:,1] - b[:,1]))
    a0 = cv.undistortPoints(left[0],k1,d1,P=k1).reshape(-1,2)
    b0 = cv.undistortPoints(right[0],k2,d2,P=k2).reshape(-1,2)
    lines = (pixel_fundamental(k1,k2,r,t) @ np.c_[a0,np.ones(len(a0))].T).T
    distances = abs(np.einsum("ij,ij->i", lines, np.c_[b0,np.ones(len(b0))])) / np.linalg.norm(lines[:,:2],axis=1)
    sample = np.zeros(size[::-1],np.uint8)
    assert rectify_image(sample,k1,d1,r1,p1).shape == sample.shape
    print(f"Mono RMS {rms1:.6f}, {rms2:.6f}; stereo RMS {rms:.6f} px.")
    print(f"Baseline {np.linalg.norm(t):.5f} m; max rectified row error {row_error:.5f} px.")
    # Check three distinct things: image fit, actual baseline vector, and row alignment; a low
    # reprojection error alone does not establish a correct rig.
    assert rms < .02 and np.linalg.norm(t-rig_t) < .001 and row_error < .02
    assert np.max(distances) < .02 and Q.shape == (4,4)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, help="Local folder of mono calibration images.")
    p.add_argument("--pattern", type=int, nargs=2, default=(6,7), metavar=("COLS","ROWS"))
    p.add_argument("--square", type=float, default=1.0, help="Use actual square size for metric translation.")
    args = p.parse_args()
    if args.images:
        if min(args.pattern) < 2 or args.square <= 0:
            p.error("Use positive square size and at least two corners per axis.")
        objs, points, size = detect(args.images,args.pattern,args.square)
        rms, k, distortion, _, _ = cv.calibrateCamera(objs,points,size,None,None)
        print(f"Matched {len(points)} views; reprojection RMS {rms:.5f} px; size {size}.")
        print("K:\n",k,"\nDistortion:",distortion.ravel())
    else:
        synthetic()

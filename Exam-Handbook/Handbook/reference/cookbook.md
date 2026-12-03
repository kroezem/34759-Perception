# Code cookbook: copy-paste snippets by task

[Start](../README.md) · [Formula sheet](formulas.md) · [Glossary](glossary.md) · [Quick lookup](quick-lookup.md)

Short, self-contained snippets in the instructors' style. Replace each `/path/to/...` with a real path. Every block on this page is run by `python tools/check_cookbook.py` against synthetic data, so the snippets are known to execute in the exam `.venv`. For the full original code, search `Weekly-Projects/*/Instructor-Solutions/code/*.py`.

**Jump to:** [Load data](#load-data) · [Image basics](#image-basics) · [Threshold and morphology](#threshold-morphology-and-counting) · [Filters by hand](#filters-by-hand) · [Edges, Hough, corners](#edges-hough-and-corners) · [Matching](#features-and-matching) · [Optical flow](#optical-flow) · [Regression and RANSAC](#regression-and-ransac) · [Template and stereo](#template-matching-and-stereo) · [Calibration](#calibration) · [Epipolar/E/F](#epipolar-geometry) · [Point clouds](#point-clouds-open3d) · [Clustering](#clustering) · [Histogram and Kalman](#histogram-and-kalman-filters) · [Classification and PCA](#classification-and-pca) · [VO and pose](#visual-odometry-and-pose) · [SLAM least squares](#slam-least-squares)

Every snippet assumes:

```python
import cv2
import numpy as np
```

## Load data

```python
img = cv2.imread("/path/to/image.png")                 # BGR uint8, None if path wrong
gray = cv2.imread("/path/to/image.png", cv2.IMREAD_GRAYSCALE)
assert img is not None and gray is not None, "check path / working directory"
print(img.shape, img.dtype, gray.min(), gray.max())

data = np.loadtxt("/path/to/data.csv", delimiter=",", ndmin=2)   # no header; add skiprows=1 if there is one
x = np.loadtxt("/path/to/lr_x.txt")                            # whitespace separated
arr = np.load("/path/to/array.npy")
```

Point clouds (`.ply`, `.pcd`, `.xyz`): quickest is `python examples/17_point_clouds.py info /path/to/cloud.ply`. In code, use `o3d.io.read_point_cloud` (see [Point clouds](#point-clouds-open3d)) or, for plain text, `np.loadtxt(path)[:, :3]`. To reuse the loader that also handles ASCII PLY without Open3D:

```python
import importlib.util, sys
spec = importlib.util.spec_from_file_location("pc", "examples/17_point_clouds.py")  # path relative to Handbook/
pc = importlib.util.module_from_spec(spec); spec.loader.exec_module(pc)
xyz, rgb = pc.load_points("/path/to/source.ply")
```

## Image basics

```python
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)          # for matplotlib
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)          # H 0..179
b, g, r = cv2.split(img)
crop = img[10:60, 20:90]                            # rows y0:y1, cols x0:x1
h, w = img.shape[:2]
small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)   # size is (width, height)
M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 1.0)  # +angle = counter-clockwise
rot = cv2.warpAffine(img, M, (w, h))
blur = cv2.GaussianBlur(gray, (5, 5), 0)
med = cv2.medianBlur(gray, 5)
mean_bgr = cv2.mean(img)[:3]
```

## Threshold, morphology and counting

```python
_, bw = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)          # > 127 -> 255
_, bw_inv = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)  # <= 127 -> 255
t_otsu, bw_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)

# Red in HSV wraps around 0/180: union of two ranges
m1 = cv2.inRange(hsv, (0, 100, 50), (10, 255, 255))
m2 = cv2.inRange(hsv, (170, 100, 50), (179, 255, 255))
red = cv2.bitwise_or(m1, m2)

k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
opened = cv2.morphologyEx(red, cv2.MORPH_OPEN, k)    # remove specks
closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k)  # fill holes

n, labels, stats, cents = cv2.connectedComponentsWithStats(closed, connectivity=8)
areas = stats[1:, cv2.CC_STAT_AREA]                  # label 0 = background
count = int((areas >= 100).sum())

contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
big = [c for c in contours if cv2.contourArea(c) > 100]
out = img.copy(); cv2.drawContours(out, big, -1, (0, 255, 0), 2)
fg = cv2.bitwise_and(img, img, mask=closed)          # keep only masked pixels
```

## Filters by hand

```python
from scipy.signal import correlate2d, convolve2d
I = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], float)
Kn = np.array([[0, 1, 1], [-1, 0, 2], [-2, -1, 0]], float)
corr = correlate2d(I, Kn, mode="valid")       # kernel as written
conv = convolve2d(I, Kn, mode="valid")        # kernel flipped both axes
assert np.isclose(conv, correlate2d(I, Kn[::-1, ::-1], mode="valid")).all()
same = cv2.filter2D(I, -1, Kn, borderType=cv2.BORDER_CONSTANT)  # filter2D = CORRELATION, zero padding
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)            # signed float output
count_ge = int((correlate2d(gray.astype(float), Kn, mode="valid") >= 80).sum())
```

## Edges, Hough and corners

```python
edges = cv2.Canny(gray, 100, 200)                              # low, high (hysteresis)
lines = cv2.HoughLines(edges, 1, np.pi / 180, 150)             # rho px, theta rad, votes
n_lines = 0 if lines is None else len(lines)                   # each row: [[rho, theta]]
segs = cv2.HoughLinesP(edges, 1, np.pi / 180, 50, minLineLength=30, maxLineGap=5)
circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1, minDist=20,
                           param1=100, param2=30, minRadius=5, maxRadius=60)
n_circles = 0 if circles is None else circles.shape[1]         # rows: (x, y, r)

# Harris exactly as in the Week 2 instructor notebook
dst = cv2.cornerHarris(np.float32(gray), 2, 3, 0.04)           # blockSize, Sobel ksize, k
n_harris = int((dst > 0.01 * dst.max()).sum())                 # pixel count above threshold
corners = cv2.goodFeaturesToTrack(gray, 50, 0.01, 20)          # Shi-Tomasi: max, quality, minDist
```

## Features and matching

```python
img1 = cv2.imread("/path/to/object.png", cv2.IMREAD_GRAYSCALE)
img2 = cv2.imread("/path/to/scene.png", cv2.IMREAD_GRAYSCALE)
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(img1, None)
kp2, des2 = sift.detectAndCompute(img2, None)

bf = cv2.BFMatcher(cv2.NORM_L2)                       # ORB: cv2.NORM_HAMMING
good = [m for m, n in (p for p in bf.knnMatch(des1, des2, k=2) if len(p) == 2)
        if m.distance < 0.75 * n.distance]            # Lowe ratio test
cross = sorted(cv2.BFMatcher(cv2.NORM_L2, crossCheck=True).match(des1, des2), key=lambda m: m.distance)

flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=50))  # kd-tree (SIFT only)
pts1 = np.float32([kp1[m.queryIdx].pt for m in good])  # queryIdx -> image 1
pts2 = np.float32([kp2[m.trainIdx].pt for m in good])  # trainIdx -> image 2
if len(good) >= 4:
    H, inl = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    print("homography inliers", int(inl.sum()), "of", len(good))

orb = cv2.ORB_create(1000)
kpo, deso = orb.detectAndCompute(img1, None)
vis = cv2.drawMatches(img1, kp1, img2, kp2, good[:50], None, flags=2)
```

## Optical flow

```python
prev = cv2.imread("/path/to/frame1.png", cv2.IMREAD_GRAYSCALE)
nxt = cv2.imread("/path/to/frame2.png", cv2.IMREAD_GRAYSCALE)
p0 = cv2.goodFeaturesToTrack(prev, 200, 0.01, 7)                       # (N,1,2) float32
p1, st, err = cv2.calcOpticalFlowPyrLK(prev, nxt, p0, None, winSize=(21, 21), maxLevel=3)
ok = st.ravel() == 1
d = (p1 - p0).reshape(-1, 2)[ok]                                       # new - old, (dx, dy)
mag = np.linalg.norm(d, axis=1)
print("max |dx|", np.abs(d[:, 0]).max(), "largest motion", mag.max())

flow = cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0)  # (H,W,2): dx, dy
mag_d, ang_d = cv2.cartToPolar(flow[..., 0], flow[..., 1])              # angle in radians
```

## Regression and RANSAC

```python
x = np.array([0, 1, 2, 3, 4, 5], float); y = 2 + 0.5 * x; y[4] = 20     # one outlier
A = np.c_[x, np.ones_like(x)]
(slope, intercept), *_ = np.linalg.lstsq(A, y, rcond=None)
coef = np.polyfit(x, y, 2)                                             # highest power first

from sklearn.linear_model import LinearRegression, RANSACRegressor
lr = LinearRegression().fit(x.reshape(-1, 1), y)                       # X must be 2D
print(lr.coef_[0], lr.intercept_)
rs = RANSACRegressor(random_state=0).fit(x.reshape(-1, 1), y)          # Week 6 Ex 3
print(rs.estimator_.coef_[0], rs.estimator_.intercept_, rs.inlier_mask_)

from sklearn.preprocessing import PolynomialFeatures
Xp = PolynomialFeatures(degree=3).fit_transform(x.reshape(-1, 1))      # [1, x, x^2, x^3]
mse = np.mean((y - lr.predict(x.reshape(-1, 1))) ** 2)
```

## Template matching and stereo

```python
scene = cv2.imread("/path/to/scene.png", cv2.IMREAD_GRAYSCALE)
tmpl = cv2.imread("/path/to/patch.png", cv2.IMREAD_GRAYSCALE)
res = cv2.matchTemplate(scene, tmpl, cv2.TM_SQDIFF)
mn, mx, mn_loc, mx_loc = cv2.minMaxLoc(res)
top_left = mn_loc                      # SQDIFF -> min; CCORR_NORMED / CCOEFF_NORMED -> max_loc
th, tw = tmpl.shape

# Manual SAD disparity for one patch (signed arithmetic!)
L = cv2.imread("/path/to/left.png", cv2.IMREAD_GRAYSCALE).astype(np.int32)
R = cv2.imread("/path/to/right.png", cv2.IMREAD_GRAYSCALE).astype(np.int32)
y0, y1, x0, x1 = 20, 40, 60, 80
sad = [np.abs(L[y0:y1, x0:x1] - R[y0:y1, x0 - d:x1 - d]).sum() for d in range(0, 25)]
d_best = int(np.argmin(sad))
f_px, B_m = 520.0, 0.14
Z = f_px * B_m / d_best if d_best > 0 else np.inf

stereo = cv2.StereoBM_create(numDisparities=64, blockSize=15)          # %16, odd
disp = stereo.compute(L.astype(np.uint8), R.astype(np.uint8)).astype(np.float32) / 16.0
sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=64, blockSize=5)
disp2 = sgbm.compute(L.astype(np.uint8), R.astype(np.uint8)).astype(np.float32) / 16.0
valid = disp > 0
depth = np.zeros_like(disp); depth[valid] = f_px * B_m / disp[valid]
```

## Calibration

```python
import glob
pattern = (7, 6)                                            # INNER corners (cols, rows)
objp = np.zeros((pattern[0] * pattern[1], 3), np.float32)
objp[:, :2] = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2) * 0.025  # square size (m)
objpoints, imgpoints = [], []
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
for fn in sorted(glob.glob("/path/to/calib/*.png")):
    g = cv2.imread(fn, cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCorners(g, pattern, None)
    if ok:
        objpoints.append(objp)
        imgpoints.append(cv2.cornerSubPix(g, c, (11, 11), (-1, -1), crit))
if objpoints:
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, g.shape[::-1], None, None)
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, g.shape[::-1], 1, g.shape[::-1])
    und = cv2.undistort(g, K, dist, None, newK)
    print("RMS reprojection error (px)", rms, "\nK=\n", K, "\ndist (k1,k2,p1,p2,k3)", dist.ravel())
```

## Epipolar geometry

```python
# pts1, pts2: (N,2) float32 matched points (see Features and matching)
F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)   # pts2^T F pts1 = 0
if F is not None and F.shape == (3, 3):
    in1, in2 = pts1[mask.ravel() == 1], pts2[mask.ravel() == 1]
    lines2 = cv2.computeCorrespondEpilines(in1.reshape(-1, 1, 2), 1, F).reshape(-1, 3)  # in image 2
    lines1 = cv2.computeCorrespondEpilines(in2.reshape(-1, 1, 2), 2, F).reshape(-1, 3)  # in image 1
    # lines are already normalised: a^2 + b^2 = 1, so |a x + b y + c| is the pixel distance
    err = np.abs(np.sum(lines2[:, :2] * in2, axis=1) + lines2[:, 2])
    print("mean point-to-epiline distance (px)", err.mean())
    print("rank", np.linalg.matrix_rank(F), "singular values", np.linalg.svd(F)[1])

Kc = np.array([[700, 0, 320], [0, 700, 240], [0, 0, 1]], float)
E, emask = cv2.findEssentialMat(pts1, pts2, Kc, cv2.RANSAC, 0.999, 1.0)
if E is not None and E.shape == (3, 3):
    n_in, Rr, tr, pmask = cv2.recoverPose(E, pts1, pts2, Kc)   # tr is a UNIT vector (no scale)
    P1 = Kc @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = Kc @ np.hstack([Rr, tr])
    Xh = cv2.triangulatePoints(P1, P2, pts1.T, pts2.T)
    X3 = (Xh[:3] / Xh[3]).T
```

## Point clouds (Open3D)

```python
import copy
import open3d as o3d
reg = o3d.pipelines.registration
source = o3d.io.read_point_cloud("/path/to/source.ply")     # .ply / .pcd
target = o3d.io.read_point_cloud("/path/to/target.ply")
xyz = np.asarray(source.points)                               # (N,3) NumPy view

def preprocess(pcd, voxel):                                   # Week 5 instructor recipe
    down = pcd.voxel_down_sample(voxel)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
    fpfh = reg.compute_fpfh_feature(down, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))
    return down, fpfh

voxel = 0.05
s_down, s_f = preprocess(source, voxel)
t_down, t_f = preprocess(target, voxel)
thr = 1.5 * voxel
glob_res = reg.registration_ransac_based_on_feature_matching(
    s_down, t_down, s_f, t_f, True, thr,
    reg.TransformationEstimationPointToPoint(False), 3,
    [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(thr)],
    reg.RANSACConvergenceCriteria(100000, 0.999))
icp = reg.registration_icp(s_down, t_down, thr, glob_res.transformation,
                           reg.TransformationEstimationPointToPlane())   # or PointToPoint()
print("fitness", icp.fitness, "inlier_rmse", icp.inlier_rmse, "\n", icp.transformation)
ev = reg.evaluate_registration(source, target, 0.02, np.eye(4))
aligned = copy.deepcopy(source).transform(icp.transformation)            # transform() mutates

plane, inliers = source.segment_plane(distance_threshold=0.01, ransac_n=3, num_iterations=1000)
labels = np.array(source.cluster_dbscan(eps=0.05, min_points=10))       # -1 = noise
n_clusters = labels.max() + 1
```

RGB-D to point cloud (Week 5 Exercise 2):

```python
color = o3d.io.read_image("/path/to/color.jpg")
depth = o3d.io.read_image("/path/to/depth.png")
rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(color, depth, convert_rgb_to_intensity=True)
cam = o3d.camera.PinholeCameraIntrinsic(o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault)
pcd = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, cam)
pcd.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])   # flip for viewing
```

## Clustering

```python
from sklearn.cluster import KMeans, DBSCAN, MeanShift, estimate_bandwidth
from sklearn.metrics import silhouette_score
X = np.loadtxt("/path/to/clusters.txt", ndmin=2)
inertias = {k: KMeans(n_clusters=k, n_init=10, random_state=0).fit(X).inertia_ for k in range(1, 9)}
sil = {k: silhouette_score(X, KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)) for k in range(2, 9)}
km = KMeans(n_clusters=3, init="random", n_init=10, max_iter=300, tol=1e-4, random_state=0).fit(X)  # Week 6 style
db = DBSCAN(eps=0.5, min_samples=5).fit(X)
n_db = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0); n_noise = int((db.labels_ == -1).sum())
bw = estimate_bandwidth(X, quantile=0.2)
ms = MeanShift(bandwidth=bw).fit(X); n_ms = len(ms.cluster_centers_)
```

## Histogram and Kalman filters

```python
from scipy import ndimage
world = ["green", "red", "red", "green", "green"]
p = np.ones(5) / 5
def sense(p, z, p_hit=0.6, p_miss=0.2):                     # Week 7 instructor
    q = np.array([p[i] * (p_hit if z == world[i] else p_miss) for i in range(len(p))])
    return q / q.sum()
def move(p, U, kernel=(0.1, 0.8, 0.1)):                      # cyclic world
    return ndimage.convolve1d(np.roll(p, U), kernel, mode="wrap")
for z, u in zip(["red", "green"], [1, 1]):
    p = move(sense(p, z), u)

# Matrix Kalman (instructor order: update, then predict)
x = np.array([[0.], [0.]]); P = np.eye(2) * 1000
F = np.array([[1., 1.], [0., 1.]]); H = np.array([[1., 0.]]); R = np.array([[1.]]); Q = np.zeros((2, 2))
I = np.eye(2)
for z in [1, 2.1, 2.9, 4.1, 5.0, 5.9, 7.1, 8.1]:
    y = np.array([[z]]) - H @ x
    S = H @ P @ H.T + R
    K = P @ H.T @ np.linalg.inv(S)
    x = x + K @ y
    P = (I - K @ H) @ P
    x = F @ x; P = F @ P @ F.T + Q                           # predict; skip update when no detection
```

## Classification and PCA

```python
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
X, y = datasets.load_iris(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
sc = StandardScaler().fit(Xtr)                              # fit on TRAIN only
pca = PCA(n_components=0.95).fit(sc.transform(Xtr))        # keep 95% variance
print("components", pca.n_components_, "ratios", pca.explained_variance_ratio_)
Ztr, Zte = pca.transform(sc.transform(Xtr)), pca.transform(sc.transform(Xte))
svm = SVC(kernel="rbf", gamma=0.7, C=1.0).fit(Ztr, ytr)    # Week 8 instructor settings
print("test acc", svm.score(Zte, yte))
knn = KNeighborsClassifier(n_neighbors=5).fit(Ztr, ytr)
cm = confusion_matrix(yte, knn.predict(Zte))
grid = GridSearchCV(SVC(kernel="rbf", gamma=0.7), {"C": np.logspace(-3, 3, 7)}, cv=5).fit(Ztr, ytr)
pca_full = PCA().fit(X); cum = np.cumsum(pca_full.explained_variance_ratio_)
n95 = int(np.searchsorted(cum, 0.95) + 1)
```

## Visual odometry and pose

```python
# 3D-2D (Week 9 instructor): landmarks_3d (N,3), pts_2d (N,2), K
K9 = np.array([[718.856, 0, 607.1928], [0, 718.856, 185.2157], [0, 0, 1]])
rng = np.random.default_rng(0)
landmarks_3d = rng.uniform([-5, -2, 8], [5, 2, 30], (60, 3))
rvec_true, tvec_true = np.array([0.0, 0.05, 0.0]), np.array([0.2, 0.0, -1.0])
pts_2d, _ = cv2.projectPoints(landmarks_3d, rvec_true, tvec_true, K9, None)
pts_2d = pts_2d.reshape(-1, 2)
ok, rvec, tvec, inliers = cv2.solvePnPRansac(landmarks_3d, pts_2d, K9, None)
Rm, _ = cv2.Rodrigues(rvec)                 # world -> camera
R_world = Rm.T                              # camera orientation in world
cam_pos = (-Rm.T @ tvec).ravel()            # camera position in world
rvec_world, _ = cv2.Rodrigues(R_world)      # axis-angle (axis * angle in rad)
angle_deg = np.degrees(np.linalg.norm(rvec_world))

# compose relative motions: T_20 = T_21 @ T_10 (4x4, frame-0 coords -> frame-2 coords)
def T(R, t):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = np.ravel(t); return M
T_10 = T(Rm, tvec); T_21 = T(np.eye(3), [0, 0, -1])
T_20 = T_21 @ T_10
C2_in_0 = -T_20[:3, :3].T @ T_20[:3, 3]
```

## SLAM least squares

```python
A = np.array([[1, 0, 0, 0], [-1, 1, 0, 0], [0, -1, 1, 0],
              [1, 0, 0, -1], [0, 1, 0, -1], [0, 0, 1, -1]], float)   # unknowns X0 X1 X2 L0
b = np.array([-3, 5, 3, -10, -5, -1], float)
W = np.diag([1, 1, 1, 1, 1, 5])                                       # weights = 1/variance
x_ls = np.linalg.solve(A.T @ A, A.T @ b)                               # [-3, 2.125, 5.5, 6.875]
x_wls = np.linalg.solve(A.T @ W @ A, A.T @ W @ b)                      # [-3, 2.18, 5.71, 6.82]
```

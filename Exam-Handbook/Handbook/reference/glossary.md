# Glossary A–Z: every course term, one line, one link

[Start](../README.md) · [Formula sheet](formulas.md) · [Code cookbook](cookbook.md) · [Quick lookup](quick-lookup.md)

Use `Cmd+F` on this page. Wk = lecture week. Links go to the section that explains the term.

[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [Q](#q) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [Y](#y)

## A
- **Accuracy:** correct predictions / total. Wk 8 → [formulas §11](formulas.md#11-classification-pca-detection)
- **Adaptive threshold:** threshold computed per neighbourhood; for uneven lighting. Wk 1 → [topic 01](../topics/01-image-processing.md#segmentation-and-counting)
- **Aperture problem:** on a straight edge only the motion normal to it is observable. Wk 2 → [topic 02](../topics/02-features-and-motion.md#optical-flow)
- **Attraction basin:** region whose mean-shift trajectories end at the same mode = one cluster. Wk 6 → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **Axis–angle / rotation vector:** `rvec = θ·k`; minimal, no gimbal lock; `cv2.Rodrigues`. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#rotation-representations-slide-table)

## B
- **Bag of words (visual):** quantise descriptors into a vocabulary; compare histograms for loop closure. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)
- **Bandwidth:** mean-shift kernel radius h. Wk 6 → [topic 07](../topics/07-clustering-regression.md#pick-a-clusterer)
- **Barrel / pincushion distortion:** radial distortion with magnification falling / rising with radius. Wk 4 → [topic 05](../topics/05-calibration-epipolar.md#theory-checklist)
- **Baseline:** line (distance B) between the two camera centres. Wk 3 → [topic 04](../topics/04-stereo-vision.md#theory-checklist)
- **Bayer filter (CFA):** RGB mosaic over the sensor, 2× green; demosaicing. Wk 1 → [topic 01](../topics/01-image-processing.md#theory-checklist)
- **Bayes rule:** posterior ∝ likelihood × prior, normalised by the evidence. Wk 7 → [formulas §10](formulas.md#10-state-estimation)
- **Block matching (SAD/SSD/NCC):** window comparison along the epipolar line. Wk 3 → [topic 04](../topics/04-stereo-vision.md#local-and-global-correspondence)
- **Border point:** DBSCAN point within ε of a core point but not core itself. Wk 6 → [topic 07](../topics/07-clustering-regression.md#pick-a-clusterer)
- **Brightness constancy:** `I(x,y,t) = I(x+dx, y+dy, t+dt)` → `Ix u + Iy v + It = 0`. Wk 2/9 → [formulas §2](formulas.md#2-edges-features-and-optical-flow)
- **Bundle adjustment (BA):** jointly refine poses + 3D points by minimising reprojection error (LM, sparse). Wk 9/10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)

## C
- **Camera centre:** `C = −Rᵀt`. Wk 4 → [formulas §5](formulas.md#5-camera-model-and-calibration)
- **Canny:** smooth → gradient → NMS → double threshold → hysteresis. Wk 2 → [topic 02](../topics/02-features-and-motion.md#theory-checklist)
- **Closing:** dilate then erode; fills small holes. Wk 1 → [topic 01](../topics/01-image-processing.md#theory-checklist)
- **Connected components:** label groups of connected pixels (4- or 8-connectivity). Wk 1 → [topic 01](../topics/01-image-processing.md#segmentation-and-counting)
- **Convolution vs correlation:** convolution flips the kernel 180°; `filter2D` correlates. Wk 1 → [topic 01](../topics/01-image-processing.md#filtering)
- **Core point:** DBSCAN point with ≥ MinPts in its ε-ball (incl. itself). Wk 6 → [topic 07](../topics/07-clustering-regression.md#pick-a-clusterer)
- **Co-visibility graph:** keyframes linked when they observe the same map points (ORB-SLAM). Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)
- **Cross-check (mutual) matching:** keep a match only if it is best in both directions. Wk 2 → [topic 02](../topics/02-features-and-motion.md#descriptor-matching)
- **Curse of dimensionality:** data become sparse in high dimensions → reduce with PCA. Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)

## D
- **DBSCAN:** density-based clustering (ε, MinPts), arbitrary shapes, noise label −1. Wk 6 → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **Degrees of freedom (P 11, H 8, F 7, E 5, pose 6):** → [formulas §7](formulas.md#7-degrees-of-freedom-and-minimal-samples)
- **Depth Anything V2:** monocular network giving **relative** depth only. Wk 4 → [topic 11](../topics/11-learned-methods.md#geometry-calibration-and-depth)
- **Dilation / erosion:** grow / shrink white regions. Wk 1 → [topic 01](../topics/01-image-processing.md#theory-checklist)
- **Disparity:** `d = xL − xR`; `Z = fB/d`. Wk 3 → [topic 04](../topics/04-stereo-vision.md#rectification-and-disparity)
- **Distortion (k1, k2, k3, p1, p2):** radial + tangential lens model. Wk 4 → [formulas §5](formulas.md#5-camera-model-and-calibration)
- **Distortion (k-means):** sum of squared distances to the assigned centres = inertia. Wk 6 → [formulas §9](formulas.md#9-regression-and-clustering)
- **DLT (Direct Linear Transform):** stack 2 equations per correspondence, `Ap = 0`, SVD. Wk 4 → [topic 05](../topics/05-calibration-epipolar.md#theory-checklist)
- **DoG (difference of Gaussians):** approximates LoG; SIFT keypoints are DoG extrema across scale. Wk 2 → [topic 02](../topics/02-features-and-motion.md#theory-checklist)
- **Drift:** accumulated VO error from chaining transforms. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#relative-pose-details)
- **Dynamic programming (stereo):** global optimisation along each scanline. Wk 3 → [topic 04](../topics/04-stereo-vision.md#theory-checklist)

## E
- **EKF / UKF:** nonlinear Kalman via Jacobians / sigma points. Wk 7 → [topic 08](../topics/08-state-estimation.md#theory-checklist)
- **Elbow method:** pick k where distortion stops dropping quickly. Wk 6 → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **Epipolar line / plane / epipole:** → [topic 04](../topics/04-stereo-vision.md#theory-checklist), conventions → [topic 05](../topics/05-calibration-epipolar.md#fundamental-and-essential-matrices)
- **EPnP:** PnP for n ≥ 4 with virtual control points. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#relative-pose-details)
- **Essential matrix E:** `E = [t]×R`, rank 2, 5 DoF, calibrated coordinates. Wk 4 → [topic 05](../topics/05-calibration-epipolar.md#fundamental-and-essential-matrices)
- **Essential graph:** sparse pose graph ORB-SLAM optimises at loop closure. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)
- **Evidence p(z):** normaliser of Bayes rule (0.36 in the slide example). Wk 7 → [topic 08](../topics/08-state-estimation.md#gaussian-fusion-and-slide-examples)
- **Extrinsics / intrinsics:** pose R, t / K (f, principal point, skew). Wk 4 → [topic 05](../topics/05-calibration-epipolar.md#theory-checklist)

## F
- **Farnebäck flow:** dense optical flow `(H, W, 2)`. Wk 2 → [topic 02](../topics/02-features-and-motion.md#optical-flow)
- **Fitness / inlier RMSE:** Open3D registration quality metrics. Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#icp-loop-and-alignment-metrics)
- **FPFH / PFH:** 3D histogram descriptors from normal angles; FPFH is the fast version. Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#theory-checklist)
- **Front end / back end:** data association + loop detection / state estimation + optimisation. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)
- **Fundamental matrix F:** pixel-level epipolar constraint, rank 2, 7 DoF, 8-point algorithm. Wk 4 → [topic 05](../topics/05-calibration-epipolar.md#fundamental-and-essential-matrices)

## G
- **Gauss–Newton / Levenberg–Marquardt / gradient descent:** → [topic 10](../topics/10-visual-odometry-slam.md#non-linear-least-squares)
- **Gaussian fusion:** product of two Gaussians (KF update). Wk 7 → [topic 08](../topics/08-state-estimation.md#gaussian-fusion-and-slide-examples)
- **GeoCalib:** single-image calibration via up-vector and latitude fields + differentiable LM. Wk 4 → [topic 11](../topics/11-learned-methods.md#geocalib-single-image-calibration)
- **Gimbal lock:** Euler-angle singularity. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#rotation-representations-slide-table)
- **Global vs local registration:** descriptors + RANSAC vs ICP. Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#choose-global-vs-local)
- **Global vs local stereo:** energy minimisation vs window matching. Wk 3 → [topic 04](../topics/04-stereo-vision.md#theory-checklist)
- **Graph-based SLAM:** nodes = poses/landmarks, edges = odometry/observations ("springs"). Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#graphs-and-weighted-least-squares)
- **Graph cuts:** whole-image global stereo optimisation. Wk 3 → [topic 04](../topics/04-stereo-vision.md#theory-checklist)

## H
- **Hamming distance:** for binary descriptors (ORB, BRIEF). Wk 2 → [topic 02](../topics/02-features-and-motion.md#descriptor-matching)
- **Harris corner:** structure tensor, `R = det − k·trace²`. Wk 2 → [topic 02](../topics/02-features-and-motion.md#corners-and-scale)
- **Histogram filter:** discrete Bayes filter, multimodal, cost mᵈ. Wk 7 → [topic 08](../topics/08-state-estimation.md#histogram-update-and-prediction)
- **HOG:** histogram-of-oriented-gradients features (sliding window + SVM). Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)
- **Homography H:** plane-to-plane (or pure rotation) map, 8 DoF, 4 points. Wk 4 → [topic 05](../topics/05-calibration-epipolar.md#theory-checklist)
- **Hough transform:** voting in (ρ, θ) or (a, b, r). Wk 2 → [topic 02](../topics/02-features-and-motion.md#edges-and-hough-voting)
- **HSV:** hue/saturation/value; OpenCV H 0–179. Wk 1 → [formulas §1](formulas.md#1-image-processing)
- **Hysteresis:** Canny keeps weak edges connected to strong ones. Wk 2 → [topic 02](../topics/02-features-and-motion.md#edges-and-hough-voting)

## I
- **ICP:** iterate nearest neighbours + Kabsch; point-to-point / point-to-plane. Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#icp-loop-and-alignment-metrics)
- **IMU:** fast, noisy inertial sensor; gives metric scale and gravity to VIO. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#visual-inertial-odometry-vio)
- **Innovation:** `y = z − Hx⁻`. Wk 7 → [topic 08](../topics/08-state-estimation.md#matrix-kalman)
- **Instance / semantic segmentation:** per-object masks / per-pixel class. Wk 8 → [topic 11](../topics/11-learned-methods.md#state-estimation-and-detection)
- **IoU:** intersection / union of boxes. Wk 8 → [formulas §11](formulas.md#11-classification-pca-detection)

## K
- **Kabsch / Procrustes:** SVD rigid fit, `R = VUᵀ` (see slide caveat). Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#kabsch--procrustes-correct-form)
- **Kalman filter / gain:** → [topic 08](../topics/08-state-estimation.md#matrix-kalman)
- **KalmanNet:** RNN estimates the Kalman gain. Wk 7 → [topic 11](../topics/11-learned-methods.md#state-estimation-and-detection)
- **Kd-tree:** space-partitioning tree for nearest-neighbour search (SIFT matching, ICP). Wk 2/5 → [topic 02](../topics/02-features-and-motion.md#theory-checklist)
- **Kernel trick:** implicit high-dimensional mapping (linear, polynomial, RBF). Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)
- **Keyframe:** selected frame kept for optimisation. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)
- **k-means:** → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **kNN classifier:** vote of k nearest samples, `P = kj/K`. Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)

## L
- **Laplacian of Gaussian (LoG):** second-derivative edge detector (zero crossings). Wk 2 → [topic 02](../topics/02-features-and-motion.md#edges-and-hough-voting)
- **LightGlue / LoFTR / SuperPoint / RAFT:** learned matching / detector-free matching / learned keypoints / dense flow. Wk 2 → [topic 11](../topics/11-learned-methods.md#features-matching-and-flow)
- **Locally weighted regression:** many local linear fits. Wk 6 → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **Loop closure:** recognising a revisited place; adds a constraint that removes drift. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#vo-vs-sfm-vs-slam)
- **Loosely vs tightly coupled VIO:** → [topic 10](../topics/10-visual-odometry-slam.md#visual-inertial-odometry-vio)
- **Lucas–Kanade:** sparse flow, constant motion in a window, least squares. Wk 2/9 → [topic 02](../topics/02-features-and-motion.md#optical-flow)

## M
- **Mahalanobis / Manhattan distance:** alternative kNN metrics. Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)
- **Margin / support vectors:** SVM boundary set by the closest samples. Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)
- **Mean shift:** mode-seeking clustering; no k, needs bandwidth. Wk 6 → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **Median filter:** non-linear, removes salt-and-pepper noise. Wk 1 → [topic 01](../topics/01-image-processing.md#filtering)
- **MSE:** mean squared error. Wk 6 → [formulas §3](formulas.md#3-fitting-and-ransac)
- **MSCKF / OKVIS / ROVIO / VINS-Mono:** VIO systems → [topic 10](../topics/10-visual-odometry-slam.md#visual-inertial-odometry-vio)

## N
- **NCC:** normalised cross-correlation (max is best). Wk 3 → [formulas §4](formulas.md#4-stereo)
- **NMS (non-maximum suppression):** Canny edge thinning; detection duplicate removal. Wk 2/8 → [formulas §11](formulas.md#11-classification-pca-detection)
- **Normalised DLT:** zero-mean, mean distance √2 before DLT. Wk 4 → [formulas §5](formulas.md#5-camera-model-and-calibration)
- **Normal (surface):** smallest-eigenvalue PCA eigenvector. Wk 8 → [topic 09](../topics/09-classification-pca.md#pca-which-eigenvector)

## O
- **One-stage / two-stage detector:** YOLO / Faster R-CNN. Wk 8 → [topic 11](../topics/11-learned-methods.md#state-estimation-and-detection)
- **One-vs-all / one-vs-one:** multi-class SVM strategies. Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)
- **Opening:** erode then dilate; removes specks. Wk 1 → [topic 01](../topics/01-image-processing.md#theory-checklist)
- **Optical flow:** apparent motion field. Wk 2 → [topic 02](../topics/02-features-and-motion.md#optical-flow)
- **ORB:** FAST + rotated BRIEF binary descriptor. Wk 2 → [topic 02](../topics/02-features-and-motion.md#corners-and-scale)
- **ORB-SLAM:** tracking / local mapping / loop closing threads. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)
- **Otsu:** automatic threshold minimising intra-class variance. Wk 1 → [topic 01](../topics/01-image-processing.md#theory-checklist)

## P
- **P3P:** PnP from 3 points via cosine law, up to 4 solutions. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#relative-pose-details)
- **Particle filter:** weighted samples, resampling, multimodal. Wk 7 → [topic 08](../topics/08-state-estimation.md#theory-checklist)
- **PCA:** eigenvectors of the covariance; keep ~95% variance. Wk 8 → [topic 09](../topics/09-classification-pca.md#pca-which-eigenvector)
- **Pinhole model:** `u = fX/Z + cx`. Wk 1/4 → [formulas §5](formulas.md#5-camera-model-and-calibration)
- **PnP:** pose from 3D–2D correspondences (`solvePnPRansac`). Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#pick-the-relative-pose-estimator-by-available-observations)
- **Point-to-plane ICP:** residual projected on the target normal. Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#icp-loop-and-alignment-metrics)
- **Polynomial regression:** extra `xⁿ` columns, degree by cross-validation. Wk 6 → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **Pose:** rotation + translation (6 DoF). Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#theory-checklist)
- **Precision / recall:** TP/(TP+FP) / TP/(TP+FN). Wk 8 → [formulas §11](formulas.md#11-classification-pca-detection)
- **Projection matrix P:** `K[R|t]`, 11 DoF. Wk 4 → [formulas §5](formulas.md#5-camera-model-and-calibration)

## Q
- **Q (process noise) / R (measurement noise):** Kalman tuning. Wk 7 → [topic 08](../topics/08-state-estimation.md#matrix-kalman)
- **Q matrix (stereo):** `reprojectImageTo3D` disparity-to-depth matrix. Wk 3/4 → [topic 04](../topics/04-stereo-vision.md#local-and-global-correspondence)
- **Quaternion:** 4-number rotation, `q ≡ −q`. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#rotation-representations-slide-table)

## R
- **RAFT-Stereo:** learned matching cost + optimiser; still needs rectification, f and B. Wk 4 → [topic 11](../topics/11-learned-methods.md#geometry-calibration-and-depth)
- **RANSAC:** sample, fit, count inliers; `N = log(1−p)/log(1−wˢ)`. Wk 2 → [topic 03](../topics/03-robust-fitting.md#ransac-loop)
- **Ratio test:** `d1 < 0.75–0.8·d2`. Wk 2 → [topic 02](../topics/02-features-and-motion.md#descriptor-matching)
- **Rectification (stereo):** warp so epipolar lines are horizontal rows. Wk 3/4 → [topic 05](../topics/05-calibration-epipolar.md#rectify-a-stereo-rig)
- **Rectification (non-linear filter):** `max(f, 0)` / ReLU. Wk 1 → [topic 01](../topics/01-image-processing.md#theory-checklist)
- **Reprojection error:** pixel distance between observed and projected points. Wk 4/9 → [formulas §12](formulas.md#12-visual-odometry-and-slam)
- **Rodrigues formula:** axis-angle ↔ rotation matrix. Wk 9/10 → [formulas §12](formulas.md#12-visual-odometry-and-slam)

## S
- **Scale ambiguity (monocular):** t from E only up to scale. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#relative-pose-details)
- **Scale space:** detect features across Gaussian blur levels / octaves. Wk 2 → [topic 02](../topics/02-features-and-motion.md#theory-checklist)
- **SfM vs VO vs SLAM:** → [topic 10](../topics/10-visual-odometry-slam.md#vo-vs-sfm-vs-slam)
- **Shape features (linearity/planarity/scattering):** from PCA eigenvalues. Wk 8 → [formulas §8](formulas.md#8-point-clouds-and-registration)
- **Shi–Tomasi:** `min(λ1, λ2)`, `goodFeaturesToTrack`. Wk 2 → [topic 02](../topics/02-features-and-motion.md#corners-and-scale)
- **SIFT:** DoG scale space, 36-bin orientation, 128-D descriptor, L2. Wk 2 → [topic 02](../topics/02-features-and-motion.md#theory-checklist)
- **Silhouette:** `(b−a)/max(a,b)`. Wk 6 → [topic 07](../topics/07-clustering-regression.md#theory-checklist)
- **Sliding window detection:** classify many windows over an image pyramid. Wk 8 → [topic 09](../topics/09-classification-pca.md#theory-checklist)
- **Sobel:** 3×3 derivative kernels. Wk 2 → [formulas §2](formulas.md#2-edges-features-and-optical-flow)
- **Soft constraints (stereo):** similarity, uniqueness, ordering, disparity gradient. Wk 3 → [topic 04](../topics/04-stereo-vision.md#theory-checklist)
- **Sparse bundle adjustment:** BA exploiting the sparse Jacobian. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems)
- **Spin image:** 2D histogram spun around a point's normal. Wk 5 → [topic 06](../topics/06-point-cloud-registration.md#theory-checklist)
- **StereoBM / StereoSGBM:** OpenCV block matching; output ÷ 16. Wk 3 → [topic 04](../topics/04-stereo-vision.md#local-and-global-correspondence)
- **Structure tensor:** Harris matrix of gradient products (not the Hessian). Wk 2 → [practice crosswalk](../practice/past-exam-crosswalk.md#three-traps-in-the-notes)
- **SVM:** max-margin classifier, C and kernel. Wk 8 → [topic 09](../topics/09-classification-pca.md#fit-features-and-choose-classifiers)

## T
- **Template matching:** `matchTemplate`; top-left; min for SQDIFF. Wk 3 → [topic 04](../topics/04-stereo-vision.md#template-matching-find-a-known-patch)
- **Total least squares:** perpendicular residuals, SVD. Wk 2 → [topic 03](../topics/03-robust-fitting.md#pick-the-residual-before-the-algorithm)
- **Total probability:** prediction step sums over previous states. Wk 7 → [formulas §10](formulas.md#10-state-estimation)
- **Triangulation:** 3D point from two views (`triangulatePoints`). Wk 9 → [cookbook](cookbook.md#epipolar-geometry)

## U
- **Uniqueness / ordering constraints:** → [topic 04](../topics/04-stereo-vision.md#theory-checklist)
- **Up-vector / latitude field:** GeoCalib outputs. Wk 4 → [topic 11](../topics/11-learned-methods.md#geocalib-single-image-calibration)

## V
- **VIO:** visual–inertial odometry. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#visual-inertial-odometry-vio)
- **Visual odometry (2D–2D, 3D–2D, 3D–3D):** → [topic 10](../topics/10-visual-odometry-slam.md#pick-the-relative-pose-estimator-by-available-observations)
- **Voxel down-sampling:** one point per voxel; sets the FPFH/normal radii in Week 5. → [formulas §8](formulas.md#8-point-clouds-and-registration)

## W
- **Weighted least squares:** `(AᵀWA)⁻¹AᵀWb`, W = 1/variance. Wk 10 → [topic 10](../topics/10-visual-odometry-slam.md#1d-linear-slam-worked-example-slides)
- **Windowed BA:** BA over the last few frames in VO. Wk 9 → [topic 10](../topics/10-visual-odometry-slam.md#relative-pose-details)

## Y
- **YOLO:** one-stage CNN detector. Wk 8 → [topic 11](../topics/11-learned-methods.md#state-estimation-and-detection)

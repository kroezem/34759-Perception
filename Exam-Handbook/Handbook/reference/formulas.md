# Formula sheet: every equation in one place

[Start](../README.md) · [Glossary](glossary.md) · [Code cookbook](cookbook.md) · [Calculators](../examples/18_calculators.py)

Grouped by course week. Every worked number below was checked by running code. To compute instead of reading, use `python examples/18_calculators.py <cmd>` (from `Handbook/`). The commands are listed at [the bottom](#calculator-commands).

**Jump to:** [Image](#1-image-processing) · [Edges/features/flow](#2-edges-features-and-optical-flow) · [Fitting/RANSAC](#3-fitting-and-ransac) · [Stereo](#4-stereo) · [Camera/calibration](#5-camera-model-and-calibration) · [Epipolar](#6-epipolar-geometry) · [DoF table](#7-degrees-of-freedom-and-minimal-samples) · [Point clouds](#8-point-clouds-and-registration) · [Clustering/regression](#9-regression-and-clustering) · [Filters](#10-state-estimation) · [Classification](#11-classification-pca-detection) · [VO/SLAM](#12-visual-odometry-and-slam)

---

## 1 Image processing

| Quantity | Formula / fact |
| --- | --- |
| Cross-correlation | `g(i,j) = Σ_u Σ_v w(u,v) · f(i+u, j+v)` (kernel as written; OpenCV `filter2D`) |
| Convolution | `g(i,j) = Σ_u Σ_v w(u,v) · f(i−u, j−v)` = correlation with kernel **rotated 180°** (flip both axes) |
| Mean (box) filter | `w = 1/(2k+1)²` for a `(2k+1)×(2k+1)` window; weights ≥ 0 that sum to 1 = weighted mean |
| Valid output size | `(H − kh + 1) × (W − kw + 1)`; "same" needs padding of `k` pixels per side |
| Sharpening | `sharp = f + α(f − blur(f))`; for 3×3 box: kernel `(1+α)·δ − α·box` (δ = identity kernel) |
| Rectification (ReLU) | `g = max(f, 0)`, a nonlinear filter |
| Median | sort window, take middle value; best for salt-and-pepper; nonlinear (no kernel) |
| Otsu threshold | choose `t` minimising **within-class variance** `w0·σ0² + w1·σ1²` (≡ maximising between-class `w0·w1·(μ0−μ1)²`) |
| Gray from RGB (OpenCV) | `Y = 0.299R + 0.587G + 0.114B` |
| OpenCV 8-bit HSV | H ∈ [0,179] (degrees / 2), S, V ∈ [0,255]; red wraps (≈0–10 ∪ 170–179) |
| Opening / closing | open = erode → dilate (removes small white specks); close = dilate → erode (fills small dark holes) |
| Connectivity | 4-conn: N,S,E,W neighbours; 8-conn adds diagonals |

## 2 Edges, features and optical flow

| Quantity | Formula / fact |
| --- | --- |
| Sobel | `Gx = [[-1,0,1],[-2,0,2],[-1,0,1]]`, `Gy = [[-1,-2,-1],[0,0,0],[1,2,1]]` |
| Gradient | magnitude `√(Gx² + Gy²)`, orientation `θ = atan2(Gy, Gx)`, points **across** the edge |
| Central difference | `[-1, 0, 1]` (÷2); the official sample's Harris key uses `[-2,-1,0,1,2]` |
| LoG | edges at zero crossings of `∇²(G*I)`; DoG `G(kσ) − G(σ)` ≈ (k−1)σ²∇²G |
| Canny | Gaussian smoothing → gradient → non-max suppression → double threshold → hysteresis |
| Harris matrix | `M = Σ_window w · [[Ix², IxIy],[IxIy, Iy²]]` (structure tensor; **not** the Hessian) |
| Harris response | `R = det M − k (trace M)² = λ1λ2 − k(λ1+λ2)²`, `k ≈ 0.04–0.06` (instructor uses 0.04) |
| Interpretation | both λ small → flat; one large → edge (R < 0); both large → corner (R ≫ 0) |
| Shi–Tomasi | `R = min(λ1, λ2)` (`goodFeaturesToTrack`) |
| SIFT orientation | gradient `m(x,y) = √((L(x+1,y)−L(x−1,y))² + (L(x,y+1)−L(x,y−1))²)`, histogram **36 bins (10° each)** |
| SIFT descriptor | 16×16 patch → 4×4 cells × 8 orientation bins = **128** values; matched with L2 (kd-tree) |
| Ratio test | accept if `d1 < r · d2` (Lowe ≈ 0.75–0.8; Week 4 instructor code uses 0.8) |
| Descriptor distance | SIFT/SURF → L2 (`NORM_L2`); ORB/BRIEF/BRISK → Hamming (`NORM_HAMMING`) |
| Brightness constancy | `I(x,y,t) = I(x+dx, y+dy, t+dt)` → `Ix·u + Iy·v + It = 0` (1 equation, 2 unknowns: aperture problem) |
| Lucas–Kanade | `[[ΣIx², ΣIxIy],[ΣIxIy, ΣIy²]] [u,v]ᵀ = −[ΣIxIt, ΣIyIt]ᵀ`; 5×5 window → 25 equations; same matrix as Harris |
| Hough line | `ρ = x cosθ + y sinθ`, θ = angle of the line's **normal**; vertical `x=30` → (ρ=30, θ=0); horizontal `y=20` → (ρ=20, θ=π/2). (Slide writes the variant `x cosθ − y sinθ = ρ`: same idea, y axis flipped.) |
| Hough circle | `(x−a)² + (y−b)² = r²` → 3 parameters, 3D accumulator; cost grows exponentially with parameter count (slides: ≤ 4 parameters advised) |

## 3 Fitting and RANSAC

| Quantity | Formula / fact |
| --- | --- |
| OLS line `y = β1x + β0` | `β1 = Σ(xi−x̄)(yi−ȳ) / Σ(xi−x̄)²`, `β0 = ȳ − β1·x̄` (minimises vertical residuals) |
| Matrix form | `β = (XᵀX)⁻¹ Xᵀy`, design `X = [x, 1]` (instructor Week 6 uses `[1, x]` → intercept first); prefer `np.linalg.lstsq` |
| RSS / MSE | `RSS = Σ(yi − ŷi)²`, `MSE = RSS / N` |
| Polynomial | add columns `x², x³…`; still linear in parameters; pick degree by cross-validation |
| Point–line distance | line `ax + by + c = 0`: `|ax0 + by0 + c| / √(a² + b²)` |
| Total least squares | centre points, normal = right singular vector of smallest singular value |
| RANSAC trials | `N = ⌈ log(1−p) / log(1 − wˢ) ⌉` (p confidence, w inlier ratio, s sample size) |

RANSAC N for **p = 0.99**:

| s \ w | 0.9 | 0.8 | 0.7 | 0.6 | 0.5 | 0.4 | 0.3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 (line) | 3 | 5 | 7 | 11 | 17 | 27 | 49 |
| 3 (plane, 3D rigid, circle) | 4 | 7 | 11 | 19 | 35 | 70 | 169 |
| 4 (homography) | 5 | 9 | 17 | 34 | 72 | 178 | 567 |
| 5 (essential) | 6 | 12 | 26 | 57 | 146 | 448 | 1893 |
| 6 (DLT P) | 7 | 16 | 37 | 97 | 293 | 1123 | 6315 |
| 7 (F, 7-pt) | 8 | 20 | 54 | 163 | 588 | 2809 | 21055 |
| 8 (F, 8-pt) | 9 | 26 | 78 | 272 | 1177 | 7025 | 70188 |

N does **not** depend on the number of data points. It grows with s and with the outlier fraction.

## 4 Stereo

| Quantity | Formula / fact |
| --- | --- |
| Disparity | `d = xL − xR` (rectified; same row) |
| Depth | `Z = f·B / d` (f in px, B in metres → Z in metres). Derivation: similar triangles `(B − xL + xR)/(Z − f) = B/Z` |
| Back-projection | `X = (u − cx)·Z / fx`, `Y = (v − cy)·Z / fy` |
| Depth sensitivity | `|ΔZ| ≈ f·B·|Δd| / d² = Z²·|Δd| / (f·B)` (error grows with Z²) |
| StereoBM/SGBM output | int16 fixed point: **divide by 16**; invalid ≤ `(minDisparity−1)·16`; `numDisparities` % 16 == 0; blockSize odd |
| SAD / SSD | `Σ|IL − IR|`, `Σ(IL − IR)²` → take the **minimum**; NCC → take the **maximum** |
| NCC | `Σ(I1−Ī1)(I2−Ī2) / √(Σ(I1−Ī1)² · Σ(I2−Ī2)²)` ∈ [−1, 1] |
| Template output | `(H−h+1, W−w+1)`, location = **top-left**; `minMaxLoc` returns `(x, y)` |
| Global stereo | energy `E(d) = E_data(d) + λ·E_smooth(d)`; scanline DP or whole-image graph cuts; SGBM ≈ semi-global |
| Rescaling images by s | f, cx, cy, d scale by s; **B does not**; Z unchanged |

## 5 Camera model and calibration

| Quantity | Formula / fact |
| --- | --- |
| Projection | `λ[u, v, 1]ᵀ = K [R | t] [X, Y, Z, 1]ᵀ`, `P = K[R|t]` is 3×4 |
| Intrinsics | `K = [[fx, s, cx], [0, fy, cy], [0, 0, 1]]` (5 parameters; skew s usually 0) |
| Pinhole | `u = fx·Xc/Zc + cx`, `v = fy·Yc/Zc + cy` |
| World → camera | `Xc = R·Xw + t`; camera centre in world `C = −Rᵀt`; `t = −R·C` |
| Crop by (x0, y0) then scale by s | `fx' = s·fx`, `fy' = s·fy`, `cx' = s·(cx − x0)`, `cy' = s·(cy − y0)` |
| DLT for P | per 3D–2D pair: `[X Y Z 1 0 0 0 0 −xX −xY −xZ −x]` and `[0 0 0 0 X Y Z 1 −yX −yY −yZ −y]`; `Ap = 0`; p = column of V for smallest singular value (SVD `A = UDVᵀ`); 11 unknowns → ≥ 6 points (5½) |
| Homography | `x' ~ Hx`, 9 entries, 8 DoF → ≥ 4 points; rows `[−x −y −1 0 0 0 xx' yx' x']`, `[0 0 0 −x −y −1 xy' yy' y']` |
| Normalised DLT | translate points to zero mean, scale so mean distance to origin = **√2**; solve; denormalise `H = T'⁻¹ H̃ T` |
| Planar target (Zhang) | Z = 0 → each view gives a homography; ≥ 3 views of differing orientation for K; refine with Levenberg–Marquardt on reprojection error |
| Radial distortion | `x_d = x(1 + k1r² + k2r⁴ + k3r⁶)`, `r² = x² + y²` (barrel k1 < 0, pincushion k1 > 0) |
| Tangential distortion | `x_d += 2p1xy + p2(r² + 2x²)`, `y_d += p1(r² + 2y²) + 2p2xy` |
| OpenCV dist vector | `(k1, k2, p1, p2, k3)` |
| Reprojection RMS | `√( (1/N) Σ ‖x_i − π(K,R,t,X_i)‖² )` in pixels |

## 6 Epipolar geometry

> **Two conventions are in use. Check which one a question uses.**
>
> | | **OpenCV / Hartley–Zisserman / mock exam** | **Week 4 slides** |
> | --- | --- | --- |
> | Constraint | `x2ᵀ F x1 = 0` | `xᵀ F x' = 0` |
> | Line in image 2 for x1 | `l2 = F x1` | `l' = Fᵀ x` |
> | Line in image 1 for x2 | `l1 = Fᵀ x2` | `l = F x'` |
> | Epipoles | `F e1 = 0`, `Fᵀ e2 = 0` | `F e' = 0`, `Fᵀ e = 0` |
> | E and F | `E = [t]× R`, `F = K2⁻ᵀ E K1⁻¹` | `E = [t]× R`, `F = K⁻ᵀ E K'⁻¹` |
>
> The slide F is the **transpose** of the H&Z F. `cv2.findFundamentalMat(pts1, pts2)` returns the H&Z version (`pts2ᵀ F pts1 = 0`). `cv2.computeCorrespondEpilines(pts, whichImage, F)` takes `whichImage=1` for points in image 1 and returns lines in image 2.

| Quantity | Formula / fact |
| --- | --- |
| Skew matrix | `[t]× = [[0, −tz, ty], [tz, 0, −tx], [−ty, tx, 0]]`, `[t]× v = t × v` |
| Normalised coords | `x̂ = K⁻¹ x` (calibrated) |
| E properties | rank 2, singular values `(σ, σ, 0)`, **5 DoF** (3 rot + 3 trans − scale) |
| F properties | rank 2 (`det F = 0`), **7 DoF** (9 − scale − det constraint) |
| Line `l = (a,b,c)` | `ax + by + c = 0`; distance of point = `|ax + by + c| / √(a² + b²)`; `(a,b,c)` and `(−a,−b,−c)` are the same line |
| 8-point algorithm | per pair one row `[x'x, x'y, x', y'x, y'y, y', x, y, 1]` (H&Z order); normalise (as DLT), SVD, **enforce rank 2** by zeroing smallest singular value, denormalise `F = T2ᵀ F̃ T1` |
| Homography vs F | H: RANSAC with 4 points, no translation needed (plane or pure rotation); F: RANSAC with 8 points, needs translation |
| Epipolar terms | baseline = line joining camera centres; epipole = baseline ∩ image plane (image of other camera centre); epipolar plane = plane through both centres and the 3D point; epipolar line = epipolar plane ∩ image plane |
| Rectified case | image planes parallel to baseline → epipolar lines parallel (horizontal scanlines); epipoles at **infinity** |
| Forward motion | epipole = focus of expansion, inside the image; epipolar lines radiate from it |

## 7 Degrees of freedom and minimal samples

| Entity | DoF | Minimal data | Notes |
| --- | --- | --- | --- |
| Projection matrix P (3×4) | 11 | 6 points (2 eq each) | 5 intrinsic + 6 extrinsic; 12 entries − scale |
| Homography H (3×3) | 8 | 4 point pairs | 9 entries − scale |
| Fundamental F | 7 | 8 (linear 8-point; 7-point exists) | rank-2 constraint |
| Essential E | 5 | 5 (5-point algorithm) | translation only up to scale |
| Rigid pose SE(3) | 6 | 3 non-collinear 3D–3D pairs | RANSAC sample in point-cloud registration |
| PnP | 6 | 3 (P3P → up to **4** solutions) | 4th point / RANSAC disambiguates; EPnP n ≥ 4 |
| Intrinsics K | 5 | – | fx, fy, cx, cy, skew |
| 2D line / circle / 3D plane | 2 / 3 / 3 | 2 / 3 / 3 points | |
| Rotation | 3 | – | matrix 9 numbers, unit quaternion 4, axis-angle 3, Euler 3 |
| Similarity 3D (with scale) | 7 | 3 | monocular VO drift includes scale |

## 8 Point clouds and registration

| Quantity | Formula / fact |
| --- | --- |
| Rigid transform | `q = R p + t`; inverse `p = Rᵀ q − Rᵀ t`; 4×4 `T = [[R, t],[0, 1]]`; chain right-to-left `T_ac = T_ab · T_bc` |
| Valid rotation | `RᵀR = I`, `det R = +1` |
| Kabsch / Procrustes | centroids `cp, cq`; `p' = p − cp`, `q' = q − cq`; `H = Σ p' q'ᵀ = U S Vᵀ`; **`R = V Uᵀ`** (if `det R < 0` flip last row of Vᵀ); `t = cq − R cp` |
| ⚠ Slide version | slide writes `Cpq = Σ p'q'ᵀ`, `R = U Vᵀ`: with that C this gives Rᵀ (q→p). It is right only if C is defined as `Σ q'p'ᵀ`. Use the formula above, or check by applying R to one point |
| ICP point-to-point | minimise `Σ ‖R pi + t − qi‖²` with qi = nearest neighbour (kd-tree); Kabsch every iteration because correspondences change |
| ICP point-to-plane | minimise `Σ ((R pi + t − qi) · ni)²`, needs target normals; faster convergence on smooth surfaces |
| Open3D metrics | **fitness** = inlier correspondences / #source points (higher better); **inlier_rmse** = RMS distance of inlier pairs (lower better) |
| Normal from PCA | eigenvector of **smallest** eigenvalue of the neighbourhood covariance; sign ambiguous → flip towards sensor |
| Shape features (λ1≥λ2≥λ3) | linearity `(λ1−λ2)/λ1`, planarity `(λ2−λ3)/λ1`, scattering `λ3/λ1`, change of curvature `λ3/(λ1+λ2+λ3)` |
| Open3D radii (Week 5) | normals `2·voxel` (max_nn 30), FPFH `5·voxel` (max_nn 100), RANSAC/ICP threshold `1.5·voxel` |
| Descriptors | Spin image: 2D histogram (α radial, β along normal) spun about normal. PFH: angle triplet (α, φ, θ) (+ distance d) for **all pairs** in radius → O(nk²). FPFH: SPFH of point + weighted SPFH of neighbours → O(nk), 33-bin |

## 9 Regression and clustering

| Quantity | Formula / fact |
| --- | --- |
| Taxonomy | supervised: regression (numeric target), classification (nominal); unsupervised: clustering; reinforcement |
| k-means objective | distortion / inertia `J = Σ_k Σ_{x∈Ck} ‖x − μk‖²`; always decreases with k → elbow |
| k-means loop | init k centres → assign nearest → recompute centroids → repeat until no change |
| Silhouette | `s = (b − a) / max(a, b)`; a = mean intra-cluster distance, b = mean distance to nearest other cluster; +1 good, 0 boundary, < 0 likely wrong cluster |
| Silhouette "avoid k" | clusters with scores below the average, individual scores < 0, big differences in cluster sizes (thickness) |
| Mean shift vector | `m(x) = Σ K(xi − x) xi / Σ K(xi − x) − x`; Gaussian kernel `K ∝ exp(−‖·‖²/2h²)`; bandwidth h |
| DBSCAN | core: ≥ MinPts in ε-ball **including itself** (sklearn `min_samples`; the slide words it "more than"); border: < MinPts but within ε of a core; noise: neither (label −1) |
| DBSCAN algorithm | label core/border/noise → drop noise → connect core points within ε (density-connected) → assign each border point to its closest core's cluster |

## 10 State estimation

| Quantity | Formula / fact |
| --- | --- |
| Bayes (measurement) | `p(x|z) = p(z|x) p(x) / p(z)`, `p(z) = Σ_x p(z|x) p(x)` (evidence = normaliser) |
| Total probability (motion) | `p(x_t) = Σ_{x_{t−1}} p(x_t | x_{t−1}, u) p(x_{t−1})` (convolution with motion kernel) |
| Histogram cost | `mᵈ` cells for m bins per dimension, d dimensions |
| Slide example | world `[g, r, r, g, g]`, uniform prior, sense red with P(red|red)=0.6, P(red|green)=0.2 → unnormalised `[.04,.12,.12,.04,.04]`, **sum 0.36**, posterior `[1/9, 1/3, 1/3, 1/9, 1/9]` |
| Gaussian pdf | `p(x) = 1/√(2πσ²) · exp(−(x−μ)² / 2σ²)` |
| Fusion (update) | `μ' = (r²μ + σ²ν) / (σ² + r²)`, `σ'² = σ²r² / (σ² + r²) = 1/(1/σ² + 1/r²)` (narrower than both) |
| Predict (move) | `μ' = μ + u`, `σ'² = σ² + q²` (variances add) |
| Worked | (μ=10,σ²=4)+(ν=12,r²=4) → **11, 2**; (10, 8)+(13, 2) → **12.4, 1.6**; predict (8, 4)+(10, 6) → **18, 10** |
| Scalar KF gain form | `K = P/(P+R)`, `μ ← μ + K(z − μ)`, `P ← (1 − K)P` |
| Slide exercise | μ0=0, σ²=10000, z=[5,6,7,9,10], R=4, u=[1,1,2,1,1], Q=2 (update then predict) → final update 9.9999 / var 2.0059, final predict **10.9999 / var 4.0059** |
| KF predict | `x⁻ = F x + B u`, `P⁻ = F P Fᵀ + Q` |
| KF update | `y = z − H x⁻`, `S = H P⁻ Hᵀ + R`, `K = P⁻ Hᵀ S⁻¹`, `x = x⁻ + K y`, `P = (I − K H) P⁻` (Joseph form `(I−KH)P(I−KH)ᵀ + KRKᵀ` is numerically safer) |
| CV model (1D) | `x = [p, v]`, `F = [[1, Δt],[0, 1]]`, `H = [1, 0]` |
| CA model (2D) | `[px,py,vx,vy,ax,ay]`, `p += vΔt + ½aΔt²`, `v += aΔt` |
| Instructor 1D KF | x0=[0,0], P=1000I, F=[[1,1],[0,1]], H=[1,0], R=1, Q=0, z=[1,2.1,2.9,4.1,5,5.9,7.1,8.1] (update then predict) → final prediction **[9.057, 1.007]** |
| EKF / UKF / PF | EKF: Jacobians of f, h; UKF: sigma points through f, h; PF: weighted samples (sample motion → weight by likelihood → normalise → resample), handles multimodal |

## 11 Classification, PCA, detection

| Quantity | Formula / fact |
| --- | --- |
| kNN | `P(class j | x) = kj / K`; parameters k and distance metric (Euclidean, Mahalanobis, Manhattan); non-linear; slow on big data |
| SVM | `h(x) = wᵀx + b`, label `sign(h(x))`; margin width `2/‖w‖`; support vectors define the boundary; C = soft-margin penalty; RBF `K = exp(−γ‖x−x'‖²)` |
| Multi-class SVM | one-vs-all (K classifiers, largest decision value wins) or one-vs-one (K(K−1)/2 classifiers, majority vote; sklearn `SVC` default) |
| PCA steps | centre → covariance → eigen-decompose → sort by λ → keep components explaining ≈ 95% → project `Y = (X − μ) V_k` |
| Explained variance | `λi / Σ λ`; cumulative ≥ 0.95 → number of components |
| Metrics | accuracy `(TP+TN)/all`; precision `TP/(TP+FP)`; recall `TP/(TP+FN)`; F1 `2PR/(P+R)` |
| IoU | `area(A∩B) / area(A∪B)` ∈ [0,1]; two 10×10 boxes offset (5,5) → 25/175 = **0.143** |
| NMS | sort by score → keep best → drop remaining with IoU > threshold (e.g. 0.5) → repeat |

## 12 Visual odometry and SLAM

| Quantity | Formula / fact |
| --- | --- |
| Trajectory | `C_n = T_n T_{n−1} … T_1 C_0` (drift accumulates; uncertainty always grows when concatenating) |
| Pose covariance | `Σk = J_{C} Σ_{k−1} J_Cᵀ + J_T Σ_{Tk} J_Tᵀ` |
| 3D–3D | minimise `Σ ‖X_{k−1} − (R X_k + t)‖²` (Kabsch + RANSAC with 3 points) |
| 3D–2D (PnP) | `λ [u, v, 1]ᵀ = K (R P + t)`; P3P via cosine law `s2² + s3² − 2 s2 s3 cosα = a²` (×3) → up to 4 solutions |
| 2D–2D | essential matrix (5-point minimal) → recoverPose (cheirality: points in front of both cameras) → t up to scale |
| solvePnP output | `rvec, tvec` map **world → camera**; camera pose in world: `R_wc = Rᵀ`, `C = −Rᵀ t` |
| Rodrigues | `R = I + sinθ [k]× + (1 − cosθ)[k]×²`; `θ = arccos((trace R − 1)/2)`; rvec = θ·k |
| Quaternion | `q = (cos θ/2, k sin θ/2)`; `q` and `−q` are the same rotation |
| Reprojection error | `Σ ‖p_i^k − π(C_k, X_i)‖²` |
| Bundle adjustment | `min_{C_k, X_i} Σ_{k,i} ‖p_i^k − π(C_k, X_i)‖²` (poses **and** points; pose-only fixes points); sparse structure → sparse BA |
| Linear LS | `x = (AᵀA)⁻¹ Aᵀ b`; weighted `x = (AᵀWA)⁻¹ AᵀW b`, `W = diag(1/σ²)` |
| Gauss–Newton | `(JᵀJ) Δ = −Jᵀ r` |
| Levenberg–Marquardt | `(JᵀJ + λI) Δ = −Jᵀ r` (λ large → gradient descent, small → GN); robust |
| Gradient descent | `Δ = −α Jᵀ r` |
| 1D SLAM slides | X0 = −3 (anchor), odometry +5, +3; L0 seen at 10, 5, 2. Rows `[1 0 0 0]`, `[−1 1 0 0]`, `[0 −1 1 0]`, `[1 0 0 −1]`, `[0 1 0 −1]`, `[0 0 1 −1]`, b = `[−3, 5, 3, −10, −5, −2]` |
| → case 1 (odometry only) | `[−3, 2, 5]` |
| → case 2 (consistent) | `[−3, 2, 5, 7]` |
| → case 3 (X2 sees L0 at 1, "wrong") | `[−3, 2.125, 5.5, 6.875]` |
| → case 4 (weighted) | slide uses `W = diag(1,1,1,1,1,5)` → `[−3, 2.18, 5.71, 6.82]`. ⚠ The slide text says "variance 5", but its W puts weight **5** on that row (i.e. variance 1/5). With true variance 5 (weight 0.2) the answer is `[−3, 2.05, 5.2, 6.95]`. |

---

## Calculator commands

Run these from `Handbook/` with `../.venv/bin/python` (or your selected interpreter). Lists use Python syntax, and `None` in `--z` means a missed detection.

```sh
python examples/18_calculators.py ransac --p 0.99 --w 0.5 --s 4
python examples/18_calculators.py depth --f 720 --B 0.12 --d 288 --raw16
python examples/18_calculators.py fuse --mu 10 --var 8 --z 13 --r 2
python examples/18_calculators.py kf1d --mu 0 --var 10000 --z "[5,6,7,9,10]" --u "[1,1,2,1,1]" --R 4 --Q 2
python examples/18_calculators.py kf --x "[[0],[0]]" --P "[[1000,0],[0,1000]]" --F "[[1,1],[0,1]]" --H "[[1,0]]" --R "[[1]]" --z "[1,None,2.9]"
python examples/18_calculators.py hist --prior "[.2,.2,.2,.2,.2]" --like "[.2,.6,.6,.2,.2]"
python examples/18_calculators.py hist-move --p "[0,1,0,0,0]" --shift 2 --kernel "[.1,.8,.1]"
python examples/18_calculators.py wls --A "[[1,0,0,0],[-1,1,0,0],[0,-1,1,0],[1,0,0,-1],[0,1,0,-1],[0,0,1,-1]]" --b "[-3,5,3,-10,-5,-1]" --w "[1,1,1,1,1,5]"
python examples/18_calculators.py iou --a "[0,0,10,10]" --b "[5,5,15,15]"
python examples/18_calculators.py project --K "[[800,0,320],[0,800,240],[0,0,1]]" --X "[0.5,0.1,4]"
python examples/18_calculators.py epiline --F "[[0,0,0],[0,0,-1],[0,1,0]]" --x "[100,50]"
python examples/18_calculators.py dof
```

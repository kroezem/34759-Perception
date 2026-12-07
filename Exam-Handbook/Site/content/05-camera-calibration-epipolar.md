---
title: Camera projection, calibration & the fundamental matrix
nav_title: "05 · Calibration & epipolar"
section: Topics
decks: [w04-camera, w04-epipolar]
order: 5
summary: "Week 4, both decks. The projection matrix P = K[R|t] (intrinsics, extrinsics, 11 DoF), calibration from known 3D points with DLT and SVD, calibration with a planar pattern via homographies (Zhang), normalised DLT, RANSAC, radial distortion, learned calibration (GeoCalib); then epipolar geometry in general, the essential matrix E = [t]×R and fundamental matrix F = K⁻ᵀEK⁻¹ with all their properties, the 8-point algorithm, rectification, and where learning enters (LightGlue, RAFT-Stereo, monocular depth)."
keywords: "week 4 camera matrix projection matrix P K R t intrinsics extrinsics focal length principal point skew homogeneous coordinates 11 degrees of freedom calibration DLT direct linear transform SVD smallest singular value 6 points homography 4 points normalised DLT zhang chessboard calibrateCamera findChessboardCorners reprojection error radial distortion barrel pincushion fisheye k1 k2 tangential undistort GeoCalib up-vector latitude field essential matrix fundamental matrix epipolar constraint epipole rank 2 five degrees of freedom seven degrees of freedom 8-point algorithm findFundamentalMat computeCorrespondEpilines rectification RAFT-Stereo depth anything monocular depth scale"
---

::: tip How to use this page
Week 4 has two decks: **Camera Matrix and Camera Calibration** (first half of this page) and **Epipolar Geometry and the Fundamental Matrix** (second half). The basic epipolar vocabulary (baseline, epipole, epipolar plane and line) and the [[pinhole camera model]] are defined in [chapter 04](04-stereo-vision.html#epipolar-geometry). For numbers, jump to **[Which recipe?](#which-recipe-for-which-question)**.
:::

## At a glance

| Object | Size | Maps | DoF | Minimum points | Estimate with |
|---|---|---|---|---|---|
| **K** (intrinsics) | 3×3 | normalised coords → pixels | 5 | – | calibration |
| **P = K[R\|t]** | 3×4 | 3D world point → pixel | **11** (5 + 6) | **6** 3D–2D pairs | DLT (SVD) |
| **H** (homography) | 3×3 | plane → image, or image → image under pure rotation | **8** | **4** 2D–2D pairs | normalised DLT + RANSAC |
| **E** (essential) | 3×3 | normalised point ↔ epipolar line in the other view | **5** | 5 (8 linear) | 5-point / 8-point on normalised coords |
| **F** (fundamental) | 3×3 | pixel ↔ epipolar line in the other view | **7** | 7 (8 linear) | (normalised) **8-point** + RANSAC, rank-2 enforced |

![Slide 3 (calibration deck): outline.](slide:w04-camera/3)

---

## Camera projection

### Intrinsics vs extrinsics in plain words

A camera turns a 3D point into a pixel in **two separate stages**, and each stage has its own set of parameters:

1. **Extrinsics ($R$, $t$): WHERE the camera is and WHICH WAY it points.** They re-express a world point in the camera's own coordinate frame (camera at the origin, looking down its $+Z$ axis). They describe the camera's **pose in the world** and know nothing about the lens.
2. **Intrinsics ($K$): WHAT the camera is, meaning its lens and sensor.** Once the point is in camera coordinates, $K$ converts the ray direction $(X_c/Z_c,\ Y_c/Z_c)$ into **pixels**: how many pixels per unit (focal length $f_x, f_y$) and where the optical axis hits the sensor (principal point $c_x, c_y$). They are a property of the **device** and do not change when the camera moves.

**Rule of thumb:** if you could change it by carrying the camera somewhere else, it is **extrinsic**. If you would have to open the camera, change the lens or change the image resolution, it is **intrinsic**.

![Same cube, change one thing at a time: moving the camera (extrinsics) changes the view itself; changing K (intrinsics) only magnifies or shifts the same view in pixels.](diagram:cal_intr_extr.png)

| | **Extrinsics** | **Intrinsics** |
|---|---|---|
| Describes | camera **pose** in the world (position + orientation) | the camera **device** (lens + sensor geometry) |
| Symbols | $R$ (3×3 rotation), $t$ (3×1 translation) | $K$ (3×3, upper triangular) |
| DoF | **6** (3 rotation + 3 translation) | **5** ($f_x, f_y, c_x, c_y, s$), plus distortion coefficients |
| Maps | world coordinates (m) → camera coordinates (m) | normalised camera coordinates → pixels |
| Units | $t$ in metres; $R$ unitless | $f_x, f_y, c_x, c_y$ in **pixels** |
| Changes when | the camera or robot **moves**, or you redefine the world frame | you **zoom**, refocus strongly, **resize or crop** the image, or swap the camera |
| From `cv2.calibrateCamera` | `rvecs`, `tvecs`: **one pair per calibration image** (the board is in a different place in each) | `K` (camera matrix) and `dist`: **one set shared by all images** |
| Needed for | where the camera is: VO, SLAM, PnP, registration | pixels ↔ rays: metric depth, the essential matrix, undistortion |

::: exam What changes what? Quick lookup
| Scenario | Changes | Unchanged |
|---|---|---|
| Robot drives 2 m forward | $t$ | $K$, (and $R$ if it did not turn) |
| Camera pans / tilts on its mount | $R$ (and $t$ unless it rotates about the optical centre) | $K$ |
| Zoom in (longer focal length) | $f_x, f_y$ grow | $R, t$, $c_x, c_y$ (ideally) |
| Image resized by factor $s$ (e.g. 0.5) | $f_x, f_y, c_x, c_y$ **all ×s** | $R, t$ |
| Image cropped, top-left corner removed by $(a, b)$ px | $c_x - a$, $c_y - b$ | $f_x, f_y$, $R, t$ |
| A different camera bolted at the same spot | $K$ (and distortion) | $R, t$ |
| World origin redefined (e.g. a new chessboard position) | $R, t$ | $K$ |
:::

::: example Tiny worked example: keep intrinsics and extrinsics apart
**Focal length in pixels.** Lens $f = 4$ mm, pixel pitch $2\ \mu$m = 0.002 mm → $f_x = 4 / 0.002 = 2000$ px. That is intrinsic: it is about the lens and sensor.

**Resizing changes K.** A 640×480 camera has $K = \begin{bmatrix}800&0&320\\0&800&240\\0&0&1\end{bmatrix}$. Downscale the images to 320×240 (factor 0.5): $K_{half} = \begin{bmatrix}400&0&160\\0&400&120\\0&0&1\end{bmatrix}$. $R$ and $t$ are untouched: the camera did not move.

**Moving does not change K.** Drive the same camera 1 m forward: $t$ changes by 1 m along the camera's $Z$ axis, but $K$ is still the matrix above. A point that was 5 m away is now 4 m away, so it projects $5/4$ times further from the principal point. The view changes, but the same $K$ produced it.
:::

::: answer Statement drill: Correct or Wrong?
| Statement | Answer |
|---|---|
| The focal length is an extrinsic parameter. | **Wrong**: intrinsic (part of K) |
| Moving the robot that carries the camera changes R and t but not K. | **Correct** |
| Halving the image resolution halves $f_x, f_y, c_x, c_y$. | **Correct** |
| Lens distortion coefficients are intrinsic parameters. | **Correct**: device property, kept outside $K$ |
| `calibrateCamera` returns one K for all images and one (rvec, tvec) per image. | **Correct** |
| The translation $t$ is the camera's position in world coordinates. | **Wrong**: the camera centre is $C = -R^\top t$ |
| K is 3×4. | **Wrong**: $K$ is 3×3; $P = K[R \mid t]$ is 3×4 |
| The projection matrix P has 11 degrees of freedom: 5 intrinsic + 6 extrinsic. | **Correct** |
| Two different cameras at exactly the same pose share extrinsics but not intrinsics. | **Correct** |
| Knowing only the extrinsics, you can convert a pixel into a viewing ray. | **Wrong**: pixel → ray needs $K^{-1}$ |
:::

### The full chain with symbols

![From a world point to a pixel: extrinsics, perspective division, intrinsics.](diagram:cal_pipeline.png)

::: term Extrinsics | extrinsic parameters | camera pose
The position and **orientation of the camera with respect to the world** coordinates (slide 5): a rotation $R$ (3 DoF) and translation $t$ (3 DoF), **6 parameters**. They move a world point into camera coordinates: $X_{cam} = R\,X_w + t$. On slide 6, with the camera origin $^kX$ given in world coordinates, $t = -R\,{}^kX$, so $X_{cam} = [R \mid -R\,{}^kX]\,X_w$ (and conversely ${}^kX = -R^\top t$, the [[camera centre]]).
:::

::: exam Where is the camera? C = −Rᵀt, never just −t
$t$ is **not** the camera position. It is where the world origin lands in camera coordinates. The camera centre $C$ is the world point that maps to the camera origin: set $X_{cam} = 0$ in $0 = R\,C + t$, so $C = -R^{-1}t = -R^\top t$. Only when $R = I$ is it simply $-t$.
:::

::: example Tiny worked example: camera centre with a rotation
$X_{cam} = R X_w + t$ with $R$ = +90° about $z$: $R = \begin{bmatrix}0&-1&0\\1&0&0\\0&0&1\end{bmatrix}$ (it sends world $+x$ to camera $+y$), and $t = (3, 1, -2)$.

1. $R^\top = \begin{bmatrix}0&1&0\\-1&0&0\\0&0&1\end{bmatrix}$ (transpose = inverse for a rotation).
2. $R^\top t = (0\cdot3 + 1\cdot1 + 0,\ -1\cdot3 + 0 + 0,\ -2) = (1, -3, -2)$.
3. $C = -R^\top t = (-1, 3, 2)$.
4. **Check:** $R\,C + t = (-3, -1, 2) + (3, 1, -2) = (0, 0, 0)$ ✔. The camera centre lands on the camera origin.

Typical wrong answers: $-t = (-3, -1, 2)$ (forgot the rotation), $-R\,t$ (used R instead of Rᵀ), $+R^\top t$ (lost the minus). Recipe: [projection recipe](#camera-projection).
:::

::: term Intrinsics | intrinsic parameters | calibration matrix | camera matrix
All **remaining** parameters (slide 5), the ones internal to the camera, collected in the 3×3 **calibration matrix**
$$K = \begin{bmatrix} f_x & s & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$$
**5 DoF**: focal lengths $f_x, f_y$ (in pixels: focal length in mm × pixels per mm in each direction), principal point $(c_x, c_y)$, and skew $s$ (≈ 0 for modern sensors). Lens distortion coefficients are extra intrinsics outside $K$.
:::

::: term Homogeneous coordinates | homogeneous point
A point $(x, y)$ written as $(x, y, 1)$, or any multiple $(wx, wy, w)$; to get back, **divide by the last entry**. A 3D point $(X, Y, Z)$ becomes $(X, Y, Z, 1)$. They make perspective projection a single matrix multiplication, and make translation part of a matrix. The last entry $w$ (or $\lambda$) is the **homogeneous scale** (slide 9).
:::

::: term Projection matrix | camera projection matrix | P matrix | P
The 3×4 matrix $P = K[R \mid t]$ that maps a homogeneous world point to a homogeneous pixel (slides 9–10):
$$\lambda\begin{bmatrix}x\\y\\1\end{bmatrix} = \begin{bmatrix}P_{11}&P_{12}&P_{13}&P_{14}\\P_{21}&P_{22}&P_{23}&P_{24}\\P_{31}&P_{32}&P_{33}&P_{34}\end{bmatrix}\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix}$$
12 entries but defined only **up to scale**, so **11 unknowns = 5 intrinsic + 6 extrinsic** (slide 10). "Great news for calibration": it's a **linear** system. $\lambda$ equals the point's depth $Z_{cam}$. The camera centre $C$ satisfies $PC = 0$.
:::

::: vars Every symbol in λ x = K [R | t] X
| Symbol | Meaning | Unit |
|---|---|---|
| $X = (X, Y, Z, 1)$ | 3D point in **world** coordinates (homogeneous) | m |
| $R$, $t$ | extrinsics: world → camera rotation and translation | –, m |
| $X_c = RX + t$ | the point in **camera** coordinates | m |
| $(X_c/Z_c, Y_c/Z_c)$ | normalised image coordinates (perspective division by depth) | – |
| $K$ | intrinsics | pixels |
| $(x, y)$ or $(u, v)$ | resulting pixel | pixels |
| $\lambda$ | homogeneous scale = depth $Z_c$; divide by it | m |
:::

::: trap The minus sign on slides 8–9
The slides put the image plane **behind** the pinhole (a real camera), so the image is upside down: $^cx = -f\cdot{}^kX_p/{}^kZ_p$, and the slide's camera matrix has $-f s_x$, $-f s_y$ on the diagonal. OpenCV (and most exam numbers) use a **virtual image plane in front** of the centre, so $K$ has **positive** $f_x, f_y$: $u = f_x X_c/Z_c + c_x$. The projection depends on the **ratio X/Z** either way (slide 8).
:::

![Slide 4: image formation.](slide:w04-camera/4)

![Slide 5: extrinsics and intrinsics.](slide:w04-camera/5)

![Slide 6: expressing a world point in camera coordinates.](slide:w04-camera/6)

![Slide 7: rotation and translation in homogeneous form.](slide:w04-camera/7)

![Slide 8: the projection depends on X/Z.](slide:w04-camera/8)

![Slide 9: the analytic camera matrix.](slide:w04-camera/9)

![Slide 10: projection matrix, 11 unknowns.](slide:w04-camera/10)

::: example Tiny worked example: project one point
$K = \begin{bmatrix}800&0&320\\0&800&240\\0&0&1\end{bmatrix}$, camera rotated 10° about y, $t = (0.1, -0.2, 2.0)$. The world point $(0.5, 0.2, 1.0)$:
1. Camera coords: $X_c = RX + t = (0.766, 0, 2.898)$.
2. Normalised: $(0.766/2.898,\ 0/2.898) = (0.264, 0)$.
3. Pixels: $u = 800\cdot0.264 + 320 = 531.5$, $v = 800\cdot0 + 240 = 240$.
The world origin $(0, 0, 0)$ goes to $X_c = t$ → $(0.05, -0.1)$ → $(360, 160)$.
:::

::: example Tiny worked example: counting unknowns
$P$: 12 entries − 1 scale = **11**. Each 3D–2D correspondence gives **2** equations (x and y; the third row only gives $\lambda$). $11/2 = 5.5$ → **6 points** minimum (slide 12). A homography: 9 − 1 = **8** unknowns, 2 equations per point → **4 points**.
:::

@@recipe projection_matrix.py

---

## Calibration with known 3D points (DLT)

::: term Camera calibration | calibration
Estimating a camera's **intrinsics** (K and distortion), and usually the pose of each calibration view, from images of points whose 3D positions are known.
:::

::: term DLT | direct linear transform
Writing the projection equations as a **homogeneous linear system $A\mathbf p = 0$** and solving it with SVD (slides 11–14). For $P$, each point gives (slides 12–13)
$$\begin{aligned}0 &= P_{11}X + P_{12}Y + P_{13}Z + P_{14} - P_{31}xX - P_{32}xY - P_{33}xZ - P_{34}x\\ 0 &= P_{21}X + P_{22}Y + P_{23}Z + P_{24} - P_{31}yX - P_{32}yY - P_{33}yZ - P_{34}y\end{aligned}$$
i.e. two rows $[X, Y, Z, 1, 0, 0, 0, 0, -xX, -xY, -xZ, -x]$ and $[0, 0, 0, 0, X, Y, Z, 1, -yX, -yY, -yZ, -y]$ of $A$ ($2N \times 12$).
**Solution (slide 14):** SVD $A = UDV^\top$; take the **last column of V** (the one for the **smallest singular value**); reshape the 12 numbers into the 3×4 $P$. (Minimising $\Vert A\mathbf p\Vert$ subject to $\Vert\mathbf p\Vert = 1$, which rules out the trivial $\mathbf p = 0$.)
:::

![Slide 11: λ gives no third equation.](slide:w04-camera/11)

![Slide 12: two equations per point, so 6 points.](slide:w04-camera/12)

![Slide 13: the A matrix.](slide:w04-camera/13)

![Slide 14: solve with SVD; the last column of V.](slide:w04-camera/14)

::: trap The 3D points must not all lie on one plane
With all calibration points on a plane ($Z = 0$), the DLT for $P$ is degenerate: the columns for Z are zero. That is exactly why planar calibration uses **homographies** instead (next section).
:::

---

## Calibration with a planar pattern (homographies, Zhang's method)

In the real world we don't have known 3D points, unless we use a **calibration pattern** (slide 15): a chessboard whose corners are at known positions on a plane.

::: term Calibration pattern | chessboard | checkerboard | calibration target
A printed pattern (chessboard, circle grid, ChArUco) with known geometry. Put the world frame **on the board**, so every corner has known coordinates $(X, Y, 0)$ (e.g. multiples of the square size). `cv2.findChessboardCorners(gray, (nx, ny))` finds the **inner** corners (the Week 4 exercise used a 6×7 grid).
:::

::: term Homography calibration | Zhang's method | Zhang
Since $Z = 0$ on the board, the third column of $P$ drops out and the projection becomes a 3×3 **[[homography]]** $H$ (slide 16):
$$\begin{bmatrix}x\\y\\1\end{bmatrix} \equiv \begin{bmatrix}P_{11}&P_{12}&P_{14}\\P_{21}&P_{22}&P_{24}\\P_{31}&P_{32}&P_{34}\end{bmatrix}\begin{bmatrix}X\\Y\\1\end{bmatrix}$$
A homography **projects points from one plane to another**. It has 9 entries, 8 unknowns (scale), so **≥ 4 correspondences** (slide 17). Each view gives one $H$; each $H = K[r_1\ r_2\ t]$ gives 2 constraints on $K$, so with **several views of the board at different orientations** you get a closed-form $K$, then refine everything.
:::

::: steps Calibration with homographies (slides 18–19, 23)
1. With a **static camera, move the pattern** and take images. Use **different orientations**: with only one orientation the homography-based estimate is degenerate.
2. Detect the pattern corners → correspondences (known board coordinates ↔ pixels).
3. For each image solve $H$ with **normalised DLT**:
   - normalise the coordinates: translate to **zero mean**, scale so the **average distance to the origin is $\sqrt2$**;
   - form $A$ (2 rows per point, slide 17);
   - solve with SVD; de-normalise.
4. DLT is **sensitive to outliers**: use **RANSAC** for robustness (choose N; pick 4 random matches; compute H by normalised DLT; project all points $x \to x'$; count points with distance < t; repeat; keep the H with the most inliers), then **nonlinear least squares** for accuracy on the inliers (slide 19).
5. Closed-form initial $K$ from the $H$ constraints.
6. **Nonlinear refinement (Levenberg–Marquardt) of the [[reprojection error]]** over K, distortion and all poses (slide 23).

Output: **K, distortion coefficients, the pose of every view**. In OpenCV: `rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, (w, h), None, None)`.
:::

::: term Normalised DLT | normalized DLT | Hartley normalisation
DLT run on **normalised** coordinates: translate the points so their centroid is the origin and scale them so the average distance from the origin is $\sqrt2$ (slide 18), solve, then undo the normalisation ($H = T'^{-1}\tilde H T$, slide 14 of the epipolar deck). Without it, pixel coordinates (~hundreds) and the 1s in $A$ differ hugely in size, making the SVD numerically poorly conditioned.
:::

::: term Reprojection error RMS | RMS reprojection error | calibration error
`calibrateCamera` returns the **root-mean-square [[reprojection error]]** in pixels over all corners of all views: how far the detected corners are from where the calibrated model projects them. Good calibrations are typically well **below 1 px** (slide 27: "sub-pixel").
:::

![Slide 15: calibration in the real world uses a pattern.](slide:w04-camera/15)

![Slide 16: Z = 0 turns P into a homography.](slide:w04-camera/16)

![Slide 17: solving the homography by DLT.](slide:w04-camera/17)

![Slide 18: calibration steps.](slide:w04-camera/18)

![Slide 19: RANSAC + nonlinear least squares.](slide:w04-camera/19)

![Slide 23: the classical pipeline.](slide:w04-camera/23)

@@recipe dlt_calibration.py

---

## Lens distortion

::: term Radial distortion | barrel distortion | pincushion distortion | fisheye | lens distortion
Real lenses bend straight lines (slide 20): **barrel** (lines bow outward, wide-angle lenses), **pincushion** (lines bow inward, telephoto), **fisheye** (extreme barrel). Modelled by a polynomial in the distance $r$ from the image centre (slide 21), usually quartic:
$$\hat x_c = x_c(1 + \kappa_1 r_c^2 + \kappa_2 r_c^4), \qquad \hat y_c = y_c(1 + \kappa_1 r_c^2 + \kappa_2 r_c^4)$$
"or higher order" ($\kappa_3 r^6$). $\kappa_1 < 0$ → barrel; $\kappa_1 > 0$ → pincushion. Applied in **normalised** coordinates (before K). The effect grows with distance from the centre and is zero at the centre.
:::

::: term Tangential distortion
Distortion from the lens not being exactly parallel to the sensor; OpenCV coefficients $p_1, p_2$. OpenCV's `dist` vector order is **$(k_1, k_2, p_1, p_2, k_3)$**.
:::

::: term Undistortion | undistort
Removing lens distortion. Whole image: `cv2.undistort(img, K, dist)`; points: `cv2.undistortPoints(pts, K, dist, P=K)` (without `P=K` it returns normalised coordinates). `cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha)` chooses a new K that keeps all pixels (`alpha=1`, black borders) or only valid ones (`alpha=0`), and returns the valid `roi` for cropping.
:::

![Barrel and pincushion distortion of a square grid.](diagram:cal_distortion.png)

![Slide 20: barrel, pincushion, fisheye.](slide:w04-camera/20)

![Slide 21: the polynomial model; distorted vs undistorted.](slide:w04-camera/21)

::: example Tiny worked example: radial distortion
Normalised point $(0.4, 0.3)$: $r^2 = 0.16 + 0.09 = 0.25$. With $\kappa_1 = -0.25$, $\kappa_2 = 0.06$: factor $= 1 - 0.25\cdot0.25 + 0.06\cdot0.0625 = 1 - 0.0625 + 0.00375 = 0.941$. Distorted point $(0.376, 0.282)$: pulled **inward** (barrel). The image centre $(0, 0)$ does not move.
:::

@@recipe chessboard_calibration.py

---

## Learned calibration (slides 22–28)

::: term Learning in calibration | measurements hybrid priors
A network can enter the calibration pipeline in **three places** (slide 22):
1. **Measurements:** learned corner / target detection; the solver is untouched.
2. **Hybrid:** learned cues feed a **geometric solver that is part of the network** (differentiable).
3. **Priors:** the network **replaces the known object** itself.
Only the third changes what you can **guarantee**. The estimator (nonlinear least squares, LM) stays the same; what changes is **where the measurements come from**, and "a learned measurement carries an assumption where a target carried a ruler" (slide 24).
:::

::: term GeoCalib
A single-image calibration network (slides 24–27). It does **not** regress the focal length directly. It predicts two dense per-pixel geometric fields: the **up-vector field** (where gravity's "up" projects at each pixel) and the **latitude field** (the angle between each viewing ray and the horizon plane), both analytically tied to **focal length, roll and pitch**, plus a **per-pixel confidence**. A **differentiable Levenberg–Marquardt** optimiser then solves for the camera parameters, **weighting each pixel's residual by its confidence** (low-confidence pixels, e.g. sky or textureless areas, get little influence), and training gradients flow back through it, so the network learns to predict fields the optimiser can use (and to report low confidence when it can't).
:::

::: exam Target-based (Zhang) vs single image (GeoCalib), slide 27
| | Target-based (Zhang) | Single image (GeoCalib) |
|---|---|---|
| Input | many views of a physical target | one ordinary photograph |
| Recovers | $f_x, f_y, c_x, c_y$, skew, distortion, poses | focal length, roll, pitch |
| Principal point | estimated | **assumed centred** |
| Distortion | full radial + tangential | one optional parameter |
| Accuracy | sub-pixel reprojection error | degrees of error on field of view |
| Needs the camera? | yes, physically | no: works on an image you were sent |
| Fails when | target poorly covered, or one orientation only | scene lacks perspective cues; domain shift |
:::

::: answer Slide 28 questions: suggested answers
1. **Up-vector yes, focal length no?** Up and horizon are visible as **local geometric evidence** in every image (vertical edges, floors, horizon), while focal length is a global property with no local appearance cue: a crop or a different sensor looks the same. Predicting fields tied analytically to $f$ lets geometry recover it.
2. **Centred principal point breaks** for cropped images, off-centre sensors or undistorted-and-cropped images; the error is absorbed into a **wrong focal length** (and roll/pitch).
3. **500 photos from an unknown phone:** no physical camera, so **single-image** (GeoCalib), checking that the estimates are consistent across photos.
4. **Focal length 15% wrong** corrupts everything **metric that uses f**: depth $Z = fB/d$, 3D reconstruction, field of view and angles, PnP translation. Things that never use $K$ are fine: 2D matching, the fundamental matrix, relative depth ordering, classification.
:::

![Slide 22: three places learning can enter.](slide:w04-camera/22)

![Slide 24: same estimator, different measurements.](slide:w04-camera/24)

![Slide 25: what GeoCalib predicts.](slide:w04-camera/25)

![Slide 26: geometry inside the network.](slide:w04-camera/26)

![Slide 27: what you get, and what you give up.](slide:w04-camera/27)

![Slide 28: questions to take away.](slide:w04-camera/28)

Slide 29 just repeats the deck title.

---

## Epipolar geometry: the general case (epipolar deck)

The vocabulary (baseline, epipoles, epipolar plane, epipolar lines) is in [chapter 04](04-stereo-vision.html#epipolar-geometry). Given two views and a ray through a camera centre, we can find the baseline and the epipolar lines through the epipolar plane (slide 3).

![Where the epipole is depends on how the second camera moved.](diagram:epi_cases.png)

![Slide 3: the general case.](slide:w04-epipolar/3)

![Slide 4: what about this case?](slide:w04-epipolar/4)

![Slide 5: parallel image planes.](slide:w04-epipolar/5)

![Slide 6: epipolar lines in the wild.](slide:w04-epipolar/6)

![Slide 7: what about this?](slide:w04-epipolar/7)

::: answer Slides 4–7: where are the epipoles?
- **Slide 4:** camera 2's centre is in front of camera 1, so **epipole 1 lies inside image 1** (you can see where camera 2 is), while epipole 2 lies **far outside** image 2.
- **Slide 5:** image planes **parallel to the baseline**: epipoles **at infinity**; the epipolar lines are parallel **scanlines**, which is what **disparity** calculation uses.
- **Slide 6:** the camera moved **forward** towards the books: the epipolar lines **radiate from one point inside the image**, the epipole = **focus of expansion** (the point the camera moves towards).
- **Slide 7:** the camera moved mostly **sideways**: the epipolar lines are **almost parallel**; the epipoles are very far away.
:::

---

## Essential vs fundamental matrix (E vs F) in plain words

**The problem both solve:** you see a point $x$ in image 1. Where can its match be in image 2? The 3D point lies somewhere along the **viewing ray** through $x$. Seen from camera 2, that ray is a **line** in image 2: the [[epipolar line]]. So the match is not known exactly, but it must lie **on that line**, which turns a 2D search into a 1D search. **E and F are the 3×3 matrices that turn a point in one image into its epipolar line in the other**, and $x^\top(\cdot)x' = 0$ is the test "is $x'$ on the line of $x$?".

The only difference between them is **which coordinates go in**:

- **E (essential)** works on **normalised coordinates** $\hat x = K^{-1}x$ (rays, with the intrinsics already removed). It contains **only the relative pose** $R, t$ between the cameras: $E = [t]_\times R$. To use it you need $K$.
- **F (fundamental)** works on **raw pixels**. It is E with both cameras' intrinsics folded in: $F = K^{-\top}EK'^{-1}$. It contains **pose and intrinsics**, and you can estimate it from pixel matches alone, **without calibrating**.

So: **F = "E for pixels"**, and **E = "F for calibrated cameras"**. With known K: $E = K^\top F K'$ (slide convention).

![E and F do the same job; they differ only in which coordinates they take in.](diagram:ef_flow.png)

| | **Essential matrix E** | **Fundamental matrix F** | (compare: homography H) |
|---|---|---|---|
| Input coordinates | **normalised** $\hat x = K^{-1}x$ | **pixels** $(u, v, 1)$ | pixels |
| Contains | $R, t$ only | $R, t$ **and** $K, K'$ | plane + pose + K |
| Formula | $E = [t]_\times R$ | $F = K^{-\top}EK'^{-1}$ | – |
| Need calibration? | **yes** ($K$ known) | **no** | no |
| Maps a point to | its **epipolar line** in the other image | its **epipolar line** in the other image | the **matching point itself** |
| Constraint | $\hat x^\top E\hat x' = 0$ | $x^\top Fx' = 0$ | $x' \sim Hx$ |
| DoF | **5** (3 rot + 3 trans − 1 scale) | **7** (9 − 1 scale − 1 for $\det F = 0$) | **8** |
| Rank | 2, with its **two non-zero singular values equal** | 2 ($\det F = 0$), singular values not equal | 3 (invertible) |
| Minimum matches | 5 (5-point); 8 with the linear method | 7; **8** with the linear 8-point method | 4 |
| What you can get out | **R and t (t only up to scale)**: `cv2.recoverPose` | epipolar lines, epipoles; R, t only after $E = K^\top F K'$ | plane-induced mapping |
| OpenCV | `cv2.findEssentialMat(p1, p2, K, cv2.RANSAC)` | `cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC)` | `cv2.findHomography` |
| Valid when | the cameras have a baseline ($t \ne 0$) | same | scene is a **plane**, or the camera only **rotates** |

::: trap Degenerate cases: when E and F stop working
- **Pure rotation ($t = 0$):** $E = [0]_\times R = 0$. There is no baseline, so no epipolar geometry. Use a **homography** instead.
- **All points on one plane:** many different F fit the matches equally well, so F is not unique. A homography explains the matches.
- **t only up to scale:** E (and hence the recovered $t$) is defined up to scale, so monocular two-view geometry cannot give metric distances.
:::

::: example Worked example: one match, through E and through F
Slide convention $\hat x = R\hat x' + T$ (a point in camera 2 coordinates, expressed in camera 1). Take $R = I$ and $T = (1, 0, 1)$: camera 2 sits 1 m right and 1 m forward of camera 1. Both cameras have $K = \begin{bmatrix}500&0&320\\0&500&240\\0&0&1\end{bmatrix}$.

**1. Build E.** $[T]_\times = \begin{bmatrix}0&-1&0\\1&0&-1\\0&1&0\end{bmatrix}$, so $E = [T]_\times R = \begin{bmatrix}0&-1&0\\1&0&-1\\0&1&0\end{bmatrix}$.

**2. One 3D point.** $X = (1, 1, 5)$ in camera 1. In camera 2: $X' = R^\top(X - T) = (0, 1, 4)$.

**3. Normalised coordinates** (divide by depth): $\hat x = (0.2, 0.2, 1)$, $\hat x' = (0, 0.25, 1)$.

**4. Epipolar line and check with E:** $E\hat x' = (-0.25, -1, 0.25)$, the line $-0.25\hat u - \hat v + 0.25 = 0$ in normalised image 1. Test: $\hat x^\top E\hat x' = 0.2(-0.25) + 0.2(-1) + 0.25 = 0$ ✔.

**5. Pixels:** $x = K\hat x = (420, 340, 1)$, $x' = K\hat x' = (320, 365, 1)$.

**6. Wrong coordinates into E:** $x^\top E\,x' = -44\,475 \ne 0$. **E only works on normalised coordinates.**

**7. Build F** $= K^{-\top}EK^{-1} \propto \begin{bmatrix}0&-4&960\\4&0&-3280\\-960&3280&0\end{bmatrix}$ (scaled by $10^6$; scale does not matter).

**8. Line with F, in pixels:** $Fx' \propto (-500, -2000, 890\,000) \propto (1, 4, -1780)$, i.e. the line $u + 4v - 1780 = 0$ in image 1. Check the true match: $420 + 4\cdot340 - 1780 = 0$ ✔.

**9. Epipole** (where the line of **every** point passes through): the image of camera 2's centre $T = (1, 0, 1)$ in image 1 is $K(1, 0, 1)/1 = (820, 240)$. Check: $820 + 4\cdot240 - 1780 = 0$ ✔. It lies off the 640-wide image, because camera 2 is to the right.
:::

::: answer Statement drill: Correct or Wrong?
| Statement | Answer |
|---|---|
| E can be applied directly to pixel coordinates. | **Wrong**: normalise with $K^{-1}$ first (or use F) |
| F can be estimated from point matches without knowing K. | **Correct** |
| E has 5 degrees of freedom; F has 7. | **Correct** |
| E and F are both rank 2. | **Correct** |
| E's two non-zero singular values are equal. | **Correct** (F's are generally not) |
| Given x, the constraint $x^\top F x' = 0$ tells you exactly where $x'$ is. | **Wrong**: only which **line** it is on |
| From E you can recover R and t, with t only up to scale. | **Correct** |
| With known intrinsics, $E = K^\top F K'$ (slide convention). | **Correct** |
| If the camera only rotates, E is the right model for its motion. | **Wrong**: $t = 0$ gives $E = 0$; use a homography |
| F depends on the 3D scene points. | **Wrong**: only on the cameras ($K, K', R, t$) |
| The epipole is the image of the other camera's centre. | **Correct** |
| The 8-point algorithm needs at least 8 correspondences. | **Correct** |
:::

## The essential matrix

::: term Calibrated coordinates | normalised coordinates | normalized image coordinates
Pixels with the intrinsics removed: $\hat x = K^{-1}x$ (slide 8). They are the direction of the viewing ray, $\hat x = X/Z$ in camera coordinates.
:::

The full definition of the [[essential matrix]] is in chapter 10. The Week 4 derivation and properties (slides 8–10):

::: steps Deriving E (slide 9)
With $\hat x = R\,\hat x' + T$ (the point seen by the right camera expressed in the left frame; any scale):
1. Cross with $T$ on both sides: $T\times\hat x = T\times R\hat x' + T\times T = T\times R\hat x'$ (since $T \times T = 0$).
2. Dot with $\hat x$: $\hat x\cdot(T\times\hat x) = 0$ (perpendicular), so $0 = \hat x\cdot(T \times R\hat x')$.
3. In matrix form: $\hat x^\top E\,\hat x' = 0$ with $E = [T]_\times R$.
:::

::: exam Properties of E (slide 10)
- $\hat x^\top E\,\hat x' = 0$, $E = [t]_\times R$, a 3×3 matrix.
- $E\hat x'$ is the epipolar line associated with $\hat x'$ ($l = E\hat x'$); $E^\top\hat x$ is the epipolar line associated with $\hat x$ ($l' = E^\top\hat x$).
- $E e' = 0$ and $E^\top e = 0$ (the epipoles are its null vectors).
- $E$ is **singular (rank two)**; its two non-zero singular values are equal.
- $E$ has **five degrees of freedom** (3 rotation + 3 translation − 1 scale).
:::

![Slide 8: normalised coordinates.](slide:w04-epipolar/8)

![Slide 9: deriving the essential matrix.](slide:w04-epipolar/9)

![Slide 10: properties of E.](slide:w04-epipolar/10)

---

## The fundamental matrix

::: term Fundamental matrix
The 3×3 matrix relating **pixel** coordinates of corresponding points directly, without knowing $K$ (slide 11): substitute $\hat x = K^{-1}x$ into $\hat x^\top E\hat x' = 0$:
$$x^\top F\,x' = 0 \quad\text{with}\quad F = K^{-\top} E\,K'^{-1}$$
Properties (slide 12):
- $Fx'$ is the epipolar line of $x'$; $F^\top x$ is the epipolar line of $x$;
- $Fe' = 0$ and $F^\top e = 0$;
- $F$ is **singular, rank two: $\det F = 0$**;
- $F$ has **seven degrees of freedom** (9 entries − 1 scale − 1 for $\det F = 0$).
:::

::: exam E or F: which coordinates go in?
| | Acts on | Needs K? | Constraint |
|---|---|---|---|
| **Essential matrix E** | **normalised (calibrated) camera coordinates** $\hat x = K^{-1}x$ | yes, to normalise first | $\hat x^\top E\,\hat x' = 0$ |
| **Fundamental matrix F** | **homogeneous pixel coordinates** $x = (u, v, 1)$ | no: K is folded into F | $x^\top F\,x' = 0$, $F = K^{-\top}EK'^{-1}$ |

Neither maps a point to its match: both map a point to the **epipolar line** in the other image (the match lies somewhere on that line).
:::

::: trap Two conventions: slides vs OpenCV / textbook
The slides write $x^\top F x' = 0$ with $l = Fx'$, "the **transpose** of the Hartley & Zisserman form used in the textbook" (slide 12). **OpenCV** (and H&Z) use $x_2^\top F x_1 = 0$, with $l_2 = F x_1$ the line in image 2. So $F_{\text{slides}} = F_{\text{OpenCV}}^\top$. Whatever the convention, the line for a point is "F times that point", and it lies in the **other** image. Check which image each point belongs to before multiplying.
:::

::: vars Every symbol in xᵀ F x' = 0
| Symbol | Meaning |
|---|---|
| $x = (x, y, 1)$ | pixel in image 1, homogeneous |
| $x' = (x', y', 1)$ | its match in image 2 |
| $K, K'$ | intrinsics of the two cameras |
| $E$ | essential matrix ($[t]_\times R$) |
| $F$ | fundamental matrix, $F = K^{-\top}EK'^{-1}$ (slide convention) |
| $l = Fx'$ | epipolar line in image 1, written as $(a, b, c)$: the points with $au + bv + c = 0$ |
| $e, e'$ | epipoles: null vectors of $F^\top$ and $F$ |
:::

::: term Epipolar line equation | line coefficients
A line in an image is a 3-vector $l = (a, b, c)$: the pixel $(u, v)$ is on it when $au + bv + c = 0$, i.e. $l^\top x = 0$. The **distance** of a pixel from the line is $|au + bv + c|/\sqrt{a^2 + b^2}$: the "epipolar residual" used to test matches. `cv2.computeCorrespondEpilines(pts, whichImage, F)` returns normalised $(a, b, c)$ with $a^2 + b^2 = 1$.
:::

![Slide 11: from E to F.](slide:w04-epipolar/11)

![Slide 12: properties of F.](slide:w04-epipolar/12)

::: example Tiny worked example: is a point on the epipolar line?
Line $l = (0, 1, -240)$ means $v = 240$ (a horizontal scanline, as in rectified stereo). Pixel $(410, 243)$: $0\cdot410 + 1\cdot243 - 240 = 3$, distance $3/\sqrt{0 + 1} = 3$ px from the line. Pixel $(380, 240)$: residual 0 → on the line.
:::

### Computing F: the 8-point algorithm

::: term 8-point algorithm | eight-point algorithm | normalised 8-point
DLT for $F$ (slide 13): each correspondence gives one linear equation in the 9 entries,
$$x x' f_{11} + x y' f_{12} + x f_{13} + y x' f_{21} + y y' f_{22} + y f_{23} + x' f_{31} + y' f_{32} + f_{33} = 0$$
(slide convention). Stack $n \ge 8$ rows into $A\mathbf f = 0$ and solve by SVD (last column of V). Steps (slide 14):
1. **Normalise** image coordinates ($\tilde x = Tx$, $\tilde x' = T'x'$).
2. **RANSAC with 8 points**; initial solution via SVD; **enforce $\det\tilde F = 0$ by SVD** (set the smallest singular value to 0, recompose).
3. **De-normalise:** $F = T^\top \tilde F T'$.

Compare the homography (no translation, slide 14): $x' = Hx$, RANSAC with **4** points, no rank constraint, $H = T'^{-1}\tilde H T$. OpenCV: `F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.99)` (threshold in pixels, confidence); `mask` marks inliers.
:::

::: trap Why enforce rank 2?
The linear SVD solution with noisy points is generally **rank 3**: then the epipolar lines don't all pass through one epipole. Setting the smallest singular value to zero gives the closest rank-2 matrix.
:::

![Slide 13: the 8-point algorithm.](slide:w04-epipolar/13)

![Slide 14: homography vs fundamental matrix estimation.](slide:w04-epipolar/14)

@@recipe fundamental_matrix.py

### Back to rectified stereo (slides 15–19)

To use **block matching** to produce 3D points, we first **convert to rectified stereo** (slide 15): match some points → compute F → compute rectifying transformations that send the epipoles to infinity → warp both images so they are **scan-line aligned** (slides 17–19). OpenCV: calibrated `cv2.stereoRectify`; uncalibrated `cv2.stereoRectifyUncalibrated(pts1, pts2, F, imgSize)` → two homographies → `cv2.warpPerspective`.

::: trap Knowing F does not rectify anything
F (and the constraint $x^\top F x' = 0$) describes the geometry of the **original, unrectified** images: it holds for every match whether or not the images are rectified, and its epipolar lines are generally **slanted** (slides 6–7). The scanlines only become horizontal and aligned after a **separate step**: compute two rectifying homographies from F (or from the calibration) and **warp** both images. F is an input to rectification, not the rectification itself.
:::

![Slide 15: how would you convert to rectified stereo?](slide:w04-epipolar/15)

![Slide 16: rectified epipolar geometry.](slide:w04-epipolar/16)

![Slide 18: match points, compute F.](slide:w04-epipolar/18)

![Slide 19: rectified images are scan-line aligned.](slide:w04-epipolar/19)

![Slide 17.](slide:w04-epipolar/17)

---

## Where learning enters two-view geometry (slides 20–24)

The pipeline: **match → estimate E or F → rectify → disparity → $Z = fB/d$** (slide 20). Learning enters in the same three roles as calibration: **measurements** (better correspondences into an unchanged solver), **hybrid** (a differentiable solver), **priors** (the network supplies what the data cannot). The third role is **where units and scale break**.

::: term Learned correspondence
SuperPoint, LightGlue, LoFTR ([chapter 02](02-edges-features-flow.html#learned-features-and-matching-slides-56-68)) replace hand-crafted descriptors and the ratio test, but **everything downstream is unchanged**: still normalised 8-point, still RANSAC, still the rank-2 projection. The **epipolar residual** decides whether the matches fit one rigid motion: a confident match can still be wrong (slide 21).
:::

::: term RAFT-Stereo | learned stereo
Replaces the hand-designed **matching cost and disparity optimiser** (slide 22). It does **not** replace: it still expects a **rectified pair**, and still needs **f and B** to turn disparity into metres. Fails on occlusion, textureless surfaces, domain shift. "An accurate disparity with a wrong baseline is still a wrong depth."
:::

::: term Monocular depth | Depth Anything | relative depth | metric depth
Depth from **one** image (slide 23). $Z = fB/d$, and one image has **no B**: metric depth from one image is hard not because the problem is difficult, but because **the information is absent**. **Depth Anything V2** returns **relative depth**: it orders the scene but cannot say 4 m or 8 m. "Metric" variants learn scale from a training domain and **transfer only as far as that domain does**. "A network cannot manufacture a baseline."
:::

::: exam What learning changes, and what it keeps (slide 24)
- **Correspondence:** learned matchers replace descriptors; **E and F still verify**.
- **Stereo:** networks replace the cost; **calibration still supplies scale**.
- **Monocular:** priors replace the second view; **scale must be validated**.
- **Calibration:** learned cues replace the target, **not the camera model**.
- Use learning where measurement is hard; keep geometry for units, constraints and validation.
:::

![Slide 20.](slide:w04-epipolar/20)

![Slide 21: learned correspondence.](slide:w04-epipolar/21)

![Slide 22: RAFT-Stereo.](slide:w04-epipolar/22)

![Slide 23: monocular depth.](slide:w04-epipolar/23)

![Slide 24: what learning changes, and what it keeps.](slide:w04-epipolar/24)

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| K, R, t (or rvec), 3D points | pixel coordinates, depth, camera centre, decompose P | [projection recipe](#camera-projection) |
| ≥ 6 3D–2D pairs or ≥ 4 2D–2D pairs | P or H by DLT, smallest singular value | [DLT recipe](#calibration-with-a-planar-pattern-homographies-zhang-s-method) |
| chessboard images or points | K, distortion, RMS error, undistorted point | [calibration recipe](#lens-distortion) |
| matched points in two images | F, inliers, epipolar line, epipole, E, R and t | [fundamental matrix recipe](#computing-f-the-8-point-algorithm) |

---

## Theory checklist

- [ ] Extrinsics = camera pose wrt world (R, t: 6 DoF); intrinsics = the rest (K: $f_x, f_y, c_x, c_y$, skew: 5 DoF) + distortion.
- [ ] $\lambda x = K[R|t]X$; projection depends on X/Z; P has 11 unknowns; λ gives no third equation.
- [ ] DLT: 2 equations per 3D–2D point → 6 points; $A\mathbf p = 0$; SVD; last column of V (smallest singular value).
- [ ] Planar pattern: Z = 0 → homography (8 DoF, 4 points); move the pattern, many orientations; normalised DLT (zero mean, average distance √2); RANSAC for robustness + nonlinear least squares (LM on reprojection error) for accuracy.
- [ ] Radial distortion $x(1 + \kappa_1 r^2 + \kappa_2 r^4)$; barrel ($\kappa_1 < 0$), pincushion ($\kappa_1 > 0$), fisheye.
- [ ] Learning in calibration: measurements / hybrid / priors; GeoCalib predicts up-vector + latitude fields + confidence, differentiable LM; recovers f, roll, pitch; assumes centred principal point.
- [ ] Epipoles: inside the image, at infinity (parallel planes → scanlines), focus of expansion (forward motion).
- [ ] E: $\hat x^\top E\hat x' = 0$, $E = [t]_\times R$, rank 2, 5 DoF, $Ee' = 0$, lines $E\hat x'$ and $E^\top\hat x$.
- [ ] F: $x^\top Fx' = 0$, $F = K^{-\top}EK^{-1}$, rank 2 ($\det F = 0$), 7 DoF; slides use the transpose of OpenCV's convention.
- [ ] 8-point: normalise, RANSAC (8 points), SVD, enforce rank 2, de-normalise. Homography: 4 points, no rank constraint.
- [ ] Learning: matchers feed the same E/F + RANSAC; RAFT-Stereo still needs rectification, f and B; monocular depth is relative, and a network cannot manufacture a baseline.

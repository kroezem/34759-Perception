---
title: Stereo vision — epipolar geometry, disparity, depth, correspondence
nav_title: "04 · Stereo vision"
section: Topics
decks: [w03]
order: 4
summary: "Week 3. Two cameras give depth: the pinhole model, epipolar geometry (baseline, epipole, epipolar plane and line, 1D search), rectification, depth from disparity Z = fB/d, the correspondence problem and its soft constraints, sparse vs dense, local (SAD/SSD/NCC windows) vs global (energy minimisation) matching, template matching, StereoBM/SGBM."
keywords: "week 3 stereo vision binocular baseline epipole epipolar plane epipolar line epipolar constraint 1D search rectification rectified parallel horizontal epipolar lines epipoles at infinity disparity depth Z = f B / d similar triangles disparity map correspondence problem similarity uniqueness ordering disparity gradient sparse dense local area-based global energy data term smoothness term dynamic programming graph cuts SAD SSD NCC window size template matching matchTemplate TM_SQDIFF TM_CCORR_NORMED StereoBM StereoSGBM numDisparities blockSize reprojectImageTo3D Q matrix occlusion textureless"
---

::: tip How to use this page
The Week 3 "Stereo Vision" deck. The general two-view case with the **fundamental and essential matrix** is in the Week 4 epipolar deck: [chapter 05](05-camera-calibration-epipolar.html). For numbers, jump to **[Which recipe?](#which-recipe-for-which-question)**.
:::

## At a glance

Two cameras a known distance apart see the same scene. A point that is **close** appears at very different x-positions in the two images; a point **far away** appears at almost the same position. That horizontal shift, the **disparity**, gives the depth:

$$Z = \frac{f\cdot B}{d}, \qquad d = x_L - x_R$$

The rest of the lecture is about **finding which pixel in the right image matches each pixel in the left** (the correspondence problem), using epipolar geometry to shrink the search to a single line.

| Step | What | Slides |
|---|---|---|
| Geometry | the match of $p$ must lie on the **epipolar line**: a 1D search | 13–24 |
| Rectification | warp both images so epipolar lines are **horizontal rows** | 26–30 |
| Depth | similar triangles → $Z = fB/d$ | 32–43 |
| Correspondence | soft constraints; sparse vs dense; local windows (SAD/SSD/NCC) vs global energy | 45–59 |

![Slide 3: outline.](slide:w03/3)

![Slide 9: stereo computation. Left + right image → disparity map → 3D.](slide:w03/9)

---

## What is stereo vision?

::: term Stereo vision | stereo | binocular vision
Recovering **depth (3D structure)** from **two images** of the same scene taken from slightly different positions, like our two eyes. "The mind perceives an object of three dimensions by means of the two dissimilar pictures projected by it on the two retinae" (Wheatstone 1838, slide 8). Applications include 3D cinema and TV (slide 6), stereo cameras on robots, and depth sensors.
:::

::: exam Baseline size (slide 7)
Human eyes are ~**6 cm** apart; a hammerhead shark's ~**50 cm**. A **larger baseline gives larger disparities**, so better depth resolution at long range, but makes matching harder (the views differ more and more points are seen by only one camera).
:::

![Slide 6: stereo in 3D cinema and TV.](slide:w03/6)

![Slide 7: baselines in nature.](slide:w03/7)

![Slide 8: Wheatstone 1838 and stereo cameras.](slide:w03/8)

![Slide 5.](slide:w03/5)

---

## The pinhole camera (slides 11–12)

::: term Pinhole camera model | pinhole model | pinhole camera
The simplest camera model: all light rays pass through a single point, the **camera centre** (optical centre) $C$, and hit the **image plane** at distance $f$ (the **focal length**) behind it (drawn in front for convenience). The **principal axis** is the line through $C$ perpendicular to the image plane; it hits the plane at the **principal point** $p$. A 3D point $(X, Y, Z)$ in camera coordinates projects to $x = f\,X/Z$, $y = f\,Y/Z$: the further away (larger $Z$), the closer to the image centre. In pixels: $u = f_x X/Z + c_x$, $v = f_y Y/Z + c_y$. The full model with the calibration matrix $K$ is in [chapter 05](05-camera-calibration-epipolar.html).
:::

![Slide 12: pinhole model with camera centre C, principal axis, image plane and focal length f.](slide:w03/12)

![Slide 11.](slide:w03/11)

::: example Tiny worked example: projection
$f = 500$ px, principal point $(320, 240)$. The point $(X, Y, Z) = (0.4, -0.2, 2)$ m projects to $u = 500\cdot0.4/2 + 320 = 420$, $v = 500\cdot(-0.2)/2 + 240 = 190$. Move it to $Z = 4$ m: $u = 370$, $v = 215$ (twice as close to the centre).
:::

---

## Epipolar geometry

If we see a point $p$ in camera 1, are there any constraints on where we will find it ($p'$) in camera 2 (slide 14)? **Yes:** the 3D point lies somewhere on the ray from $O$ through $p$, and every point on that ray projects into camera 2 somewhere on **one line**.

::: term Baseline
The line connecting the **two camera centres** $O$ and $O'$ (slide 18). Its length $B$ is the distance between the cameras.
:::

::: term Epipole | epipoles
The point where the **baseline intersects an image plane** (slide 19): $e$ in image 1, $e'$ in image 2. Equivalently, $e'$ is the image of camera centre $O$ as seen by camera 2. **All epipolar lines pass through the epipole** (slide 23). The epipole can lie outside the image, or at **infinity** (when the baseline is parallel to the image plane, e.g. rectified stereo).
:::

::: term Epipolar plane
The plane that contains the **two camera centres and the 3D point** $X$ (slide 20). Every 3D point defines its own epipolar plane; all of them contain the baseline (they rotate around it like pages of a book).
:::

::: term Epipolar line | epipolar lines
The **intersection of the epipolar plane with an image plane** (slide 21). For a point $p$ in image 1, its match $p'$ must lie on the epipolar line $l'$ in image 2, so we **search for matches along epipolar lines**: the correspondence search becomes a **1D problem** (slide 22).
:::

::: term Epipolar constraint
The rule that the match of a point must lie on the corresponding epipolar line. Algebraically $p'^\top F\,p = 0$ (pixels, fundamental matrix $F$) or $\hat p'^\top E\,\hat p = 0$ (normalised coordinates, [[essential matrix]] $E$), see [chapter 05](05-camera-calibration-epipolar.html).
:::

![Epipolar geometry: every 3D point on the ray through p projects onto the same epipolar line in image 2.](diagram:st_epipolar.png)

![Slide 21: baseline, epipoles, epipolar plane, epipolar lines.](slide:w03/21)

![Slide 22: search along the epipolar line, a 1D problem.](slide:w03/22)

![Slide 24: where are the epipoles in this case?](slide:w03/24)

::: answer Slide 24 / 30: "Where are the epipoles?"
- **Converging cameras** (slide 24): the epipolar lines in each image are not parallel; extend them and they meet at the epipole, usually **outside the image** (the other camera is off to the side, not visible).
- **Rectified / parallel cameras** (slide 30): the epipolar lines are **parallel** horizontal rows, so they "meet" at **infinity**: the epipoles are **at infinity** (the baseline is parallel to the image planes and never intersects them).
:::

Slides 13–20 and 23 build the same picture step by step: scene point, image planes and optical centres (13), the question of where $p'$ can be (14–17), baseline (18), epipoles (19), epipolar plane (20), all epipolar lines intersect at the epipoles (23).

![Slide 13.](slide:w03/13)

---

## Rectified stereo

::: term Rectification | stereo rectification | rectified stereo
The original images are **reprojected onto a common plane parallel to the baseline** (slide 28). After rectification the **epipolar lines become parallel** (and, under certain conditions, also **horizontal**) and corresponding points lie in the **same row**. Matching then means sliding along one row. The epipoles move to **infinity**. OpenCV: `cv2.stereoRectify` → `cv2.initUndistortRectifyMap` → `cv2.remap`; `stereoRectify` also returns the **Q** matrix used by `reprojectImageTo3D`.
:::

![Slide 26: the general (converging) case.](slide:w03/26)

![Slide 27: the rectified case.](slide:w03/27)

![Slide 28: rectification reprojects both images onto a plane parallel to the baseline.](slide:w03/28)

![Slide 29: rectified pair, corresponding points on the same row.](slide:w03/29)

![Slide 30: all epipolar lines intersect at the epipoles: where are they here?](slide:w03/30)

---

## Depth from disparity

Assume for now that we can find the matching point along the row (slides 32–41):

::: term Disparity | disparity map
The difference in horizontal image position of the same scene point in the left and right rectified images: $d = x_L - x_R$ (pixels). **Large disparity = close**, **small disparity = far**, zero disparity = infinitely far. A **disparity map** stores $d$ for every pixel of the reference (left) image, usually displayed with bright = near (slide 43).
:::

::: term Depth from disparity | triangulation | depth
For a rectified pair, **similar triangles** (slides 37–41) give
$$\frac{B - x_L + x_R}{Z - f} = \frac{B}{Z} \quad\Longrightarrow\quad Z = f\,\frac{B}{x_L - x_R} = \frac{f\,B}{d}$$
Depth is **inversely proportional to disparity**. Units: $f$ and $d$ in pixels (same unit), $B$ in metres → $Z$ in metres.
:::

::: vars Every symbol in Z = fB/d
| Symbol | Meaning | Unit |
|---|---|---|
| $Z$ | depth: distance from the camera **plane** to the point, along the optical axis | m |
| $f$ | focal length | **pixels** (from calibration, $f_x$) |
| $B$ | baseline: distance between the two camera centres | m |
| $x_L, x_R$ | x-coordinate of the point in the left / right image, measured from each image's principal point | pixels |
| $d = x_L - x_R$ | disparity | pixels |
:::

::: exam Which way does the depth go wrong?
$Z = fB/d$, so $Z$ is **proportional to f and to B** and **inversely proportional to d**:

| What is wrong | Effect on every computed depth |
|---|---|
| baseline used is **larger** than the true one | depth **too large** (by the same factor) |
| baseline used is **smaller** than the true one | depth **too small** |
| focal length used is **larger** than the true one | depth **too large** |
| disparity measured **too large** (e.g. +1 px) | depth **too small** |
| disparity measured **too small** | depth **too large** |

A learned matcher (RAFT-Stereo) only produces $d$: if $d$ is right but $B$ is wrong, the depths are wrong by exactly the ratio $B_{used}/B_{true}$.
:::

::: example Tiny worked example: a wrong baseline
$f = 700$ px, $d = 20$ px, true $B = 0.10$ m → $Z = 700\cdot0.10/20 = 3.5$ m. Software uses $B = 0.20$ m → $Z = 7.0$ m: **twice the baseline, twice the depth** (too large). With $B = 0.05$ m → 1.75 m (too small).
:::

![Top view of a rectified rig: similar triangles give Z = fB/d.](diagram:st_rectified_top.png)

![Slide 41: solving for Z.](slide:w03/41)

![Slide 43: reference image and disparity map.](slide:w03/43)

![Depth is 1/disparity, so a 1-pixel disparity error matters a lot at long range.](diagram:st_depth_disparity.png)

::: example Tiny worked example: depth from disparity
$f = 720$ px, $B = 0.12$ m, $x_L = 412$, $x_R = 394$ → $d = 18$ px → $Z = 720\cdot0.12/18 = 86.4/18 = $ **4.8 m**.
- Point at 2 m: $d = 86.4/2 = 43.2$ px.
- Double the baseline: every disparity doubles; the same 1-px error gives half the depth error.
- Depth error: $|\Delta Z| \approx \frac{Z^2}{fB}|\Delta d|$. At 4.8 m a 1-px error gives $4.8^2/86.4 = 0.27$ m; at 20 m it gives 4.6 m.
:::

::: example Tiny worked example: 3D point from a pixel
Same rig, principal point $(c_x, c_y) = (320, 240)$, left pixel $(u, v) = (412, 300)$, $Z = 4.8$ m: $X = (u - c_x)Z/f = 92\cdot4.8/720 = 0.613$ m, $Y = (v - c_y)Z/f = 60\cdot4.8/720 = 0.4$ m.
:::

::: trap Disparity units and sign
- OpenCV `StereoBM`/`StereoSGBM` return **int16 disparities × 16**: divide by 16 (`disp = raw.astype(np.float32) / 16`). Invalid pixels are ≤ `minDisparity − 1` (e.g. −1 after scaling): mask them out before $Z = fB/d$.
- $d$ is positive with $d = x_L - x_R$ (the point is further right in the left image). If a question defines it the other way round, follow the question.
- If images were downscaled by $s$, scale $f$ (pixels) and $d$ by $s$, but **not** $B$.
:::

Slides 33–40 build the derivation step by step (one camera, two cameras with baseline $B$, the unknown $Z$, similar triangles); slide 42 shows the geometry once more.

![Slide 39: similar triangles.](slide:w03/39)

@@recipe stereo_depth.py

---

## The correspondence problem

::: term Correspondence problem | stereo matching | stereo correspondence
How to match **corresponding pixels** between the two stereo images: which pixel in the right image shows the same scene point as this pixel in the left (slide 45)? Everything above assumed it was solved.
:::

::: term Soft constraints | uniqueness constraint | ordering constraint | similarity constraint | disparity gradient
Beyond the **hard** epipolar constraint, "soft" constraints help identify correspondences (slide 46):
- **Similarity:** corresponding regions look alike.
- **Uniqueness:** a pixel has **at most one** match in the other image.
- **Ordering:** points keep their **left-to-right order** along the epipolar line (fails for thin foreground objects).
- **Limited disparity gradient:** disparity changes smoothly across a surface (neighbouring pixels have similar depth).
:::

::: exam Assumptions (slide 47)
To find matches we assume that **most scene points are visible from both views** and that **image regions for the matches are similar in appearance**.
:::

::: term Occlusion | half-occlusion
A scene point visible in **one** camera but hidden from the other (e.g. background just beside a foreground object's edge). It has **no correct match**, so any disparity found there is wrong. Left–right consistency checks detect it.
:::

![Slide 45.](slide:w03/45)

![Slide 46: soft constraints.](slide:w03/46)

![Slide 47: assumptions.](slide:w03/47)

### Sparse vs dense

::: term Sparse stereo | sparse correspondence
**Extract features** (e.g. SIFT, SURF, Harris) in both images **and match them** (slide 49). Depth only at those points.
- **Pros:** distinctive, reliable matches; fast; robust to illumination; no rectification strictly needed.
- **Cons:** only a **few** 3D points, no surface; nothing in textureless areas.
:::

::: term Dense stereo | dense correspondence
Find a correspondence (a disparity) for **every pixel** of the reference image (slide 50): a full disparity map. Methods: **local (area-based)**, **global (energy-based)**, and others (slide 48).
:::

![Slide 48: sparse output vs dense output (local, global, other).](slide:w03/48)

![Slide 49: sparse stereo, pros and cons.](slide:w03/49)

### Local (window) methods

::: steps Dense local matching (slides 50–51)
For each epipolar line (row), for each pixel in the left image:
1. compare it with **every pixel on the same epipolar line** in the right image (within a disparity range);
2. choose the pixel that **maximises a similarity** metric (or **minimises a dissimilarity**).

**Improvement:** don't match single pixels, but **windows** around them (a single pixel value is far too ambiguous).
:::

::: term SAD | sum of absolute differences
$\text{SAD}(d) = \sum_{(i,j)\in W} |I_L(x+i, y+j) - I_R(x+i-d, y+j)|$. Dissimilarity: **lower is better**; 0 = identical. Cheap.
:::

::: term SSD | sum of squared differences
$\text{SSD}(d) = \sum_{(i,j)\in W} \big(I_L(x+i, y+j) - I_R(x+i-d, y+j)\big)^2$. Dissimilarity: **lower is better**. Punishes big differences more than SAD (slide 53: the SSD curve over $d$, its minimum $d_{min}$ is the best matching disparity).
:::

::: term NCC | normalised cross-correlation | normalized cross correlation
$\text{NCC}(d) = \dfrac{\sum (I_L - \bar I_L)(I_R - \bar I_R)}{\sqrt{\sum (I_L - \bar I_L)^2 \sum (I_R - \bar I_R)^2}}$ over the window. Similarity in $[-1, 1]$: **higher is better**, 1 = perfect. Subtracting the means and dividing by the norms makes it **invariant to brightness offset and contrast (gain)** differences between the cameras. Undefined on a flat window (division by zero).
:::

![Slide 52: SAD, SSD, normalised cross-correlation.](slide:w03/52)

![Slide 53: SSD along the scanline; the minimum is the best disparity.](slide:w03/53)

![What the cost curve looks like: textured (clear minimum), textureless (flat), repetitive (several minima).](diagram:st_ssd_curves.png)

::: example Tiny worked example: SAD and SSD along a row
Left row `10 10 50 90 40 10 …`, right row `10 50 90 40 10 10 …`; match left pixel 3 (value 90) with a 3-pixel window `[50, 90, 40]`.

| d | right window | SAD | SSD |
|---|---|---|---|
| 0 | [90, 40, 10] | 40+50+30 = 120 | 1600+2500+900 = 5000 |
| **1** | **[50, 90, 40]** | **0** | **0** |
| 2 | [10, 50, 90] | 40+40+50 = 130 | 1600+1600+2500 = 5700 |

Best disparity **d = 1** (minimum SAD/SSD; NCC = 1).
:::

::: exam Window size (slide 54: pros and cons)
| | Small window (W = 3) | Big window (W = 21) |
|---|---|---|
| Detail | fine detail, sharp depth edges | blurred: objects "fatten" across depth edges |
| Noise | **noisy**, many wrong matches | smooth, robust |
| Textureless areas | ambiguous | more texture inside the window → better |
| Assumption | – | assumes the whole window has one disparity (fronto-parallel): wrong at depth edges and on slanted surfaces |
:::

![The same scene matched with a 3×3 and a 21×21 window.](diagram:st_window_size.png)

![Slide 54: SSD with W = 3 and W = 21.](slide:w03/54)

::: exam Good and bad areas to match (slide 55)
- **Good:** strongly **textured** regions with unique patterns (posters, edges with structure, corners).
- **Bad:** **textureless / uniform** regions (white walls, floor: flat cost curve), **repetitive patterns** (several minima), **occluded** regions near depth discontinuities (no true match), **specular / reflective** surfaces (appearance changes with viewpoint), image borders (point not in the other image).
:::

![Slide 55: good and bad areas.](slide:w03/55)

### Global methods

::: term Local stereo | area-based stereo | local methods
Methods where each pixel's disparity is determined **only by the pixel itself and its neighbourhood** (window) (slide 56). Fast, but errors where the window assumption fails.
:::

::: term Global stereo | energy minimisation | data term | smoothness term
Methods that **optimise the disparities of many pixels jointly** (slides 57–59). Better solutions at the expense of more computation. Stereo becomes **energy function minimisation**:
$$E(D) = \underbrace{\sum_p C(p, d_p)}_{\text{data term: matching cost}} + \lambda\underbrace{\sum_{(p,q)\ \text{neighbours}} V(d_p, d_q)}_{\text{smoothness term: penalise disparity jumps}}$$
- **Per scanline** (all pixels of one row jointly): **dynamic programming**.
- **Whole image** jointly: **graph cuts** (or belief propagation).
:::

::: exam What happens if λ (the smoothness weight) goes up or down?
The two terms pull against each other: the **data term** wants each pixel's best local match; the **smoothness term** charges for every disparity jump between neighbours.

| Change | Effect | Use it when |
|---|---|---|
| **Increase λ** | jumps cost more, so flat regions come out as **one smooth disparity**; noise, speckle and the flip-flopping caused by **repetitive or weak texture** disappear | the result is noisy or alternates on a surface that should be flat |
| **Decrease λ** | each pixel follows its own best match: more detail, but **more noise**, like local block matching | real depth edges are being smeared |
| λ too large | real depth boundaries get flattened away (objects merge into the background) | – |

The penalty does not **forbid** jumps. A real depth edge still wins when its data-term saving is bigger than the penalty, which is why raising λ beats "force one disparity per row". In SGBM, λ is split into **P1** (small changes) and **P2** (big jumps): raise them for smoother maps.
:::

::: term Semi-global matching | SGBM | StereoSGBM
Semi-global block matching: aggregates the global energy along several 1D directions (e.g. 8 paths) instead of the full 2D problem. A compromise: much better than local block matching, much faster than graph cuts. OpenCV `cv2.StereoSGBM_create(minDisparity, numDisparities, blockSize, P1, P2)`; **P1** = penalty for a disparity change of 1 between neighbours, **P2** (> P1) = penalty for larger jumps.
:::

::: term StereoBM | block matching
OpenCV's local SAD block matcher: `cv2.StereoBM_create(numDisparities=64, blockSize=15)`. `numDisparities` must be a **multiple of 16**, `blockSize` **odd** (5–255). Input: **rectified, grayscale** images. Other settings used in the Week 3 exercise: `setMinDisparity`, `setUniquenessRatio` (reject if the best cost isn't clearly better than the second), `setSpeckleWindowSize/Range` (remove small blobs), `setDisp12MaxDiff` (left–right check).
:::

![Slide 56: local SSD result with W = 21.](slide:w03/56)

![Slide 57: global methods, per scanline (dynamic programming).](slide:w03/57)

![Slide 58: whole image (graph cuts).](slide:w03/58)

![Slide 59: energy = data + smoothness.](slide:w03/59)

---

## Template matching (Week 3 exercise 1)

::: term Template matching | matchTemplate
Slide a small **template** image over a larger image and compute a (dis)similarity score at every position, the same SAD/SSD/NCC idea used for stereo windows. `res = cv2.matchTemplate(image, template, method)` returns an array of shape $(H - h + 1, W - w + 1)$: the score for the template's **top-left corner** at each position. Then `min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(res)`.
:::

::: trap Max or min? And (x, y)
| Method | Best match at |
|---|---|
| `TM_SQDIFF`, `TM_SQDIFF_NORMED` | **minimum** (`min_loc`) |
| `TM_CCORR`, `TM_CCORR_NORMED`, `TM_CCOEFF`, `TM_CCOEFF_NORMED` | **maximum** (`max_loc`) |

The locations are **(x, y)** = (column, row) of the **top-left corner**. Bottom-right = `(x + w, y + h)` with `h, w = template.shape[:2]`. Template matching is **not** scale- or rotation-invariant.
:::

@@recipe stereo_matching_by_hand.py

---

## Summary (slides 61–65)

The deck's summary: what stereo vision is; stereo/epipolar geometry; the rectified stereo case; depth from stereo matches ($Z = fB/d$); the correspondence problem; dense vs sparse; local vs global; (dis)similarity measures.

![Slide 65: summary.](slide:w03/65)

![Slide 64.](slide:w03/64)

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| f, B, disparity (or $x_L$, $x_R$) | depth Z, 3D point, disparity for a depth, depth error | [depth recipe](#depth-from-disparity) or $Z = fB/d$ by hand |
| two rectified images | disparity map, depth of a region, number of valid pixels | [depth recipe](#depth-from-disparity) (StereoBM/SGBM) |
| two rows / windows of numbers | best disparity by SAD / SSD / NCC | [matching recipe](#template-matching-week-3-exercise-1) |
| an image + a template | location of the template | [matching recipe](#template-matching-week-3-exercise-1) |

---

## Theory checklist

- [ ] Stereo: depth from two views; human baseline ~6 cm; larger baseline → better depth resolution, harder matching.
- [ ] Pinhole: camera centre, image plane, focal length f, principal axis and point; $x = fX/Z$.
- [ ] Baseline (joins the camera centres), epipole (baseline ∩ image plane), epipolar plane (both centres + the 3D point), epipolar line (epipolar plane ∩ image plane). All epipolar lines pass through the epipole. Search becomes 1D.
- [ ] Rectification: reproject onto a common plane parallel to the baseline; epipolar lines parallel (horizontal); epipoles at infinity; same row.
- [ ] $Z = fB/(x_L - x_R) = fB/d$ from similar triangles; $Z \propto 1/d$; error $\propto Z^2$.
- [ ] Correspondence problem; soft constraints: similarity, uniqueness, ordering, limited disparity gradient; assumptions: visible in both, similar appearance.
- [ ] Sparse (features: reliable but few points) vs dense (every pixel: local, global, other).
- [ ] Local: compare windows along the row; SAD, SSD (minimise), NCC (maximise, brightness/contrast invariant). Small window noisy; big window smooth but fattened edges.
- [ ] Bad areas: textureless, repetitive, occlusions, specular, borders.
- [ ] Global: energy = data + smoothness; per scanline dynamic programming; whole image graph cuts; more computation, better results. SGBM in between.

# 04 · Template matching, stereo correspondence and depth

[Start](../README.md) · [Day index](../reference/day-index.md) · [Runnable template and stereo example](../examples/05_stereo.py)

**Source:** Day 5, Stereo Vision PDF pp. 11–24 (projection and epipolar geometry), 26–30 (rectification), 32–43 (disparity), 45–59 (correspondence); Week 3 Exercises 1–2 and solutions. Day 6 supplies stereo project images.

## Template matching: find a known patch

- Match a patch of shape `(h,w)` against a search image of shape `(H,W)` using `matchTemplate`. The output is `(H-h+1, W-w+1)`, indexed by the **top-left** candidate placement. `minMaxLoc` returns positions in `(x,y)) order.
- Use the **maximum** for `TM_CCORR_NORMED` or `TM_CCOEFF_NORMED`. Use the **minimum** for `TM_SQDIFF` and `TM_SQDIFF_NORMED`. The exercise solution changes both the metric and which extremum it reads.
- `CCORR` compares vector alignment; `CCOEFF` first subtracts the local means, reducing sensitivity to additive brightness shifts. Avoid flat patches with normalized coefficient matching. Nor is basic template matching inherently scale- or rotation-invariant; resize/rotate a known template or use [local features](02-features-and-motion.md#descriptor-matching) when viewpoint varies.
- If searching a crop, add its top-left offset to the returned position. If you need the center rather than the top-left, add half the template size.

## Rectification and disparity

A point in the first image restricts its candidate correspondence in the second to an **epipolar line**. In the usual rectified, parallel configuration, matching is along the **same row**, not arbitrary 2D motion. A nearby point generally shifts more between images.

With consistent rectified principal points and `d = x_left - x_right`, the ideal pair satisfies `Z = fx*B/d`. Take focal length `fx` and disparity `d` in pixels, and baseline `B` in the desired depth unit. E.g. 720 px, 0.12 m and 18 px gives 4.8 m. If principal points differ, use calibrated geometry or the supplied `Q` matrix rather than applying the simplified formula blindly.

- Zero disparity gives no finite depth in the simple model. First reject invalid/mismatched values, including the matcher sentinel. Larger positive disparity means closer depth for equal camera geometry.
- Approximate sensitivity: `abs(delta_Z) ≈ fx*B*abs(delta_d)/d²`. A 1 px error is much worse at long range.
- If resizing both images by factor `s`, scale focal length, principal point, and disparity by `s`, not the physical baseline. If using a calibrated `Q`, make sure its geometry matches the current rectified resolution.

## Local and global correspondence

| Choice | Use | Failure to spot |
| --- | --- | --- |
| Sparse SIFT/ORB matches | Need a smaller set of reliable 3D points | No dense surface; verify epipolar constraint. |
| Local block matching (SAD, SSD, or normalized correlation) | Rectified images and usable local texture | Wrong matches in flat/repetitive regions or at occluded pixels. |
| Larger block | More texture and less noisy cost curves | Smears across depth discontinuities. |
| Smaller block | Preserves small/near-boundary structures | Noisy or ambiguous if there isn't enough texture. |
| StereoSGBM | Prefer smoothness while allowing depth boundaries | Tradeoff controlled by disparity change penalties; still fails on occlusions. |

Dense matching builds costs over candidate disparities; a global or semi-global method incorporates neighboring pixels, trading photometric agreement against disparity smoothness. Uniqueness checks, left–right consistency, and speckle filters help reject unreliable matches, but aren't a cure for missing observations.

**OpenCV gotchas:** `numDisparities` is positive and divisible by 16 for BM/SGBM. For StereoBM use a supported positive odd block size (e.g. 15). The standard `compute` output is signed fixed point, so `raw.astype(np.float32)/16` converts to pixels; don't use the raw or visualization-normalized values for depth. Reject invalid raw values at or below `(minDisparity-1)*16`; also reject nonpositive disparities when targeting positive depth with the simple convention.

**3D:** Under the simple model, `X=(u-cx)*Z/fx`, `Y=(v-cy)*Z/fy`. For calibrated rigs, `reprojectImageTo3D(disparity,Q)` handles geometry defined by the camera calibration. Export only valid, finite samples; PLY is a file format, not a reconstruction algorithm.

**Run:** `python examples/05_stereo.py`. Synthetic tests use a known template location and stereo shift. The tests do not claim to reproduce the missing Week 3 exercise photos.

## Theory checklist

Formulas: [formula sheet §4](../reference/formulas.md#4-stereo). Learned stereo (RAFT-Stereo) and monocular depth: [topic 11](11-learned-methods.md#geometry-calibration-and-depth).

- **Stereo vision** recovers depth from two views (like human eyes ~6 cm apart); applications: 3D cinema/TV, robot depth sensing.
- **Epipolar geometry terms:** **baseline** = line joining the two camera centres. **Epipole** = intersection of the baseline with an image plane. **Epipolar plane** = plane containing both camera centres and the 3D point. **Epipolar line** = intersection of the epipolar plane with an image plane. All epipolar lines pass through the epipole. Matches lie on the epipolar line, so the search is **1D**.
- **Rectification:** reproject both images onto a common plane **parallel to the baseline**. Epipolar lines become parallel (and horizontal under suitable conditions), and the epipoles go to infinity. Matching is then along the same row.
- **Depth from disparity:** similar triangles give `Z = f·B/(xL − xR) = f·B/d`. Disparity is inversely proportional to depth: near objects have large disparity.
- **Correspondence problem:** hard constraint is epipolar geometry. **Soft constraints:** similarity (appearance), uniqueness (at most one match), ordering (points keep their order along the epipolar line), limited disparity gradient (smooth surfaces). Assumptions: most points are visible in both views, and matching regions look similar.
- **Sparse vs dense:** sparse = match features (SIFT, SURF, Harris…). Pros: reliable, fast, distinctive. Cons: few 3D points, no surface. Dense = a disparity for every pixel: local (area-based) methods, global (energy-based) methods, others.
- **Local (window) methods:** for each pixel compare windows along the same epipolar line and choose the best (dis)similarity: **SAD, SSD, NCC**. Small windows give more detail but are noisy and ambiguous in low texture. Big windows are smoother and more robust but blur depth discontinuities ("fattening") and lose small structures.
- **Good vs bad areas to match:** textured areas are good. **Bad:** textureless/uniform regions (e.g. a flat black wall), repetitive patterns, occlusions/half-occluded regions near depth edges, specular or reflective surfaces, regions visible in only one view.
- **Global methods:** a pixel's disparity is not decided from its neighbourhood alone. Stereo is posed as **energy minimisation = data term + smoothness term**, optimised jointly along each scanline (dynamic programming) or over the whole image (graph cuts). Better results at more computation. SGBM is the semi-global compromise.

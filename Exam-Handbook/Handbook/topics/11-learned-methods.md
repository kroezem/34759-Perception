# 11 · Learned methods vs classical geometry (all weeks)

[Start](../README.md) · [Glossary](../reference/glossary.md) · [Slide quizzes](../practice/slide-quizzes.md)

**Source:** Week 2 deck "Deep Features and Matching" (PDF pp. 56–68); Week 4 calibration deck (GeoCalib) and epipolar deck ("Where deep learning enters two-view geometry"); Week 7 KalmanNet slide; Week 8 detection slides. These are theory-only; no weights are needed.

**Slide refrain:** *Learning proposes, geometry verifies.* Learned models give better **measurements**; explicit geometry (RANSAC, epipolar residual, calibration) still decides **consistency, units and scale**.

## Where learning enters a pipeline (Week 4 framing)

| Role | What changes | What you can still guarantee |
| --- | --- | --- |
| **Measurements** | learned corners/matches feed an **unchanged** solver | everything the solver guaranteed |
| **Hybrid** | learned cues feed a geometric solver that is **part of the network** (differentiable) | geometry structure kept; accuracy depends on training |
| **Priors** | the network **replaces the known object/second view** | only role that changes guarantees: **units and scale break** |

## Features, matching and flow

| Classical component | Learned replacement | What it does | Geometry check | Typical failure |
| --- | --- | --- | --- | --- |
| Sobel / Canny edges | **learned edge detector** | training decides which structures matter; multi-scale features suppress texture edges; outputs a boundary **probability** per pixel | contour/shape model | texture, blur, **domain shift** |
| Harris + SIFT | **SuperPoint** | one network predicts **keypoints and descriptors**. Training: (1) synthetic pre-training on simple shapes (unambiguous corner labels), (2) **homographic adaptation** (warped views create repeatability targets without manual labels), (3) joint prediction of score map + descriptor map | repeatability across views | low texture, large viewpoint change |
| NN + ratio test | **LightGlue** | **self-attention** (context within each image) + **cross-attention** (between images); predicts correspondences **and unmatched points**; **adaptive computation** (less time on easy pairs); works with SIFT or learned features | epipolar model + RANSAC | repeated patterns |
| detect → describe → match | **LoFTR** (detector-free) | self/cross-attention over **dense** feature maps, match coarsely then refine; finds correspondences where detectors find nothing | epipolar model + RANSAC | occlusion, weak calibration |
| Lucas–Kanade / variational flow | **RAFT** | a feature vector per pixel, **all-pairs correlation volumes**, **iteratively refines** one dense flow field | temporal/scene constraints | large motion, unseen imagery |

- **Canny vs learned edges:** Canny needs no training data, has predictable parameters and low compute, and is deterministic. Learned detectors are stronger on semantic boundaries (they suppress texture edges) but need training data, may degrade under domain shift, and cost more compute. Validate on the target sensor.
- **Sparse vs detector-free vs dense:** SuperPoint+LightGlue = selected locations, efficient for pose and mapping. LoFTR = no separate detector, useful in weakly textured scenes, repeated patterns, difficult viewpoint changes. RAFT = a displacement for nearly every pixel, useful for motion and temporal propagation.
- **Exercise template (slide):** choose a pipeline (classical SIFT + ratio + mutual + RANSAC / SuperPoint + LightGlue + RANSAC / LoFTR + confidence filtering + RANSAC) and justify it from texture, viewpoint change, runtime and failure modes. Report tentative matches, inlier count, inlier ratio and visual plausibility.

## Geometry, calibration and depth

- **Learned correspondence in two-view geometry:** replaces hand-crafted descriptors and the ratio test; **everything downstream is unchanged** (still normalised 8-point, RANSAC, rank-2 projection). The epipolar residual decides whether matches fit one rigid motion: a confident match can still be wrong.
- **RAFT-Stereo:** replaces the hand-designed **matching cost and disparity optimiser**. It still **expects a rectified pair** and still **needs f and B** to turn disparity into metres. Fails on occlusion, textureless surfaces, domain shift. *An accurate disparity with a wrong baseline is still a wrong depth.*
- **Monocular depth:** `Z = fB/d` and one image has no B. Metric depth from one image is not just hard: **the information is absent**. **Depth Anything V2** returns **relative depth** (orders the scene, can't say 4 m vs 8 m). "Metric" variants learn scale from a training domain and transfer only as far as that domain does. *A network cannot manufacture a baseline.*
- **Summary (slide):** correspondence → learned matchers, E/F still verify. Stereo → networks replace the cost, calibration still supplies scale. Monocular → priors replace the second view, so scale must be validated. Calibration → learned cues replace the target, not the camera model. *Use learning where measurement is hard; keep geometry for units, constraints and validation.*

### GeoCalib (single-image calibration)

- Does **not** regress focal length directly. It predicts two **dense per-pixel fields**: the **up-vector field** (where gravity's "up" projects at each pixel) and the **latitude field** (angle between each viewing ray and the horizon plane), plus a **per-pixel confidence**. Both fields are analytically tied to focal length, roll and pitch.
- **Why fields?** A dense geometric quantity is **visible in the image** and can be supervised; a focal length is **not visible anywhere**, it acts only through geometry.
- Architecture: one encoder–decoder CNN → fields + confidence → **differentiable Levenberg–Marquardt** → f, roll, pitch. Gradients flow back through the optimiser, so the network learns fields the optimiser can use and reports low confidence when it cannot.
- Same estimator as classical calibration (non-linear LS / LM); what changes is **where the measurements come from**: *a learned measurement carries an assumption where a target carried a ruler.*

| | Target-based (Zhang) | Single image (GeoCalib) |
| --- | --- | --- |
| Input | many views of a physical target | one ordinary photo |
| Recovers | fx, fy, cx, cy, skew, distortion, poses | focal length, roll, pitch |
| Principal point | estimated | **assumed centred** |
| Distortion | full radial + tangential | one optional parameter |
| Typical accuracy | sub-pixel reprojection error | degrees of error on field of view |
| Needs the camera? | yes, physically | no; works on an image you were sent |
| Fails when | target poorly covered, or one orientation only | scene lacks perspective cues; domain shift |

**Slide take-away questions:** suggested answers, reasoned from the slides (not an official key).
1. *Why can a network predict an up-vector field reliably but not a focal length?* The up/latitude fields are locally visible (vertical structures, horizon, perspective cues) and can be supervised per pixel; focal length is a global parameter with no direct appearance.
2. *GeoCalib assumes a centred principal point. When does that break?* Cropped or off-centre-cropped images, some lens shifts. The error is absorbed into the estimated focal length (and roll/pitch), biasing it.
3. *500 photos from an unknown phone: target-based or single-image?* Single-image (no access to the camera to photograph a target). If you can get the phone, target-based is far more accurate.
4. *A learned calibration reports a focal length 15% wrong: what is corrupted?* Anything metric that uses K: back-projected rays, 3D reconstruction/depth scale, angles, E-matrix pose, PnP translation, rectification. What survives: K-independent results such as 2D matches, F estimated from pixels, image-space detections, relative depth ordering.

## State estimation and detection

- **KalmanNet (Week 7):** the Kalman gain controls how strongly a measurement corrects the prediction. Classical KF: compute K from the covariance recursion with F, H, Q, R. **KalmanNet: an RNN estimates K** from filter signals and their history, while keeping the **shared update** `x̂⁺ = x̂⁻ + K (z − h(x̂⁻))`. Useful when Q, R or the model are unknown or mis-specified.
- **Deep detectors (Week 8):** CNNs learn **features and classifier together** from data. **Two-stage:** propose regions, then classify them (**Faster R-CNN**). **One-stage:** predict boxes and classes in one pass (**YOLO**), faster. Detection is still classification applied to many regions, then IoU + NMS.
- **Beyond boxes:** **semantic segmentation** = a class label for every pixel (road, car, person); **instance segmentation** also separates individual objects (**Mask R-CNN**).

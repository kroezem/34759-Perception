---
title: Learned vs classical methods (all weeks)
nav_title: "11 · Learned vs classical"
section: Topics
order: 11
summary: "One page that lines up every learned method in the course against the classical method it replaces, what stays the same, and how it fails. Uses the Week 4 framing (measurements / hybrid / priors). Every entry links to the full explanation in its own chapter."
keywords: "learned methods deep learning neural network CNN classical geometry measurements hybrid priors SuperPoint LightGlue LoFTR RAFT RAFT-Stereo GeoCalib Depth Anything monocular depth KalmanNet YOLO Faster R-CNN Mask R-CNN what does learning replace what stays the same scale baseline domain shift"
---

::: tip What this page is for
Exam questions like "which part does the network replace?", "what does it still need?" or "why can't it give metric depth?" cut across weeks. This page answers them in one table. Each name links to its full definition, slides and examples in the topic chapter.
:::

## The framing: three places learning can enter (Week 4)

From the calibration and epipolar decks ([chapter 05](05-camera-calibration-epipolar.html#learned-calibration-slides-22-28)): a network can enter a geometric pipeline in **three roles**.

| Role | What the network does | What stays classical | Example |
|---|---|---|---|
| **1. Measurements** | produces better inputs (corners, keypoints, matches, disparities) | the solver is **unchanged** (8-point + RANSAC, least squares) | [[SuperPoint]] + [[LightGlue]] feeding `findFundamentalMat` |
| **2. Hybrid** | learned cues feed a **differentiable geometric solver inside the network** | the geometry (camera model, LM optimiser) | [[GeoCalib]] (up-vector + latitude fields → differentiable LM) |
| **3. Priors** | the network **supplies what the data cannot** (replaces the target, the second view) | nothing guarantees the units: **scale must be validated** | [[monocular depth]] (Depth Anything) |

Only the third role changes what you can **guarantee**. "A learned measurement carries an assumption where a target carried a ruler." "A network cannot manufacture a baseline."

---

## Week by week

| Week | Classical method | Learned replacement | What the network replaces | What still comes from geometry / the model | Typical failure |
|---|---|---|---|---|---|
| 2 · Features | Harris / SIFT / ORB + ratio test | [[SuperPoint]] (detector + descriptor), [[LightGlue]] (attention matcher), [[LoFTR]] (detector-free) | keypoints, descriptors, the matching decision | RANSAC, homography / F estimation downstream | domain shift; confident but wrong matches still need geometric verification |
| 2 · Flow | Lucas–Kanade, Farneback | [[RAFT]] | the per-pixel correspondence search (correlation volume + iterative updates) | the brightness-constancy idea; using the flow (VO, tracking) | textureless regions, large unseen motions |
| 4 · Calibration | Zhang chessboard + LM | [[GeoCalib]] (one image) | the **calibration target** (prior role) | the camera model; LM optimiser (differentiable) | scenes without perspective cues; assumes a **centred principal point**; degrees of FoV error vs sub-pixel for Zhang |
| 4 · Two-view | SIFT + 8-point + RANSAC | learned matchers | the correspondences only | **normalised 8-point, RANSAC, rank-2**: E and F still verify | — |
| 3/4 · Stereo | block matching / SGBM | [[RAFT-Stereo]] | matching cost + disparity optimisation | **rectification**, and $Z = fB/d$: **f and B** still give metres | occlusion, textureless surfaces; "an accurate disparity with a wrong baseline is still a wrong depth" |
| 4 · Depth | stereo ($Z = fB/d$) | [[monocular depth]] (Depth Anything V2) | the **second view** (prior role) | nothing: there is **no B**, so the output is **relative** depth | metric scale only within the training domain |
| 7 · Filtering | Kalman filter | [[KalmanNet]] | **how the gain K is computed** (an RNN instead of the $P, Q, R$ recursion) | predict → innovation → correct structure | needs training data; no calibrated covariance to report |
| 8 · Detection | sliding window + HOG + SVM | [[two-stage detector|Faster R-CNN]], [[one-stage detector|YOLO]], [[instance segmentation|Mask R-CNN]] | features **and** classifier, learned together | boxes, IoU, NMS on the outputs | needs large labelled datasets |
| 10 · SLAM | [[ORB-SLAM]] (hand-crafted features, BA, BoW loops) | learned front ends ([chapter 10](10-visual-odometry-slam.html#modern-visual-slam-systems-slides-41-45)) | features / matching / loop detection | bundle adjustment / pose-graph optimisation in the back end | drift and scale still need geometry (and an IMU or stereo for metric scale) |

---

## The recurring exam points

::: exam What learning changes, and what it keeps (Week 4, slide 24 of the epipolar deck)
- **Correspondence:** learned matchers replace descriptors; **E and F still verify**.
- **Stereo:** networks replace the cost; **calibration still supplies scale**.
- **Monocular:** priors replace the second view; **scale must be validated**.
- **Calibration:** learned cues replace the target, **not the camera model**.
- Use learning where measurement is hard; keep geometry for **units, constraints and validation**.
:::

::: example Tiny worked example: does the network fix it?
1. "A learned stereo network gives disparity 20 px; f = 700 px; the baseline was entered as 0.1 m but is really 0.2 m." Depth $= 700\cdot0.1/20 = 3.5$ m, but the truth is $700\cdot0.2/20 = 7$ m. The network was right; **the geometry input was wrong**, so the depth is wrong.
2. "Depth Anything says pixel A is twice as far as pixel B." That ordering is usable; "A is 8 m away" is not, without a known scale.
3. "LightGlue returns 500 matches with high confidence." Still run `findFundamentalMat(..., FM_RANSAC)` and keep only the inliers: confidence is not geometric consistency.
:::

::: why Why does the course keep the classical methods?
They give **units** (metres, pixels), **guarantees** (a rank-2 F, a reprojection error you can check), **uncertainty** (Kalman covariance) and they **work without training data**. Learned components win where the measurement itself is hard (textureless matching, wide baselines, appearance changes), so modern systems combine both.
:::

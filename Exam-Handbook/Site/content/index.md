---
title: DTU 34759 Perception exam handbook
nav_title: Home
section: Start here
order: 0
search: false
decks: [w01-course]
summary: "Offline handbook for the 2-hour multiple-choice exam (8 Dec 2026). Everything is defined in full, every slide is in here, and everything is searchable."
---

## Find anything in two seconds

Press **⌘K** (Mac) or **Ctrl K** (Windows/Linux), or just **/**, from any page. Then type a few words. Search is **fuzzy**, so typos are fine, and it searches all of these at once:

| Badge | What it finds |
|---|---|
| <span class="r-kind page">page</span> / <span class="r-kind">§</span> | **theory**: handbook pages and every section inside them |
| <span class="r-kind code">code</span> | **code**: every recipe, including the code itself (search `solvePnPRansac`, `findFundamentalMat`…) |
| <span class="r-kind term">term</span> | glossary definitions (every dotted teal word in the text) |
| <span class="r-kind slide">slide</span> | the text of **every lecture slide**, opening the slide image itself |
| <span class="r-kind question">mock Q</span> | a question from the mock exams, with its answer and justification (sidebar → *Previous questions*) |

Multiple words must **all** match (in any order): `kalman missing`, `kabsch reflection`, `fitness rmse`. Use the chips under the search box to show only **Theory**, only **Code**, only terms, only mock questions or only slides. **↑ ↓** moves, **Enter** opens, **⌘/Ctrl + Enter** opens in a new tab.

Other shortcuts: **[** and **]** go to the previous and next page. Click any image to zoom. **◐** (top right) toggles dark mode. Every code block has a **Copy** button.

::: tip Theory and code are separate
Each topic has a **theory page** (under *Topics* in the sidebar: definitions, slides, diagrams, worked examples, no code) and a **code page** (under *Code*: "which recipe for which question", then every runnable recipe in full, no theory). In the theory text, a dashed <span class="r-kind code">code</span> box points to the matching recipe; every recipe links back to its theory.
:::

## Topics

<div class="cards">
<a class="card" href="01-image-processing.html"><b>01 · Image processing</b><span>Pixels, BGR/RGB/HSV, Bayer; mean & weighted kernels, correlation vs convolution, sharpening; thresholding, Otsu, median; morphology; connected components.</span></a>
<a class="card" href="02-edges-features-flow.html"><b>02 · Edges, features & flow</b><span>Gradients, Sobel, LoG, Canny; Harris, scale space, SIFT, ORB; ratio test & matching; Lucas-Kanade, Farneback; SuperPoint, LightGlue, LoFTR, RAFT.</span></a>
<a class="card" href="03-robust-fitting.html"><b>03 · Robust fitting</b><span>Least squares by hand, total least squares, Hough lines & circles (ρ, θ), RANSAC and its iteration formula.</span></a>
<a class="card" href="04-stereo-vision.html"><b>04 · Stereo vision</b><span>Pinhole camera, baseline, epipolar geometry, rectification, disparity and Z = fB/d; SAD/SSD/NCC, window size, occlusion, StereoBM/SGBM.</span></a>
<a class="card" href="05-camera-calibration-epipolar.html"><b>05 · Calibration & epipolar</b><span>P = K[R|t], intrinsics/extrinsics, DLT & SVD, homography, Zhang chessboard, radial distortion, GeoCalib; essential & fundamental matrix, 8-point, RAFT-Stereo, monocular depth.</span></a>
<a class="card" href="06-point-cloud-registration.html"><b>06 · Point-cloud registration</b><span>Pose, ICP, Kabsch, RANSAC in 3D, spin images, PFH/FPFH, fitness vs inlier RMSE, Open3D pipeline.</span></a>
<a class="card" href="07-clustering-regression.html"><b>07 · Clustering & regression</b><span>ML taxonomy; linear & polynomial regression, MSE; k-means (distortion, elbow, silhouette), mean shift (bandwidth, modes), DBSCAN (ε, MinPts, core/border/noise).</span></a>
<a class="card" href="08-state-estimation.html"><b>08 · State estimation</b><span>Histogram filter, Gaussian & Kalman filter (predict/update, every matrix), missing measurements, EKF/UKF, particle filter.</span></a>
<a class="card" href="09-classification-pca-detection.html"><b>09 · Classification & PCA</b><span>Classes, samples, features; PCA (7 steps, 95%), normals & shape features in 3D; k-NN; SVM (margin, support vectors, kernels); detection: sliding window, IoU, NMS, YOLO.</span></a>
<a class="card" href="10-visual-odometry-slam.html"><b>10 · Visual odometry & SLAM</b><span>Rotations & gimbal lock, optical flow/LK, PnP & camera centre, essential matrix & scale, drift, bundle adjustment, VIO, 1D graph SLAM, GN/GD/LM, ORB-SLAM.</span></a>
<a class="card" href="11-learned-vs-classical.html"><b>11 · Learned vs classical</b><span>Every learned method in the course next to the classical one it replaces: what the network replaces, what geometry still supplies, how it fails.</span></a>
</div>


## Code

<div class="cards">
<a class="card" href="code-01-image-processing.html"><b>Code · 01</b><span>Image basics, filters by hand, threshold/morphology/count, Otsu.</span></a>
<a class="card" href="code-02-edges-features-flow.html"><b>Code · 02</b><span>Sobel, Harris, feature matching + homography, Lucas-Kanade.</span></a>
<a class="card" href="code-03-robust-fitting.html"><b>Code · 03</b><span>Least squares, Hough, RANSAC line + iterations.</span></a>
<a class="card" href="code-04-stereo-vision.html"><b>Code · 04</b><span>Depth from disparity, SAD/SSD/NCC by hand.</span></a>
<a class="card" href="code-05-camera-calibration-epipolar.html"><b>Code · 05</b><span>Projection, DLT, chessboard calibration, F / E.</span></a>
<a class="card" href="code-06-point-cloud-registration.html"><b>Code · 06</b><span>4×4 transforms, Kabsch, RANSAC + Kabsch, ICP, Open3D.</span></a>
<a class="card" href="code-07-clustering-regression.html"><b>Code · 07</b><span>Regression & MSE, k-means by hand, mean shift, DBSCAN core/border/noise.</span></a>
<a class="card" href="code-08-state-estimation.html"><b>Code · 08</b><span>Histogram filter, 1D and matrix Kalman, particle filter.</span></a>
<a class="card" href="code-09-classification-pca-detection.html"><b>Code · 09</b><span>PCA by hand, normals & shape features, k-NN, SVM, IoU & NMS.</span></a>
<a class="card" href="code-10-visual-odometry-slam.html"><b>Code · 10</b><span>Rotations, essential matrix pose, PnP, VO chaining, 1D SLAM, GN/LM.</span></a>
</div>

## Calculators

**[Calculators](calculators.html)** (sidebar → *Exam tools*): depth from disparity, pinhole projection, SAD/SSD/NCC, ratio test, IoU + NMS, RANSAC iterations, 1D Kalman, histogram filter, least-squares line, Hough, 2D PCA, SVM side/distance. Each one shows the formula with your numbers substituted.

## Exam tools: two course-wide lookups

- **[What happens if…](what-happens-if.html)**: every parameter in the course, week by week, with what increasing it does and why (baseline, λ, ε, k, Q and R, NMS threshold, pyramid direction…).
- **[Exam wording traps](exam-wording.html)**: statements that are loosely true or contain one overreaching word ("Harris uses the Hessian", "ICP finds the global optimum", "Kalman is optimal"…), with the answer the course expects.

**Paste a whole question into search (⌘K):** with 5+ words it switches to relevance ranking and groups the hits into Glossary / Theory / Code / Mock questions / Slides, and shows which course words it searched for.

## Previous questions

**[Mock 02](practice-mock-02.html)** and **[Mock 03](practice-mock-03.html)** (sidebar → *Previous questions*): every question with its answer, why it is right, why the other options are wrong, and the slides it comes from. Search finds them with the <span class="r-kind question">mock Q</span> badge.

## Lecture slides

Every slide of every lecture is in the sidebar under **Lecture slides**, rendered as images, so you never need to open the PDFs. Search finds the slide text too.

## What the real exam looks like

From the 2026 announcement (`Exam-Reference/exam_announce.txt`) and the 2020/2021 papers:

| | |
|---|---|
| Length | 2 hours, **38 questions**, weights 2–6% each, sum 100% |
| Format | One best answer; wrong = 0, no minus points. Many **"Correct / Wrong" statement grids** |
| Theory | Mostly short **fact recall from the slides** (Harris eigenvalues, SIFT is 128-D, DBSCAN noise points, ICP deterministic, Kalman variance after predict…) |
| Python | The question contains a **code block that generates the data**: copy it into your editor and continue. No internet: only numpy, opencv-python, scikit-learn are promised |
| Pace | About **3 minutes per question**. Skip and come back rather than sink 15 minutes into one |

::: exam Python questions: rules that cost points when broken
1. **Paste the given code exactly as written. Never comment out or "fix" a line of it.** Odd-looking lines (an added offset, a few outliers, a shifted batch) are usually the point of the question.
2. Do the steps **in the stated order**, with the **stated parameters** (connectivity, kernel size, `random_state`, `fit_intercept`…). Each wrong option is usually what you get by skipping or changing one step.
3. "First N rows train, rest held out": fit on `[:N]`, predict and score on `[N:]`. Never fit on everything, and never report the training error.
4. Check the **index convention** (pixel (x, y) is array `[y, x]`; 0- or 1-based IDs) and the **rounding** asked for.
5. If your number matches none of the options, re-read the steps before guessing. Usually one step was skipped.
:::

## About the course

From the Week 1 course-introduction deck (slides 4–19), useful for "what is this course about" questions:

- **Course:** 34759 Perception for Autonomous Systems, 10 ECTS, lecturers Lazaros Nalpantidis and Evangelos Boukas (slides 4–5).
- **What and why** (slides 6–8): *perception* turns raw sensor data into a usable description of the world; an *autonomous system* acts without continuous human control; it needs perception to know where it is and what is around it.
- **General objectives** (slide 9): theory and practice of perception; transform input from **imaging and 3D sensors** into a more abstract description; let systems perceive, act and interact; both the maths and the tools (Python, **OpenCV**, **Open3D**).
- **Learning objectives** (slide 10): 3D reconstruction from multiple views; image feature extraction and matching; ranging sensors; 3D point-cloud processing; combining visual/3D input with state estimation; classical vs learning-based classification; the steps of visual odometry.
- **Literature** (slide 11): Szeliski, *Computer Vision: Algorithms and Applications* (2nd ed., 2022); Forsyth & Ponce, *Computer Vision: A Modern Approach* (2nd ed.).
- **Terminology and timeline** (slides 12–15): Monday lectures + exercises, Thursday weekly projects; final project in groups of 5 (report 10±2 pages + video); exam on **8 December**.
- **Evaluation** (slides 16–18): weekly project hand-ins (pass/fail) and the final project report (pass/fail, worth an extra 20%) plus the **2-hour on-campus online multiple-choice exam, 60% of the grade**.

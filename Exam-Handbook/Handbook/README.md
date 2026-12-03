# DTU 34759 · Perception for Autonomous Systems

Open this **folder** in VS Code. This is a local reference for exam prep; the Markdown, links, search, and included data do not need an internet connection.
[Workspace start](../README.md) · [Weekly Projects](../Weekly-Projects/README.md)

## Exam-day fast path

| I need… | Open |
| --- | --- |
| **A formula, constant or worked number** (Z=fB/d, RANSAC N, Kalman, IoU, DoF of F/E/H/P…) | [Formula sheet](reference/formulas.md) |
| **What a term means** (FPFH, epipole, KalmanNet, gimbal lock, ORB-SLAM…) | [Glossary A–Z](reference/glossary.md) |
| **Code to paste** for a data question (threshold/count, Hough, SIFT, LK, SAD, calibrate, F, ICP, k-means, SVM, PnP…) | [Code cookbook](reference/cookbook.md) |
| **To compute something by hand-type numbers** | `python examples/18_calculators.py --help` ([commands](reference/formulas.md#calculator-commands)) |
| **To open / cluster / register a point cloud file** (.ply .pcd .xyz) | `python examples/17_point_clouds.py --help` |
| **A theory question the lecturers asked in the slides** | [Slide quiz bank](practice/slide-quizzes.md) |
| **An API or a weird result** | [Quick lookup by API or symptom](reference/quick-lookup.md) |
| **The instructors' exact code** | Search (`Cmd+Shift+F`) in `Weekly-Projects/*/Instructor-Solutions/code/*.py` |

Run commands from this `Handbook/` folder with the workspace interpreter: `../.venv/bin/python examples/18_calculators.py dof` (or select `.venv/bin/python` in VS Code and use `python`).

## Start from the problem

| If the question asks you to… | Go to |
| --- | --- |
| Read, index, crop, rotate, resize, or display an image | [Image processing: coordinates and color](topics/01-image-processing.md#coordinates-color-and-dtypes) |
| Work out the output of a kernel, remove noise, or sharpen | [Image processing: filters](topics/01-image-processing.md#filtering) |
| Segment by color, count objects, or replace a background | [Image processing: segmentation](topics/01-image-processing.md#segmentation-and-counting) |
| Find object boundaries, lines, circles, or corners | [Edges, Hough, and interest points](topics/02-features-and-motion.md) |
| Match the same object across two images | [Descriptor matching and rejection](topics/02-features-and-motion.md#descriptor-matching) |
| Estimate motion between frames | [Sparse and dense optical flow](topics/02-features-and-motion.md#optical-flow) |
| Fit a model with outliers or calculate RANSAC iterations | [Robust fitting](topics/03-robust-fitting.md) |
| Find a template, compute disparity, or recover depth | [Stereo vision](topics/04-stereo-vision.md) |
| Calibrate a camera, interpret F/E, or rectify stereo | [Calibration and epipolar geometry](topics/05-calibration-epipolar.md) (⚠ [two F conventions](topics/05-calibration-epipolar.md#fundamental-and-essential-matrices)) |
| Align point clouds or choose ICP versus RANSAC | [Point cloud registration](topics/06-point-cloud-registration.md) |
| Choose a clusterer or fit a regression model | [Clustering and regression](topics/07-clustering-regression.md) |
| Update a belief or track through occlusion | [Histogram and Kalman filters](topics/08-state-estimation.md) |
| Choose kNN/SVM, project PCA, find normals, or calculate IoU | [Classification and PCA](topics/09-classification-pca.md) |
| Estimate camera motion, correct drift, or solve a pose graph | [Visual odometry and SLAM](topics/10-visual-odometry-slam.md) |
| Compare a learned method with its classical counterpart | [Learned methods vs geometry](topics/11-learned-methods.md) |
| Jump back to a lecture, exercise, or weekly project | [Course day index](reference/day-index.md) |
| Rehearse finding the right method under time pressure | [Practice scenarios](practice/scenarios.md) |
| Work through the instructors' sample exam | [All six sample questions mapped](practice/official-sample.md) |
| Practice question types from the 2020 or 2021 exams | [Past-exam crosswalk and recipes](practice/past-exam-crosswalk.md) |
| Check what still works when disconnected | [Offline readiness check](reference/offline-setup.md) |
| Point reusable examples at files from the exam ZIP | [Numerical question workflow](reference/exam-workflow.md) |

Every topic page ends with a **Theory checklist** of slide-level facts for the multiple-choice theory questions.

## By lecture week

| Week | Topic page | Slides (`../../Lecture Slides/`) |
| --- | --- | --- |
| 1 | [01 Image processing](topics/01-image-processing.md) | Image Processing |
| 2 | [02 Edges, features, flow](topics/02-features-and-motion.md) · [03 Robust fitting](topics/03-robust-fitting.md) · [11 Learned](topics/11-learned-methods.md#features-matching-and-flow) | Edges, Features, Optical Flow and Robust Fitting |
| 3 | [04 Stereo](topics/04-stereo-vision.md) | Stereo Vision |
| 4 | [05 Calibration and epipolar](topics/05-calibration-epipolar.md) · [11 Learned](topics/11-learned-methods.md#geometry-calibration-and-depth) | Camera Projection and Calibration; Epipolar Geometry |
| 5 | [06 Registration](topics/06-point-cloud-registration.md) | Point Cloud Registration and Pose Estimation |
| 6 | [07 Clustering and regression](topics/07-clustering-regression.md) | Point Cloud Clustering and Regression |
| 7 | [08 State estimation](topics/08-state-estimation.md) | Histogram and Kalman Filters |
| 8 | [09 Classification, PCA, detection](topics/09-classification-pca.md) | Classification, PCA and Object Detection |
| 9 | [10 VO and VIO](topics/10-visual-odometry-slam.md#relative-pose-details) | Visual Odometry and VIO |
| 10 | [10 SLAM](topics/10-visual-odometry-slam.md#bundle-adjustment-and-slam-systems) | Visual SLAM and Optimization |

## Find things in VS Code

- **Quick Open:** `Cmd+P` on Mac or `Ctrl+P` on Windows/Linux. Type part of a filename such as `formulas`, `cookbook`, `glossary`.
- **Search across files:** `Cmd+Shift+F` or `Ctrl+Shift+F`. Search exact APIs (`solvePnPRansac`, `cornerHarris`), terms (`epipole`, `silhouette`) or question words (`inlier ratio`, `count objects`). The search also covers the instructors' code copies.
- **Search in a page:** `Cmd+F` inside the formula sheet or glossary.
- **Markdown preview:** `Cmd+Shift+V` or `Ctrl+Shift+V`. Follow relative links to jump between pages and examples.
- **Run examples:** integrated terminal, commands shown on each page. Everything needed is installed in `../.venv`.

The exam combines slide-based theory with data-driven multiple-choice questions. Use [the exam workflow](reference/exam-workflow.md) to rehearse opening supplied data and adapting a known example.

## Self-checks

```sh
../.venv/bin/python tools/check_examples.py     # runs all examples, cookbook snippets and link check
```

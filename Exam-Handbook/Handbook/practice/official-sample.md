# Instructor sample exam: find it, run it, check it

[Start](../README.md) · [General exam workflow](../reference/exam-workflow.md)

Use the original sample PDF for wording and options. This page gives the shortcut to the relevant material and a check for each of the six sample questions.

| Question | Find it | Check |
| --- | --- | --- |
| 1 · RGB | [Color and dtypes](../topics/01-image-processing.md#coordinates-color-and-dtypes); Day 1 image processing | Three channels. Equal R, G, B represent neutral gray (including white and black). RGB has no separate intensity channel. |
| 2 · Correlation using convolution | [Filter arithmetic](../topics/01-image-processing.md#filtering); [runnable kernel example](../examples/07_filter_math.py) | Yes: flip the kernel on both axes before supplying it to convolution. A symmetric kernel needs no visible change. |
| 3 · Harris | [Corners and scale](../topics/02-features-and-motion.md#corners-and-scale); Day 3 lecture and Week 2 Exercise 2 | The sample keys the original five-tap derivative stencil `[-2, -1, 0, 1, 2]`. Harris uses local gradient products and is not Canny. An implementation can use different derivative approximations; read whether the question refers to the original or a specific API. |
| 4 · Circle count | [Hough voting](../topics/02-features-and-motion.md#edges-and-hough-voting); Day 3, Week 2 Exercise 1 | The sample script runs grayscale → Canny(100, 200) → HoughCircles **on that edge image** with the exact settings. Count what the detector returns, not every visible circle. OpenCV versions can give different counts. Do not resize or add a blur here. |
| 5 · Difficult stereo surface | [Stereo correspondence](../topics/04-stereo-vision.md#local-and-global-correspondence); Day 5 slides and Week 3 Exercise 2 | A flat black wall offers little texture, so many candidate matches have similar costs. Graffiti and stones offer more local variation. |
| 6 · Linear regression on files | [Least squares](../topics/03-robust-fitting.md#pick-the-residual-before-the-algorithm); official regression notebook | With `y = a*x + b`, slope ≈ **0.55**, intercept ≈ **19.86**. Check order: feature column, then ones column. The sample notebook uses sklearn; NumPy least squares solves the same unregularized model without importing its unused Open3D dependency. |

## Run it exactly as a dataset question

```sh
python examples/08_official_sample_numerical.py
python examples/08_official_sample_numerical.py --data "/path/to/extracted/Sample Exam Material"
python examples/08_official_sample_numerical.py --question circles
python examples/08_official_sample_numerical.py --question regression
```

The sample data comes with the handbook and the first command uses it. The second version rehearses changing only the dataset folder, which contains `images/` and `regression/`. Use the OpenCV build installed in your exam interpreter, particularly if your Hough count is near two choices.

**Verification:** using OpenCV 4.14.0 on the supplied file, the exact Q4 pipeline returned **313 detections**. Q6 returned **0.54587938** and **19.85633731**. Both ran with the bundled data and with the path pointing at a separate extracted sample directory.

# 01 · Image processing: pixels, filters and masks

[Start](../README.md) · [Day index](../reference/day-index.md) · [Runnable examples](../examples/01_image_processing.py)

**Source:** Day 1, Image Processing PDF pp. 7–16 (image/color), 18–43 (filters), 45–51 (nonlinear filters), 53–59 (morphology and connectivity); Day 2, Week 1 Exercises 1–2 and Weekly Project.

## Coordinates, color and dtypes

- Image shape is `(H, W, C)` or `(H, W)` for grayscale. Pixel coordinates are written `(x, y)`, but NumPy indexing is `im[y, x]`. Crop `im[y0:y1, x0:x1]`; the upper bounds are excluded.
- OpenCV image loading returns BGR by default. Matplotlib expects RGB. Draw using BGR colors if the image is in BGR; convert once at display time.
- OpenCV resize/warp output size is `(width, height)`, not NumPy shape order. For isotropic resize to width `w2`, compute `h2 = round(h * w2 / w)`.
- For `uint8`, subtract/calculate gradients in float or signed integer before clipping. NumPy unsigned subtraction wraps; e.g., `0 - 1` becomes 255 in `uint8`. Converting *after* subtraction cannot recover the sign.
- Positive angles in `getRotationMatrix2D` rotate visually counterclockwise. `warpAffine` with the original canvas size may clip corners; enlarge the canvas and move the transformed center if preserving the full frame matters.
- Pinhole scaling: `u = fx*X/Z + cx`, `v = fy*Y/Z + cy`. With fixed X and Y, doubling depth halves the offset from the principal point, not the whole pixel coordinate.

## Filtering

| Need | Use | Trap |
| --- | --- | --- |
| Local average | Box/mean | Averages across edges; specify padding at borders. |
| Smooth Gaussian-like noise | Gaussian | Larger sigma removes more fine detail. |
| Suppress isolated salt-and-pepper noise | Median | Sort window values and choose middle; nonlinear, cannot represent with a fixed weighted sum. |
| Keep fine detail while sharpening | `sharp = x + a*(x - blur(x))` | Operate in float, then clip to display range. |
| Compute directional response | Derivative or Sobel | Signed response tells which way intensity changes. |

**Correlation** uses the kernel as written. **Convolution** flips both kernel axes. For a symmetric kernel the two are identical; for a symmetric centered derivative stencil with opposite signs they differ by sign. OpenCV `filter2D` performs correlation. Example: the 1D patch `[2, 4, 9]` with `[-1, 0, 1]` gives correlation `+7`, convolution `-7`. Check the question's indexing convention before choosing a sign.

## Segmentation and counting

1. Build a binary mask. Use fixed/inverted grayscale for stable brightness separation, adaptive threshold for spatially varying illumination, Otsu for roughly separable global groups, or HSV `inRange` for colors.
2. Keep the desired objects **white/nonzero**. In the Week 1 exercise, `THRESH_BINARY_INV` makes pixels **at or below** the threshold white. Standard OpenCV HSV uses hue 0–179 for 8-bit data; red can wrap across both ends.
3. **Opening** = erode then dilate; suppress small white islands. **Closing** = dilate then erode; fill small dark gaps. Erosion shrinks and dilation expands white blobs. Large kernels can remove real targets or merge neighbors.
4. Use `connectedComponentsWithStats` for labels, areas, and centroids; skip label 0. Use `findContours(..., RETR_EXTERNAL, ...)` to draw or analyze outer boundaries. Diagonal pixels join under 8-connectivity but not 4-connectivity.
5. Filter by area and inspect difficult cases. Touching apples can be one blob even if the mask looks good. If opening cannot separate them without deleting good targets, use distance-transform peaks as instance seeds rather than expecting a single contour to represent one apple.

**Change one object:** Pick its component label, make `mask = labels == wanted_id`, then assign a color or change hue only at those pixels. **Green screen:** threshold green; foreground is the complement. Replace green pixels with a same-shaped background; clean mask edges before compositing. A soft alpha transition can help with halos but does not restore missing foreground if the threshold removed it.

**Run:** `python examples/01_image_processing.py`. The built-in image includes known objects so you can check what went wrong when parameters change.

**Numerical check:** [Filter math](../examples/07_filter_math.py) runs correlation and convolution on a hard-coded patch, compares border padding conventions, and shows which side contains a pixel at exactly the threshold. Edit the matrix and kernel to match a question.

## Theory checklist

Slide-level facts from the Image Processing deck that multiple-choice questions use. Formulas: [formula sheet §1](../reference/formulas.md#1-image-processing). Code: [cookbook](../reference/cookbook.md#threshold-morphology-and-counting).

- **Digital image:** a matrix (discretised 2D space) of quantised integer samples. Image formation is modelled by the pinhole camera ([topic 05](05-calibration-epipolar.md#camera-model-and-calibration)).
- **Bayer colour filter array:** each sensor pixel sees only R, G or B through a mosaic (2× green); full RGB is reconstructed by interpolation (demosaicing).
- **RGB:** three 2D images R(x,y), G(x,y), B(x,y), each 0–255 in 8-bit; any colour is a mix of the three. Equal R=G=B is a neutral grey (incl. black, white). RGB has no separate intensity channel. Other colour spaces: HSV/HSI (hue, saturation, value), L\*a\*b\* (lightness + two colour-opponent axes, roughly perceptually uniform). HSV separates colour from brightness, so thresholding hue is more robust to illumination than thresholding RGB.
- **Linear filter:** each output pixel is a weighted sum of input neighbours. Mean filter: all weights `1/(2k+1)²`. If weights ≥ 0 and sum to 1, it is a weighted mean; weights can be any real numbers (e.g. derivatives).
- **Correlation vs convolution:** the same, except convolution rotates the kernel 180°. They are equal for symmetric kernels. Convolution is commutative and associative; correlation is not.
- **Identity kernel** (1 in the centre) leaves the image unchanged. An off-centre impulse shifts the image: with **convolution** the content moves **towards** the side the 1 is on (1 at the bottom-centre → content moves down, since `g(x) = f(x−1)`); with **correlation** it moves the **opposite** way. Check: `python examples/07_filter_math.py`.
- **Sharpening:** the detail removed by blurring is `f − blur(f)`; adding it back gives `f + α(f − blur(f))`, which accentuates edges.
- **Non-linear filters:** thresholding, rectification (`max(f,0)`, the ReLU used in CNNs), median. The mean is sensitive to outliers; the median replaces a pixel by the median of its neighbours and removes salt-and-pepper noise while keeping edges.
- **Otsu's method:** automatic global threshold. Exhaustively searches the threshold that **minimises the intra-class variance** (weighted sum of the two class variances). Good for bimodal histograms; fails with uneven illumination (use adaptive thresholding).
- **Morphology** (binary images, with a structuring element: disk, rectangle…): **erosion** shrinks white regions, **dilation** grows them. **Opening** = erosion then dilation: removes small objects while preserving the shape/size of larger ones. **Closing** = dilation then erosion: fills small holes. Greyscale morphology also exists.
- **Connected components:** pixels connected to neighbours with the same (or similar) value get one label; works on binary, grey or colour images; **4-connectivity** (edge neighbours) vs **8-connectivity** (adds diagonals). Two diagonal pixels are one component under 8-conn and two under 4-conn.

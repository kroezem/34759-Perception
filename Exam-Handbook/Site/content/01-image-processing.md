---
title: Image processing — pixels, colour, filters, masks
nav_title: "01 · Image processing"
section: Topics
decks: [w01-image]
order: 1
summary: "Week 1. What a digital image is (matrix, quantisation, BGR vs RGB, (x, y) vs [row, col]), the Bayer filter, RGB/HSV/Lab colour spaces, linear filtering (mean, weighted kernels, cross-correlation vs convolution, sharpening), non-linear filters (thresholding, Otsu, ReLU, median), morphology (erosion, dilation, opening, closing) and connected components (4 vs 8 connectivity)."
keywords: "week 1 image processing pixel matrix quantization uint8 overflow BGR RGB HSV hue saturation value Lab bayer demosaicing grayscale conversion crop resize rotate mean filter box filter kernel weighted mean cross-correlation convolution flip filter2D identity kernel shift sharpening unsharp mask thresholding THRESH_BINARY_INV otsu adaptive threshold rectification relu median filter salt and pepper morphology erosion dilation opening closing structuring element connected components 4-connectivity 8-connectivity findContours connectedComponentsWithStats inRange"
---

::: tip How to use this page
Week 1, "Image Processing" deck (Lazaros Nalpantidis). The course-introduction deck from the same week is summarised on the [home page](index.html#about-the-course). Hand calculations (filter output at one pixel, Otsu threshold, component counts) are in the **[recipes](#which-recipe-for-which-question)**.
:::

## At a glance

::: term Image processing
The operations we perform on an image to **change or enhance it** and make it suitable for further analysis, so that useful information can be **highlighted or extracted** (slide 5).
:::

The deck's outline (slides 3–4): what image processing is → **colour** → **linear filtering** → **non-linear filters / thresholding** → **morphology** → **connected components**. Summary (slide 60): RGB and other colour spaces; convolution and cross-correlation; non-linear filters and thresholding; morphology; connected components analysis.

| Task | Tool | One-line rule |
|---|---|---|
| Remove Gaussian-like noise | mean or Gaussian filter (linear) | blurs edges too |
| Remove salt-and-pepper noise | **median** filter (non-linear) | keeps edges |
| Sharpen | $f + \alpha(f - f_{blur})$ | adds back the detail blurring removed |
| Separate objects from background | **threshold** (fixed, Otsu, adaptive, HSV range) | output is a binary mask |
| Remove specks | **opening** (erode → dilate) | keeps the size of big objects |
| Fill small holes | **closing** (dilate → erode) | keeps the size of objects |
| Count objects | **connected components** / contours | skip label 0 (background); 4- vs 8-connectivity |

![Slide 3: outline.](slide:w01-image/3)

![Slide 5: what is image processing?](slide:w01-image/5)

---

## What is a digital image?

![Slide 7: the pinhole model.](slide:w01-image/7)

![Slide 8: image formation through a lens onto a grid of sensor cells.](slide:w01-image/8)

::: term Digital image | image | pixel | pixels
A **matrix / table** (a discretised 2D space) in which each cell, a **pixel**, takes **discrete integer values** (quantised samples) (slides 9–10). A grey image is an $H \times W$ array; a colour image is $H \times W \times 3$. In 8-bit images (`uint8`) each value is 0 (black) … 255 (white). Image formation is modelled by the pinhole camera (slide 7; see the [[pinhole camera model]] and [chapter 05](05-camera-calibration-epipolar.html)).
:::

::: term Quantisation | quantization | sampling
**Sampling** = measuring the continuous light pattern only at grid points (the pixels: discretised **space**). **Quantisation** = rounding each measured value to one of a fixed set of levels (discretised **values**), e.g. 256 levels for 8 bits.
:::

![Slide 9: an image is a matrix of quantised samples.](slide:w01-image/9)

![Slide 10.](slide:w01-image/10)

::: trap (x, y) vs [row, col], and width vs height
- A pixel **coordinate** is written $(x, y)$ = (column, row), but NumPy indexes `img[y, x]` = `img[row, col]`.
- `img.shape` is `(height, width, channels)`, but `cv2.resize(img, (width, height))` takes **width first**.
- Crop: `img[y0:y1, x0:x1]` (end excluded).
- y grows **downward**: (0, 0) is the **top-left** corner.
:::

::: trap uint8 arithmetic wraps around
`np.uint8(200) + np.uint8(100)` = **44** (300 − 256), and `np.uint8(10) - np.uint8(20)` = **246**. `cv2.add` / `cv2.subtract` **saturate** instead (→ 255 / 0). Convert to `int` or `float` before subtracting images or computing gradients.
:::

---

## Colour

::: term Bayer filter | Bayer colour filter array | Bayer pattern | demosaicing
Each sensor cell (also called a **photosite**, sensel or sensor pixel) can only measure **light intensity**, so a mosaic of red, green and blue filters is placed over the cells: every pixel sees only **one** colour (slides 11–12). The pattern has **twice as many green** as red or blue cells (2×2 block: G R / B G), because the eye is most sensitive to green. The full RGB image is **reproduced by interpolating** the two missing colours at every pixel from its neighbours (**demosaicing**).
:::

::: term RGB | RGB colour space | colour image | color image
A colour image is made of **three 2D images** $R(x,y)$, $G(x,y)$, $B(x,y)$, each with values **0–255** (8-bit). The values of one pixel in the three images describe its red-ness, green-ness and blue-ness (slides 13–14). **All colours can be reproduced by mixing** red, green and blue (slide 15): the RGB cube with black at (0, 0, 0), white at (1, 1, 1), and **grey levels on the diagonal** where R = G = B. Yellow = R + G, cyan = G + B, magenta = R + B.
:::

::: term BGR
OpenCV's channel order: `cv2.imread` returns **B, G, R**. `img[y, x]` gives `[B, G, R]`. Convert once with `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)` for Matplotlib or RGB questions. The Week 1 exercises did `b, g, r = cv2.split(img); img = cv2.merge([r, g, b])`, which does the same thing.
:::

::: term HSV | HSI | hue | saturation | value
A colour space that separates **colour** from **brightness** (slide 16): **Hue** = the colour itself (chromatic information, an angle around the colour wheel); **Saturation** = purity (how far from white/grey); **Value / Intensity** = brightness. Thresholding on hue is much more robust to lighting changes than thresholding R, G, B. In OpenCV 8-bit images, **H is 0–179** (degrees ÷ 2) and S, V are 0–255.
:::

::: term Lab | L*a*b* | CIELAB
A colour space (slide 16) with **L\*** = lightness and two colour-opponent axes, **a\*** (green ↔ red) and **b\*** (blue ↔ yellow). Designed to be roughly **perceptually uniform**: equal distances look like equal colour differences.
:::

::: term Grayscale | greyscale | grey conversion
`cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)` computes a weighted sum $Y = 0.299R + 0.587G + 0.114B$ (green counts most, as in the Bayer pattern). Not the plain average.
:::

::: term Photosite | sensor cell | sensel
One light-sensitive cell of the camera sensor. It counts the light that reaches it, so it measures **one intensity**. Behind a [[Bayer filter]] that intensity is for **one colour channel only** (R, G or B, whichever filter sits on top of it); the other two channels at that pixel are interpolated from neighbours.
:::

![Slides 11–12: the Bayer colour filter array; full RGB is reproduced by interpolation.](slide:w01-image/12)

![Slide 11.](slide:w01-image/11)

![Slide 13: three 2D images R, G, B.](slide:w01-image/13)

![Slide 14.](slide:w01-image/14)

![Slide 15: the RGB colour cube.](slide:w01-image/15)

![Slide 16: Lab and HSI/HSV.](slide:w01-image/16)

![OpenCV hue values. Red wraps around, so a red mask needs two ranges.](diagram:ip_hue_scale.png)

::: example Tiny worked example: colours in numbers
- Pure red in **RGB** (255, 0, 0) is stored by OpenCV as **BGR** (0, 0, 255).
- (128, 128, 128) is mid-grey: R = G = B means no colour (saturation 0).
- Yellow RGB (255, 255, 0): hue 60° → OpenCV **H = 30**; S = 255; V = 255.
- Grey value of RGB (30, 200, 10): $0.299\cdot30 + 0.587\cdot200 + 0.114\cdot10 = 9 + 117.4 + 1.1 = 127.5 → 128$.
:::

@@recipe image_basics.py

---

## Linear filtering

::: term Filtering | filter | image filter
Forming a **new image whose pixels are a combination of the original pixels** (slide 27). Why: to get useful information (e.g. extract edges or contours to understand shape) and to enhance the image (blur to remove noise, sharpen).
:::

::: term Mean filter | box filter | averaging filter | blur
Replace each pixel by the **average of its neighbours** (slides 19, 28), because nearby pixels likely belong to the same object and should have similar values. For a $(2k+1)\times(2k+1)$ window:
$$S[f](m, n) = \sum_{i=-k}^{k}\sum_{j=-k}^{k} \frac{1}{(2k+1)^2}\, f(m+i, n+j)$$
Reduces noise, but also **blurs edges**, and it is **sensitive to outliers** (one 255 pixel raises the whole neighbourhood). OpenCV: `cv2.blur(img, (3, 3))`.
:::

::: term Kernel | filter kernel | weights | linear filter
The table of weights $w(i, j)$ used in a linear filter, of size $2k+1$ (slides 29–31): $S[f](m, n) = \sum_{i=-k}^{k}\sum_{j=-k}^{k} w(i,j)\,f(m+i, n+j)$.
- Mean filter: $w(i,j) = 1/(2k+1)^2$.
- If all $w(i,j) \ge 0$ and they **sum to 1**: a **weighted mean** (e.g. Gaussian). Brightness is preserved.
- But $w(i,j)$ can be **arbitrary real numbers** (e.g. negative weights in derivative / sharpening kernels).
:::

::: vars Every symbol in the filter equation
| Symbol | Meaning |
|---|---|
| $f$ | input image; $f(m, n)$ = value at row $m$, column $n$ |
| $S[f]$ | output (filtered) image |
| $w(i, j)$ | kernel weight at offset $(i, j)$ from the centre |
| $k$ | kernel "radius": the kernel is $(2k+1)\times(2k+1)$, e.g. $k = 1$ → 3×3 |
| $i, j$ | offsets from $-k$ to $+k$ |
:::

![Slide 20: one output value of a 3×3 mean filter.](slide:w01-image/20)

Slides 18–19 ask what linear filters are and what they are for (noise reduction). Slides 22–25 then slide the 3×3 window across the whole grid, one output pixel at a time (1, 4, 8, 10, …), until the full mean-filtered image is built:

![Slide 25: the full mean-filtered output.](slide:w01-image/25)

::: example Tiny worked examples from the slides
- **Slide 28:** neighbourhood $\begin{bmatrix}10&5&3\\4&5&1\\1&1&7\end{bmatrix}$. Sum $= 10+5+3+4+5+1+1+1+7 = 37$; mean $= 37/9 = $ **4.1**.
- **Slide 20:** a 3×3 window with values (0, 0, 0, 10, 40, 0, 10, 0, 0): $60/9 = $ **6.66**.
- **Slide 21:** a 5×5 window: sum 170, $170/25 = $ **6.8**. A bigger window = more smoothing.
:::

![Slide 21: a 5×5 window.](slide:w01-image/21)

![Slide 26: noise reduction with mean filtering.](slide:w01-image/26)

![Slide 28: mean filtering.](slide:w01-image/28)

![Slide 30: kernel size 2k+1.](slide:w01-image/30)

![Slide 31: weights.](slide:w01-image/31)

### Cross-correlation vs convolution

::: term Cross-correlation | correlation
Slide 32: $S[f] = w \otimes f$, $\;S[f](m,n) = \sum_{i}\sum_{j} w(i,j)\,f(m+i, n+j)$. Lay the kernel **as written** over the neighbourhood, multiply element-wise, sum (slide 33: $1\cdot1 + 2\cdot2 + \ldots + 9\cdot9$ when kernel and patch are both $1..9$). OpenCV's `cv2.filter2D` computes **correlation**.
:::

::: term Convolution
Slide 32: $S[f] = w * f$, $\;S[f](m,n) = \sum_{i}\sum_{j} w(i,j)\,f(m-i, n-j)$. Same as correlation but with the kernel **rotated 180°** (flipped left-right **and** up-down, slides 34–35): $1\cdot9 + 2\cdot8 + \ldots + 9\cdot1$. For **symmetric** kernels (mean, Gaussian) the two are identical. Convolution is **commutative** ($w * f = f * w$) and **associative** ($(a * b) * f = a * (b * f)$), which is why filters can be combined into one kernel. `scipy.ndimage.convolve` computes true convolution.
:::

![Flip the kernel 180° and correlation becomes convolution.](diagram:ip_corr_conv.png)

![Slide 32: the two formulas.](slide:w01-image/32)

![Slide 33: cross-correlation.](slide:w01-image/33)

![Slide 34: convolution.](slide:w01-image/34)

![Slide 35: convolution flips the kernel.](slide:w01-image/35)

::: example Tiny worked example: slides 33–34 with numbers
Kernel and patch both $\begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix}$.
- Correlation: $1 + 4 + 9 + 16 + 25 + 36 + 49 + 64 + 81 = $ **285**.
- Convolution: $9 + 16 + 21 + 24 + 25 + 24 + 21 + 16 + 9 = $ **165**.
:::

::: term Identity kernel | impulse kernel | shift kernel
A kernel with a single **1 at the centre** and 0 elsewhere returns the **identical image** (slide 37). A single 1 **off-centre** shifts the image by one pixel. Which way depends on correlation vs convolution: with **correlation**, a 1 on the **right** of the kernel copies the pixel to the right, so the content moves **left**; with **convolution** (kernel flipped) it moves **right**.
:::

![Slide 36: blur with a mean filter.](slide:w01-image/36)

![Slide 37: the identity kernel.](slide:w01-image/37)

### Sharpening

::: term Sharpening | unsharp masking | sharpening filter
Blurring removes **detail** $= f - f_{blur}$. Adding it back amplified (slides 38–43):
$$f_{sharp} = f + \alpha(f - f_{blur}) = (1+\alpha)f - \alpha f_{blur} = \big((1+\alpha)w - \alpha v\big) * f$$
with $w$ = the identity kernel and $v$ = the mean (blur) kernel. For $\alpha = 1$ and a 3×3 box: kernel $= \begin{bmatrix}0&0&0\\0&2&0\\0&0&0\end{bmatrix} - \frac19\begin{bmatrix}1&1&1\\1&1&1\\1&1&1\end{bmatrix}$, which **accentuates edges** (slide 43). The weights still sum to 1.
:::

![The detail removed by blurring, added back: overshoot on both sides of the edge makes it look crisper.](diagram:ip_sharpen.png)

![Slide 38: before/after sharpening.](slide:w01-image/38)

![Slide 39: what does blurring take away? Add it back.](slide:w01-image/39)

![Slide 41: the sharpening equation with kernels.](slide:w01-image/41)

![Slide 42: identity and box kernels.](slide:w01-image/42)

![Slide 43: the sharpening filter accentuates edges.](slide:w01-image/43)

![Slide 40.](slide:w01-image/40)

::: example Tiny worked example: sharpen one pixel
Neighbourhood $\begin{bmatrix}10&10&10\\10&40&10\\10&10&10\end{bmatrix}$, $\alpha = 1$. Mean $= (8\cdot10 + 40)/9 = 13.33$. Detail $= 40 - 13.33 = 26.67$. Sharpened $= 40 + 26.67 = $ **66.7** (the bright dot gets brighter relative to its surroundings).
:::

@@recipe filter_by_hand.py

---

## Non-linear filters

::: term Thresholding | threshold | binary threshold
$g(m,n) = 255$ if $f(m,n) > A$, else 0 (slide 45): every pixel becomes black or white, giving a **binary mask**. Non-linear (no kernel can express it). OpenCV: `T, mask = cv2.threshold(gray, A, 255, cv2.THRESH_BINARY)`. `cv2.THRESH_BINARY_INV` gives 255 where $f \le A$ (dark objects on a bright background become **white**, as in the Week 1 exercise with A = 225).
:::

::: term Otsu's method | Otsu | Otsu threshold
**Automatic** (adaptive) global thresholding (slide 46): the algorithm **exhaustively searches** every threshold $t$ and picks the one that **minimises the intra-class variance**, defined as a **weighted sum of the variances of the two classes**:
$$\sigma_w^2(t) = w_0(t)\,\sigma_0^2(t) + w_1(t)\,\sigma_1^2(t)$$
(equivalently it **maximises** the between-class variance $w_0w_1(\mu_0 - \mu_1)^2$). Works well for a **bimodal** histogram; fails with uneven illumination (use **adaptive thresholding**: a different threshold per neighbourhood). OpenCV: `cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`, and the returned value is the chosen $t$.
:::

::: vars Every symbol in Otsu
| Symbol | Meaning |
|---|---|
| $t$ | candidate threshold: class 0 = pixels ≤ t, class 1 = pixels > t |
| $w_0, w_1$ | fraction of pixels in each class (weights, sum to 1) |
| $\mu_0, \mu_1$ | mean grey value of each class |
| $\sigma_0^2, \sigma_1^2$ | variance of each class |
| $\sigma_w^2$ | within-class (intra-class) variance, the quantity minimised |
:::

::: steps Otsu threshold → opening → count, step by step (the exam-announcement pipeline)
1. **Histogram.** Count how many pixels have each grey level 0–255.
2. **Try every threshold t** = 0…255. For each t, split into class 0 (≤ t) and class 1 (> t). Compute $w_0, w_1$ (pixel fractions), $\mu_0, \mu_1$ (means) and $\sigma_0^2, \sigma_1^2$ (variances).
3. **Score.** $\sigma_w^2(t) = w_0\sigma_0^2 + w_1\sigma_1^2$. Keep the t with the **smallest** score, which is the same t as the **largest** between-class $w_0w_1(\mu_0-\mu_1)^2$.
4. **Binarise.** `t, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)`. Pixels > t become 255. `t` is returned. **Foreground count after this step = `np.count_nonzero(bw)`.**
5. **Opening** = erosion then dilation, with a 3×3 square: `cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))`. Erosion removes specks smaller than the element; dilation regrows the surviving shapes. Thin protrusions and corners are lost, so the pixel count **drops**.
6. **Connected components.** `n, labels = cv2.connectedComponents(opened, connectivity=8)`. **Objects = n − 1**, because label 0 is the background.
7. **Report the value at the step the question names.** "Pixels after step 1" is the count from step 4, **not** after the opening.
:::

![Otsu tries every threshold and keeps the one where the two classes are each as tight as possible.](diagram:ip_otsu.png)

::: term Adaptive threshold | adaptiveThreshold
A threshold computed **per neighbourhood** (e.g. the local mean minus a constant C), so it copes with shadows and uneven lighting. `cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, blockSize, C)`.
:::

::: term Rectification | ReLU | rectified linear unit
$g(m, n) = \max(f(m, n), 0)$: negative values become 0, positive values pass unchanged (slide 47). A **crucial component of modern convolutional networks** (the ReLU activation).
:::

::: term Median filter | medianBlur | salt and pepper noise
Replace each pixel by the **median** of its neighbours (slide 50): sort the values in the window and take the middle one. The mean is **sensitive to outliers**; the median ignores them, so it removes **salt-and-pepper noise** (isolated black/white pixels) while **keeping edges sharp** (slides 48–51). Non-linear. `cv2.medianBlur(img, 3)` (size must be odd).
:::

![Mean vs median on a step edge with two spikes.](diagram:ip_mean_median.png)

![Slide 45: thresholding.](slide:w01-image/45)

![Slide 46: Otsu's method.](slide:w01-image/46)

![Slide 47: rectification.](slide:w01-image/47)

![Slide 48: sometimes mean filtering does not work.](slide:w01-image/48)

![Slide 49: the mean-filtered result.](slide:w01-image/49)

![Slide 51: the median-filtered result.](slide:w01-image/51)

![Slide 50.](slide:w01-image/50)

::: example Tiny worked example: mean vs median
Window values: `10 12 11 255 10 13 12 11 10` (one salt pixel). Mean $= 344/9 = 38.2$ (ruined by the outlier). Sorted: `10 10 10 11 11 12 12 13 255` → median = **11** (the 5th of 9).
:::

::: example Tiny worked example: Otsu by hand (recipe data)
Grey levels 1–8 with counts `2 5 6 2 0 3 7 5` (30 pixels). At $t = 4$: class 0 = levels 1–4 (15 pixels, mean 2.53, variance 0.78), class 1 = levels 5–8 (15 pixels, mean 7.13, variance 0.52). Within-class variance $= 0.5\cdot0.78 + 0.5\cdot0.52 = 0.65$, the smallest of all $t$ → **Otsu picks 4**.
:::

@@recipe otsu_by_hand.py

---

## Morphology

::: term Morphology | morphological operations | structuring element
The most common **binary image** operations (slide 53): **erosion, dilation, opening, closing**. All rely on sliding a **structuring element** (a small shape: disk, rectangle, or any other) over the image. Grayscale morphology also exists (erosion = local min, dilation = local max). OpenCV: `cv2.erode`, `cv2.dilate`, `cv2.morphologyEx(mask, cv2.MORPH_OPEN / MORPH_CLOSE, kernel)`; `kernel = np.ones((3, 3), np.uint8)` or `cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))`. With `None` as kernel OpenCV uses a 3×3 square; `iterations=n` repeats it.
:::

::: term Erosion | erode
A pixel stays white only if the **whole** structuring element placed there fits inside the white region (slide 54). White objects **shrink**; specks smaller than the element and thin bridges **disappear**; holes grow. (Slide 54: eroding a square with a disk gives a smaller square.)
:::

::: term Dilation | dilate
A pixel becomes white if the structuring element placed there **touches any** white pixel (slide 55). White objects **grow** (corners get rounded with a disk); small holes and gaps **fill**; nearby objects can **merge**.
:::

::: term Opening | morphological opening
**Erosion, then dilation** (slide 56), with the same element. Useful for **removing small objects** (noise specks, thin connections) while **preserving the shape and size of larger objects**.
:::

::: term Closing | morphological closing
**Dilation, then erosion** (slide 57). Useful for **filling small holes** (and small gaps) while **preserving the shape and size of objects**.
:::

![Morphology on one binary image: what each operation adds (green) or removes (pink).](diagram:ip_morphology.png)

![Slide 53: morphology.](slide:w01-image/53)

![Slide 54: erosion.](slide:w01-image/54)

![Slide 55: dilation.](slide:w01-image/55)

![Slide 56: opening.](slide:w01-image/56)

![Slide 57: closing.](slide:w01-image/57)

::: example Tiny worked example: 1D erosion and dilation
Binary row `0 1 1 1 0 1 0`, element of width 3 (centre ± 1).
- Erosion: a pixel stays 1 only if it and both neighbours are 1 → `0 0 1 0 0 0 0` (the single 1 vanishes).
- Dilation: a pixel becomes 1 if any of the 3 is 1 → `1 1 1 1 1 1 1`.
- Opening (erode then dilate): `0 1 1 1 0 0 0`: the lone pixel is gone, the 3-pixel object keeps its size.
:::

::: trap Which colour is the object?
Morphology and connected components treat **white (non-zero) as foreground**. If your objects are dark on a bright background, threshold with `THRESH_BINARY_INV` first, or "erosion" will grow your objects.
:::

---

## Connected components analysis

::: term Connected components | connected components analysis | CCA | labelling
Checks each pixel for **connectivity with its neighbours**; each group of connected pixels becomes **one component** and gets the **same label** (slide 59). Connectivity means two neighbouring pixels share the **same or similar** value. It works on binary, greyscale or colour images. `n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)`: label 0 is the **background**, so there are `n - 1` objects; `stats[i, cv2.CC_STAT_AREA]` is the pixel area.
:::

::: term 4-connectivity | 8-connectivity | connectivity | neighbourhood
**4-connectivity:** a pixel's neighbours are up, down, left, right. **8-connectivity:** those 4 plus the 4 **diagonals**. Two blobs touching only at a corner are **one** component with 8-connectivity and **two** with 4-connectivity (slide 59: "4- or 8-connectivity are typical").
:::

::: term Contours | findContours
The outlines of white regions. `cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)` returns only **outer** outlines (holes ignored); `len(cnts)` counts objects. Filter tiny noise with `cv2.contourArea(c) > min_area`, as in the Week 1 exercise.
:::

![4- vs 8-connectivity on the same pixels.](diagram:ip_connectivity.png)

![Slide 59: connected components analysis.](slide:w01-image/59)

::: steps Counting objects (the Week 1 exercise pipeline)
1. Grey image → **threshold** (`THRESH_BINARY_INV` for dark objects; Otsu if no value is given; HSV `inRange` for a colour).
2. Clean the mask: **opening** to remove specks, **closing** to fill holes.
3. Clear the border if the frame edge is falsely white (`mask[0,:] = mask[-1,:] = mask[:,0] = mask[:,-1] = 0`).
4. **Count**: `connectedComponentsWithStats` (skip label 0) or `findContours(RETR_EXTERNAL)`.
5. **Filter** by area; check that touching objects were not merged.
:::

@@recipe threshold_morphology_count.py

![Slide 60: summary.](slide:w01-image/60)

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| an image / array | width, height, channels, pixel value, grey value, HSV | [image basics](#colour) |
| a small grid + a kernel | output at one pixel; correlation vs convolution; mean; median; sharpened value | [filter recipe](#sharpening) |
| an image | number of objects, areas, effect of opening/closing, 4 vs 8 | [threshold & count recipe](#connected-components-analysis) |
| a histogram | Otsu threshold | [Otsu recipe](#non-linear-filters) |
| edges, gradients, Canny | | [chapter 02](02-edges-features-flow.html#edges) |

---

## Theory checklist

- [ ] Image processing = operations that change/enhance an image so information can be highlighted or extracted.
- [ ] Digital image = matrix of quantised integer samples; `uint8` 0–255; shape (H, W, C); `img[y, x]`; OpenCV is BGR.
- [ ] Bayer filter: one colour per sensor cell, 2× green, demosaicing interpolates the rest.
- [ ] RGB = three 2D images; R = G = B is grey. HSV separates hue / saturation / value (OpenCV H = 0–179). Lab: lightness + two opponent axes, perceptually uniform.
- [ ] Linear filter = weighted sum $\sum w(i,j)f(m+i, n+j)$; mean filter weights $1/(2k+1)^2$; weights ≥ 0 summing to 1 = weighted mean; weights can be any real numbers.
- [ ] Correlation uses the kernel as written; convolution rotates it 180°; equal for symmetric kernels. Identity kernel = same image; off-centre 1 = shift.
- [ ] Sharpening: $f + \alpha(f - f_{blur}) = ((1+\alpha)w - \alpha v) * f$.
- [ ] Thresholding, Otsu (minimise intra-class variance = weighted sum of the two class variances), rectification $\max(f, 0)$ (ReLU in CNNs), median (robust to outliers, removes salt-and-pepper, keeps edges).
- [ ] Erosion shrinks, dilation grows; opening = erode → dilate (removes small objects); closing = dilate → erode (fills small holes); both keep object size; structuring element.
- [ ] Connected components: same label per connected group; 4- vs 8-connectivity; label 0 is background.

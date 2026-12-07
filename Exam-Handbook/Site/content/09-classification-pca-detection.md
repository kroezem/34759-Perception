---
title: Classification, PCA & object detection
nav_title: "09 · Classification & PCA"
section: Topics
decks: [w08]
order: 9
summary: "Week 8. Classification vocabulary (classes, samples, features, decision boundaries, the train/test pipeline); dimensionality reduction with PCA (the 7 steps, eigenvectors and eigenvalues, explained variance, keep 95%); PCA on 3D point clouds (surface normals, eigenvalue shape features, oriented bounding boxes); the classifiers k-NN (vote, p = k_j/K, distance metrics) and SVM (hyperplane, margin 2/‖w‖, support vectors, sign rule, multi-class, kernel trick); object detection (sliding window, image pyramid, IoU, NMS, two-stage vs one-stage CNN detectors, semantic vs instance segmentation)."
keywords: "week 8 classification class label sample instance feature feature vector decision boundary training set test set accuracy dimensionality reduction curse of dimensionality PCA principal component analysis covariance eigenvector eigenvalue explained variance ratio 95% projection standardisation StandardScaler surface normal shape features linearity planarity scattering oriented bounding box L-shape k-NN k nearest neighbours KNeighborsClassifier Euclidean Manhattan Mahalanobis SVM support vector machine hyperplane margin support vectors sign function one-vs-all one-vs-rest one-vs-one kernel trick RBF polynomial kernel SVC LinearSVC object detection sliding window image pyramid HOG IoU intersection over union non-maximum suppression NMS Faster R-CNN YOLO two-stage one-stage semantic segmentation instance segmentation Mask R-CNN"
---

::: tip How to use this page
Read **[At a glance](#at-a-glance)** first. Every method has a picture, a step list, and a **Tiny worked example** with small numbers. The runnable code is on the **[code page](code-09-classification-pca-detection.html)**. Clustering and regression are on [chapter 07](07-clustering-regression.html).
:::

## At a glance

| Method | What it does | Key formula | You choose |
|---|---|---|---|
| **PCA** | rotates the data onto its directions of largest variance; keep the top ones | eigenvectors of the covariance; ratio $\lambda_i/\sum\lambda$ | how much variance to keep (e.g. 95%) |
| **PCA on 3D points** | normals, shape features, oriented boxes | $e_3$ = normal; $\lambda_1, \lambda_2, \lambda_3$ = shape | the neighbourhood size |
| **k-NN** | label = majority of the k nearest training samples | $p(C_j\mid x) = k_j/K$ | k, distance metric |
| **SVM** | the max-margin hyperplane between classes | $h(x) = w^\top x + b$, label $= \text{sgn}(h(x))$, margin $2/\Vert w\Vert$ | kernel, C, (gamma, degree) |
| **Detection** | classify many windows, then clean up | IoU $= \frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}$, NMS | window size, stride, scales, thresholds |

![Slide 3: outline.](slide:w08/3)

---

## What is classification? (slides 5–10)

Classification is **supervised** learning with a **nominal** (category) target (slides 6–7; the taxonomy is in [chapter 07](07-clustering-regression.html#what-are-clustering-and-regression-slides-5-8)).

::: term Class | label | classes
The categories we want to predict (slide 8), e.g. Setosa, Versicolor, Virginica (the Iris flowers), or ground / building / pole for LiDAR points.
:::

::: term Sample | instance | samples
One individual, independent example (slide 8): one flower = one table row; one LiDAR point; one image.
:::

::: term Feature vector | feature | features
The **measurable properties** of a sample (slide 8), e.g. petal length, collected in a vector $x$. A sample with many features has a **high-dimensional** feature vector.
:::

::: term Decision boundary
The output of a classification algorithm: the boundaries that **separate the classes** in feature space. A new sample is classified according to **which side of the boundary it falls on** (slide 9).
:::

::: term Training set | test set | train/test split
The **training set** ($N$ labelled samples, $K$ classes) is used to learn what each class looks like; the **test set** is a separate set the classifier has **never seen**, used to evaluate it by comparing predicted with true labels (slide 10). In sklearn: `train_test_split(X, y, test_size=0.2, random_state=42)`.
:::

::: term Accuracy | confusion matrix
**Accuracy** = fraction of test samples predicted correctly (`clf.score(X_test, y_test)`). A **confusion matrix** counts true class (rows) vs predicted class (columns): the diagonal is correct, off-diagonal entries show which classes get confused.
:::

![Slide 6: the ML taxonomy.](slide:w08/6)

![Slide 7: classification is supervised, nominal target.](slide:w08/7)

![Slide 8: classes, samples, features.](slide:w08/8)

![Slide 9: decision boundaries.](slide:w08/9)

![Slide 10: the image classification pipeline.](slide:w08/10)

::: example Tiny worked example: the vocabulary on Iris
150 flowers (**samples**), each with 4 numbers (**features**: sepal length, sepal width, petal length, petal width) → **feature vector** $x \in \mathbb R^4$, and one of 3 **classes**. Split 120 for training, 30 for testing. If 29 of the 30 test flowers are predicted correctly, **accuracy** = 29/30 = 0.967.
:::

---

## Dimensionality reduction and PCA (slides 12–17)

::: term Dimensionality reduction
Describing each sample with **fewer features** (slide 12). High-dimensional vectors are generally well suited to ML, **but** some features may be **redundant** (small variance), and many dimensions lead to the **curse of dimensionality**. Reducing the dimension boosts **speed and performance**.
:::

::: term Curse of dimensionality
With many dimensions the data becomes **sparse**: the space grows exponentially, so the same number of samples covers it ever more thinly, and distances between points become less meaningful (slide 12).
:::

::: term PCA | principal component analysis
A dimensionality-reduction method (slides 13–14). It:
- creates **new features that are linear combinations** of the original ones;
- makes the new features **orthogonal** to each other;
- keeps the new features that account for **a large amount of the variance**;
- i.e. **re-bases the dataset's coordinate system** onto its lines of greatest variance.

The new axes are the [[principal component|principal components]]: the **eigenvectors of the covariance matrix**.
:::

::: term Eigenvector | eigenvalue | eigen-decomposition
For a square matrix $C$, an eigenvector $e$ satisfies $Ce = \lambda e$: $C$ only stretches it, by the eigenvalue $\lambda$. For a **covariance** matrix (slide 16): the **eigenvector points in a direction of variance**; the **eigenvalue** is the variance along it, i.e. how much of the total variance that direction explains. Covariance matrices are symmetric, so the eigenvectors are orthogonal: `np.linalg.eigh(C)` (returns them **smallest first**).
:::

::: term Explained variance ratio | variance score | explained variance
The **significance** of principal component $i$ (slide 15): $\lambda_i / \sum_j \lambda_j$, the fraction of the total variance it explains. Keep the components whose cumulative ratio reaches e.g. **95%**. sklearn: `pca.explained_variance_ratio_`; `PCA(n_components=0.95)` picks the number for you.
:::

::: steps PCA (slide 15)
1. **Centre** the input data (subtract the mean of each feature).
2. Compute the **covariance matrix** (features × features).
3. Compute its **eigenvectors and eigenvalues**. The **first principal component** is the eigenvector with the **largest eigenvalue**: it points in the direction of largest variance, and its eigenvalue gives the magnitude. The **second** is orthogonal to the first and points along the second-largest spread.
4. **Sort** the eigenvectors by eigenvalue (largest first).
5. Compute the **variance score** (explained variance ratio) of each.
6. **Keep** the eigenvectors that explain most (e.g. **95%**) of the variance; remove the rest (← this is the dimensionality reduction).
7. **Project** the samples onto the kept eigenvectors: $y_i = (x - \mu)\cdot e_i$.
:::

![PCA in 2D: PC1 along the long axis of the cloud; dropping PC2 loses only 7% of the variance.](diagram:ml_pca_axes.png)

![Slide 13: PCA.](slide:w08/13)

![Slide 14: characteristics.](slide:w08/14)

![Slide 15: the 7 steps.](slide:w08/15)

![Slide 16: eigenvectors and eigenvalues.](slide:w08/16)

![Slide 17: what are the principal components here?](slide:w08/17)

@@recipe pca_by_hand.py

::: answer Slide 17: the principal components of that cloud
The points are spread much more **horizontally** than vertically, so **PC1 is (roughly) horizontal**, along the long direction of the cloud, with the large eigenvalue; **PC2 is vertical**, perpendicular to it, with the small eigenvalue. Keeping only PC1 describes each point by its horizontal position.
:::

::: example Tiny worked example: PCA by hand
Samples $(2,1), (3,2), (4,2), (5,4), (6,4)$.
1. Mean $(4, 2.6)$; centred: $(-2,-1.6), (-1,-0.6), (0,-0.6), (1,1.4), (2,1.4)$.
2. Covariance (divide by $N - 1 = 4$): $\text{var}_x = (4 + 1 + 0 + 1 + 4)/4 = 2.5$; $\text{var}_y = (2.56 + 0.36 + 0.36 + 1.96 + 1.96)/4 = 1.8$; $\text{cov} = (3.2 + 0.6 + 0 + 1.4 + 2.8)/4 = 2.0$. So $C = \begin{bmatrix}2.5 & 2\\2 & 1.8\end{bmatrix}$.
3. Eigenvalues from $\lambda^2 - 4.3\lambda + (4.5 - 4) = 0$: $\lambda = (4.3 \pm \sqrt{18.49 - 2})/2 = 4.18$ and $0.12$.
4–5. PC1 explains $4.18/4.30 = 97.2\%$.
6. 97.2% ≥ 95% → keep **1** component.
7. PC1 $= (0.766, 0.643)$; the first sample projects to $(-2)(0.766) + (-1.6)(0.643) = -2.56$.
:::

::: trap Standardise features with different units
PCA follows variance, so a feature measured in millimetres (large numbers) dominates one in metres. If the features have different units, **standardise first** (`StandardScaler`: zero mean, unit variance per feature), as the Week 8 exercise did before PCA and SVM. Also: the **sign** of an eigenvector is arbitrary (sklearn may return $-e$); both are correct.
:::

---

## PCA for 3D point clouds (slides 19–21)

Here PCA is **not** used to reduce dimensions: it reveals the **local geometry** of a neighbourhood.

::: steps Surface normals with PCA (slide 19)
Take a point and its **k nearest neighbours**; apply PCA to those 3D points:
1. **Centre** them (subtract the centroid).
2. Compute the **3×3 covariance matrix** $C$.
3. Eigenvalues $\lambda_1 \ge \lambda_2 \ge \lambda_3$, eigenvectors $e_1, e_2, e_3$.

Then: $e_1, e_2$ span the **best-fitting plane**; $e_3$ (least variance) is the **[[surface normal]]**; $\lambda_3 \approx 0$ → the surface is **locally flat**; the **sign of $e_3$ is ambiguous**: flip it to point **towards the sensor** ($e_3\cdot(\text{sensor} - p) > 0$).
:::

::: term Shape features | eigenvalue features | linearity | planarity | scattering
The **relative size** of $\lambda_1, \lambda_2, \lambda_3$ describes the shape of a neighbourhood (slide 20):
- **one** large eigenvalue → **linear**: pole, wire, trunk;
- **two** large, one ≈ 0 → **planar**: road, facade, roof;
- **three** similar → **scattered**: vegetation, noise.

A compact, **rotation-invariant** feature vector for every 3D point, used as input to a classifier (k-NN, SVM) to label each LiDAR point (ground, building, pole…). One common form (with $\sigma_i = \sqrt{\lambda_i}$): linearity $(\sigma_1 - \sigma_2)/\sigma_1$, planarity $(\sigma_2 - \sigma_3)/\sigma_1$, scattering $\sigma_3/\sigma_1$.
:::

::: term Oriented bounding box | OBB
A box aligned with the object rather than with the axes (slide 21). Segment one obstacle (e.g. a car), apply PCA to its **(x, y)** points in **bird's-eye view**: $e_1$ = the object's **heading**; project the points onto $e_1, e_2$; **min/max** along each give **length and width**. Much tighter than an axis-aligned box, so better for tracking and collision checking. **Caveat:** a LiDAR often sees only one or two sides (an **L-shape**), which biases the axes; L-shape fitting or learned 3D detectors do better.
:::

![Eigenvalue patterns for linear, planar and scattered neighbourhoods.](diagram:ml_shape_features.png)

![Slide 19: surface normals.](slide:w08/19)

![Slide 20: shape features from the eigenvalues.](slide:w08/20)

![Slide 21: oriented bounding boxes.](slide:w08/21)

@@recipe pca_point_cloud.py

::: example Tiny worked example: normal and shape of a neighbourhood
Neighbours $(0,0,1.00), (1,0,1.02), (0,1,0.98), (1,1,1.01), (0.5,0.5,1.00)$: eigenvalues ≈ $0.25, 0.25, 0.0001$. Two large, one ≈ 0 → **planar**; normal $e_3 \approx (0, 0, \pm1)$; the sensor is above at $(0, 0, 5)$, so choose $(0, 0, +1)$. A pole's points would give eigenvalues like $1, 0.0002, 0.0001$ → **linear**.
:::

---

## k-nearest neighbours (slides 23–26)

::: term k-NN | k-nearest neighbours | k nearest neighbors | kNN
A **geometric** classification method based on the assumption that **neighbouring samples belong to the same class** (slide 23). To classify a new sample $x_*$: compute its distance to **all** training samples, select the **k nearest**, and give the class probability
$$p(C_j \mid x_*) = \frac{k_j}{K}$$
$k_j$ = number of the nearest neighbours that belong to class $j$; $K$ = total number of nearest neighbours (= k). Predict the class with the **most votes**.
:::

::: term Distance metric | Euclidean distance | Manhattan distance | Mahalanobis distance
How "near" is measured (slide 25). **Euclidean** (most common): $\sqrt{\sum (a_i - b_i)^2}$. **Manhattan**: $\sum\lvert a_i - b_i\rvert$. **Mahalanobis**: $\sqrt{(a - b)^\top\Sigma^{-1}(a - b)}$, which accounts for the data's covariance $\Sigma$ (scale and correlation of the features).
:::

::: exam k-NN facts (slides 25–26)
- Parameters: the **number of neighbours k** and the **distance metric**.
- **Very small k does not perform well on noisy data** (one mislabelled neighbour decides).
- k-NN is a **non-linear** classifier.
- Despite its simplicity it is **powerful**.
- It can be **very slow for large datasets** (distances to all training samples at prediction time; no real training step).
:::

![k-NN with k = 3 and k = 7 on the same query point.](diagram:ml_knn.png)

![Slide 23: k-NN.](slide:w08/23)

![Slide 24: k = 5, red with probability 4/5.](slide:w08/24)

![Slide 25: parameters.](slide:w08/25)

![Slide 26: characteristics.](slide:w08/26)

@@recipe knn_classify.py

::: example Tiny worked example: k-NN by hand
Training: red $(1,1), (2,1), (1,2), (3,3)$; blue $(4,4), (5,4), (4,5)$. New point $x_* = (3.5, 3)$, k = 3.
1. Distances: $(3,3)$: 0.5 (red); $(4,4)$: $\sqrt{0.25 + 1} = 1.12$ (blue); $(5,4)$: $\sqrt{2.25 + 1} = 1.80$ (blue); next $(4,5)$: 2.06…
2. The 3 nearest: red, blue, blue → $p(\text{blue}) = 2/3$, $p(\text{red}) = 1/3$ → **blue**.
3. With k = 1: only $(3,3)$ → **red**. The answer depends on k.
:::

---

## Support vector machines (slides 28–36)

::: term SVM | support vector machine | SVC
A **geometric** classifier that finds a line / plane / hyperplane in feature space separating the classes (slide 28), choosing the boundary that satisfies two criteria (slide 30):
1. the distance between the samples and the boundary is **as large as possible** (**max margin**);
2. the samples are classified **as well as possible**.
:::

::: term Hyperplane | decision function
The SVM boundary $h(x) = w^\top x + b = 0$ (slide 30). In 2D it is the line $px + qy + b = 0$ with $w = (p, q)$ (slide 29); $w$ is **perpendicular** to the line. The **signed distance** of a point $(x_0, y_0)$ from the line is $D = \frac{px_0 + qy_0 + b}{\sqrt{p^2 + q^2}} = \frac{w^\top x + b}{\Vert w\Vert}$.
:::

::: term Margin | maximum margin
The width of the empty "street" between the two classes. With the closest points on $w^\top x + b = \pm1$, the margin is $\frac{2}{\Vert w\Vert}$ (slide 32). The SVM **maximises** it while classifying the training points correctly.
:::

::: term Support vectors
The training samples that **lie on the margin** and alone **define the separating boundary** (slide 31: "It is only these 3 points that define our separation boundary!"). Move any other point (without crossing the margin) and the boundary does not change.
:::

::: term Sign function | sgn
$\text{sgn}(x) = -1$ if $x < 0$, $0$ if $x = 0$, $1$ if $x > 0$ (slide 32). The SVM classification rule: $f(x_*) = \text{sgn}(h(x_*))$: label **+1** if the sample is **above** (on the positive side of) the boundary, **−1** otherwise.
:::

![The SVM margin, its support vectors, and w perpendicular to the boundary.](diagram:ml_svm_margin.png)

![Slide 28: which line is best?](slide:w08/28)

![Slide 29: lines in 2D, distance to a line.](slide:w08/29)

![Slide 30: the two criteria; h(x) = wᵀx + b.](slide:w08/30)

![Slide 31: margin and support vectors.](slide:w08/31)

![Slide 32: max margin 2/‖w‖, the sign rule.](slide:w08/32)

::: example Tiny worked example: classify with a given hyperplane
$w = (1, 1)$, $b = -3$ (the line $x + y = 3$).
- Point $(1, 1)$: $h = 1 + 1 - 3 = -1$ → **class −1**; distance $\lvert-1\rvert/\sqrt2 = 0.71$.
- Point $(3, 2)$: $h = 3 + 2 - 3 = +2$ → **class +1**; distance $2/\sqrt2 = 1.41$.
- Point $(1.5, 1.5)$: $h = 0$ → **on the boundary**.
- If the support vectors sit on $h = \pm1$, the margin is $2/\Vert w\Vert = 2/\sqrt2 = 1.41$.
:::

### Extending SVMs (slides 33–36)

Three extensions (slide 33): more than 2 dimensions, more than 2 classes, data not linearly separable.

::: term One-vs-all | one-vs-rest | OvR | one-vs-one | OvO | multi-class SVM
An SVM separates **two** classes; for more (slide 35):
- **1-vs-all (one-vs-rest):** one binary classifier per class (that class vs all others); choose the class with the **largest decision value**. $K$ classifiers.
- **1-vs-1:** one classifier for **each pair** of classes; choose the class that **most classifiers vote for**. $K(K-1)/2$ classifiers.

sklearn `SVC` uses one-vs-one internally; `LinearSVC` uses one-vs-rest.
:::

::: term Kernel trick | kernel function | RBF kernel | polynomial kernel
When the data are **not linearly separable**, use a **kernel** (slide 36): it implicitly moves the problem into a **higher-** (even infinite-) **dimensional space** where it **is** linearly separable, without computing the new coordinates. Typical kernels: **linear**, **polynomial** (`degree`), **Gaussian / radial basis function (RBF)** (`gamma`). In 2D the result looks like a curved boundary.
:::

::: term C parameter | gamma
SVC hyperparameters. **C**: penalty for training errors; large C → narrow margin, few training errors (risk of overfitting); small C → wide margin, tolerates errors. **gamma** (RBF): how far one support vector's influence reaches; large gamma → very local, wiggly boundary. Chosen by cross-validation (`GridSearchCV` in the exercise).
:::

![The kernel trick: lifting x to (x, x²) makes the classes separable.](diagram:ml_kernel_trick.png)

![Slide 33: extending SVMs.](slide:w08/33)

![Slide 34: beyond 2D: planes and hyperplanes.](slide:w08/34)

![Slide 35: multi-class: 1-vs-all and 1-vs-1.](slide:w08/35)

![Slide 36: the kernel trick.](slide:w08/36)

@@recipe svm_classify.py

::: example Tiny worked example: counting classifiers
4 classes. **1-vs-all**: 4 classifiers. **1-vs-1**: $4\cdot3/2 = 6$ classifiers. For a sample where the 1-vs-1 votes are A: 3, B: 2, C: 1, D: 0 → **A**.
:::

::: example Tiny worked example: why a kernel helps
1D data: blue at $-3, -2, 2, 3$, red at $-1, 0, 1$. No single threshold separates them. Add the feature $x^2$: blue → 9, 4, 4, 9; red → 1, 0, 1. Now "$x^2 > 2.5$" separates them perfectly: a straight line in $(x, x^2)$ space.
:::

---

## Object detection (slides 38–41)

::: term Object detection
Not only **what** is in the image (image classification: one label for the whole image) but **which objects and where**: per object a **class + score + bounding box** $(x, y, w, h)$ (slide 38). An autonomous system needs the "where" and "how many": cars, pedestrians, cyclists, signs. Idea: **reuse classifiers** to decide "object vs background" for many candidate regions.
:::

::: term Bounding box
A rectangle $(x, y, w, h)$: top-left corner, width and height in pixels (other conventions: $(x_1, y_1, x_2, y_2)$ corners, or centre + size). Its area is $w\cdot h$.
:::

::: term Sliding window
Turn detection into **many binary classification problems** (slide 39): slide a **fixed-size window** over the image a few pixels at a time (the **stride**); for each window extract features → classifier → score (object vs background); keep windows scoring above a threshold. **Positions × scales → tens of thousands of windows per image**, so features and classifier must be fast.
:::

::: term Image pyramid
Rescaled copies of the image (each smaller by a factor, e.g. 1.25). Running the same fixed-size window on every level finds objects of **different sizes** (slide 39): a big object fits the window on a small copy.
:::

::: exam Which way to rescale? Make the object match the window
The window and classifier are fixed, so you rescale the **image** until the object has the size the detector was trained on.

| Object in the image is… | Rescale the image | Why |
|---|---|---|
| **bigger** than the window | **shrink** it (downsample, e.g. ×0.5) | the object shrinks to window size |
| **smaller** than the window (e.g. half size) | **enlarge** it (upsample, e.g. ×2) | the object grows to window size |

Changing the **stride** only changes **where** the window is placed, never the object-to-window size ratio. A smaller stride gives finer positions but cannot find objects at the wrong scale.
:::

::: term HOG | histogram of oriented gradients
The classic hand-crafted feature for sliding-window detection (slide 43): divide the window into cells, build a histogram of gradient orientations per cell, normalise. **HOG + linear SVM** is the classic pedestrian detector (Dalal & Triggs).
:::

::: term IoU | intersection over union | Jaccard index
How much two boxes A and B overlap (slide 40):
$$\text{IoU} = \frac{\text{area}(A\cap B)}{\text{area}(A\cup B)} = \frac{\text{area}(A\cap B)}{\text{area}(A) + \text{area}(B) - \text{area}(A\cap B)}$$
between **0** (no overlap) and **1** (identical boxes). Also used to decide whether a detection matches the ground truth (commonly IoU ≥ 0.5).
:::

Neighbouring windows and scales all fire on the same object, giving many overlapping boxes. [[NMS|Non-maximum suppression]], the same idea as in Canny but applied to boxes, keeps one per object:

::: trap Check the box format before computing IoU
Boxes come in two common formats: **corners** $[x_{min}, y_{min}, x_{max}, y_{max}]$ (width $= x_{max} - x_{min}$) and **(x, y, w, h)** (top-left corner + width and height). Feeding one format to code written for the other gives wrong areas and wrong IoUs. `cv2.dnn.NMSBoxes` expects **(x, y, w, h)**. Also check whether box IDs in the question are **1-based** (row 1 = first box) while Python indices are 0-based.
:::

::: steps Non-maximum suppression for boxes (slide 40)
1. **Sort** all detections by score.
2. **Keep** the highest-scoring box.
3. **Discard** every remaining box with **IoU > threshold** (e.g. 0.5) with it.
4. **Repeat** with the next box that is left.
:::

![IoU of two boxes, and NMS keeping one box per object.](diagram:ml_iou_nms.png)

![Slide 38: from classification to detection.](slide:w08/38)

![Slide 39: sliding window detection.](slide:w08/39)

![Slide 40: IoU and NMS.](slide:w08/40)

@@recipe iou_nms.py

::: example Tiny worked example: IoU and NMS
A = $(0, 0, 4, 4)$, B = $(2, 2, 4, 4)$. Overlap: x from 2 to 4, y from 2 to 4 → $2\times2 = 4$. Union $= 16 + 16 - 4 = 28$. **IoU = 4/28 = 0.14**.
NMS with threshold 0.5 on boxes scored 0.9, 0.8, 0.75, 0.6, 0.5: keep 0.9; 0.75 and 0.6 overlap it with IoU 0.79 → drop; next left is 0.8 → keep; 0.5 overlaps it with IoU 0.82 → drop. **Kept: 0.9 and 0.8**: two objects.
:::

::: example Tiny worked example: counting sliding windows
A 640×480 image, 64×64 window, stride 8: $\left(\frac{640 - 64}{8} + 1\right)\left(\frac{480 - 64}{8} + 1\right) = 73 \times 53 = 3869$ windows at one scale. Add a pyramid with factor 1.25 (512×384, 409×307, …) and it grows to about 8,800.
:::

### From hand-crafted to deep detectors (slide 41)

::: term Two-stage detector | Faster R-CNN | R-CNN
A CNN detector that first **proposes regions** likely to contain an object, then **classifies** each proposal and refines its box (slide 41). Example: **Faster R-CNN**. Usually more accurate, slower.
:::

::: term One-stage detector | YOLO | single-shot detector
A CNN detector that predicts **boxes and classes in one pass** over the image (slide 41). Example: **YOLO** ("you only look once"). Fast: real-time. Still uses NMS on its outputs.
:::

::: term Semantic segmentation
A **class label for every pixel** (road, car, person…), without separating individual objects (slide 41): two touching cars are one "car" region.
:::

::: term Instance segmentation | Mask R-CNN
Like semantic segmentation, but also **separates the individual objects**: car 1, car 2 (slide 41). Example: **Mask R-CNN** (Faster R-CNN + a per-object mask).
:::

CNNs **learn the features and the classifier together** from data (slide 41), replacing the hand-designed HOG + SVM.

![Slide 41: deep detectors and segmentation.](slide:w08/41)

---

## Summary (slide 43)

![Slide 43: summary. Good features + the right classifier → reliable perception; detection is classification applied to many image regions.](slide:w08/43)

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| a data matrix | principal components, eigenvalues, explained variance, how many for 95%, projection | [PCA recipe](#dimensionality-reduction-and-pca-slides-12-17) |
| 3D neighbour points / an obstacle's (x, y) | normal, flat or not, linear/planar/scattered, heading, length, width | [3D PCA recipe](#pca-for-3d-point-clouds-slides-19-21) |
| labelled points + a new point + k | class, probability $k_j/K$, nearest neighbours | [k-NN recipe](#k-nearest-neighbours-slides-23-26) |
| w and b, or labelled data | class of a point, distance, margin, support vectors, train an SVM, test accuracy | [SVM recipe](#support-vector-machines-slides-28-36) |
| boxes and scores | IoU, boxes kept by NMS, number of sliding windows | [IoU / NMS recipe](#object-detection-slides-38-41) |

---

## Theory checklist

- [ ] Classes (labels), samples (instances), features → feature vector; output = decision boundaries; train on N labelled images with K classes, evaluate on unseen test data.
- [ ] Dimensionality reduction: redundant (small-variance) features, curse of dimensionality (sparsity); boosts speed and performance.
- [ ] PCA: new features = linear combinations, orthogonal, keep the high-variance ones, re-base the coordinate system. 7 steps: centre, covariance, eigen, sort, variance score, keep ~95%, project.
- [ ] Eigenvector = direction of variance; eigenvalue = how much variance it explains. PC1 = largest eigenvalue; PC2 orthogonal to it.
- [ ] PCA in 3D: k neighbours → 3×3 covariance → $e_3$ = normal (flip towards sensor), $\lambda_3 \approx 0$ = flat; shape features (linear / planar / scattered) as rotation-invariant classifier input; oriented bounding box from PCA of (x, y), L-shape caveat.
- [ ] k-NN: distances to all samples, k nearest, $p(C_j\mid x) = k_j/K$; parameters k and the metric (Euclidean, Manhattan, Mahalanobis); small k bad with noise; non-linear; simple but powerful; slow for big data.
- [ ] SVM: max margin + classify well; $h(x) = w^\top x + b$; margin $2/\Vert w\Vert$; support vectors alone define the boundary; $f(x) = \text{sgn}(h(x))$; distance $\lvert w^\top x + b\rvert/\Vert w\Vert$.
- [ ] Extensions: hyperplanes in nD; multi-class 1-vs-all (largest decision value) and 1-vs-1 (vote); kernel trick (linear, polynomial, RBF) for non-separable data.
- [ ] Detection: class + score + box; sliding window (+ image pyramid, many windows, must be fast); IoU = intersection/union; NMS steps; HOG + SVM; two-stage (Faster R-CNN) vs one-stage (YOLO); semantic vs instance (Mask R-CNN) segmentation.

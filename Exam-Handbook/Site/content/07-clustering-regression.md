---
title: Point-cloud clustering & regression
nav_title: "07 · Clustering & regression"
section: Topics
decks: [w06]
order: 7
summary: "Week 6. The machine-learning taxonomy (supervised / unsupervised / reinforcement; regression / classification / clustering), regression (linear, polynomial, locally weighted; MSE; line and plane fitting on point clouds), and the three clustering algorithms: k-means (distortion, elbow, silhouette, its issues), mean shift (kernel density, bandwidth, modes, attraction basins) and DBSCAN (ε, MinPts, core / border / noise, density-connected). Plus which feature space to cluster in (xyz, xyz + colour, xyz + normals)."
keywords: "week 6 machine learning taxonomy supervised unsupervised reinforcement regression classification clustering linear regression polynomial regression locally weighted regression MSE mean squared error cross-validation overfitting plane fitting k-means kmeans distortion inertia elbow method silhouette convex initialisation mean shift bandwidth kernel density estimation gaussian kernel mode attraction basin DBSCAN eps epsilon MinPts min_samples core point border point noise point density-connected density edge feature space xyz rgb hsv normals cluster_dbscan pothole"
---

::: tip How to use this page
Read **[At a glance](#at-a-glance)** first. Every algorithm has a picture, a step list, and a **Tiny worked example** with numbers small enough to do by hand. The runnable code is on the **[code page](code-07-clustering-regression.html)**. Classification (k-NN, SVM) and PCA are the Week 8 topic: [chapter 09](09-classification-pca-detection.html).
:::

## At a glance

| Algorithm | Kind | You must choose | Finds the number of clusters? | Cluster shapes | Noise handling |
|---|---|---|---|---|---|
| **Linear / polynomial regression** | supervised, numeric target | model (degree) | – | – | outliers pull the fit (use RANSAC, [chapter 03](03-robust-fitting.html)) |
| **k-means** | unsupervised | **k**, initial centres | **no**, you give k | **convex** only | every point is assigned (no noise label) |
| **Mean shift** | unsupervised | **bandwidth h** (and kernel) | **yes** | any (follows density modes) | every point goes to some mode |
| **DBSCAN** | unsupervised | **ε** and **MinPts** | **yes** | **any** (non-convex) | **yes: noise points get label −1** |

![Slide 3: outline.](slide:w06/3)

---

## What are clustering and regression? (slides 5–8)

![The machine-learning taxonomy from slide 6.](diagram:ml_taxonomy.png)

::: term Supervised learning
Learning from examples whose **target values are known** (slide 6): every training sample comes with the right answer (a number or a label). Two kinds: **regression** and **classification**.
:::

::: term Unsupervised learning
Learning when the **target values are unknown** (slide 6): no labels, only the data. **Clustering** groups together similar instances. Advantage: no labelled data needed (slide 52).
:::

::: term Reinforcement learning
Interacting with a dynamic environment where the system must perform a certain goal (slide 6), learning from rewards rather than from labelled examples. Not examined in detail in this course.
:::

::: term Regression
Supervised learning where the **target value is numeric** (slides 6, 10), e.g. predict a height, a distance, the z of a surface at (x, y).
:::

::: term Classification
Supervised learning where the **target value is nominal**, a category (slide 6), e.g. car / pedestrian / cyclist. Full treatment in [chapter 09](09-classification-pca-detection.html).
:::

::: term Clustering
Unsupervised: **partition a point cloud (or any data) into groups of similar points**, i.e. clusters, finding the underlying structure (slides 18–19). No labels are given; the algorithm decides what "similar" means through a distance in some feature space.
:::

::: why Why is ML important for perception? (slide 8)
- Create **initial object hypotheses**, e.g. cluster a scene into separate objects, then feed each cluster to **pose estimation** ([chapter 06](06-point-cloud-registration.html)).
- Build an **abstract representation of the scene** (ground plane + walls + objects instead of a million points).
- Also: fit models (lines, planes, surfaces) to noisy sensor data; detect anomalies like **potholes** (slide 53).
:::

![Slide 6: a taxonomy of ML algorithms.](slide:w06/6)

![Slide 8: why ML matters for perception.](slide:w06/8)

::: example Tiny worked example: which kind of problem is it?
- "Predict the depth (in metres) of a pixel": number → **regression**.
- "Is this LiDAR point ground, building or pole?" with labelled training data: category → **classification**.
- "Split this point cloud into separate objects", no labels: → **clustering**.
- "A robot learns to drive by trial and error with rewards": → **reinforcement learning**.
:::

---

## Regression (slides 10–16)

![Slide 10: regression is supervised, numeric target.](slide:w06/10)

Regression assigns the correct **significance (weights)** to the input variables and forms a **weighted linear combination** of them that predicts the output (slide 11). With 1 input and 1 output the result is a **regression line**; with $n-1$ inputs and 1 output it is an **$(n-1)$-dimensional hyperplane** in $n$-dimensional space (e.g. 2 inputs x, y → a plane for z).

![Slide 11: regression weights the inputs.](slide:w06/11)

::: def The regression model (slide 12)
Find a function $f$ with $y = f(x) + \varepsilon$, where $\varepsilon$ is noise.
- **[[Linear regression]]:** assumes $f$ is linear.
- **Locally weighted regression:** fits **multiple linear models on small neighbourhoods** of the data (each prediction uses a line fitted to the nearby points, weighted by closeness), so the overall curve can bend.
:::

::: term MSE | mean squared error
The standard error function for regression (slide 13):
$$\text{MSE} = \frac1N\sum_{n=1}^{N}(t_n - y_n)^2$$
$t_n$ = true value, $y_n$ = predicted value. Squared, so large errors count a lot (and outliers dominate). RMSE = $\sqrt{\text{MSE}}$ (same unit as $y$); SSE = $\sum(t_n - y_n)^2$ = $N\cdot$MSE.
:::

::: vars Every symbol in y = bᵀx + c (slide 14)
| Symbol | Meaning |
|---|---|
| $x = (x_1, \dots, x_n)$ | the inputs (features) of one sample |
| $b = (b_1, \dots, b_n)$ | **regression coefficients** (weights), one per input |
| $c$ | intercept (offset), the output when all inputs are 0 |
| $y = b_1x_1 + \dots + b_nx_n + c = b^\top x + c$ | predicted output |
| goal | find $b$ (and $c$) minimising the squared error between true and predicted outputs |
:::

The closed-form solution is least squares: stack the samples in $X$ (with a column of 1s for $c$) and solve $\beta = (X^\top X)^{-1}X^\top y$; for one input, slope $= \text{Cov}(x, y)/\text{Var}(x)$ and intercept $= \bar y - \text{slope}\cdot\bar x$. The derivation, total least squares and the outlier problem are in [chapter 03](03-robust-fitting.html#least-squares).

![Slide 12: y = f(x) + ε.](slide:w06/12)

![Slide 13: mean squared error.](slide:w06/13)

![Slide 14: linear regression.](slide:w06/14)

::: term Polynomial regression
When a straight line does not fit, **add dimensions to the input**: $X = [x, x^2, x^3, \dots, x^n]$ (slide 15). The model is then still **linear in the coefficients**, so it is solved exactly like linear regression. The **degree $n$ is found by cross-validation**.
:::

::: term Cross-validation | k-fold cross-validation
Estimating how well a model works on **unseen** data: split the data into $k$ parts (folds), train on $k-1$, measure the error on the held-out fold, rotate, average. Used to choose a degree, a k, a bandwidth… The **training** error always falls as the model gets more complex; the **cross-validated** error falls and then rises again.
:::

::: term Overfitting | underfitting
**Underfitting:** the model is too simple to follow the data (a line through a parabola): high error on training and test data. **Overfitting:** the model is so flexible it fits the noise (degree-12 polynomial through 18 points): tiny training error, large error on new data.
:::

![Underfit, good fit and overfit; residuals are the vertical red bars.](diagram:ml_regression.png)

![Slide 15: polynomial regression.](slide:w06/15)

::: example Tiny worked example: fit a line by hand
Points $(0, 1), (1, 3), (2, 4), (3, 6)$.
1. Means: $\bar x = 1.5$, $\bar y = 3.5$.
2. $\text{Cov}(x, y) = \frac14[(-1.5)(-2.5) + (-0.5)(-0.5) + (0.5)(0.5) + (1.5)(2.5)] = \frac14[3.75 + 0.25 + 0.25 + 3.75] = 2.0$.
3. $\text{Var}(x) = \frac14[2.25 + 0.25 + 0.25 + 2.25] = 1.25$.
4. Slope $b = 2.0/1.25 = 1.6$; intercept $c = 3.5 - 1.6\cdot1.5 = 1.1$. Line: $y = 1.6x + 1.1$.
5. Predictions $1.1, 2.7, 4.3, 5.9$; errors $-0.1, 0.3, -0.3, 0.1$; MSE $= (0.01 + 0.09 + 0.09 + 0.01)/4 = 0.05$.
:::

::: why Regression on 3D point clouds (slide 16)
- **Line fitting:** a wall in a 2D LiDAR scan (Week 6 exercise 3: polar readings → $x = r\cos\theta$, $y = r\sin\theta$ → `RANSACRegressor`).
- **Plane fitting:** the ground: $z = c + b_1x + b_2y$ (two inputs, one output).
- **Non-linear surfaces:** polynomial regression in x and y.

Plain regression minimises **vertical** errors (in $y$ or $z$); for a near-vertical wall, model $x$ as a function of $y$ instead, or use total least squares / a RANSAC plane ([chapter 03](03-robust-fitting.html), [chapter 06](06-point-cloud-registration.html)).
:::

![Slide 16: regression on point clouds.](slide:w06/16)

@@recipe regression_fit.py

---

## Clustering (slides 18–19)

![Slide 18: clustering is unsupervised.](slide:w06/18)

![Slide 19: partition a point cloud into groups.](slide:w06/19)

---

## k-means (slides 20–26)

::: term k-means | kmeans | k means
Partitions the data into **k clusters** so that each point belongs to exactly one cluster, choosing the assignment that **minimises the distortion** (slide 20). **k must be known in advance.**
:::

::: term Distortion | inertia | within-cluster sum of squares | WCSS
The k-means objective (slide 20):
$$J = \sum_{k}\sum_{n \in k} d(x_n, \mu_k)^2$$
the sum, over all points, of the **squared** Euclidean distance between each point $x_n$ and the centroid $\mu_k$ of the cluster it is assigned to. sklearn calls it `inertia_`. It always **decreases** when $k$ grows (with $k = N$ it is 0).
:::

::: steps k-means (slides 21–22)
1. **Initialise** $k$ cluster centres randomly (often $k$ random data points).
2. **Assign** each point to its **nearest** cluster centre.
3. **Re-compute** each centre as the **centroid (mean)** of all points assigned to it.
4. Check convergence (assignments no longer change, or centres move less than a tolerance); otherwise repeat steps 2–4.

Each step 2 and step 3 can only lower $J$, so it always converges, but to a **local** minimum.
:::

![One k-means iteration on 7 points.](diagram:ml_kmeans_steps.png)

![Slide 20: the distortion objective.](slide:w06/20)

![Slide 21: the iterative process.](slide:w06/21)

![Slide 22: the iterations, animated.](slide:w06/22)

::: example Tiny worked example: one k-means iteration
Points $(1,1), (1.5,2), (3,4.5), (5,7), (3.5,5), (4.5,5), (3.5,4.5)$; initial centres $\mu_1 = (1,1)$, $\mu_2 = (5,7)$.
1. Assign: $(1.5, 2)$ is $1.12$ from $\mu_1$ and $6.10$ from $\mu_2$ → cluster 1. $(3, 4.5)$: $\sqrt{4 + 12.25} = 4.03$ vs $\sqrt{4 + 6.25} = 3.20$ → cluster 2. All others are closer to $\mu_2$. Clusters: $\{(1,1), (1.5,2)\}$ and the other five.
2. Update: $\mu_1 = ((1 + 1.5)/2, (1 + 2)/2) = (1.25, 1.5)$; $\mu_2 = ((3 + 5 + 3.5 + 4.5 + 3.5)/5, (4.5 + 7 + 5 + 5 + 4.5)/5) = (3.9, 5.2)$.
3. Assign again: nothing changes → converged. $J = 0.625 + 7.0 = 7.625$.
:::

### How to choose k (slides 23–24)

::: term Elbow method
Run k-means for several $k$, compute the distortion for each, **plot distortion vs k**, and pick the $k$ where the curve **stops decreasing rapidly** (the "elbow") (slide 23). After that point, extra clusters only split real clusters.
:::

::: term Silhouette | silhouette coefficient | silhouette analysis
For each point (slide 24): $a$ = its mean distance to the points of **its own** cluster, $b$ = its mean distance to the points of the **nearest other** cluster,
$$s = \frac{b - a}{\max(a, b)} \in [-1, 1]$$
**+1**: far from other clusters (good); **0**: on the boundary; **−1**: on average closer to another cluster (probably wrong cluster). In the silhouette plot, **thickness = cluster size**. **Avoid a k** that gives clusters scoring below the average, individual scores < 0, or big differences in cluster sizes. Choose the k with the highest mean silhouette.
:::

![Elbow and silhouette on three blobs: both say k = 3.](diagram:ml_elbow_silhouette.png)

![Slide 23: the elbow method.](slide:w06/23)

![Slide 24: silhouette analysis.](slide:w06/24)

::: example Tiny worked example: one silhouette value
A point whose mean distance to its own cluster is $a = 1$ and to the nearest other cluster is $b = 4$: $s = (4 - 1)/4 = 0.75$, well clustered. With $a = 3$, $b = 2$: $s = (2 - 3)/3 = -0.33$, closer to the other cluster.
:::

### Issues with k-means (slide 25)

::: trap k-means issues (slide 25)
- You must **define k**.
- The final assignments **depend on initialisation**: different runs can give different clusters, and k-means **may not reach the global optimum** (fix: run several times, `n_init=10`, and keep the lowest $J$; or k-means++ initialisation).
- It can describe only **convex** cluster geometries (each cluster is the set of points closer to its centre than to any other: a convex Voronoi cell). Two interleaved moons cannot be separated.
- **Computationally demanding** as the number of points and dimensions grows.
- (Also: every point is forced into a cluster: no notion of noise; sensitive to feature scaling.)
:::

![k-means vs DBSCAN on non-convex data.](diagram:ml_kmeans_vs_dbscan.png)

![Slide 25: issues.](slide:w06/25)

### Which space to cluster in? (slides 26, 41)

::: term Feature space
The space whose coordinates are the numbers you give the clustering algorithm for each point. For a point cloud (slides 26, 41):
- **3D:** X, Y, Z (position only: splits by location);
- **6D:** X, Y, Z, R, G, B, or X, Y, Z + L, U, V, or X, Y, Z + H, S, V (position + colour);
- **> 6D:** add gradients, texture, **normals**, FPFH…

Distances mix units, so **scale or weight** the columns. In the Week 6 exercise, k-means on a cube with xyz only cut the cube into 6 spatial chunks; normals alone confused opposite faces; **xyz + 5 × normals** gave the 6 faces.
:::

![Slide 26: which space for k-means?](slide:w06/26)

@@recipe kmeans_by_hand.py

::: example Tiny worked example: why weight the features
Two points on adjacent cube faces, 0.05 m apart, with normals $(0,0,1)$ and $(1,0,0)$. With xyz only, their distance is 0.05: same cluster. With $[x, y, z, 5n]$, the normal part adds $5\cdot\Vert(0,0,1) - (1,0,0)\Vert = 5\cdot1.41 = 7.1$: now they are far apart, so different faces separate.
:::

---

## Mean shift (slides 27–42)

::: term Mean shift
An algorithm that finds the **maxima (modes) of a density function** given discrete samples of it: a **density hill-climbing** algorithm (slide 27). Every point starts its own window; each window repeatedly moves to the **mean of the points inside it** until it stops; windows that end at the same mode form one cluster. **No need to set the number of clusters**, but you must set the **bandwidth** (and the kernel).
:::

::: term Bandwidth | kernel bandwidth
The radius of the window (or width of the kernel), $h$ (slide 27). **Small h** → many small modes → **many clusters**; **large h** → the density is smoothed → **few clusters** (eventually one).
:::

::: term Kernel density estimation | KDE | density estimate
A smooth estimate of the data density from the samples (slide 29):
$$\hat f_h(x) = \frac{1}{nh}\sum_{i=1}^{n}K\!\left(\frac{x - x_i}{h}\right), \qquad K\!\left(\frac{x - x_i}{h}\right) = \frac{1}{\sqrt{2\pi}}\,e^{-\frac{(x - x_i)^2}{2h^2}}\ \text{(Gaussian kernel, typically used)}$$
Put a small bump on every data point and add them up. Mean shift climbs this curve without computing it explicitly.
:::

::: term Mode | density mode
A **local maximum** of the density: where mean shift windows stop moving (the mean-shift vector is zero there).
:::

::: term Mean-shift vector
The step from the window's current centre to the **centre of mass** of the points inside it (slides 30–36): $m(x) = \frac{\sum_i K(x - x_i)\,x_i}{\sum_i K(x - x_i)} - x$. It points uphill on the density.
:::

::: term Attraction basin
The region for which **all trajectories lead to the same mode** (slide 37). A **cluster** = all data points in the attraction basin of one mode.
:::

![Mean shift on 8 points in 1D with h = 2: two modes, two basins, two clusters.](diagram:ml_meanshift.png)

::: steps Mean shift clustering (slide 39)
1. Choose a kernel and a bandwidth.
2. For each point:
   a. centre a window on that point;
   b. compute the (kernel-weighted) mean of the data in the window;
   c. move the window centre to that mean;
   d. repeat b–c until convergence.
3. Assign points whose windows lead to **nearby modes** to the **same cluster**.
:::

![Slide 27: mean shift.](slide:w06/27)

![Slide 28: find the modes.](slide:w06/28)

![Slide 29: kernel density estimation.](slide:w06/29)

![Slides 30–36: region of interest, centre of mass, mean-shift vector; the window moves until it stops.](slide:w06/30)

![Slide 36: converged at the mode.](slide:w06/36)

![Slide 37: attraction basin.](slide:w06/37)

![Slide 38: attraction basins in an image.](slide:w06/38)

![Slide 39: the algorithm.](slide:w06/39)

@@recipe mean_shift.py

::: example Tiny worked example: one mean-shift step (flat kernel)
Data $1, 2, 2.5, 3, 8, 8.5, 9, 9.5$; window centred at $x = 1$ with radius $h = 2$. Points inside $[-1, 3]$: $1, 2, 2.5, 3$. New centre $= (1 + 2 + 2.5 + 3)/4 = 2.125$; mean-shift vector $= +1.125$. Next step: points within 2 of 2.125 are the same four → mean 2.125 → **converged at the mode 2.125**. A window starting at 9.5 ends at $(8 + 8.5 + 9 + 9.5)/4 = 8.75$. Two modes → **2 clusters**. With $h = 6$ every window covers everything → 1 cluster.
:::

::: example Tiny worked example: the Gaussian-kernel step
Same data, start at 1, $h = 2$: weights $e^{-(1 - x_i)^2/8}$ are $1, 0.88, 0.75, 0.61$ for the left group and ≈ 0 for the right. New centre $= \frac{1\cdot1 + 0.88\cdot2 + 0.75\cdot2.5 + 0.61\cdot3}{1 + 0.88 + 0.75 + 0.61} \approx 2.00$. Far points get almost no weight.
:::

### Mean shift for segmentation (slides 40–42)

::: steps 2D image segmentation by mean shift (slide 40)
1. Compute **features for each pixel** (colour, gradients, texture…).
2. Set a kernel size for the features $K_f$ and for the position $K_s$.
3. Initialise windows at individual pixel locations.
4. Run mean shift for each window until convergence.
5. **Merge windows** that end within width $K_f$ and $K_s$ of each other.
:::

For a 3D point cloud the same question as for k-means applies: which space (slide 41)? XYZ, XYZ + RGB/LUV/HSV, or more.

![Slide 40: image segmentation by mean shift.](slide:w06/40)

![Slide 41: which space for mean shift?](slide:w06/41)

![Slide 42: segmentation results.](slide:w06/42)

---

## DBSCAN (slides 43–50)

::: term DBSCAN | density-based clustering
**Density-Based Spatial Clustering of Applications with Noise** (slide 43): partition the points into **dense regions separated by not-so-dense regions**. A cluster is a **maximal set of density-connected points**, so clusters can have **arbitrary shape**. **Density at a point p** = the number of points within a circle/sphere of radius **ε** around p; a region is **dense** if that circle contains at least **MinPts** points.
:::

::: term ε | eps | epsilon radius
The neighbourhood radius in DBSCAN. sklearn `DBSCAN(eps=…)`, Open3D `cluster_dbscan(eps=…)`.
:::

::: term MinPts | min_samples | min_points
The minimum number of points within ε (**including the point itself**, slide 44) for a point to be a core point. sklearn `min_samples` also counts the point itself.
:::

::: term Core point
A point with **at least MinPts points within ε, including itself** (slide 44). (The slide says "more than a specified number… including itself"; the standard definition and sklearn use **≥ MinPts**.)
:::

::: term Border point
A point with **fewer than MinPts** within ε, but which **lies in the ε-neighbourhood of a core point** (slide 44). It joins that core point's cluster (the closest core point's cluster if several, slide 48).
:::

::: term Noise point | outlier point
Any point that is **neither core nor border** (slide 44). It is not assigned to any cluster: label **−1** in sklearn and Open3D.
:::

::: term Density edge | density-connected | density-reachable
A **density edge** joins two **core** points $p$ and $q$ that are within ε of each other. $p$ is **density-connected** to $q$ if there is a **path of density edges** from $p$ to $q$ (slide 47). A cluster = all core points connected this way + their border points.
:::

![Core, border and noise with ε = 1, MinPts = 4.](diagram:ml_dbscan_types.png)

::: steps DBSCAN algorithm (slide 48)
1. Label every point as **core, border or noise**.
2. **Eliminate noise** points.
3. For every core point $p$ not yet in a cluster: create a new cluster with $p$ and **all points density-connected to $p$**.
4. Assign each **border** point to the cluster of its **closest core point**.
:::

![Slide 43: DBSCAN, density definition.](slide:w06/43)

![Slide 44: core, border and noise points.](slide:w06/44)

![Slide 45: an example, ε = 1, MinPts = 4.](slide:w06/45)

![Slide 46: what are A, B and C?](slide:w06/46)

::: answer Slide 46: A, B, C
Count the points inside each circle, **including the point itself**:
- **A**: A + 4 others = **5 ≥ 4** → **core**.
- **B**: B, A and one more = **3 < 4** → not core; but B is inside A's circle and A is core → **border**.
- **C**: C + 1 other = **2 < 4**, and no core point within ε → **noise**.
:::

![Slide 47: density edge, density-connected.](slide:w06/47)

![Slide 48: the algorithm.](slide:w06/48)

![Slide 49: original points and the clusters found.](slide:w06/49)

::: exam DBSCAN pros and cons (slide 50)
**Pros:** clusters can have **non-convex shape**; **no need to define the number of clusters**; **resistant to noise**.
**Cons:** some points (noise) are **not assigned to any cluster** (not necessarily bad); you must define **ε and MinPts**; problems with point clouds that contain **regions of varying density** (one ε cannot fit both a dense and a sparse region).
:::

![Slide 50: pros and cons.](slide:w06/50)

@@recipe dbscan_by_hand.py

::: example Tiny worked example: DBSCAN by hand
Points $(0,0), (0.5,0), (0, 0.5), (0.5,0.5), (1.3,0.5)$ and far away $(4,4), (4.4,4), (4,4.4), (4.4,4.4)$ and $(2.5,2.5)$; ε = 0.9, MinPts = 4.
1. $(0.5, 0.5)$ has 5 points within 0.9 (the four square corners + $(1.3, 0.5)$, distance 0.8) → core. The other three corners each have 4 → core.
2. $(1.3, 0.5)$ has only itself and $(0.5, 0.5)$ → 2 → not core, but next to a core point → **border**, joins cluster 1.
3. The far square: each corner has 4 (all within $0.4\sqrt2 = 0.57$) → 4 core points → cluster 2.
4. $(2.5, 2.5)$: only itself → **noise**.

Result: **2 clusters, 1 noise point**. Raise MinPts to 5 → the corners of the far square (4 each) become noise.
:::

::: trap Effect of the parameters
- **ε larger** → more neighbours → more core points, clusters **merge**, less noise.
- **ε smaller** → clusters split, more **noise**.
- **MinPts larger** → stricter density → fewer core points, more noise.
- MinPts = 1 → every point is core → each connected group is a cluster, no noise.
:::

---

## Which recipe for which question?

| The question gives you… | …and asks | Use |
|---|---|---|
| (x, y) points or a point cloud | slope, intercept, MSE, prediction, plane, polynomial degree, RANSAC wall | [regression recipe](#regression-slides-10-16) |
| points + initial centres or k | assignment, new centres after one iteration, distortion, elbow, silhouette | [k-means recipe](#k-means-slides-20-26) |
| points + bandwidth | where a window moves, which mode, how many clusters | [mean shift recipe](#mean-shift-slides-27-42) |
| points + ε + MinPts | core / border / noise, number of clusters, number of noise points | [DBSCAN recipe](#dbscan-slides-43-50) |

---

## Summary (slides 52–53)

![Slide 52: summary.](slide:w06/52)

![Slide 53: regression and clustering in practice: pothole detection.](slide:w06/53)

---

## Theory checklist

- [ ] Supervised (targets known: regression = numeric, classification = nominal), unsupervised (targets unknown: clustering), reinforcement (act in an environment towards a goal).
- [ ] ML in perception: initial object hypotheses (input to pose estimation), abstract scene representation, model fitting.
- [ ] Regression: $y = f(x) + \varepsilon$; linear $y = b^\top x + c$; 1 input → line, $n-1$ inputs → hyperplane; locally weighted = many local linear models; MSE $= \frac1N\sum(t_n - y_n)^2$.
- [ ] Polynomial regression: inputs $[x, x^2, \dots, x^n]$, still linear in the coefficients; degree by **cross-validation**; overfitting vs underfitting.
- [ ] Point-cloud regression: line, plane, non-linear surface fitting.
- [ ] k-means: needs k; minimises the distortion (sum of **squared** distances to the assigned centroid); 4 steps; depends on initialisation; local optimum; convex clusters only; slow for many points/dimensions.
- [ ] Choosing k: elbow (distortion vs k), silhouette $(b - a)/\max(a, b)$: +1 good, 0 boundary, −1 wrong; avoid clusters below average, negative scores, very unequal sizes.
- [ ] Feature space: xyz, xyz + RGB/LUV/HSV, + normals, gradients, texture; scale the columns.
- [ ] Mean shift: density hill climbing; finds modes; no k but needs bandwidth h + kernel; KDE formula with Gaussian kernel; attraction basin = cluster; small h → many clusters.
- [ ] DBSCAN: ε, MinPts (incl. itself); core / border / noise; density edge, density-connected; algorithm; arbitrary shapes, no k, robust to noise; fails with varying density; noise label −1.

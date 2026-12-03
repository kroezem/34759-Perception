# 09 · Classification, PCA, surface normals and object detection

[Start](../README.md) · [Day index](../reference/day-index.md) · [Runnable classifiers and PCA](../examples/12_clustering_classification.py)

**Source:** Day 15 Classification PDF pp. 8–17 (classification/PCA), 19–21 (point cloud PCA), 23–36 (kNN/SVM), 38–41 (detection); Week 8 SVM/PCA solution notebooks.

## Fit features and choose classifiers

1. Split labeled data before fitting scaling or PCA; apply the same fitted transforms to held-out points. A pipeline protects against accidental leakage. Use stratification where sensible and comparable splits when selecting models.
2. kNN uses nearest samples under the chosen metric; a small k is flexible/noisy, large k smooths boundaries and may bias toward common classes. Scaling changes neighbor relationships.
3. Linear SVM maximizes the margin; closest training samples influence the separating boundary. Soft-margin C balances margin versus training violations; high C penalizes violations more. Kernel SVM can be nonlinear; for RBF, high gamma makes influence more local. Tune based on held-out data, not training accuracy.
4. Accuracy is correct count / total. If class imbalance matters, read the confusion matrix and per-class precision/recall. Precision asks how many predicted positives were right; recall asks how many actual positives were found.

## PCA: which eigenvector?

Center samples, then eigendecompose the covariance (or SVD the centered data). A largest eigenvalue identifies a direction of largest variance, not necessarily maximum class separation. Explained variance fraction is `lambda_i/sum(lambda)`. Project centered samples onto orthonormal leading eigenvectors; reconstruct by multiplying back and adding the mean.

- In a local plane neighborhood, the **smallest** covariance eigenvector is normal to the surface. Its sign is ambiguous until oriented relative to a viewpoint or consistent geometry.
- Planar vs line-like vs volumetric: a plane has two large spread directions and one small; a line has one large and two small; isotropic noise has similar spreads. Scale and neighbor radius can change the diagnosis.
- For a PCA-oriented bounding box, project centered points into the principal axes, take coordinatewise min/max, then transform the box back. This gives a PCA-aligned box, not a guarantee of globally minimum volume.

## Detection

An image classifier predicts a label; object detection also localizes instances. Sliding-window search can evaluate positions/scales but produces overlapping detections. With boxes represented as `(xmin,ymin,xmax,ymax)`, IoU is intersection area divided by union; no overlap gives zero. NMS keeps a high-score box and suppresses overlapping lower-score **same-class** boxes above its IoU threshold in a class-wise setup. A smaller threshold is more aggressive; densely adjacent true objects may be removed.

## Theory checklist

Formulas: [formula sheet §11](../reference/formulas.md#11-classification-pca-detection). Code: [cookbook](../reference/cookbook.md#classification-and-pca). Deep detectors: [topic 11](11-learned-methods.md#state-estimation-and-detection).

- **Terminology:** classes/labels (the categories to predict), samples/instances (independent examples, one table row), features (measurable properties → feature vector x). The output is **decision boundaries**; a new sample is classified by which side it falls on. Image classification pipeline: labelled training set (N images, K classes) → train → evaluate on unseen images.
- **Dimensionality reduction:** many features can be redundant (small variance) and high dimension causes the **curse of dimensionality** (data sparsity), so reduce for speed and performance.
- **PCA:** new features are **linear combinations** of the originals, **orthogonal** to each other, ordered by variance explained; re-bases the data on its lines of greatest variance. Steps: centre → covariance → eigenvectors/eigenvalues → sort → variance score → **keep ~95%** → project. Eigenvector = direction of variance; eigenvalue = how much variance. PC1 = largest eigenvalue; PC2 orthogonal to it with the second largest spread. Week 8 instructor code standardises (`StandardScaler`) before PCA.
- **PCA for 3D point clouds** (Hoppe 1992), applied to a point and its k nearest neighbours. Here PCA reveals local geometry rather than reducing dimensions: **e1, e2 span the best-fit plane, e3 (least variance) = surface normal**; λ3 ≈ 0 → locally flat; sign of e3 ambiguous → flip towards the sensor.
- **Shape features** (Demantké 2011): the relative sizes of λ1 ≥ λ2 ≥ λ3 describe the neighbourhood (linear / planar / scattered) as a compact, **rotation-invariant** per-point feature vector. Feed it to kNN/SVM to label LiDAR points (ground, building, pole…).
- **Oriented bounding boxes:** segment one obstacle, PCA on its bird's-eye-view (x, y): e1 = heading; project onto e1, e2 and take min/max for length and width. Much tighter than axis-aligned boxes (better for tracking and collision checks). **Caveat:** LiDAR often sees only one or two sides (L-shape) → biased axes; L-shape fitting or learned 3D detectors do better.
- **k-NN:** geometric; assumes neighbours share the class. Compute distances to all samples, take the k nearest, `P(class j) = kj/K` (slide: 4 of 5 neighbours red → red with probability 4/5). Parameters: k and the metric (Euclidean; Mahalanobis, Manhattan…). Very small k does badly on noisy data; **non-linear** classifier; simple but powerful; **slow on large datasets**.
- **SVM:** geometric; finds the separating hyperplane `h(x) = wᵀx + b` that (1) **maximises the margin** and (2) classifies the training samples as well as possible. Only the closest points, the **support vectors**, define the boundary. Label = `sign(h(x))` (+1 above, −1 below). Extends to more dimensions (hyperplanes). **Multi-class:** one-vs-all (largest decision value wins) or one-vs-one (one classifier per pair, majority vote). **Kernel trick:** map to a higher (even infinite) dimensional space where the data are linearly separable; kernels: linear, polynomial, Gaussian/RBF.
- **Object detection:** classification = one label per image ("what?"); detection = per object class + score + bounding box ("which, where, how many?").
  - **Sliding window:** slide a fixed window, extract features (e.g. **HOG**) → classifier (e.g. **SVM**) → score object vs background; keep windows above threshold. Repeat on an **image pyramid** for different sizes; tens of thousands of windows, so features and classifier must be fast.
  - Overlapping detections → **IoU** and **NMS** (sort by score → keep best → discard boxes with IoU > threshold, e.g. 0.5 → repeat).

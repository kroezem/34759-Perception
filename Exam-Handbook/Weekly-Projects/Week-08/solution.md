# Week 8 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

Use a stratified split, fit scaler/PCA on training samples only, and use the exact same split when comparing kernels. Examine the different roles of k, C, gamma and the number of PCA components. For 3D geometry find a plane normal from the **smallest** PCA eigenvector, not the first displayed principal component. For an extension, convert a classifier into a sliding-window detector and examine when NMS drops neighboring true objects.

From `Handbook/`, run `python examples/12_clustering_classification.py`. Iris ships with scikit-learn and requires no download.

[Classification/PCA notes](../../Handbook/topics/09-classification-pca.md)

**Run actual MNIST:** [mnist_classifier.py](mnist_classifier.py) accepts `--mnist /path/to/mnist.npz` (keys `x_train,y_train,x_test,y_test`). It fits scaling and PCA on training data before SVM. Default execution uses bundled scikit-learn 8×8 digits only as an offline sanity check; its score is not a verified MNIST result. Use `--train-limit 0` for the full training split if time allows.

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

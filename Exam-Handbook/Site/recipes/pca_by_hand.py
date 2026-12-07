# RECIPE: PCA. By hand (centre -> covariance -> eigen-decomposition -> sort -> explained variance -> keep ~95% ->
#         project) and with sklearn PCA, including n_components=0.95 and reconstruction
# Use when: "first principal component", "explained variance (ratio) of PC1", "how many components for 95%",
#           "project this sample onto the PCs", "reduce 4 features to 2", "eigenvalues of the covariance".
import numpy as np
from sklearn.decomposition import PCA
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
X = np.array([[2.0, 1.0], [3.0, 2.0], [4.0, 2.0], [5.0, 4.0], [6.0, 4.0]])   # rows = samples, columns = features
keep = 0.95                                                                  # fraction of variance to keep
# =====================================================================================

# 1. centre: subtract the mean of every feature (column)
mu = X.mean(axis=0)
Xc = X - mu
print("mean", mu, "\ncentred data\n", Xc)

# 2. covariance matrix (features x features). np.cov divides by N-1; sklearn's explained_variance_ does too.
C = np.cov(Xc, rowvar=False)
print("covariance\n", C)

# 3-4. eigenvectors / eigenvalues, sorted LARGEST first (eigh returns them smallest first)
vals, vecs = np.linalg.eigh(C)
order = np.argsort(vals)[::-1]
vals, vecs = vals[order], vecs[:, order]           # column i of vecs = principal component i
print("eigenvalues (variance along each PC):", vals)
print("eigenvectors (COLUMNS are PC1, PC2, ...):\n", vecs)

# 5. explained variance ratio = eigenvalue / sum of eigenvalues
ratio = vals / vals.sum()
print("explained variance ratio:", ratio, " cumulative:", np.cumsum(ratio))
n_keep = int(np.searchsorted(np.cumsum(ratio), keep) + 1)
print(f"6. keep the first {n_keep} component(s) to explain >= {keep:.0%}")

# 7. project: y = (x - mean) . e_i   for each kept eigenvector
Y = Xc @ vecs[:, :n_keep]
print("projected samples (scores)\n", Y)
X_back = Y @ vecs[:, :n_keep].T + mu                # reconstruction from the kept components
print("reconstruction error (sum of squares):", round(float(np.sum((X - X_back) ** 2)), 4))

# ---- sklearn gives the same numbers (eigenvector SIGNS may be flipped: both are correct) ---
pca = PCA().fit(X)
print("sklearn components_ (ROWS are PCs)\n", pca.components_)
print("sklearn explained_variance_", pca.explained_variance_, " ratio", pca.explained_variance_ratio_)
pca95 = PCA(n_components=keep).fit(X)               # a float in (0, 1) = keep enough PCs for that much variance
print("PCA(n_components=0.95) keeps", pca95.n_components_, "component(s); transform:", pca95.transform(X).ravel())
print("project one new sample (4, 3):", pca.transform([[4.0, 3.0]]))

# Note: if features have different units (cm vs kg), standardise first: StandardScaler().fit_transform(X)
# otherwise the feature with the largest numbers dominates the first PC.

# RECIPE: SVM. Hyperplane h(x) = w.x + b BY HAND (classify with sign, distance to the line, margin 2/||w||),
#         then sklearn SVC (coef_, intercept_, support_vectors_), kernels, multi-class, and the exercise workflow
#         (scale -> split -> fit -> accuracy). PCA before the SVM is a SEPARATE optional step at the end.
# Use when: "which side of w.x + b = 0 is the point on", "distance of a point to the boundary", "margin width",
#           "which points are support vectors", "train an SVM and report test accuracy", "linear vs RBF kernel".
import numpy as np
from sklearn import datasets
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
w = np.array([1.0, 1.0]); b = -3.0            # a given boundary: x + y - 3 = 0
points = np.array([[1.0, 1.0], [3.0, 2.0], [1.5, 1.5]])
# =====================================================================================

for p in points:
    h = w @ p + b
    side = "ON the boundary" if abs(h) < 1e-12 else f"class {int(np.sign(h)):+d}"
    print(f"point {p}: h = w.x + b = {h:+.3f} -> {side},  distance |h| / ||w|| = {abs(h) / np.linalg.norm(w):.4f}")
print(f"margin width = 2 / ||w|| = {2 / np.linalg.norm(w):.4f}  (if the support vectors sit on w.x + b = +-1)")

# ---- sklearn on a tiny separable set: read off w, b and the support vectors ------------------
X = np.array([[1, 1], [2, 1], [1, 2], [3, 3], [4, 3], [3, 4]], dtype=float)
y = np.array([-1, -1, -1, 1, 1, 1])
svm = SVC(kernel="linear", C=1e6).fit(X, y)          # huge C = hard margin (no training errors allowed)
w_, b_ = svm.coef_[0], svm.intercept_[0]
print(f"learned w = {w_}, b = {b_:.4f}, margin = {2 / np.linalg.norm(w_):.4f}")
print("support vectors:\n", svm.support_vectors_, "\nper class:", svm.n_support_)
print("decision_function (= h(x)) of the training points:", svm.decision_function(X))
print("predict (2.5, 2.0):", svm.predict([[2.5, 2.0]]))

# ---- The exercise workflow on Iris (3 classes): scale -> split -> fit -> score --------------
iris = datasets.load_iris()
Xs = StandardScaler().fit_transform(iris.data)          # zero mean, unit variance per feature
Xtr, Xte, ytr, yte = train_test_split(Xs, iris.target, test_size=0.2, random_state=42)
for name, model in [("linear", SVC(kernel="linear", C=1.0)),
                    ("rbf", SVC(kernel="rbf", gamma=0.7, C=1.0)),
                    ("poly", SVC(kernel="poly", degree=3, C=1.0))]:
    model.fit(Xtr, ytr)
    print(f"{name:6s} kernel: train acc {model.score(Xtr, ytr):.3f}, test acc {model.score(Xte, yte):.3f}")
pred = SVC(kernel="rbf", gamma=0.7, C=1.0).fit(Xtr, ytr).predict(Xte)
print("accuracy_score", accuracy_score(yte, pred), "\nconfusion matrix (rows = true, columns = predicted)\n", confusion_matrix(yte, pred))
print("multi-class: SVC trains one-vs-one internally; decision_function_shape='ovr' reports one-vs-rest scores;")
print("             LinearSVC uses one-vs-rest.  C large = narrow margin / fewer training errors; gamma large = wiggly RBF boundary")

# ---- OPTIONAL separate step: PCA to 2 components first (only if the question asks for it) ----
from sklearn.decomposition import PCA
pca = PCA(n_components=2).fit(Xtr)
m = SVC(kernel="rbf", gamma=0.7, C=1.0).fit(pca.transform(Xtr), ytr)
print(f"PCA(2) -> SVM: test acc {m.score(pca.transform(Xte), yte):.3f}, variance kept {pca.explained_variance_ratio_.sum():.3f}")

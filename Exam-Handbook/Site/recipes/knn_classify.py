# RECIPE: k-nearest neighbours. BY HAND (distances, sort, vote, class probability k_j / K) for one new sample,
#         then sklearn KNeighborsClassifier (predict, predict_proba, kneighbors), Euclidean vs Manhattan
# Use when: "with k = 3, what class is the new point", "probability of class j", "which are the 3 nearest neighbours",
#           "what changes with k = 1 vs k = 5", "Manhattan distance instead".
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
X = np.array([[1, 1], [2, 1], [1, 2], [4, 4], [5, 4], [4, 5], [3, 3]], dtype=float)   # training samples
y = np.array(["red", "red", "red", "blue", "blue", "blue", "red"])                  # their labels
x_new = np.array([3.5, 3.0])
k = 3
# =====================================================================================

d = np.linalg.norm(X - x_new, axis=1)                 # Euclidean: sqrt(sum (a - b)^2)
order = np.argsort(d)
for i in order:
    print(f"sample {i} {X[i]} {y[i]:5s} distance {d[i]:.4f}")
nearest = order[:k]
classes, votes = np.unique(y[nearest], return_counts=True)
for c, v in zip(classes, votes):
    print(f"p({c} | x) = k_j / K = {v}/{k} = {v / k:.3f}")
print("prediction (majority vote):", classes[np.argmax(votes)])

# Manhattan distance |dx| + |dy| can change the neighbours:
dm = np.abs(X - x_new).sum(axis=1)
print("Manhattan nearest:", np.argsort(dm)[:k], "distances", np.sort(dm)[:k])

# ---- sklearn -------------------------------------------------------------------------------
knn = KNeighborsClassifier(n_neighbors=k).fit(X, y)    # metric="minkowski", p=2 = Euclidean; p=1 = Manhattan
print("sklearn predict:", knn.predict([x_new]), " classes_", knn.classes_, " predict_proba", knn.predict_proba([x_new]))
dist, idx = knn.kneighbors([x_new])
print("sklearn neighbours", idx, "distances", dist)
for kk in [1, 3, 5, 7]:
    print(f"k = {kk}: prediction {KNeighborsClassifier(n_neighbors=kk).fit(X, y).predict([x_new])[0]}")
print("note: with k = N (all samples) it always predicts the majority class of the whole training set")
# Features in different units? scale first: from sklearn.preprocessing import StandardScaler

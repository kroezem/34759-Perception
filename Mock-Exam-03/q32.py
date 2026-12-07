import numpy as np
import sklearn
from sympy import re

rng = np.random.default_rng(819)
X = np.array([
    [0.45, 0.08], [0.82, 0.82], [1.00, 0.78], [1.37, 0.04],
    [6.45, 0.06], [6.85, 0.87], [7.03, 0.78], [7.41, 0.03],
])
X += rng.normal(0, 0.004, size=X.shape)
y = np.array([0, 1, 1, 0, 1, 0, 0, 1])
query = np.array([[0.0, 0.0], [6.0, 0.0]])


model = sklearn.neighbors.KNeighborsClassifier(n_neighbors=3, metric="euclidean", weights="uniform").fit(X,y)

pred = model.predict_proba(query)

print(pred)
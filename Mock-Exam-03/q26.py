import numpy as np
import sklearn

rng = np.random.default_rng(671)
x = np.r_[np.linspace(2, 9, 24), np.linspace(3, 11, 9)].reshape(-1, 1)
y = 1.18 * x[:, 0] + 1.7 + rng.normal(0, 0.18, size=len(x))
# y[24:] -= 0.95

model = sklearn.linear_model.LinearRegression(fit_intercept=True).fit(x[:24], y[:24])

pred = model.predict(x[24:])

print(pred[0], y[24])
print(sklearn.metrics.mean_squared_error(pred,y[24:]))

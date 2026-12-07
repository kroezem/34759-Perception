# RECIPE: regression. Linear regression by hand (normal equations and cov/var), MSE, polynomial regression with the
#         degree chosen by cross-validation, plane fit z = c + b1 x + b2 y, sklearn LinearRegression and RANSACRegressor
# Use when: "fit a line / plane to these points", "slope and intercept", "MSE of the fit", "predict y at x = ...",
#           "which polynomial degree", "fit a wall to lidar data despite outliers", "convert range readings to x, y".
import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
x = np.array([0.0, 1.0, 2.0, 3.0])          # inputs (1 feature)
y = np.array([1.0, 3.0, 4.0, 6.0])          # targets t_n (true outputs)
x_new = 4.0                                  # where to predict
# =====================================================================================

# ---- 1. Linear regression y = b x + c BY HAND, two equivalent ways --------------------
X = np.c_[np.ones_like(x), x]                # design matrix: column of 1s (intercept) + x   -> shape (N, 2)
beta = np.linalg.solve(X.T @ X, X.T @ y)     # normal equations: beta = (X^T X)^-1 X^T y
c, b = beta
print(f"normal equations : y = {b:.4f} x + {c:.4f}")
b2 = np.cov(x, y, bias=True)[0, 1] / np.var(x)   # slope = Cov(x, y) / Var(x)
c2 = y.mean() - b2 * x.mean()                    # intercept = mean(y) - slope * mean(x)
print(f"cov / var        : y = {b2:.4f} x + {c2:.4f}   (same line)")

pred = X @ beta
mse = np.mean((y - pred) ** 2)               # MSE = 1/N sum (t_n - y_n)^2   (slide 13)
print("predictions", pred, " residuals t - y", y - pred)
print(f"MSE = {mse:.4f}   RMSE = {np.sqrt(mse):.4f}   SSE = {np.sum((y - pred) ** 2):.4f}")
print(f"prediction at x = {x_new}: {b * x_new + c:.4f}")

# ---- 2. Same with sklearn (needs X with shape (N, n_features)) -------------------------
lm = LinearRegression().fit(x.reshape(-1, 1), y)
print(f"sklearn          : slope = {lm.coef_[0]:.4f}, intercept = {lm.intercept_:.4f}, "
      f"predict({x_new}) = {lm.predict([[x_new]])[0]:.4f}")

# ---- 3. Polynomial regression: add columns x, x^2, ..., x^n, still LINEAR in the coefficients --
rng = np.random.default_rng(0)
xs = np.linspace(-3, 3, 40)
ys = 0.5 * xs ** 2 - xs + 1 + rng.normal(0, 0.4, xs.size)    # truly quadratic data
for deg in [1, 2, 3, 6, 10]:
    model = make_pipeline(PolynomialFeatures(deg), LinearRegression())
    cv_mse = -cross_val_score(model, xs.reshape(-1, 1), ys, cv=5, scoring="neg_mean_squared_error").mean()
    train_mse = np.mean((model.fit(xs.reshape(-1, 1), ys).predict(xs.reshape(-1, 1)) - ys) ** 2)
    print(f"degree {deg:2d}: training MSE {train_mse:.3f}   5-fold cross-validated MSE {cv_mse:.3f}")
print("-> training MSE always falls with degree; pick the degree with the LOWEST CROSS-VALIDATED MSE (here 2)")
print("   np.polyfit(xs, ys, 2) =", np.polyfit(xs, ys, 2), " (coefficients, highest power first)")

# ---- 4. Plane through 3D points: z = c + b1 x + b2 y (regression with 2 inputs) ----------
P = np.array([[0, 0, 1.0], [1, 0, 3.0], [0, 1, 2.0], [1, 1, 4.1], [2, 1, 6.0]])
A = np.c_[np.ones(len(P)), P[:, 0], P[:, 1]]
c3, b1, b2_ = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
print(f"plane: z = {c3:.4f} + {b1:.4f} x + {b2_:.4f} y   (minimises VERTICAL z errors, not perpendicular distance)")

# ---- 5. Robust line with RANSACRegressor (lidar wall + outliers) -----------------------
r = np.r_[np.full(20, 2.0), [0.5, 0.7, 6.0]]                   # range readings (m)
theta = np.deg2rad(np.linspace(-30, 30, r.size))                # beam angles
px, py = r * np.cos(theta), r * np.sin(theta)                   # polar -> Cartesian: x = r cos(t), y = r sin(t)
px[:20] = 2.0                                                   # make the first 20 a straight wall x = 2
py[:20] = np.linspace(-1.2, 1.2, 20)
ransac = RANSACRegressor(random_state=0).fit(py.reshape(-1, 1), px)   # wall is near-vertical: model x as a function of y
print(f"RANSAC wall: x = {ransac.estimator_.coef_[0]:.4f} y + {ransac.estimator_.intercept_:.4f}, "
      f"inliers {ransac.inlier_mask_.sum()}/{len(px)}, outlier indices {np.where(~ransac.inlier_mask_)[0]}")

# ---- 6. Train / held-out test split: fit on the TRAINING rows only, score on the TEST rows ------
# "first N rows are training, the rest are held out": slice, never refit on everything.
from sklearn.metrics import mean_squared_error
xt = np.linspace(1, 10, 12).reshape(-1, 1)                      # 12 rows: first 8 train, last 4 held out
yt = 2.0 * xt[:, 0] + 0.5 + np.array([.1, -.2, .1, 0, -.1, .2, -.1, 0, .1, 0, -.1, .1])
yt[8:] += 1.0                                                   # held-out batch has an offset (the model cannot know)
lm = LinearRegression(fit_intercept=True).fit(xt[:8], yt[:8])   # 1. fit on TRAINING rows only
pred_test = lm.predict(xt[8:])                                  # 2. predict the HELD-OUT rows
print(f"held-out: first prediction {pred_test[0]:.2f}, test MSE {mean_squared_error(yt[8:], pred_test):.2f}, "
      f"train MSE {mean_squared_error(yt[:8], lm.predict(xt[:8])):.2f}")
# Typical wrong answers: train MSE instead of test MSE (much smaller); fit on all rows (leaks the test rows in);
# fit_intercept=False (line forced through the origin). A shifted test batch makes the TEST MSE large: that is the point.

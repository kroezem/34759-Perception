# RECIPE: fit a line by least squares: closed form (slide 43), np.polyfit/lstsq, and total least squares
# Use when: "fit y = b0 + b1 x", "slope and intercept", "RSS", "regression line", "perpendicular distance".
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
y = np.array([1.0, 3.0, 4.0, 6.0, 8.0])
# =====================================================================================

xm, ym = x.mean(), y.mean()
b1 = np.sum((x - xm) * (y - ym)) / np.sum((x - xm) ** 2)     # slope β1
b0 = ym - b1 * xm                                            # intercept β0
rss = np.sum((y - (b0 + b1 * x)) ** 2)                       # residual sum of squares (VERTICAL errors)
print(f"closed form: y = {b0:.4f} + {b1:.4f} x,  RSS = {rss:.4f}")
print("np.polyfit (slope, intercept):", np.polyfit(x, y, 1))
A = np.c_[np.ones_like(x), x]                                # design matrix [1, x]
print("lstsq [b0, b1]:", np.linalg.lstsq(A, y, rcond=None)[0])

# Total least squares: minimise PERPENDICULAR distances |a x + b y + c| with a²+b²=1 (works for vertical lines)
P = np.c_[x, y]; c = P.mean(0)
n = np.linalg.svd(P - c)[2][-1]                              # normal = direction of least spread
a_, b_ = n; c_ = -n @ c
print(f"TLS line: {a_:.4f} x + {b_:.4f} y + {c_:.4f} = 0,  perpendicular distances:",
      np.abs(P @ n + c_))

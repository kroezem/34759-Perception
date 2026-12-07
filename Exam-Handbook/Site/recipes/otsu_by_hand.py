# RECIPE: Otsu's threshold by hand from a histogram: minimise the within-class (intra-class) variance
# Use when: "which threshold does Otsu choose", "intra-class variance", "between-class variance".
import numpy as np

# ============ INPUT ===================================================================
values = np.array([1, 2, 3, 4, 5, 6, 7, 8])            # grey levels (bins)
counts = np.array([2, 5, 6, 2, 0, 3, 7, 5])            # how many pixels have each level
# Rule used here: class 0 = values <= t, class 1 = values > t
# =====================================================================================

p = counts / counts.sum()
best = None
print(" t  | w0     w1     mu0    mu1    var0   var1   within  between")
for t in values[:-1]:
    c0, c1 = values <= t, values > t
    w0, w1 = p[c0].sum(), p[c1].sum()                   # class weights (fractions of pixels)
    if w0 == 0 or w1 == 0: continue
    mu0 = (p[c0] * values[c0]).sum() / w0               # class means
    mu1 = (p[c1] * values[c1]).sum() / w1
    v0 = (p[c0] * (values[c0] - mu0) ** 2).sum() / w0   # class variances
    v1 = (p[c1] * (values[c1] - mu1) ** 2).sum() / w1
    within = w0 * v0 + w1 * v1                          # Otsu MINIMISES this (weighted sum of variances)
    between = w0 * w1 * (mu0 - mu1) ** 2                # ... which is the same as MAXIMISING this
    print(f" {t}  | {w0:.3f}  {w1:.3f}  {mu0:.3f}  {mu1:.3f}  {v0:.3f}  {v1:.3f}  {within:.4f}  {between:.4f}")
    if best is None or within < best[1]: best = (t, within)
print("Otsu threshold t =", best[0], " (pixels <= t are class 0)")

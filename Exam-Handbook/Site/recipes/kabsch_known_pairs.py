# RECIPE: rigid transform (R, t) from point pairs you ALREADY KNOW match  (Kabsch / Procrustes)
# Use when: the question gives matched rows (row i of A belongs with row i of B) and says nothing about outliers.
# If some pairs may be wrong -> use ransac_kabsch_pairs.py instead.
import numpy as np
np.set_printoptions(suppress=True, precision=4)   # print 0.0001 instead of 1.000e-04

# ============ INPUT: replace with the exam's data ====================================
# A = source points, B = destination points, one point per ROW, same row = same physical point.
# Shape (N, 3). For 2D problems use shape (N, 2): the code works unchanged.
rng = np.random.default_rng(0)
A = rng.uniform(-1, 1, (10, 3))                                   # demo data
true_R, _ = np.linalg.qr(rng.normal(size=(3, 3)))
true_R *= np.sign(np.linalg.det(true_R))                          # make it a proper rotation
B = A @ true_R.T + np.array([0.5, -0.2, 1.0])                     # B = R A + t  (row form: A @ R.T + t)
# A = np.loadtxt("pairs.csv", delimiter=",")[:, :3]               # e.g. CSV columns x y z x' y' z'
# B = np.loadtxt("pairs.csv", delimiter=",")[:, 3:6]
# =====================================================================================


def kabsch(A, B):
    """Return R, t minimising sum ||R a_i + t - b_i||^2.  A, B: (N, d) arrays of matched rows."""
    cA = A.mean(axis=0)                     # centroid of the source points, shape (d,)
    cB = B.mean(axis=0)                     # centroid of the destination points
    H = (A - cA).T @ (B - cB)               # d x d cross-covariance  H = sum a'_i b'_i^T
    U, S, Vt = np.linalg.svd(H)             # H = U diag(S) Vt
    D = np.eye(A.shape[1])
    D[-1, -1] = np.sign(np.linalg.det(Vt.T @ U.T))   # -1 if the best fit would be a mirror image
    R = Vt.T @ D @ U.T                      # proper rotation, det(R) = +1
    t = cB - R @ cA                         # translation that moves centroid A onto centroid B
    return R, t


R, t = kabsch(A, B)
residuals = np.linalg.norm(A @ R.T + t - B, axis=1)   # distance between moved source point and its partner

print("R =\n", np.round(R, 4))
print("t =", np.round(t, 4))
print("det(R) =", round(float(np.linalg.det(R)), 6), "(must be +1)")
print("RMSE over all pairs =", float(np.sqrt((residuals ** 2).mean())))
print("rotation angle (deg) =", float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
# HOW TO READ: B ≈ A @ R.T + t  (row form)  ⇔  b = R a + t  (column form).
# Want the opposite direction (destination -> source)? R_inv = R.T, t_inv = -R.T @ t.

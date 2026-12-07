# RECIPE: PCA on 3D points. Surface normal of a neighbourhood (smallest eigenvector, flipped towards the sensor),
#         eigenvalue shape features (linear / planar / scattered), and an oriented bounding box in bird's-eye view
# Use when: "normal of these points", "is this neighbourhood flat / a pole / vegetation", "lambda3 ~ 0 means",
#           "heading, length and width of this obstacle", "orient the normal towards the sensor".
import numpy as np
np.set_printoptions(suppress=True, precision=4)

# ============ INPUT ===================================================================
nbrs = np.array([[0, 0, 1.00], [1, 0, 1.02], [0, 1, 0.98], [1, 1, 1.01], [0.5, 0.5, 1.00]])   # a point + its k neighbours
sensor = np.array([0.0, 0.0, 5.0])                       # sensor (camera / LiDAR) position
car_xy = np.array([[0, 0], [4, 2], [3.6, 2.8], [-0.4, 0.8], [2, 1], [1.8, 1.9]])   # one obstacle, (x, y) from above
# =====================================================================================

def pca3(P):
    c = P.mean(axis=0)
    C = np.cov(P - c, rowvar=False)
    vals, vecs = np.linalg.eigh(C)                       # ascending
    return c, vals[::-1], vecs[:, ::-1]                  # lambda1 >= lambda2 >= lambda3, columns e1 e2 e3

c, lam, E = pca3(nbrs)
n = E[:, 2]                                              # e3 = direction of LEAST variance = surface normal
if np.dot(sensor - c, n) < 0:                            # sign is ambiguous: flip it to point towards the sensor
    n = -n
print("eigenvalues l1 >= l2 >= l3:", lam)
print("normal (e3, flipped to the sensor):", n, "  e1, e2 span the plane")
print(f"l3 / (l1 + l2 + l3) = {lam[2] / lam.sum():.5f}  (surface variation / curvature, ~0 = locally flat)")

# ---- shape features from the eigenvalues (slide 20, Demantke et al. use sigma_i = sqrt(lambda_i)) --
for name, P in [("pole", np.c_[np.zeros(20), np.zeros(20), np.linspace(0, 3, 20)] + np.random.default_rng(0).normal(0, 0.01, (20, 3))),
                ("road", np.c_[np.random.default_rng(1).uniform(0, 3, (40, 2)), np.random.default_rng(2).normal(0, 0.01, 40)]),
                ("bush", np.random.default_rng(3).normal(0, 1, (60, 3)))]:
    _, l, _ = pca3(P)
    s = np.sqrt(l)
    a1, a2, a3 = (s[0] - s[1]) / s[0], (s[1] - s[2]) / s[0], s[2] / s[0]   # linearity, planarity, scattering (sum = 1)
    print(f"{name}: normalised eigenvalues {l / l.max()}, linearity {a1:.2f} planarity {a2:.2f} scattering {a3:.2f}"
          f" -> {['LINEAR', 'PLANAR', 'SCATTERED'][int(np.argmax([a1, a2, a3]))]}")

# ---- oriented bounding box in bird's-eye view: PCA of (x, y) --------------------------------
cxy = car_xy.mean(axis=0)
vals, vecs = np.linalg.eigh(np.cov(car_xy - cxy, rowvar=False))
e1, e2 = vecs[:, 1], vecs[:, 0]                          # e1 = largest variance = heading
p1, p2 = (car_xy - cxy) @ e1, (car_xy - cxy) @ e2       # coordinates along the box axes
print(f"heading e1 = {e1}, angle {np.degrees(np.arctan2(e1[1], e1[0])) % 180:.1f} deg;"
      f" length = {p1.max() - p1.min():.3f}, width = {p2.max() - p2.min():.3f}")
print("axis-aligned box would be", np.ptp(car_xy[:, 0]), "x", np.ptp(car_xy[:, 1]), "(looser)")

# Open3D equivalents: pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))
#                     pcd.orient_normals_towards_camera_location(sensor);  pcd.get_oriented_bounding_box()

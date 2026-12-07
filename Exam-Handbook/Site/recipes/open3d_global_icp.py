# RECIPE: full Open3D registration exactly like the Week 5 exercise:
#   voxel downsample -> normals -> FPFH -> RANSAC global alignment -> ICP refinement -> fitness / RMSE
# Use when: you get two point-cloud FILES (.ply / .pcd) and NO pairs. Do NOT use it when the question gives
# you matched pairs in a CSV (that is ransac_kabsch_pairs.py).
import copy
import numpy as np
np.set_printoptions(suppress=True, precision=4)   # print 0.0001 instead of 1.000e-04
import open3d as o3d

reg = o3d.pipelines.registration

# ============ INPUT: replace with the exam's data ====================================
# source = o3d.io.read_point_cloud("r1.pcd")
# target = o3d.io.read_point_cloud("r2.pcd")
pts = np.random.default_rng(3).uniform(-1, 1, (3000, 3)) * [1, 0.6, 0.3]
pts = pts[np.abs(pts[:, 0] * pts[:, 1]) < 0.2]                     # demo shape with some structure
target = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
c, s = np.cos(0.5), np.sin(0.5)
T_demo = np.array([[c, -s, 0, 0.3], [s, c, 0, -0.1], [0, 0, 1, 0.05], [0, 0, 0, 1]])
source = copy.deepcopy(target).transform(np.linalg.inv(T_demo))     # copy first: transform() changes in place
VOXEL = 0.05            # voxel side length, in the cloud's units (metres in the course data)
# =====================================================================================

o3d.utility.random.seed(0)          # RANSAC is random; seeding makes reruns identical


def preprocess(pcd, voxel):
    down = pcd.voxel_down_sample(voxel)                                         # one point per voxel
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2 * voxel, max_nn=30))
    fpfh = reg.compute_fpfh_feature(down, o3d.geometry.KDTreeSearchParamHybrid(radius=5 * voxel, max_nn=100))
    return down, fpfh                                                           # fpfh.data is 33 x N


src_down, src_fpfh = preprocess(source, VOXEL)
tgt_down, tgt_fpfh = preprocess(target, VOXEL)
thr = 1.5 * VOXEL                                                               # inlier distance for RANSAC

glob = reg.registration_ransac_based_on_feature_matching(
    src_down, tgt_down, src_fpfh, tgt_fpfh,
    True,                                    # mutual_filter: keep a match only if it is best in BOTH directions
    thr,                                     # max_correspondence_distance
    reg.TransformationEstimationPointToPoint(False),   # Kabsch; False = no scaling
    3,                                       # ransac_n: pairs per random sample
    [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(thr)],
    reg.RANSACConvergenceCriteria(100000, 0.999))       # max iterations, confidence
print("GLOBAL (RANSAC):", glob)          # prints fitness, inlier_rmse, correspondence_set size

icp = reg.registration_icp(
    src_down, tgt_down, 0.4 * VOXEL,         # tighter threshold for the precise step
    glob.transformation,                     # START FROM THE RANSAC RESULT, not identity
    reg.TransformationEstimationPointToPlane())   # needs target normals (estimated above)
print("LOCAL (ICP):", icp)
print("transformation (source -> target):\n", np.round(icp.transformation, 4))
print("fitness =", round(icp.fitness, 4), " inlier_rmse =", round(icp.inlier_rmse, 5),
      " #correspondences =", len(icp.correspondence_set))

# Score ANY given 4x4 transform at a given threshold (e.g. to compare answer options):
ev = reg.evaluate_registration(source, target, 0.02, icp.transformation)
print("evaluate_registration on full clouds: fitness", round(ev.fitness, 4), "rmse", round(ev.inlier_rmse, 5))
# HOW TO READ: fitness = |correspondence_set| / #source points. inlier_rmse = RMS distance of those pairs only.

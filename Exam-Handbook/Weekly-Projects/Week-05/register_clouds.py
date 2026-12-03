"""Optional Open3D workflow for two local point-cloud files."""
import argparse
from pathlib import Path
import numpy as np


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path);p.add_argument("target",type=Path)
    p.add_argument("--voxel",type=float,default=.05);p.add_argument("--out",type=Path,default=Path("source_to_target.txt"))
    a=p.parse_args()
    # Open3D is optional for the main handbook; import it only for this point-cloud workflow so
    # --help works without it.
    try: import open3d as o3d
    except ImportError: p.exit(2,"Install Open3D in this interpreter before going offline.\n")
    if a.voxel<=0:p.error("Voxel must be positive.")
    reg=o3d.pipelines.registration
    # Downsampling reduces correspondence work and equalizes density. Keep source/target order
    # because it determines which way the saved transform maps.
    pcd=[o3d.io.read_point_cloud(str(path)).voxel_down_sample(a.voxel) for path in (a.source,a.target)]
    if any(len(x.points)<10 for x in pcd):p.error("Not enough downsampled points.")
    # Estimate local normals below the broader FPFH feature radius. Both radii are tied to the
    # voxel size and thus are in the input length units.
    for x in pcd:
        x.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=2*a.voxel,max_nn=30))
    f=[reg.compute_fpfh_feature(x,o3d.geometry.KDTreeSearchParamHybrid(radius=5*a.voxel,max_nn=100)) for x in pcd]
    # Global RANSAC needs no pose seed. Mutual feature matches and edge-length/distance checks
    # discard implausible triples before local refinement.
    global_fit=reg.registration_ransac_based_on_feature_matching(
        *pcd,*f,True,1.5*a.voxel,reg.TransformationEstimationPointToPoint(False),3,
        [reg.CorrespondenceCheckerBasedOnEdgeLength(.9),reg.CorrespondenceCheckerBasedOnDistance(1.5*a.voxel)],
        reg.RANSACConvergenceCriteria(100000,.999))
    if not global_fit.fitness: p.error("No RANSAC consensus.")
    # Seed point-to-plane ICP with the global transform and use a stricter distance threshold.
    # This step refines an already overlapping alignment rather than bootstrapping it.
    local=reg.registration_icp(*pcd,.7*a.voxel,global_fit.transformation,reg.TransformationEstimationPointToPlane())
    print(f"Global fitness {global_fit.fitness:.3f}; local fitness {local.fitness:.3f}, local RMSE {local.inlier_rmse:.5f}.")
    if not local.fitness: p.error("ICP retained no correspondence; inspect overlap / threshold.")
    # Save a source-to-target homogeneous matrix. Fitness reports overlap under the configured
    # gate; RMSE measures residuals only for accepted pairs.
    np.savetxt(a.out,local.transformation,fmt="%.9g")

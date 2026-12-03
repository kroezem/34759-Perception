# Week 9 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

If you have 3D landmarks with 2D observations, use PnP with RANSAC and inspect reprojection error. If you have only 2D pairs, estimate E from calibrated images, recover a rotation and translation direction, then triangulate and check depth. Accumulate pose with explicit frame names; illustrate the effect of one reversed multiplication. Use a simple weighted graph with a later loop constraint to see how drift is shared across earlier poses.

From `Handbook/`, run `python examples/14_visual_odometry.py` and `python examples/15_pose_graph_slam.py`.

[VO and SLAM notes](../../Handbook/topics/10-visual-odometry-slam.md)

**Run on KITTI:** [kitti_vo.py](kitti_vo.py) expects a sequence directory with `calib.txt`, `image_0/` and `image_1/`. It generates a CSV trajectory from dense stereo depth at tracked LK points and PnP RANSAC. This is the pairwise baseline; the multiple-frame challenge requires an explicit persistent landmark table. The VO math is tested on synthetic correspondences, not on the original KITTI sequence.

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

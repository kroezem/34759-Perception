# Week 5 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

Downsample equally, estimate normals and FPFH, match features, use RANSAC to initialize a rigid pose, then refine ICP. For multiple scans label each transform by its destination and source, transform each cloud once into the chosen reference, and check overlap. Compare point-to-point vs point-to-plane at equal thresholds. For a suspicious orientation, inspect transform order and overlap before tuning iteration count.

Use `python examples/11_registration.py` from `Handbook/` to check the algorithm without real data. For PLY/PCD inputs, the optional Open3D script in this folder follows the Monday exercise pipeline. Install Open3D before disconnecting if you need that path; the pure Python core tests do not require it.

[Registration notes](../../Handbook/topics/06-point-cloud-registration.md) · [Tested numeric core](../../Handbook/examples/11_registration.py)

**Run on the actual inputs:** `python register_clouds.py r2.pcd r1.pcd --out r2_to_r1.txt`. The output maps the first file into the second. Repeat for the car pair, then refine only if the global pose is plausible. This Open3D wrapper is optional and its CLI was checked, but the original scans and Open3D runtime were not used for a full local registration test.

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

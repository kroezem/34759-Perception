# Week 4 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

Detect interior checkerboard corners in *matched* left/right views. Use 0.0336 if working in meters; set the actual inner-corner dimensions for the dataset. Calibrate each camera, estimate stereo extrinsics, rectify to a common scanline geometry, and verify row alignment on projected board corners. One undistort-and-rectify map per camera avoids applying distortion correction twice. Save the rectified inputs unchanged before running the [Week 3 manual matcher](../Week-03/solution.md).

In this folder: `python stereo_calibrate.py "/path/to/left_views" "/path/to/right_views" --pattern COLS ROWS` (replace COLS ROWS with numbers). It pairs sorted files by index; verify that correspondence before running. The no-file synthetic round trip in the handbook verifies projection, baseline and epipolar constraints.

[Calibration notes](../../Handbook/topics/05-calibration-epipolar.md) · [Synthetic verification](../../Handbook/examples/10_calibration.py)

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

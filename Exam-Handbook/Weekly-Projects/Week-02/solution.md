# Week 2 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

Read adjacent gray frames with VideoCapture. For sparse flow, detect Shi–Tomasi points, track with pyramidal LK, discard failed tracks, and threshold displacement. Refresh corners when coverage falls off. For dense flow, compute Farneback and make an HSV display or threshold the magnitude. Compare results on slow vs fast motion and at object boundaries. The threshold is px/frame, so don't blindly reuse it across downsampling or fps changes. If camera movement is present, subtract background motion or verify restricted masks before interpreting blobs as moving robots.

Run `python motion_video.py "/path/to/Robots.mp4" --method lk` from this folder. Repeat with `--method dense`. The output is a local video, not a live GUI, so headless OpenCV works.

[Optical flow notes](../../Handbook/topics/02-features-and-motion.md#optical-flow) · [Two-frame baseline](../../Handbook/examples/03_features_flow.py)

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

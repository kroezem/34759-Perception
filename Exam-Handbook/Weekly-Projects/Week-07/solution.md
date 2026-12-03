# Week 7 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

State ordering is `[px,py,vx,vy,ax,ay]`. Predict every frame using constant acceleration, then correct only after a detection or association gate accepts a measurement. Set dt from fps for physically interpretable velocity/acceleration or one frame-unit if the assignment calls for dt=1. Use NumPy for F, H, Q, R and the update; compare the first frame after reacquisition. Keep units consistent with your detection coordinates (px, px/s, px/s²).

Run `python ball_video.py "/path/to/rolling_ball.mp4"`. It uses Hough detection and logs the full state; tune radius/edge parameters to the supplied video. It's a worked adaptation, not a guarantee of tuning on the original video. The handbook verifies predictable movement and skipped measurements on synthetic data.

[Kalman notes](../../Handbook/topics/08-state-estimation.md) · [Tested filter](../../Handbook/examples/13_state_estimation.py)

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

# Week 3 · Manual stereo block matching

[All weeks](../README.md) · [Solution guide](solution.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

**Source status:** Verified: Day 6 DTU Learn card and supplied weekly-project images.

## Brief

Start with a same-size SAD function and compare the two nose patches. Rank three candidate patches and slide the 7-row nose template across its right-image span. Then use 7×7 patches to compute a disparity map for the Tsukuba pair. The project forbids OpenCV or other prebuilt template/block matchers.

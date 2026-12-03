# Week 3 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

Rectified inputs only: at a left patch centered at (x,y), test right patches at (x-d,y). Use SAD or SSD with signed/float inputs to avoid uint8 wraparound; select the minimum and reject ambiguous or invalid matches. Exclude a shared search border. Compare small vs large blocks and decide whether zero/invalid disparity should be masked. Depth needs focal length in pixels and a physical baseline, not just the image pair. Report a disparity map if calibration is unavailable.

From `Handbook/`, `python examples/09_manual_stereo.py` checks the NumPy algorithm with known disparity. To try your own pair from this folder: `python manual_pair.py "/path/to/tsukuba_left.png" "/path/to/tsukuba_right.png" --max-disparity 31`. The image reads/writes may use OpenCV; template and block matching are NumPy only.

[Stereo notes](../../Handbook/topics/04-stereo-vision.md) · [NumPy matcher](../../Handbook/examples/09_manual_stereo.py)

**Verified constraint:** do not call any prebuilt matcher. Run [the nose warm-up](nose_warmup.py) on the bundled course images, then [manual dense disparity](manual_pair.py) at its default 7×7 block size.

**Checked against the course assets:** grayscale SAD on the same-size pair is 7657; nose2 is the lowest of the three candidates (119); the provided span's best start is column 132. The manual Tsukuba run with a 7×7 block and disparities 0–31 returned a median of 20 px on its valid pixels. These are check values for this code and these inputs, not fixed properties of a different window/search range.

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

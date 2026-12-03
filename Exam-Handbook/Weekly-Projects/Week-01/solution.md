# Week 1 · Worked solution

[Brief](README.md) · [All weeks](../README.md) · [Instructor exercise solutions](Instructor-Solutions/README.md)

This guide is a worked adaptation for practice. It is not labeled as an instructor solution.

Use HSV and two hue intervals for red. Open the binary red mask to remove specks, then count large foreground components and inspect a labeled overlay. Report why touching apples can undercount and highlights/shadows can split masks. For instance separation use distance-transform seeds and watershed if simple components fail. Recolor only a chosen label. For the leaves, tune a green HSV mask separately rather than taking the complement of red. For the green-screen image, modify only pixels selected by the screen mask and compare edge halos after cleanup.

Run from `Handbook/`: `python examples/01_image_processing.py`. For your actual image: `python examples/06_run_on_your_files.py red-count "/path/to/appletree.jpg" --min-area 100 --mask outputs/tree_mask.png`. Treat 26 as the supplied reference, not a result promised by the simple baseline.

[Image processing notes](../../Handbook/topics/01-image-processing.md) · [Tested code](../../Handbook/examples/01_image_processing.py)

**Instructor code (searchable):** [Instructor-Solutions/code/](Instructor-Solutions/code/). These are plain `.py` copies of the exercise notebooks; the theory is in the [Handbook topics](../../Handbook/README.md#by-lecture-week).

# Offline readiness check

[Start](../README.md)

The workspace interpreter is **`../.venv/bin/python`** (Python 3.12). It contains NumPy, SciPy, scikit-learn, OpenCV (`opencv-python-headless`), **Open3D** (for `.ply`/`.pcd` files and the Week 5 registration API), matplotlib, pandas and ipykernel (so the instructor notebooks can run in VS Code). Package list: [`../../requirements.txt`](../../requirements.txt).

## Before disconnecting

1. Use **File → Open Folder** on `Exam-Handbook/` in VS Code. Select the interpreter `.venv/bin/python` (Cmd+Shift+P → "Python: Select Interpreter"). For notebooks, pick the same `.venv` as the kernel.
2. Open the integrated terminal and confirm with `python -c "import sys; print(sys.executable)"`. If it is not the `.venv` interpreter, call `.venv/bin/python` explicitly.
3. Turn off networking and run `.venv/bin/python Handbook/tools/check_examples.py`. It runs every example, executes every snippet in the [code cookbook](cookbook.md) against synthetic files, and checks every link and anchor. It must end with `All example checks passed.`
4. Open one output PNG in `Handbook/outputs/` and one topic page in Markdown preview (`Cmd+Shift+V`).
5. Check the latest exam instructions. This handbook can be used as preparation regardless; use it in the room only if it meets the permitted local-aid rules.

## Known limits

- **OpenCV is headless**: `cv2.imshow` does not open windows. Display with matplotlib (`plt.imshow(...)`, `plt.show()`) or save with `cv2.imwrite`. Do not install `opencv-python` alongside the headless build.
- **Open3D windows** (`draw_geometries`) need a display. Numbers (fitness, RMSE, transforms) work everywhere.
- **`scipy.ndimage.filters.convolve1d`** (Week 7 notebook) still works but is deprecated; `scipy.ndimage.convolve1d` is the same function.
- **Instructor notebooks** reference their original exercise datasets, which are not all in this folder; the searchable `.py` copies are for reading and copying code.

No Markdown extension, external links, remote fonts, cloud-mounted files, or model weights are needed.

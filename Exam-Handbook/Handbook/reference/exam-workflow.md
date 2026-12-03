# Numerical questions: from exam ZIP to an answer

[Start](../README.md) · [Offline readiness](offline-setup.md)

The October 25 course announcement says the December 8 exam mixes theory questions with numerical questions based on a supplied dataset ZIP. It is two hours, roughly 15+ individually weighted questions, one best answer each, with no deduction for incorrect responses. You can revisit questions before submitting. Local aids are allowed, but internet access and outside help are not allowed in the exam. Use this folder offline and follow the latest invigilator directions.

## Get data into a command

1. Download the exam dataset via the test interface and extract it. Keep the exam files separate from the reference folder so you don't confuse practice and test data.
2. Open the appropriate topic in VS Code. Find the closest example by searching for the method or function. Copy the example if you need to edit it; keep the original as a known test case.
3. Use absolute paths in quotes, or paths relative to the integrated terminal's working directory. Check which image is left/right, file shapes and dtypes, and units before calculating.
4. Confirm the result on a known reference case when practical. Compare the **quantity asked for**, rather than a nearby metric that happens to be printed.

Try the official practice set first: [sample questions and commands](../practice/official-sample.md). It exercises the same extracted-folder workflow.

Run from the reference folder; substitute actual paths and parameter values:

```sh
python examples/06_run_on_your_files.py template "/path/to/scene.png" "/path/to/patch.png" --metric sqdiff
python examples/06_run_on_your_files.py red-count "/path/to/image.png" --min-area 100
python examples/06_run_on_your_files.py stereo "/path/to/left.png" "/path/to/right.png" --roi 80 20 100 50 --focal 720 --baseline .12
python examples/06_run_on_your_files.py match "/path/to/object.png" "/path/to/scene.png" --method sift
python examples/06_run_on_your_files.py flow "/path/to/first.png" "/path/to/second.png" --method lk --min-motion 2
```

The example numerical constants are illustrative. Read them from the question or calibration file, and report depth in the units of the baseline.

**Offline API help:** Use `python -m pydoc cv2.matchTemplate` or `python -c "import cv2; help(cv2.StereoBM_create)"` in the same interpreter as the examples. Copy or save anything you need from the web before the exam.

**Time strategy:** Start with high-confidence questions. Mark ones that need code, grouping related calculations where useful. Check weights before spending a long time on one question. Leave time to revisit uncertain answers and select your best guess where there's no penalty.

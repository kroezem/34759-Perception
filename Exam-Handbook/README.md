# DTU 34759 · Offline exam workspace

Open **this folder** in VS Code and select the interpreter **`.venv/bin/python`** (Cmd+Shift+P → "Python: Select Interpreter"). It already contains everything: NumPy, SciPy, scikit-learn, OpenCV (headless), Open3D, matplotlib, pandas and ipykernel (for running notebooks).

**Fast path during the exam:**

- [Formula sheet](Handbook/reference/formulas.md): every equation, constant, DoF and the slide worked numbers.
- [Glossary A–Z](Handbook/reference/glossary.md): every term in one line, linked to its explanation.
- [Code cookbook](Handbook/reference/cookbook.md): tested copy-paste snippets for each data-question type.
- [Slide quiz bank](Handbook/practice/slide-quizzes.md): the lecturers' own check-your-understanding questions with answers.
- [Quick lookup](Handbook/reference/quick-lookup.md): by API or symptom.
- Calculators: `cd Handbook && ../.venv/bin/python examples/18_calculators.py --help`
- Point-cloud files: `cd Handbook && ../.venv/bin/python examples/17_point_clouds.py --help`

**Sections:**

- **[Handbook](Handbook/README.md)**: start with the problem you need to solve. Browse by topic, lecture week, API, or sample-exam question. Includes runnable Python examples, a dataset workflow, and a dependency preflight.
- **[Weekly Projects](Weekly-Projects/README.md)**: start with a particular week's assignment. Each folder separates the brief from a worked approach and holds the instructor exercise notebooks plus searchable `.py` copies (`Instructor-Solutions/code/`).

No extension is needed to read Markdown or search across both sections (`Cmd+Shift+F`).

## Check that everything works (do this before the exam)

```sh
.venv/bin/python Handbook/tools/check_examples.py
```

This runs every example, every cookbook snippet, and a check of all links and anchors. It should end with `All example checks passed.`

[Check the offline workflow](Handbook/reference/offline-setup.md) and try the [official sample](Handbook/practice/official-sample.md) before the exam. Course data included here is for your own course preparation.

## Rebuilding the environment (only if `.venv` is missing or broken)

With uv on a Mac, run from this folder **while connected**:

```sh
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python Handbook/tools/check_examples.py
```

You can run that interpreter offline; no dependency sync is needed during the exam.

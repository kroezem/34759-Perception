You are writing a realistic practice exam (Mock Exam 02) for the DTU course **34759 Perception for Autonomous Systems**. The real exam is on 8 December 2026. A student will sit this mock under exam conditions to measure how ready they are, and to test whether their offline notes are complete.

## Hard rule: do not look at the student's notes

**Do not open, list, search or read anything under `Exam-Handbook/`.** That folder holds the student's notes, and this mock exists to test whether those notes are complete. If you saw them, you would write questions the notes happen to answer, and the test would be worthless.

- This includes indirect access:
  - `grep`, `find`, `ls -R` or globbing from the project root (always exclude `Exam-Handbook/`, or use explicit paths to the allowed folders);
  - `git log`, `git show` or `git diff` (the history contains the notes);
  - the macOS Trash (it contains an old mock).
- If a tool result accidentally shows you content from `Exam-Handbook/`, do not use it, and say so in your final message.
- Run Python with the project-root interpreter, not one inside `Exam-Handbook/`:
  `/Users/makro/Projects/DTU/Perception/.venv/bin/python`. It has numpy, opencv-python, scikit-learn, scipy and open3d.

## Sources you may use (all paths relative to `/Users/makro/Projects/DTU/Perception/`)

1. **`Lecture Slides/`** is the main source. The exam follows the slides. It has 12 decks, Week 01 to Week 10 (Week 01 and Week 04 have two decks each), plus `Companion Material/`.
   - `Lecture Slides/Optional - Cherry on Top/` is optional research material. Use it for at most one question, or none.
2. **`Exam-Reference/`**, used for **format and style only**:
   - `exam_announce.txt`: the official format of the 2026 exam. **Read it first, and trust it over anything in this prompt.**
   - the 2020 and 2021 papers (`exam_2020.ipynb`, `exam_2020_anna.pdf`, `Exam2021 med noter.pdf`), `34759 - Sample Exam Questions(1).pdf` and `Sample Exam Material(1).zip`: study how the questions are phrased, how long they are, how the Correct/Wrong grids look, and how the Python questions supply data.
   - **Do not copy or lightly reword past-paper questions.** The student practises with those papers separately. New questions in the same style are what we want.

## Format to match

Confirm each point against `exam_announce.txt`. My understanding:
- **Length:** 2 hours, **38 questions**.
- **Weights:** 2–6% each, summing to exactly **100%**.
- **Answering:** one best answer per question; wrong answers score 0, with no negative marking.
- **Correct/Wrong grids:** many questions are a set of statements, each marked Correct or Wrong. Follow the past papers for how these are numbered and weighted.
- **Python questions:** the question contains a **self-contained code block that generates the data**. The student copies it into their editor and continues from there. There are no separate data files.
  - Use only **numpy, opencv-python and scikit-learn**, the only libraries the announcement promises.
  - Use a fixed seed (`np.random.default_rng(seed)`).
- **Pace:** about 3 minutes per question.

## Mix and difficulty

The previous mock had 18 heavy computational questions out of 38. That was judged **unrepresentative**: the real exam is mostly short recall of slide facts. Aim for roughly:
- **~60% short slide-fact or concept recall**: single questions and Correct/Wrong grids. Examples of the level: what a given algorithm needs as input, which statement about a method is true, what a parameter does.
- **~20% understanding / reasoning**: what happens if X changes, why method A rather than B, interpreting a figure described in words.
- **~20% numerical**:
  - small by-hand calculations, or Python with one or a few library calls;
  - each one solvable in about 3–5 minutes;
  - no more than 3 heavy multi-step pipelines in the whole exam.

## Coverage

- **Spread:** cover **all 10 weeks**, roughly in proportion to how much slide material each week has. No single week gets more than about 6 questions.
- **Learned-methods slides:** many decks end with recent learned-methods slides (learned features and matching, learned calibration, learned stereo / monocular depth, KalmanNet, deep detectors, modern SLAM). Include them in proportion; don't skip them.
- **Course-introduction deck:** include at most 1 question on it.
- **Balance:** mix theory and computation within each week rather than making whole weeks purely one kind.
- **Before writing any questions, make a blueprint table:** question number, week, deck and slide numbers it is based on, type (recall / grid / reasoning / numerical / Python), weight. Check that the weights sum to 100.

## Question quality

- **Unambiguous:** every question must be answerable from the slides alone, with exactly one defensible best answer.
- **State every convention the answer depends on:**
  - pixel (x, y) vs array [row, col];
  - 0- or 1-based indices;
  - which image is left or right;
  - which form of the epipolar constraint you mean (slides vs OpenCV order);
  - degrees or radians;
  - whether a neighbour count includes the point itself;
  - variance or standard deviation;
  - N or N−1 in a covariance.
- **Plausible distractors:** build wrong options from real confusions:
  - sign and transpose mistakes;
  - variance vs standard deviation;
  - essential vs fundamental matrix;
  - core vs border point;
  - off-by-one errors;
  - BGR vs RGB;
  - degrees of freedom vs number of equations.
  - Never use "all/none of the above".
- **Numeric options:** make them differ by clearly more than rounding. Say how many decimals to round to.
- **Stable answers:** answers must not depend on library randomness or version. Fix seeds (`random_state`, `cv2.setRNGSeed`), or design the data so any correct method gives the same answer.
- **No trivia from outside the slides:** no lecturer names, no dates, no paper authors.
- **Verify everything by running it.** Every numerical and Python answer must be checked by actually running code with the interpreter above. Keep those scripts.
- **Final self-review pass:** answer every question cold, using only the slides, as the student would. Fix anything ambiguous, any question with two defensible answers, and any that takes more than about 6 minutes.

## Deliverables

Create `Mock-Exam-02/` in the project root:

- **`START-HERE.md`**: the rules:
  - 2 hours, set a timer;
  - offline;
  - allowed aids: their own notes, Python;
  - how to fill in the answer sheet;
  - how to mark it afterwards.
- **`EXAM.md`**: all 38 questions, numbered, each with its weight in %.
  - Options are lettered A–E.
  - Correct/Wrong grids list each statement with a sub-number.
  - Code blocks are copy-paste runnable.
- **`ANSWER-SHEET.csv`**: columns `question,sub,answer`, one row per answerable item, with the answer column empty.
- **`SPOILERS-OPEN-AFTER.zip`**: answers go only in here. It contains:
  - `ANSWER-KEY.csv`;
  - `SOLUTIONS.md`: for each question, the correct answer, a short explanation, why each wrong option is wrong, and the source (deck + slide numbers);
  - the blueprint/coverage table;
  - `verify/` with the scripts that compute every numerical answer;
  - `mark.py`: reads the filled-in `ANSWER-SHEET.csv` and the key, then prints the score out of 100, a per-week breakdown, and the list of missed questions with their slide references.

**Do not put any answer, hint or solution outside the zip.** Do not reveal any answers in your final message.

## Final message

Report:
- the files you created;
- the number of questions and the total weight (must be 100);
- the number of questions per week;
- the number of Python/numerical questions;
- confirmation that you did not access `Exam-Handbook/`.

Do not mention any answers.

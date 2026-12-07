You are writing a practice exam, **Mock Exam 03**, for the DTU course **34759 Perception for Autonomous Systems**. The real exam is on 8 December 2026, three days from now. This is the student's last full rehearsal, so it must be **as realistic as possible**: the same format, difficulty, style and time pressure as the real exam. It must not be easier, and it must not be harder for the sake of being harder.

## Why this mock exists, and what went wrong with Mock 02

Mock 02 is in `Mock-Exam-02/`. A prepared student finished it in **1 h 41 min out of 2 h** and scored 86/100. It was judged **slightly too easy**, for these reasons:

1. **Too many throwaway distractors.** Many questions had one or two options no student would pick, so the question became a 50/50 or a 33/33/33. An example of the pattern (don't reuse it): "They become negative" and "The learned network knows metric scale" as options to a stereo-baseline question.
2. **Too much keyword-matchable recall.** Many questions could be answered by searching notes for the question's main noun and reading the first sentence found. Real questions more often need you to understand the idea and apply it to a situation.
3. **Always five options (A–E).** The official examples use **3 or 4 options**, sometimes 5. Five options with weak fillers is easier than three strong ones, not harder.
4. **Time.** 19 minutes to spare means the load was too light. A well-prepared student should need **most of the 2 hours**.
5. **A broken HTML copy.** The code block in Question 5 of `EXAM.html` did not copy-paste correctly. **Do not make an HTML version.** Markdown only.

## Hard rule: do not look at the student's notes

**Do not open, list, search or read anything under `Exam-Handbook/`.** That folder holds the student's notes. This mock tests whether those notes are complete, so if you see them, the test is worthless.

- This includes indirect access:
  - `grep`, `find`, `ls -R` or globbing from the project root (always exclude `Exam-Handbook/`, or use explicit paths to allowed folders);
  - `git log`, `git show`, `git diff` (the history contains the notes);
  - the macOS Trash;
  - `MOCK-02-PROMPT.md` and this file are fine to read; nothing else at the project root except the folders listed below.
- **Do not open `Mock-Exam-02/SPOILERS-OPEN-AFTER.zip`, `Mock-Exam-02/ANSWER-SHEET.csv` or `Mock-Exam-02/QUESTION-COMMENTS.txt`.** They contain the student's answers and weak points, and fitting the mock to those would make it unrepresentative.
- If a tool result accidentally shows you content from any of these, do not use it, and say so in your final message.
- Run Python with the project-root interpreter: `/Users/makro/Projects/DTU/Perception/.venv/bin/python`. It has numpy, opencv-python, scikit-learn, scipy and open3d.

## Sources you may use (paths relative to `/Users/makro/Projects/DTU/Perception/`)

1. **`Lecture Slides/`** is the main source. The exam follows the slides. It has 12 decks, Week 01 to Week 10 (Weeks 01 and 04 have two decks each), plus `Companion Material/`.
   - `Lecture Slides/Optional - Cherry on Top/` is optional research material: use it for at most one question, or none.
2. **`Exam-Reference/`**, used to calibrate **format, style and difficulty**:
   - `exam_announce.txt`: the official 2026 format with six example questions. **Read it first and trust it over anything in this prompt.** These six examples are the best evidence of what the real questions look like. Study them closely: their length, how many options they have, how the distractors are built (each wrong option is a specific mistake a student could make), and how the Python question combines two results so that skipping a step leads to a listed wrong answer.
   - the 2020 and 2021 papers (`exam_2020.ipynb`, `exam_2020_anna.pdf`, `Exam2021 med noter.pdf`), `34759 - Sample Exam Questions(1).pdf` and `Sample Exam Material(1).zip`.
   - **Do not copy or lightly reword past-paper or announcement questions.** The student practises with those separately.
3. **`Mock-Exam-02/EXAM.md`** (the questions only), so you can **avoid repeating** them. Do not reuse its scenarios, numbers or angles. Where a topic must come up again, ask a different aspect of it.

## Step 1: calibrate before you write

Before writing anything, write a short calibration note (it goes into the spoiler zip). It should contain:

- **Option counts:** for each of the six announcement examples and at least ten past-paper questions, how many options it has.
- **Difficulty:** what kind of thinking each question needs: recall a fact, apply a concept to a new case, or compute.
- **Distractors:** what specific mistake each wrong option represents.
- **Targets:** the target distribution for Mock 03, derived from the above. Match it.

## Format

Confirm each point against `exam_announce.txt`.

- **Length:** 2 hours, **38 questions**. Weights of **2–6%** each, summing to exactly **100%**. Each heading shows its weight, as in the announcement: `Question N · Topic (3% of the test grade)`.
- **Answers:** one best answer per question; a wrong answer scores 0, with no negative marking.
- **Options:** **3 or 4 options** for most questions, as in the announcement. Use 5 only where five genuinely strong options exist. Letter them `A)`, `B)`, ... as the announcement does.
- **Correct/Wrong matrix questions:** like announcement Question 2: a short stem, then a table of statements, each marked Correct or Wrong. Use **3 statements** (occasionally 4). Each statement is one answerable item on the sheet. Mix the number of Correct statements; it must not always be 2 of 3.
- **Python questions:** a short, self-contained code block that **generates noisy data** with a fixed seed (`np.random.RandomState(seed)` or `np.random.default_rng(seed)`), followed by numbered steps naming the library calls. Like announcement Question 6, the answer should **combine two or more results** (e.g. "pixel count after step 1; component count after step 3"). Every distractor should be what you get by a specific mistake:
  - skipping a step;
  - wrong connectivity;
  - wrong colour order (BGR vs RGB);
  - forgetting to convert dtype;
  - not dividing by N−1;
  - counting the background as a component;
  - and similar.

  Use only **numpy, opencv-python and scikit-learn**.
- **Pace:** the student should need roughly **2.5–3.5 minutes per question on average** and be pushed for time at the end.

## Mix and difficulty

Aim for roughly the following, adjusted to your calibration note:

- **~45% concept questions where the answer is not a sentence you can find by searching.** The student must apply the idea:
  - "what happens to X if Y doubles";
  - "which change would fix this failure";
  - "which method suits this situation, and why not the others";
  - "which statement about this scenario is wrong".

  Spread these **"what happens if" / direction-of-effect questions** across every week, not just stereo.
- **~30% slide-fact recall**, mostly in Correct/Wrong matrices. The facts should be specific: inputs and outputs of an algorithm, what a parameter controls, assumptions, failure modes, the role of each step in a pipeline. They should not be definitions anyone could guess.
- **~25% numerical**: by-hand calculations and Python. Include **4–6 Python questions** in the style of announcement Question 6, plus by-hand ones like announcement Questions 1 and 4. At most **3** questions in the whole exam should be heavy multi-step pipelines.

**Distractor rule (most important):**
- Every wrong option must be something a half-prepared student would actually choose. Build each one from a real confusion:
  - sign or direction reversed (larger/smaller, numerator/denominator);
  - variance vs standard deviation;
  - essential vs fundamental matrix;
  - core vs border point;
  - pixel (x, y) vs array [row, col];
  - corners vs (x, y, w, h) box format;
  - 0- vs 1-based indices;
  - degrees of freedom vs number of equations;
  - prediction vs update step;
  - what a learned method takes in vs what it outputs;
  - a step from the right pipeline but the wrong position in it.
- **No joke options and no "all/none of the above."**
- In the solutions, name the mistake each distractor represents. If you cannot name one, replace the option.

**Answer letters:** spread the correct letters roughly evenly. No visible pattern, and the longest option is not usually the right one.

## Coverage

- **Spread:** cover **all 10 weeks**, roughly in proportion to how much slide material each week has. Count slides per deck to set this. No single week gets more than 6 questions.
- **Learned-methods slides:** most decks end with recent learned methods (learned features and matching, learned calibration, learned stereo / monocular depth, KalmanNet and learned filtering, deep detectors and segmentation, modern SLAM). Include them **in proportion**. Ask about what they take in, what they output, what they replace in the classical pipeline, and what classical step they still rely on.
- **Introduction deck:** at most 1 question on the course-introduction deck.
- **Balance:** mix kinds within each week. No week should be all recall or all computation.
- **Blueprint first:** before writing questions, make a blueprint table with these columns:
  - question number;
  - week;
  - deck and slide numbers;
  - type: recall / matrix / concept-applied / numerical by hand / Python;
  - number of options;
  - weight;
  - the specific misconception the distractors target.

  Check that the weights sum to 100.

## Question quality

- **Unambiguous:** every question must be answerable from the slides alone, with exactly one defensible best answer.
- **State every convention the answer depends on:**
  - pixel (x, y) vs array [row, col];
  - box format;
  - 0- or 1-based IDs;
  - which image is left or right;
  - which form of the epipolar constraint (slides vs OpenCV order);
  - degrees or radians;
  - whether a neighbour count includes the point itself;
  - variance or standard deviation;
  - N or N−1;
  - 4- or 8-connectivity;
  - strict `>` or `>=` thresholds.
- **Numeric options:** they must differ by clearly more than rounding. Say how many decimals to round to.
- **Stable answers:** answers must not depend on library randomness or version. Fix seeds (`random_state`, `cv2.setRNGSeed`, `n_init`), or design the data so that any correct method gives the same answer.
- **No outside trivia:** no lecturer names, dates or paper authors.
- **Verify by running:**
  - **Extract every code block from `EXAM.md` automatically and run it exactly as written** with the interpreter above. Then compute every numerical answer with scripts. Keep those scripts.
  - For each Python question, also run each listed mistake (skip the step, wrong connectivity, etc.) and confirm it produces the distractor value. If a mistake leads to a value that is not listed, consider listing it.
- **Final self-review, cold:** answer every question using only the slides, as the student would, and time yourself. For each question, record:
  1. Can it be answered by searching notes for the question's main noun and reading the first hit? If yes for more than about a third of the exam, rewrite some into applied questions.
  2. Is any option one nobody would pick? Replace it.
  3. Is there a second defensible answer? Fix it.
  4. Would it take a prepared student more than 6 minutes? Simplify it.

## Deliverables

Create `Mock-Exam-03/` in the project root:

- **`START-HERE.md`**: the rules:
  - 2 hours, set a timer;
  - offline;
  - allowed aids: own notes and Python;
  - how to fill in the answer sheet;
  - how to mark afterwards.
- **`EXAM.md`**: all 38 questions in the announcement's style.
  - Numbered, each heading showing its weight.
  - Options `A)`, `B)`, ...
  - Matrix statements sub-numbered (e.g. 7.1, 7.2, 7.3).
  - Code blocks copy-paste runnable.
  - **No HTML version.**
- **`ANSWER-SHEET.csv`**: columns `question,sub,answer`, one row per answerable item, with the answer column empty. For a matrix question, the answer is `C` or `W` per statement.
- **`SPOILERS-OPEN-AFTER.zip`**, containing all of the answers and nothing that needs to be seen before the exam:
  - `ANSWER-KEY.csv`;
  - `SOLUTIONS.md`: for each question:
    - the correct answer;
    - a short explanation;
    - for every wrong option, the mistake it represents;
    - the source (deck + slide numbers).
  - `CALIBRATION.md` (from Step 1), the blueprint table, and the cold self-review log with your time per question;
  - `verify/` with all the scripts, including the distractor checks;
  - `mark.py`, which:
    - reads the filled-in `ANSWER-SHEET.csv` and the key;
    - scores a matrix question proportionally to the statements answered correctly;
    - prints the score out of 100, a per-week breakdown, a per-type breakdown (recall / matrix / applied / numerical / Python), and the missed questions with their slide references.

**Do not put any answer, hint or solution outside the zip.** Do not reveal any answers in your final message.

## Final message

Report:
- the files you created;
- the number of questions and the total weight (must be 100);
- questions per week and per type;
- the option-count distribution (how many questions have 3, 4 or 5 options);
- your own cold-solve time;
- confirmation that you did not access `Exam-Handbook/` or the Mock 02 answers, comments or spoilers.

Do not mention any answers.

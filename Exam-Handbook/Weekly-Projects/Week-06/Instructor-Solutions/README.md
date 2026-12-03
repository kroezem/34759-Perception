# Week 6 · Instructor exercise solutions

[Week brief](../README.md) · [Worked project guide](../solution.md) · [All instructor solutions](../../Instructor-Solutions.md)

These are unmodified instructor notebooks for the **exercises**. They are separate from the weekly project and are not an official answer key to that project.

Source: [Exercise week 6 - Solutions](https://learn.inside.dtu.dk/d2l/le/lessons/325532/topics/1287277) and [Exercises week 6](https://learn.inside.dtu.dk/d2l/le/lessons/325532/topics/1257731) from DTU Learn.

## Run offline

The original point clouds are in [TestData/](TestData/), and [laser.csv](laser.csv), [normals.png](normals.png), and [ols.gif](ols.gif) are beside the notebooks. Open the notebook using the Exam-Handbook Python 3.12 kernel. Run the scripts **from this directory** so their original relative paths work. From the `Exam-Handbook/` root:

```sh
cd Weekly-Projects/Week-06/Instructor-Solutions
../../../.venv/bin/python code/Exercise_1.py
```

Exercise 2 opens Open3D windows; close each window to continue. Its runnable [Python copy](code/Exercise_2.py) fixes the instructor's `voxleael_down_sample` typo to `voxel_down_sample`. The original notebook is unchanged; make the same edit in that cell if running it in notebook form. Exercise 3 reads the original lidar CSV.

## Notebooks

- [Exercise 1.ipynb](Exercise%201.ipynb)
- [Exercise 2.ipynb](Exercise%202.ipynb)
- [Exercise 3.ipynb](Exercise%203.ipynb)

## Searchable code copies

Plain `.py` exports of the notebooks above (markdown as comments, outputs dropped), so `Cmd+Shift+F` finds the instructors' exact API calls. These copies include explanatory comments and an Exercise 2 typo fix; regenerating them would overwrite those local edits.

- [Exercise_1.py](code/Exercise_1.py)
- [Exercise_2.py](code/Exercise_2.py)
- [Exercise_3.py](code/Exercise_3.py)

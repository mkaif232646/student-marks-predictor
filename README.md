# Student Marks Predictor

A small machine-learning project that predicts a student's marks from study
hours, previous exam score, and sleep hours — with the linear regression
model implemented **from scratch** using only the Python standard library.
No scikit-learn, no NumPy: the maths is written out in plain Python so I
can explain every step.

> Built as a learning project while studying AIML and machine learning.

## Features

- Multiple linear regression trained with the **normal equation**
  (`(X^T X) w = X^T y`), solved by hand-written Gaussian elimination
- Reproducible train/test split (fixed random seed)
- Evaluation with **MAE** and **R²** on held-out test data
- Command-line interface to train the model or predict marks for a new student
- Unit tests covering the solver, the model, and the metrics

## Tech

- Python 3 (standard library only — `csv`, `random`, `argparse`, `unittest`)
- Sample dataset in `data/student_marks.csv` (40 rows). Note: this is a
  small, made-up dataset created for learning, not real student records,
  so the scores below only show that the implementation works — they are
  not a claim about predicting real exam results.

## How to run

```bash
# Train the model and see MAE / R² on train and test data
python3 main.py train

# Predict marks for a new student
python3 main.py predict --study-hours 6 --previous-score 70 --sleep-hours 7

# Run the tests
python3 -m unittest discover -s tests -v
```

## Example output

```text
$ python3 main.py train
Dataset: 40 students (30 train / 10 test)

Learned weights
  intercept       : 11.51
  study_hours     : +4.04 marks per unit
  previous_score  : +0.33 marks per unit
  sleep_hours     : +1.58 marks per unit

Performance
  Train MAE: 2.19 marks   R²: 0.961
  Test  MAE: 2.43 marks   R²: 0.950

Sample test predictions (actual -> predicted)
  study=1.9h previous=80 sleep=5.3h   50 -> 53.6
  study=3.2h previous=70 sleep=6.7h   61 -> 57.8
  study=2.9h previous=78 sleep=7.1h   62 -> 59.8
  study=5.0h previous=42 sleep=6.4h   52 -> 55.5
  study=1.7h previous=63 sleep=6.6h   48 -> 49.3
```

```text
$ python3 main.py predict --study-hours 6 --previous-score 70 --sleep-hours 7
Input
  Study hours    : 6.0
  Previous score : 70.0
  Sleep hours    : 7.0

Predicted marks: 69.3 / 100
```

## Project structure

```text
student-marks-predictor/
├── main.py                 # CLI: train / predict commands
├── marks_predictor.py      # Linear regression, metrics, data loading
├── data/
│   └── student_marks.csv   # Small sample dataset (40 students)
└── tests/
    └── test_marks_predictor.py
```

## What I learned

- How linear regression actually fits weights, using the normal equation
  instead of a library call
- Solving a linear system with Gaussian elimination (and why pivoting helps)
- Why models are evaluated on a held-out test set, and what MAE and R²
  each tell you
- How to read learned coefficients — e.g. each extra study hour is
  associated with about 4 more marks in this sample data (association,
  not proof of cause and effect)
- Writing unit tests for ML code, including a test where the true
  weights are known in advance

## Future improvements

- Try gradient descent as an alternative way to fit the same model and
  compare the two approaches
- Use a larger, real dataset and add features (attendance, assignments)
- Add feature scaling and check how it affects gradient descent
- Plot actual vs. predicted marks to see where the model struggles
- Save/load trained weights so prediction doesn't retrain every time

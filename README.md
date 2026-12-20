# Expected Hospitalization Time Regression & Uncertainty Estimation

Predicts expected days of hospitalization for diabetic patients and estimates
prediction uncertainty, to help select patients for a clinical drug trial that
requires 5-7 days of inpatient monitoring. Patients are selected based on both
the predicted length of stay and the confidence of that prediction, with an
accompanying bias analysis across demographic groups (race, gender).

## Context

Built around a synthetic, denormalized, line-level-augmented dataset derived
from the [UCI Diabetes 130-US hospitals (1999-2008)](https://archive.ics.uci.edu/ml/datasets/Diabetes+130-US+hospitals+for+years+1999-2008)
readmission dataset. The task:

1. Build a regression model (TensorFlow + TensorFlow Probability) that predicts
   expected hospitalization time **and** a predictive uncertainty range.
2. Convert that into a binary include/exclude decision for trial recruitment,
   ranked by uncertainty.
3. Audit the model for demographic bias using the
   [Aequitas](https://github.com/dssg/aequitas) toolkit.

Starter code, schema references, and dataset originate from Udacity's
[cd0372-Applying-AI-to-EHR-Data](https://github.com/udacity/cd0372-Applying-AI-to-EHR-Data)
course repo (MIT licensed) — see `LICENSE`.

## Project structure

```
student_project.ipynb        # main notebook (EDA, features, model, bias report)
utils.py                     # provided helper functions
student_utils.py             # functions to be implemented
project_tests.py             # provided unit tests (e.g. encounter-level leakage test)
data/final_project_dataset.csv
medication_lookup_tables/    # NDC -> generic drug name lookups
data_schema_references/      # field schema + ID mapping CSVs
testing_data/                # fixtures used by project_tests.py
```

## Setup (local, CPU — no GPU required)

The dataset is tabular (~100k rows) and the model is a small feed-forward
network with TFP distribution output layers, so this trains in minutes on a
laptop CPU.

```bash
# TensorFlow Probability's distutils/tf-keras compat layer needs Python <= 3.12
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools
pip install -r requirements.txt
```

### Known environment notes

- `tensorflow-probability` requires `tf-keras` (the Keras 2 shim) alongside
  TensorFlow 2.16+, since TF defaults to Keras 3 — pinned in `requirements.txt`.
- `setuptools` must be installed explicitly in the venv; without it, importing
  `tensorflow_probability` fails with `ModuleNotFoundError: No module named
  'distutils'` on Python 3.12 (venv no longer bundles setuptools by default).
- `utils.py` (as provided by Udacity) uses pandas APIs removed in pandas 2.x
  (tuple-style multi-column selection, `.sum(level=0)`). These will need
  small compatibility fixes before `aggregate_dataset` runs — tracked as a
  to-do in the notebook rather than silently rewriting the provided file.

## Running

```bash
source .venv/bin/activate
jupyter lab student_project.ipynb
```

Run `project_tests.py` checks inline in the notebook to validate the
encounter-level train/val/test split has no patient leakage before training.

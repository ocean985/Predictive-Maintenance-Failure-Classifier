# Predictive Maintenance Failure Classifier

**CS 480 Final Project**

A machine learning project that classifies machine readings as **normal** or **failure**. It compares four classifiers on the AI4I 2020 Predictive Maintenance Dataset and serves the selected model through a Flask web form.

## Contents

- [The problem](#the-problem)
- [Features](#features)
- [Results at a glance](#results-at-a-glance)
- [How it works](#how-it-works)
- [Dataset](#dataset)
- [Model evaluation](#model-evaluation)
- [Getting started](#getting-started)
- [Local demo](#local-demo)
- [Flask routes](#flask-routes)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Limitations](#limitations)

## The problem

Temperature, rotational speed, torque, and tool wear each tell part of the story when a machine fails. The goal of this project is to combine those readings with the machine type and learn to identify conditions associated with failure.

Only 339 of the 10,000 observations in the dataset are labeled as failures. A classifier that predicts normal every time can therefore score above 96% accuracy while missing every failure. The project compares how many failures each model catches, how many false alarms it raises, and how those outcomes change when the classification threshold is adjusted.

## Features

| Feature | What it does |
| --- | --- |
| **Prediction form** | Accepts machine type, air and process temperatures, rotational speed, torque, and tool wear. |
| **Prediction result** | Displays a normal or failure classification, the estimated failure probability, the decision threshold, and the model name. |
| **Form validation** | Checks required fields, allowable machine types, numeric input, and numeric bounds before prediction. |
| **Model comparison** | Compares a majority-class baseline, logistic regression, a decision tree, and a random forest. |
| **Threshold tuning** | Uses training-set cross-validation to choose a decision threshold for each classifier. |
| **Evaluation and interpretation** | Saves confusion matrices, precision–recall curves, feature importance, logistic regression coefficients, and sample predictions. |

## Results at a glance

The shipped model is a **Random Forest** with a **0.45 classification threshold**. On the held-out test set, it detected **48 of 68 failures**, raised **28 false alarms**, and achieved an **F1 score of 0.667**.

![Random Forest confusion matrix showing 48 detected failures, 20 missed failures, 28 false alarms, and 1,904 correctly classified normal records](results/confusion_matrix_random_forest.png)

![Precision–recall curves comparing the four classifiers](results/precision_recall_curves.png)

## How it works

### Training

1. The training script loads the CSV, checks the selected columns, and splits the data into an 80% training set and a 20% test set. The stratified split preserves approximately the same failure rate in both sets.
2. Each classifier runs in a scikit-learn pipeline that scales numeric features and one-hot encodes machine type.
3. Five-fold stratified cross-validation produces out-of-fold failure scores on the training set. The script compares candidate thresholds and selects the one that gives the highest failure-class F1 score for each model.
4. The script selects the trained classifier with the highest tuned cross-validation F1, excluding the dummy baseline. It reports each classifier’s performance on the held-out test set.
5. The selected pipeline is saved to `models/best_model.joblib`. The model name, feature order, and classification threshold are saved to `models/model_info.json`.

### Web prediction

1. Flask loads the saved pipeline and metadata when the app starts.
2. The user enters six values and submits the form. Flask checks the inputs and builds a one-row DataFrame in the saved feature order.
3. The pipeline estimates the probability of the failure class. The app displays **Failure Predicted** when the estimate meets or exceeds the saved threshold. Otherwise, it displays **No Failure Detected**.

| Part | Technology |
| --- | --- |
| Web app | Flask, Jinja templates, HTML, CSS |
| Data and modeling | Python, pandas, NumPy, scikit-learn |
| Saved model | Joblib and JSON metadata |
| Evaluation plots | Matplotlib |
| Automated tests | Python `unittest` |

## Dataset

The [AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) is a synthetic dataset from the UCI Machine Learning Repository. The project includes a copy at [`data/ai4i2020.csv`](data/ai4i2020.csv).

| Model input | Format |
| --- | --- |
| Machine type | `L`, `M`, or `H` |
| Air temperature | Kelvin (K) |
| Process temperature | Kelvin (K) |
| Rotational speed | Revolutions per minute (rpm) |
| Torque | Newton-metres (Nm) |
| Tool wear | Minutes (min) |

The target is `Machine failure`, where `1` means failure and `0` means normal. Training excludes record identifiers and failure-mode columns. The failure-mode columns describe outcomes that would leak information about the target.

## Model evaluation

The table shows the **saved results** for the 2,000-record held-out test set. Precision, recall, and F1 refer to the failure class.

| Model | Threshold | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy Classifier | 0.10 | 96.6% | 0.0% | 0.0% | 0.000 |
| Logistic Regression | 0.90 | 96.3% | 43.4% | 33.8% | 0.380 |
| Decision Tree | 0.90 | 96.4% | 48.2% | 80.9% | 0.604 |
| **Random Forest** | **0.45** | **97.6%** | **63.2%** | **70.6%** | **0.667** |

The Decision Tree caught 55 of 68 failures with 59 false alarms. The Random Forest caught 48 with 28 false alarms. The Random Forest had the highest tuned cross-validation F1 and was selected for the app. If missed failures matter more than false alarms in a particular setting, that tradeoff matters when choosing a model or threshold.

- [Full model comparison](results/model_comparison.csv)
- [Sample predictions grouped by outcome](results/sample_predictions.txt)
- [Random Forest feature importance](results/feature_importance.png)
- [Decision Tree visualization](results/decision_tree.png)

## Getting started

### Run the web app

Using a terminal on macOS or Linux:

```bash
git clone https://github.com/ocean985/Predictive-Maintenance-Failure-Classifier.git
cd Predictive-Maintenance-Failure-Classifier

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The app uses the model included in the repository, so you can try the demo without training first. Press `Ctrl+C` in the terminal to stop the server.

### Retrain the models

From the project root with the virtual environment active:

```bash
python -m pip install matplotlib
python src/train_model.py
```

Matplotlib is needed for training and plots and is installed separately from the current `requirements.txt`. Retraining replaces the model and metadata in `models/` and regenerates the files in `results/`. Restart Flask to load the newly trained model. Thresholds and metrics can vary across dependency versions.


## Flask routes

Both routes render HTML. The prediction form submits standard form data.

| Method | Path | Behavior |
| --- | --- | --- |
| `GET` | `/` | Renders an empty prediction form. |
| `POST` | `/` | Processes the form and renders a prediction or an input error. |

## Testing

```bash
python -m unittest discover -s tests -v
```

The repository contains **47 tests** in [`tests/test_validation.py`](tests/test_validation.py). They exercise the standalone rules in `src/validation.py`.

| Coverage | What the tests check |
| --- | --- |
| Normal readings | Valid machine types, realistic inputs, and values on the observed boundaries. |
| Implausible readings | Examples include a stopped spindle, negative values, missing or non-finite inputs, and process temperature at or below air temperature. |
| Out-of-range readings | Warnings for individual sensor values, unusual temperature gaps, and speed–torque combinations outside the observed power range. |
| Dataset consistency | Recomputes the expected bounds from the CSV and checks that all 10,000 rows pass the standalone validator. |

The current Flask route performs its own field checks. The standalone validator tests exercise `check_inputs()` directly, so they don’t verify that its warnings or refusals appear in the web form.

## Project structure

```text
Predictive-Maintenance-Failure-Classifier/
├── data/
│   └── ai4i2020.csv
├── models/
│   ├── best_model.joblib
│   └── model_info.json
├── results/                 # Metrics, plots, and sample predictions
├── src/
│   ├── app.py               # Flask form and prediction route
│   ├── train_model.py       # Training, evaluation, and artifact generation
│   ├── validation.py        # Standalone sensor plausibility checks
│   ├── static/
│   │   └── style.css
│   └── templates/
│       └── index.html
├── tests/
│   └── test_validation.py
├── requirements.txt
└── README.md
```


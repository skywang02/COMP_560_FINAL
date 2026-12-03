# Performance of probabilistic classifiers on CDC Diabetes Health Indicators

COMP 560 final project (Sky Wang).

**Presentation.** [Video presentation and slides (Google Slides)](https://docs.google.com/presentation/d/12aLkaOBfred9q6qOwQp2cQqaPSrIzlGOmoJxDANAMsA/edit?usp=sharing)

**Question.** Transparent "glass-box" classifiers provide interpretable, actionable results, but what do they give up?

**Setup.** Predict diabetes from 21 survey answers from 253,680 U.S. adults (CDC BRFSS 2015) using naive Bayes, tree-augmented naive Bayes, and logistic regression, with a one-hidden-layer MLP as a baseline and the observed rate of diabetes as context.

**Experiments.**

We measure accuracy and robustness on a held-out test set through the following experiments.

1. *Accuracy:* AUROC, NLL, and calibration error (ECE) on the test set across the four models.
2. *Robustness:* the same test set with `k` of the 21 answers hidden at random.

**Results.** Test set, complete answers (`results/complete_inputs.csv`):

| Model | AUROC | NLL | ECE |
|---|---|---|---|
| Base rate | 0.500 | 0.404 | 0.000 |
| Naive Bayes | 0.810 | 0.499 | 0.117 |
| TAN | 0.818 | 0.345 | 0.051 |
| Logistic regression | 0.826 | 0.315 | 0.009 |
| MLP (mean of 5 seeds) | 0.827 | 0.314 | 0.006 |

## Setup

Python 3.9 or newer.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Reproducing the results

```
.venv/bin/python src/run.py       # trains everything and writes results/*.csv (about five minutes)
.venv/bin/python src/report.py    # produces paper/table1.tex and paper/figures/*.pdf from results/*.csv
```

## Layout

```
src/data.py      download, discretize, split and encode the data
src/models.py    the four probabilistic classifiers
src/metrics.py   AUROC, NLL, ECE and the bootstrap
src/run.py       the experiments
src/report.py    table and figures for the paper
results/         experiment output (CSV)
paper/           the paper, its table and figures
presentation/    the slides (PowerPoint)
```

## Credits

- Data: *Diabetes Health Indicators Dataset* by Alex Teboul (Kaggle), a cleaned extract of the CDC Behavioral Risk Factor Surveillance System 2015 survey, as mirrored by the UCI Machine Learning Repository (dataset 891, *CDC Diabetes Health Indicators*). The data is downloaded, not redistributed here.

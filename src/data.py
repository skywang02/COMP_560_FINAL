import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data" / "diabetes.csv"
URL = "https://archive.ics.uci.edu/static/public/891/data.csv"  # UCI ML Repository, dataset 891
SHA256 = "9f71fda9d4ae5f4878c99b9233b6a16accfa9a17c194116a6b78100540934964"

# The 21 survey features in file order, with the number of categories each has after discretization.
FEATURES = {
    "HighBP": 2, "HighChol": 2, "CholCheck": 2, "BMI": 6, "Smoker": 2, "Stroke": 2,
    "HeartDiseaseorAttack": 2, "PhysActivity": 2, "Fruits": 2, "Veggies": 2, "HvyAlcoholConsump": 2,
    "AnyHealthcare": 2, "NoDocbcCost": 2, "GenHlth": 5, "MentHlth": 4, "PhysHlth": 4, "DiffWalk": 2,
    "Sex": 2, "Age": 13, "Education": 5, "Income": 8,
}
# Bin edges fixed in advance; every other feature keeps one category per raw level.
BINS = {
    "BMI": [19, 25, 30, 35, 40],  # <=18, 19-24, 25-29, 30-34, 35-39, >=40
    "MentHlth": [1, 14, 30],      # days of poor mental health: 0, 1-13, 14-29, 30
    "PhysHlth": [1, 14, 30],      # days of poor physical health, same bins
    "Education": [3, 4, 5, 6],    # the two lowest levels are merged (level 1 has 174 rows)
}
CARDS = np.array(list(FEATURES.values()))           # categories per feature, 73 in total
OFFSETS = np.concatenate([[0], np.cumsum(CARDS)])   # first one-hot column of each feature


def rng(*stream):
    return np.random.default_rng([560, *stream])


def load():
    if not CSV.exists():
        CSV.parent.mkdir(exist_ok=True)
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, CSV)
    if hashlib.sha256(CSV.read_bytes()).hexdigest() != SHA256:
        raise RuntimeError(f"{CSV} is not the expected file; delete it and run again")
    df = pd.read_csv(CSV)
    codes = np.column_stack([np.digitize(df[f], BINS[f]) if f in BINS else df[f] - df[f].min() for f in FEATURES])
    assert np.array_equal(codes.max(axis=0) + 1, CARDS)
    return codes, df["Diabetes_binary"].to_numpy()  # category codes [n, 21], labels [n]


def split(y):
    g = rng(0)
    train, val, test = [], [], []
    for label in (1, 0):  # stratified by label
        rows = g.permutation(np.flatnonzero(y == label))
        a = round(0.2 * len(rows))
        b = a + round(0.2 * (len(rows) - a))
        test.append(rows[:a]), val.append(rows[a:b]), train.append(rows[b:])
    return [np.sort(np.concatenate(part)) for part in (train, val, test)]


def onehot(codes):
    x = np.zeros((len(codes), CARDS.sum()), dtype=bool)
    x[np.arange(len(codes))[:, None], codes + OFFSETS[:-1]] = True
    return x

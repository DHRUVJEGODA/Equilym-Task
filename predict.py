"""
Predict the wine cultivar from 13 chemical measurements.

Usage:
    python predict.py 14.1 2.16 2.3 18.0 105.0 2.95 3.32 0.22 2.38 5.75 1.25 3.17 1510.0
    python predict.py --file example_input.json
"""

import sys
import json
import math

import joblib
import pandas as pd

FEATURES = [
    "alcohol",
    "malic_acid",
    "ash",
    "alcalinity_of_ash",
    "magnesium",
    "total_phenols",
    "flavanoids",
    "nonflavanoid_phenols",
    "proanthocyanins",
    "color_intensity",
    "hue",
    "od280/od315_of_diluted_wines",
    "proline",
]

MODEL_PATH = "model.joblib"


def validate(values):
    """Check the input and return a list of 13 floats. Raises ValueError if invalid."""
    if not isinstance(values, (list, tuple)):
        raise ValueError("Input must be a list of 13 numbers.")

    if len(values) != len(FEATURES):
        raise ValueError(f"Expected {len(FEATURES)} values, got {len(values)}.")

    clean = []
    for name, v in zip(FEATURES, values):
        if isinstance(v, bool):
            raise ValueError(f"'{name}' must be a number, got a boolean.")
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"'{name}' must be a number, got {v!r}.")
        if math.isnan(x) or math.isinf(x):
            raise ValueError(f"'{name}' is missing or not a finite number.")
        clean.append(x)
    return clean


def predict(values, model=None):
    """Return the predicted cultivar ID and the probability of each class."""
    values = validate(values)
    if model is None:
        model = joblib.load(MODEL_PATH)

    X = pd.DataFrame([values], columns=FEATURES)
    cultivar = int(model.predict(X)[0])
    probs = model.predict_proba(X)[0]

    return {
        "cultivar_id": cultivar,
        "probabilities": {f"class_{int(c)}": round(float(p), 4) for c, p in zip(model.classes_, probs)},
    }


def main():
    args = sys.argv[1:]

    if len(args) == 0:
        print(__doc__)
        sys.exit(1)

    if args[0] == "--file":
        if len(args) != 2:
            print("Error: give one JSON file after --file")
            sys.exit(1)
        with open(args[1]) as f:
            data = json.load(f)
        values = data["features"] if isinstance(data, dict) else data
    else:
        values = args

    try:
        result = predict(values)
    except ValueError as e:
        print("Error:", e)
        sys.exit(1)

    print("Predicted cultivar ID:", result["cultivar_id"])
    print("Probabilities:")
    for name, p in result["probabilities"].items():
        print(f"  {name}: {p}")


if __name__ == "__main__":
    main()

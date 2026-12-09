# Wine Cultivar Classification (Set B)

Predict which of 3 wine cultivars (class 0, 1, 2) a wine comes from, using 13 chemical measurements.

## Files

| File | What it is |
|---|---|
| `training.ipynb` | Data exploration, split, cross-validation, test evaluation, saving the model |
| `predict.py` | Command-line prediction script |
| `model.joblib` | Saved pipeline (StandardScaler + Logistic Regression) |
| `model_comparison.csv` | Cross-validation results of all models |
| `example_input.json` | One valid example input (a real test sample, true class 0) |
| `*.png` | Figures created by the notebook |

## Requirements

- Python 3.10 or later (tested with Python 3.12.3 on Windows 11)
- No GPU needed

Install the dependencies:

```
pip install -r requirements.txt
```

## How to run

Train (runs the whole notebook and creates `model.joblib`, the figures and `model_comparison.csv`):

```
jupyter nbconvert --to notebook --execute --inplace training.ipynb
```

Or open it with `jupyter notebook training.ipynb` and run all cells.

Make a prediction from a file:

```
python predict.py --file example_input.json
```

Or pass the 13 values directly:

```
python predict.py 14.1 2.16 2.3 18.0 105.0 2.95 3.32 0.22 2.38 5.75 1.25 3.17 1510.0
```

Output:

```
Predicted cultivar ID: 0
Probabilities:
  class_0: 0.9997
  class_1: 0.0003
  class_2: 0.0
```

The 13 values must be in this order (same units as the original dataset):

alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols,
proanthocyanins, color_intensity, hue, od280/od315_of_diluted_wines, proline

`predict.py` rejects input with the wrong number of values, non-numeric values, and missing values (`nan`, `inf`).

## Dataset

- scikit-learn `load_wine()`: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html
- 178 samples, 13 numerical features, 3 classes (59 / 71 / 48)
- No missing values and no duplicate rows

## Method

- 80/20 stratified train/test split, `random_state=42` (142 train, 36 test)
- StandardScaler inside a Pipeline, so scaling is learned only from training data (or training folds during CV)
- 5-fold StratifiedKFold (`shuffle=True, random_state=42`) on the training data only
- Main metric: macro F1 (every class counts equally)

## Cross-validation results (training data)

| Model | CV accuracy | CV macro F1 |
|---|---|---|
| Dummy (most frequent) | 0.401 | 0.191 |
| KNN k=3 | 0.937 | 0.939 |
| KNN k=5 | 0.951 | 0.951 |
| KNN k=7 | 0.958 | 0.958 |
| KNN k=9 | 0.951 | 0.951 |
| **Logistic Regression** | **0.979** | **0.980** |

KNN without scaling only gets about 0.705 CV accuracy, compared to 0.951 with scaling (k=5).

## Final test results (Logistic Regression, 36 test samples)

- Accuracy: 0.972 (1 error out of 36)
- Macro F1: 0.971

| Class | Precision | Recall |
|---|---|---|
| class_0 | 1.000 | 1.000 |
| class_1 | 0.933 | 1.000 |
| class_2 | 1.000 | 0.900 |

The one error: a class_2 wine predicted as class_1 with only 54% confidence. Its values are mixed.
Flavanoids look like class_2, but alcohol and color intensity are closer to class_1.

## Decisions

- **Logistic Regression was chosen** because it has the best cross-validation macro F1.
  KNN k=7 got 36/36 on the test set compared to 35/36, but one sample is too small a difference to trust.
  Cross-validation on 142 samples is more reliable. Logistic Regression also gives smoother probabilities.
- **Macro F1 over accuracy**: accuracy gives bigger classes more weight. Macro F1 averages each class equally,
  so a weak result on the smallest class (class_2) would show up.

## Special question: what if color_intensity is on a very different scale?

KNN uses distance, so the feature with the largest numbers decides the neighbours.
In the notebook, color_intensity was multiplied by 1000:

- KNN without scaling: color_intensity went from almost no influence to about 98% of the total variance.
  12 of 36 test predictions changed.
- KNN with StandardScaler: 0 of 36 predictions changed, because every feature is standardised first.

The scaler is learned from the training data. So new inputs must still use the same units as the training data,
otherwise even the scaled model will give wrong answers.

## Known limitations

- Very small dataset (178 samples). The test set has only 36 samples, so one error = 2.8% accuracy.
- All wines come from one region in Italy, so the model may not work for other wines.
- predict.py checks the number of values and their type, but not whether the values are realistic
  (for example, a negative alcohol value would still be accepted).
- Inputs must be in the original units. A unit change will give wrong predictions.

## AI Assistance

I used Claude (Anthropic) solely for debugging, troubleshooting, and resolving errors encountered during development. All code, implementation, and model design decisions were independently developed by me. I reviewed every step, verified the results, and can explain all technical decisions, including model selection, feature scaling, cross-validation, and error analysis.

# UFC-ML-Project

A machine learning pipeline that predicts UFC fight outcomes (red corner vs. blue corner) from pre-fight fighter stats and betting-market odds, using L1-regularized logistic regression with SHAP interpretability.

## Data

`ufc-master.csv` — 7,177 UFC fights (2010–2026), one row per bout, with pre-fight fighter records, physical attributes, and moneyline/prop betting odds for both corners.

## Pipeline (`UFCPredictor.ipynb`)

1. **Cleaning** — drop leakage-prone / post-fight columns (fight-ending method, rankings computed after the card, etc.); flag and impute missing per-fighter career averages (fill with 0 + a `*_missing` indicator, since a NaN here means "no fight history," not "unknown value").
2. **Encoding** — one-hot encode categoricals (stance, weight class, title-bout flag, rank tier); map gender and winner to binary.
3. **Chronological split** — sort by date, 80/20 train/test split (train: 2010–2023, test: 2023–2026), so the model is never evaluated on fights it could have "seen" via a fighter's future record.
4. **Two feature sets** — a full model that includes betting odds/EV as features, and a non-betting model that only uses fighter stats, to see how much of the predictive power comes from the market vs. the underlying fight data.
5. **Modeling** — `LogisticRegression(penalty='l1', solver='saga')` tuned via `GridSearchCV` over `C`, with `TimeSeriesSplit` (not a standard k-fold) so validation folds never train on data from after the fold's own time window. A `RandomForestClassifier` is tuned the same way as a non-linear comparison.
6. **Interpretability** — `shap.LinearExplainer` run against the actual tuned/selected model (`best_estimator_` from the grid search) in the same standardized feature space it was fit on, plus a plain dump of surviving (non-zero) L1 coefficients.

## Results

| Model | Features | CV accuracy | Test accuracy |
|---|---|---|---|
| Logistic Regression (L1) | + betting odds | 65.9% | **69.9%** |
| Logistic Regression (L1) | fighter stats only | 60.5% | 65.0% |
| Random Forest (tuned) | + betting odds | 65.4% | 69.8% |
| Random Forest (tuned) | fighter stats only | 60.3% | 63.4% |

Test set: 1,384 fights from 2023–2026, evaluated once after all tuning (train/CV only used data prior to 2023).

**Takeaway:** betting odds are by far the single strongest predictor (`B_ev`/`R_ev` dominate the L1 coefficients) — the fighter-stats-only model gives up about 5 points of accuracy without them. Logistic regression and random forest land within a point of each other once both are properly tuned, suggesting the relationship in this feature space is mostly linear.

## Reproducing

Requires `pandas`, `numpy`, `scikit-learn`, `shap`, `matplotlib`, `jupyter`. Run:

```
jupyter nbconvert --to notebook --execute --inplace UFCPredictor.ipynb
```

## License

Code is released under the [MIT License](LICENSE). `ufc-master.csv` is third-party data and is not covered by that license.

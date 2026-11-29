# Medical Insurance Cost Prediction

Predicting individual yearly medical charges from six personal attributes, comparing linear models with gradient boosting and analysing what limits accuracy.

**Dataset:** [Medical Cost Personal Datasets (Kaggle)](https://www.kaggle.com/datasets/mirichoi0218/insurance) - 1,338 rows (1,337 after removing one duplicate), no missing values.
Features: `age`, `sex`, `bmi`, `children`, `smoker`, `region`. Target: `charges` (USD).

## Approach
1. Exploratory analysis: smoking status dominates cost, and for smokers charges jump at BMI 30.
2. Baseline linear regression, then engineered features (`bmi²`, `bmi x smoker`).
3. Outlier analysis and a log-target experiment.
4. Gradient boosting on base features only, with depth, tree-count and grid-search tuning.
5. All models compared with 5-fold cross-validation repeated 3 times, scored in dollars.

## Results (cross-validated)

| Model | RMSE (USD) | MAE (USD) | R² |
|---|---|---|---|
| Linear, base features | 6,096 | 4,207 | 0.743 |
| Linear + engineered interactions | 4,839 | 2,903 | 0.837 |
| Linear + engineered interactions, log target | 8,767 | 4,193 | 0.462 |
| Linear + BMI-30 threshold feature | 4,424 | 2,363 | 0.863 |
| Gradient boosting (tuned, base features) | 4,489 | 2,479 | 0.860 |
| Random forest (base features) | 4,606 | 2,541 | 0.853 |

## Key findings
- The smoker x BMI interaction is really a **threshold at BMI 30**. Gradient boosting (depth 2 or more) finds it without engineered features, and a single threshold feature lets a linear model match it.
- About 7 % of rows (high-cost non-smokers) cause roughly 73 % of the squared error, and the available features cannot predict them, so all models share a similar error ceiling.
- Training on `log(charges)` is worse in dollars, though better for non-smokers in relative terms.
- A single 80/20 split overstated performance (R² 0.866 vs 0.837 under cross-validation).

## Limitations
Small dataset; the BMI-30 feature was chosen after inspecting the full data; hyperparameters were tuned on the same folds used for scoring; no untouched final test set.

## Run it
1. Download `insurance.csv` from the Kaggle link above and place it next to the notebook.
2. `pip install -r requirements.txt` (pandas, numpy, scikit-learn, matplotlib, seaborn).
3. Open `insurance.ipynb` and run all cells (about 3-4 minutes).

## Files
- `insurance.ipynb` - full analysis with outputs
- `requirements.txt`

*"Built with AI assistance (Claude); I reviewed."*
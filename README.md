# Hospital Readmission Risk Model

Predicts which diabetic inpatients will be **readmitted within 30 days** of discharge, so care teams can focus follow-up on the patients most at risk.

**Data:** [UCI Diabetes 130-US Hospitals (1999-2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008): 101,766 encounters, 71,518 patients, 50 features. License: CC BY 4.0.

## Results (held-out test set, 19,773 encounters)

| Model | ROC-AUC | PR-AUC |
| --- | --- | --- |
| Logistic Regression | 0.671 | 0.225 |
| Random Forest | 0.677 | 0.234 |
| XGBoost | 0.676 | 0.240 |
| **XGBoost (tuned)** | **0.677** | **0.247** |

PR-AUC baseline (prevalence) is 0.113.

- Flagging the **top 20% riskiest discharges catches 40.5% of readmissions**, a **2.0x lift** over random selection.
- The top drivers by **SHAP** are prior inpatient admissions, discharge destination, total prior visits and number of diagnoses.

![ROC and PR curves](figures/roc_pr.png)
![SHAP summary](figures/shap_summary.png)

## What the notebook covers

1. **Data quality:** missing-value audit; dropped `weight` (97% missing) and `payer_code`; kept "Missing" as a category for specialty.
2. **Cleaning:** removed expired and hospice discharges, since those patients cannot be readmitted.
3. **EDA:** readmission rate by age, prior visits and length of stay; outlier review.
4. **Feature engineering:**
   - ICD-9 diagnosis codes grouped into clinical groups
   - medication-change counts
   - total prior visits
   - A1C-tested flag
   - age-bucket midpoints
5. **Patient-level train/test split** (`GroupShuffleSplit`), so no patient appears on both sides.
6. **Models:**
   - logistic regression, random forest and XGBoost, with class-imbalance handling
   - `RandomizedSearchCV` tuning with grouped CV
7. **Evaluation:** ROC-AUC, PR-AUC, precision and recall at a business threshold (top 20% risk), and a confusion matrix.
8. **Explainability and limitations:** SHAP; old US data, no social or vital-sign features, fairness checks needed.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook readmission_risk.ipynb
```

`data/diabetic_data.csv` is included.

## Tech

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, seaborn, Jupyter

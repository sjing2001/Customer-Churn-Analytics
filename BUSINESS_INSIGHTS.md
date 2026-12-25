# Business insights and model evaluation

## Observed sample findings

| Indicator | Reproducible result |
|---|---:|
| Customer records | 3,150 |
| Churned | 495 |
| Churn rate | 15.71% |
| Mean subscription months | 32.54 |
| Complaint records (n=241) churn rate | 82.99% |
| Non-complaint records (n=2,909) churn rate | 10.14% |
| Non-active records (n=782) churn rate | 47.31% |
| Active records (n=2,368) churn rate | 5.28% |
| Pay-as-you-go records (n=2,905) churn rate | 16.83% |
| Contract records (n=245) churn rate | 2.45% |

1. **Service recovery:** prioritize investigating complaints and unresolved service incidents. Complaint records have much higher observed churn, but correlation is not evidence that resolving complaints would prevent churn.
2. **Engagement:** investigate low activity and check that status/usage values are genuinely known before a prediction; don't use an outcome-derived status.
3. **Plan cohorts:** compare plan-level differences with explicit denominators. The contract cohort is smaller. Do not interpret the simple rate difference as the effect of switching plans.
4. **Retention planning:** prioritize model-score-ranked outreach only as a hypothesis. Run a controlled pilot and compare incremental retention, cost, and experience. No realized revenue or churn reduction can be claimed.

## Reproducible predictive evaluation

Selection by mean average precision (AP) on four grouped cross-validation folds within the training subset; one outer grouped fold is untouched during model selection. Identical actual predictor vectors cannot appear in different folds. Age and Age Group excluded. The portable score reproduces the selected estimator.

| Model | Training CV AP | Holdout ROC-AUC | Holdout AP | Holdout F1 at 0.50 |
|---|---:|---:|---:|---:|
| No-skill baseline | — | 0.500 | 0.155 | 0.000 |
| Logistic regression | 0.754 | 0.938 | 0.766 | 0.525 |
| Decision tree | 0.793 | 0.937 | 0.780 | 0.723 |
| Random forest | **0.889** | **0.978** | **0.906** | **0.754** |

Random forest holdout: 627 rows (97 positives), TN=518, FP=12, FN=31, TP=66; 93.14% accuracy, 84.62% precision, 68.04% recall. AP summarizes precision/recall across thresholds; ROC-AUC measures ranking ability. The default 0.50 cutoff is fixed before evaluation. The interactive slider is exploratory, not a production threshold tuning workflow. Use average precision / group-aware cross-validation rather than optimizing the held-out test set. Model scores are not guaranteed calibrated probabilities.

## Caveats

No individual dates, verified unique customer IDs, intervention costs, monetary customer revenue, random sampling design verification, protected-subgroup validation or prospective deployment. Retained exact copies because record identity is unknown. Grouped evaluation reduces one source of leakage, not all possible leakage. Verify predictor timing, cohort representativeness and external validation before any operational use.

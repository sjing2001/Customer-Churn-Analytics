# Customer Churn Analytics & Prediction

A reproducible end-to-end telecom analytics portfolio built with Python, Pandas, NumPy, SQLite, scikit-learn, Plotly and Streamlit. The project uses the public **Iranian Churn** case dataset from the UCI Machine Learning Repository—not live telecom customer data or a production system.

## Quick start

1. Extract the project folder to any location (e.g. your D: drive). Open the folder in VS Code.
2. In the VS Code terminal:

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

You can also double-click `START_DASHBOARD.bat` on Windows. The app will open in your local browser. If you'd rather preview without installing anything, open `dashboard_preview.html` directly in a browser. It is a self-contained companion view (overview, segment filters, model threshold explorer and risk simulator); the full Streamlit app has seven modules.

The supplied dataset, frozen model export, evaluation results and SQL results are already included. Training is **not** required to run the app.

## What the app covers

| Module | Questions / deliverables |
|---|---|
| Executive overview | How much observed churn? Where is it concentrated? |
| Customer segments | How do tenure, tariff, age group and customer value differ? |
| Service & usage | What associations appear in complaints, call failures and usage? |
| Model performance | How do logistic regression, decision tree and random forest compare? ROC, precision–recall, threshold explorer and permutation importance |
| Risk simulator | Score a hypothetical profile with the frozen selected model |
| Retention planning | Holdout cumulative gains, contact capacity, capture and ranking lift |
| Data & methodology | Provenance, assumptions, data checks, metrics and exports |

## Verified results on the included file

- 3,150 records, 14 columns (including the label and a redundant Age column); 495 observed churn cases (15.71%).
- No missing cells; 300 additional identical full rows are kept because the CSV has no unique customer ID.
- Complaint vs no complaint: 82.99% vs 10.14% observed churn; non-active vs active: 47.31% vs 5.28%.
- Model evaluation: exact 11-predictor profiles are grouped. 2,523 training records, 627 independent holdout records (97 positives); no group overlap.
- Random forest selected by 4-fold training-only grouped cross-validation average precision (0.889). Held-out ROC-AUC 0.978, average precision 0.906, accuracy 93.14%, precision 84.62%, recall 68.04%, F1 0.754 at the predeclared 0.50 threshold.
- No-skill baseline holdout accuracy 84.53%, reflecting class imbalance. A high accuracy alone is not enough.

## Reproduce from the supplied source

```powershell
py src/train.py
py src/run_sql.py
py src/build_preview.py
py -m unittest discover -s tests -v
```

The source is preserved in `data/customer_churn.csv`. Column normalization is centralized in `src/data.py`. The model export contains only the learned model parameters, test predictions and summary statistics. It uses tree traversal rather than a pickle, and prediction parity is tested against scikit-learn. Exact values can vary slightly across library versions.

## Deploy to Streamlit Community Cloud

Create a GitHub repository (e.g. `Customer-Churn-Analytics`). Upload the **contents of this project folder** (not the ZIP). Keep `app.py`, `requirements.txt`, `src/`, `data/`, `sql/`, `outputs/` and `.streamlit/` together. A public repository is allowed for this UCI dataset with attribution. Deploy at [share.streamlit.io](https://share.streamlit.io/), choose the repository, main branch and `app.py`. Test your live link in a signed-out/incognito browser before adding it to your résumé. Do not use real customer information in the demo. The local app is not yet publicly deployed.

## Source

Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository. DOI: [10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). [Data page](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset). The source is CC BY 4.0; credit must be retained when redistributing. This project is independent and not affiliated with a telecom company. See DATA_SOURCE.md and BUSINESS_INSIGHTS.md for limitations and metric definitions.

## File layout

- `app.py`: Streamlit interactive application
- `dashboard_preview.html`: standalone, local browser dashboard companion
- `src/data.py`: schema validation, normalized field names and profile grouping
- `src/train.py`: model comparison and portable inference export
- `sql/analysis.sql` and `src/run_sql.py`: 12 SQLite analysis queries
- `outputs/`: reproducible frozen model, holdout predictions, metrics, importance and query CSVs
- `tests/`: automated checks
- `BUSINESS_INSIGHTS.md`, `DATA_SOURCE.md`, `RESUME_BULLETS.md`: interpretation and portfolio documentation

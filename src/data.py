"""Validate the supplied UCI Iranian Churn CSV. Keep identical rows; no unique IDs."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/customer_churn.csv"
NAMES = {
    "call failure":"call_failures", "complains":"complaint",
    "subscription length":"tenure", "charge amount":"charge_band",
    "seconds of use":"seconds", "frequency of use":"calls",
    "frequency of sms":"sms", "distinct called numbers":"distinct_numbers",
    "age group":"age_group", "tariff plan":"plan", "status":"status",
    "age":"age", "customer value":"customer_value", "churn":"churn"
}
FEATURES = ["call_failures", "complaint", "tenure", "charge_band", "seconds",
            "calls", "sms", "distinct_numbers", "plan", "status", "customer_value"]
LABELS = {
    "call_failures":"Call failures", "complaint":"Complaint flag", "tenure":"Subscription months",
    "charge_band":"Charge band", "seconds":"Seconds of use", "calls":"Call frequency", "sms":"SMS frequency",
    "distinct_numbers":"Distinct called numbers", "plan":"Tariff plan", "status":"Activity status",
    "customer_value":"Customer value (index)", "age_group":"Age group", "age":"Age (coded)", "churn":"Churn"
}
BOUNDS = {"complaint":{0,1}, "plan":{1,2}, "status":{1,2}, "age_group":{1,2,3,4,5},"churn":{0,1}}
def load_data(path=SOURCE):
    raw = pd.read_csv(path)
    norm = lambda s: " ".join(s.strip().lower().split())
    df = raw.rename(columns={c:NAMES.get(norm(c),norm(c)) for c in raw.columns})
    required = set(NAMES.values())
    if set(df.columns) != required:
        raise ValueError(f"Schema mismatch: missing {required-set(df.columns)}, unexpected {set(df.columns)-required}")
    df = df.astype(float)
    if not np.isfinite(df.to_numpy()).all() or (df < 0).any().any():
        raise ValueError("Missing, nonfinite, or negative value; investigate before analysis.")
    for c, values in BOUNDS.items():
        if not set(df[c]).issubset(values):
            raise ValueError(f"Invalid codes in {c}")
    for c in df.columns:
        if c != "customer_value":
            if not (df[c] == df[c].round()).all():
                raise ValueError(f"Non-integer in {c}")
            df[c]=df[c].astype(int)
    counts = {"records":len(df),"fields":len(df.columns),"null_cells":int(raw.isna().sum().sum()),
              "identical_rows":int(df.duplicated().sum()),
              "age_group_maps_to_age":bool(df.groupby("age_group").age.nunique().max()==1),
              "distinct_model_profiles":int(df[FEATURES].drop_duplicates().shape[0]),
              "conflicting_profiles":int((df.groupby(FEATURES).churn.nunique()>1).sum()),
              "charge_band_max":int(df.charge_band.max())}
    return df, counts

def profile_groups(df):
    # Actual predictor vector, not target. Equivalent rows cannot cross folds.
    return df.groupby(FEATURES, sort=False, dropna=False).ngroup().to_numpy()

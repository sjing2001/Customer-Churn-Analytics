# Data source and limitations

**Iranian Churn [Dataset]. (2020). UCI Machine Learning Repository.**
DOI: https://doi.org/10.24432/C5JW3Z
Official source: https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset
License: Creative Commons Attribution 4.0 International (CC BY 4.0), https://creativecommons.org/licenses/by/4.0/

The CSV supplied by the project owner is included verbatim as data/customer_churn.csv. The UCI source describes records from an Iranian telecom company with first-nine-month aggregated features and a churn outcome at the end of month 12. No individual dates, unique IDs or intervention outcomes are present in the supplied CSV. Attribute names are normalized for analysis only.

Observed input has 14 columns, including Age (one-to-one mapping with Age Group) and Churn. The source describes 13 features; both Age and Age Group are excluded from scoring to avoid redundant demographic fields and to reduce direct age-based prediction. This does not establish fairness. The remaining 11 predictors are listed below.

| Normalized name | Meaning |
|---|---|
| call_failures | Call failure count |
| complaint | 0=no complaint, 1=complaint |
| tenure | Total subscription months |
| charge_band | Ordinal charge band (source description 0–9; file includes 10; retained) |
| seconds | Total seconds of use |
| calls | Call frequency |
| sms | SMS frequency |
| distinct_numbers | Distinct numbers called |
| plan | 1=pay-as-you-go, 2=contract |
| status | 1=active, 2=non-active in the observation period as documented; confirm timing before production |
| customer_value | Calculated customer-value index, not currency |
| age_group | Ordinal age group, descriptive analysis only |
| age | Age code exactly corresponding to the five groups, descriptive only |
| churn | 1=churn, 0=retained |

There are 3,150 source rows, no missing values, and 300 extra exact full-row copies. No records are deleted: identical data may represent distinct customers, and 15 identical predictor profiles have conflicting labels. All 2,806 distinct model predictor profiles are kept together during splitting. The 12-month description does not permit a calendar-based holdout because row dates are absent. An unseen future population may have different behavior. Status is especially important to timestamp-check to exclude target leakage in production. Analysis is observational; no causal effect, real retention lift or revenue impact is established.

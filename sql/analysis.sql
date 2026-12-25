-- Reproducible SQLite EDA on normalized customer records.
-- Counts are sample records, not verified distinct customers. Rates are percentages.

-- name: 01_overview
SELECT COUNT(*) AS records, SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct,
       ROUND(AVG(tenure),2) AS mean_tenure_months,
       ROUND(AVG(customer_value),2) AS mean_customer_value
FROM customers;

-- name: 02_complaints
SELECT complaint, COUNT(*) AS records, SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct
FROM customers GROUP BY complaint ORDER BY complaint;

-- name: 03_status
SELECT status, COUNT(*) AS records, SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct
FROM customers GROUP BY status ORDER BY status;

-- name: 04_plan
SELECT plan, COUNT(*) AS records, SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct
FROM customers GROUP BY plan ORDER BY plan;

-- name: 05_age_group
SELECT age_group, COUNT(*) AS records, SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct
FROM customers GROUP BY age_group ORDER BY age_group;

-- name: 06_tenure_bands
WITH bands AS (
 SELECT *, CASE WHEN tenure < 12 THEN '0-11'
                WHEN tenure < 24 THEN '12-23'
                WHEN tenure < 36 THEN '24-35' ELSE '36+' END AS band
 FROM customers
)
SELECT band, COUNT(*) AS records,SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct,
       ROUND(AVG(customer_value),2) AS mean_customer_value
FROM bands GROUP BY band ORDER BY band;

-- name: 07_failure_bands
WITH bands AS (
 SELECT *, CASE WHEN call_failures=0 THEN '0'
                 WHEN call_failures<=5 THEN '1-5'
                 WHEN call_failures<=10 THEN '6-10'
                 WHEN call_failures<=20 THEN '11-20' ELSE '21+' END AS band,
          CASE WHEN call_failures=0 THEN 0 WHEN call_failures<=5 THEN 1
                 WHEN call_failures<=10 THEN 2 WHEN call_failures<=20 THEN 3 ELSE 4 END AS sort_key
 FROM customers
)
SELECT band,COUNT(*) AS records,SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct
FROM bands GROUP BY band ORDER BY MIN(sort_key);

-- name: 08_usage_by_outcome
SELECT churn,COUNT(*) AS records,ROUND(AVG(seconds),2) AS avg_seconds,
       ROUND(AVG(calls),2) AS avg_calls,ROUND(AVG(sms),2) AS avg_sms,
       ROUND(AVG(call_failures),2) AS avg_failures,
       ROUND(AVG(customer_value),2) AS mean_customer_value
FROM customers GROUP BY churn;

-- name: 09_complaint_status_matrix
SELECT complaint,status,COUNT(*) AS records,SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct
FROM customers GROUP BY complaint,status ORDER BY complaint,status;

-- name: 10_charge_band
SELECT charge_band,COUNT(*) AS records,SUM(churn) AS churned,
       ROUND(100.0*AVG(churn),2) AS churn_rate_pct
FROM customers GROUP BY charge_band ORDER BY charge_band;

-- name: 11_rank_segments
WITH segments AS (
 SELECT plan,status,complaint,COUNT(*) AS records,SUM(churn) AS churned,
        100.0*AVG(churn) AS churn_rate_pct
 FROM customers GROUP BY plan,status,complaint HAVING COUNT(*)>=10
)
SELECT *,DENSE_RANK() OVER(ORDER BY churn_rate_pct DESC) AS rate_rank
FROM segments ORDER BY rate_rank;

-- name: 12_churn_concentration
WITH seg AS (
 SELECT status,complaint,COUNT(*) AS records,SUM(churn) AS churned
 FROM customers GROUP BY status,complaint
), ranked AS (
 SELECT *,SUM(churned) OVER(ORDER BY churned DESC,status,complaint
     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cumulative_churned,
     SUM(churned) OVER() AS total_churned
 FROM seg
)
SELECT *,ROUND(100.0*cumulative_churned/NULLIF(total_churned,0),2) AS cumulative_share_pct
FROM ranked ORDER BY churned DESC,status,complaint;

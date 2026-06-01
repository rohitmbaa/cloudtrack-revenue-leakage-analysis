-- ============================================================
-- CLOUDTRACK REVENUE LEAKAGE ANALYSIS
-- SQL Query Bank | Rohit Sardar | IIM Kashipur MBA | 2026
-- PwC-style Consulting Case Study (Self-Initiated)
--
-- Dialect   : PostgreSQL / BigQuery compatible
-- Tables    : customers, subscriptions, invoices, events
-- Purpose   : Identify and quantify revenue leakage across
--             5 hypotheses — churn, downgrades, upsell gaps,
--             billing failures, and renewal delays
-- ============================================================


-- ============================================================
-- SCHEMA DDL
-- Run this first to create the required tables
-- ============================================================

CREATE TABLE customers (
    customer_id          VARCHAR PRIMARY KEY,
    company_name         VARCHAR,
    customer_segment     VARCHAR,   -- 'SMB' | 'Mid-Market' | 'Enterprise'
    first_purchase_date  DATE
);

CREATE TABLE subscriptions (
    sub_id               VARCHAR PRIMARY KEY,
    customer_id          VARCHAR,
    plan_tier            VARCHAR,   -- 'Starter' | 'Pro' | 'Enterprise'
    status               VARCHAR,   -- 'active' | 'churned' | 'expired'
    monthly_amount       NUMERIC(10,2),
    start_date           DATE,
    end_date             DATE,
    period_start         DATE
);

CREATE TABLE invoices (
    invoice_id           VARCHAR PRIMARY KEY,
    customer_id          VARCHAR,
    amount               NUMERIC(10,2),
    due_date             DATE,
    paid_date            DATE,
    payment_status       VARCHAR    -- 'paid' | 'failed' | 'overdue' | 'pending'
);

CREATE TABLE events (
    event_id             VARCHAR PRIMARY KEY,
    customer_id          VARCHAR,
    event_type           VARCHAR,   -- 'feature_use' | 'login' | 'support_ticket'
    event_date           DATE
);


-- ============================================================
-- HYPOTHESIS H1: CHURN
-- ============================================================


-- ------------------------------------------------------------
-- QUERY 1: Monthly churn rate by plan tier
-- ------------------------------------------------------------
-- Hypothesis: Enterprise tier has lower churn than SMB but
-- drives disproportionate MRR loss when it does churn.
--
-- Output use: Slide 2 — Key Findings (Finding 01)
-- Power BI use: Line chart — churn rate trend by tier
-- ------------------------------------------------------------

WITH monthly_base AS (
    SELECT
        DATE_TRUNC('month', s.start_date)        AS cohort_month,
        s.plan_tier,
        COUNT(DISTINCT s.customer_id)             AS active_start,
        COUNT(DISTINCT CASE
            WHEN s.status = 'churned'
             AND DATE_TRUNC('month', s.end_date)
               = DATE_TRUNC('month', s.start_date)
            THEN s.customer_id END)               AS churned
    FROM subscriptions s
    GROUP BY 1, 2
)
SELECT
    cohort_month,
    plan_tier,
    active_start,
    churned,
    ROUND(churned * 100.0 / NULLIF(active_start, 0), 2) AS churn_rate_pct
FROM monthly_base
ORDER BY cohort_month DESC, churn_rate_pct DESC;


-- ------------------------------------------------------------
-- QUERY 2: MRR waterfall — new, expansion, contraction, churn
-- ------------------------------------------------------------
-- Hypothesis: Net MRR growth is masked by contraction —
-- expansion is happening but downgrades are eating it.
--
-- Output use: Slide 2 — Key Findings (Finding 02)
-- Power BI use: Waterfall chart (primary CFO dashboard chart)
-- ------------------------------------------------------------

WITH mrr_snapshot AS (
    SELECT
        customer_id,
        DATE_TRUNC('month', period_start)  AS month,
        monthly_amount                      AS mrr
    FROM subscriptions
    WHERE status NOT IN ('pending')
),
mrr_change AS (
    SELECT
        curr.month,
        curr.customer_id,
        curr.mrr                               AS current_mrr,
        COALESCE(prev.mrr, 0)                  AS prev_mrr,
        curr.mrr - COALESCE(prev.mrr, 0)       AS delta
    FROM mrr_snapshot curr
    LEFT JOIN mrr_snapshot prev
        ON  curr.customer_id = prev.customer_id
        AND prev.month = curr.month - INTERVAL '1 month'
)
SELECT
    month,
    SUM(CASE WHEN prev_mrr = 0         THEN delta ELSE 0 END) AS new_mrr,
    SUM(CASE WHEN delta > 0
              AND prev_mrr > 0         THEN delta ELSE 0 END) AS expansion_mrr,
    SUM(CASE WHEN delta < 0
              AND current_mrr > 0      THEN delta ELSE 0 END) AS contraction_mrr,
    SUM(CASE WHEN current_mrr = 0      THEN -prev_mrr ELSE 0 END) AS churned_mrr,
    SUM(delta)                                                 AS net_mrr_change
FROM mrr_change
GROUP BY 1
ORDER BY 1 DESC;


-- ------------------------------------------------------------
-- QUERY 3: Cohort retention table — month 1 to month 12
-- ------------------------------------------------------------
-- Hypothesis: Month 3 is the critical drop-off point —
-- customers who don't engage in first 90 days rarely renew.
--
-- Output use: Slide 3 — Root Cause Analysis
-- Power BI use: Cohort heatmap (pivot this output)
-- ------------------------------------------------------------

WITH cohort_base AS (
    SELECT
        customer_id,
        DATE_TRUNC('month', first_purchase_date) AS cohort_month
    FROM customers
),
cohort_activity AS (
    SELECT
        cb.cohort_month,
        DATE_TRUNC('month', s.period_start)       AS activity_month,
        COUNT(DISTINCT cb.customer_id)             AS active_customers
    FROM cohort_base cb
    JOIN subscriptions s ON cb.customer_id = s.customer_id
    GROUP BY 1, 2
),
cohort_size AS (
    SELECT cohort_month, COUNT(*) AS total
    FROM cohort_base
    GROUP BY 1
)
SELECT
    ca.cohort_month,
    cs.total                                       AS cohort_size,
    DATEDIFF('month', ca.cohort_month,
             ca.activity_month)                    AS month_number,
    ca.active_customers,
    ROUND(ca.active_customers * 100.0 / cs.total, 1) AS retention_pct
FROM cohort_activity ca
JOIN cohort_size cs ON ca.cohort_month = cs.cohort_month
ORDER BY ca.cohort_month, month_number;


-- ============================================================
-- HYPOTHESIS H2: DOWNGRADES
-- ============================================================


-- ------------------------------------------------------------
-- QUERY 4: Downgrade rate and revenue lost per tier
-- ------------------------------------------------------------
-- Hypothesis: Pro → Starter downgrades are frequent and
-- disproportionately triggered by billing cycle end.
--
-- Output use: Slide 2 — Key Findings (contraction_mrr driver)
-- Power BI use: Bar chart — MRR lost by downgrade path
-- ------------------------------------------------------------

WITH plan_changes AS (
    SELECT
        customer_id,
        plan_tier                               AS new_plan,
        LAG(plan_tier) OVER (
            PARTITION BY customer_id
            ORDER BY period_start
        )                                       AS prev_plan,
        monthly_amount                          AS new_mrr,
        LAG(monthly_amount) OVER (
            PARTITION BY customer_id
            ORDER BY period_start
        )                                       AS prev_mrr,
        period_start                            AS change_date
    FROM subscriptions
)
SELECT
    DATE_TRUNC('month', change_date)            AS month,
    prev_plan,
    new_plan,
    COUNT(*)                                    AS downgrade_count,
    SUM(prev_mrr - new_mrr)                     AS mrr_lost
FROM plan_changes
WHERE new_mrr < prev_mrr
  AND prev_plan IS NOT NULL
GROUP BY 1, 2, 3
ORDER BY mrr_lost DESC;


-- ============================================================
-- HYPOTHESIS H3: FAILED UPSELL OPPORTUNITIES
-- ============================================================


-- ------------------------------------------------------------
-- QUERY 5: High-usage Starter accounts never upgraded
-- ------------------------------------------------------------
-- Hypothesis: High-usage Starter accounts exist but are never
-- contacted for upgrade — revenue left on the table.
--
-- Output use: Slide 4 — Recommendation R2 (upsell programme)
-- Power BI use: Table — CSM upsell candidate list
-- Note: Multiply count × (Pro MRR − Starter MRR) = opportunity
-- ------------------------------------------------------------

SELECT
    c.customer_id,
    c.company_name,
    c.customer_segment,
    s.plan_tier,
    s.monthly_amount,
    COUNT(e.event_id)                          AS monthly_events,
    MAX(e.event_date)                          AS last_active,
    DATEDIFF('day', c.first_purchase_date,
             CURRENT_DATE)                     AS tenure_days
FROM customers c
JOIN subscriptions s
    ON  c.customer_id = s.customer_id
    AND s.status = 'active'
JOIN events e
    ON  c.customer_id = e.customer_id
    AND e.event_date >= CURRENT_DATE - INTERVAL '30 days'
WHERE s.plan_tier = 'Starter'
GROUP BY 1, 2, 3, 4, 5, 8
HAVING COUNT(e.event_id) > 500            -- usage threshold for upsell signal
   AND DATEDIFF('day', c.first_purchase_date,
                CURRENT_DATE) > 90         -- exclude brand new accounts
ORDER BY monthly_events DESC;


-- ============================================================
-- HYPOTHESIS H4: BILLING ERRORS / INVOLUNTARY CHURN
-- ============================================================


-- ------------------------------------------------------------
-- QUERY 6: Invoice failure and overdue payment analysis
-- ------------------------------------------------------------
-- Hypothesis: 5–8% of invoices are failing silently —
-- customers haven't churned intentionally, billing is broken.
--
-- Output use: Slide 4 — Recommendation R3 (dunning workflow)
-- Power BI use: KPI card — % failed invoices by month
-- ------------------------------------------------------------

SELECT
    DATE_TRUNC('month', i.due_date)             AS month,
    i.payment_status,
    COUNT(*)                                    AS invoice_count,
    SUM(i.amount)                               AS revenue_at_risk,
    ROUND(COUNT(*) * 100.0 /
        SUM(COUNT(*)) OVER (
            PARTITION BY DATE_TRUNC('month', i.due_date)
        ), 2)                                   AS status_pct
FROM invoices i
WHERE i.due_date >= CURRENT_DATE - INTERVAL '6 months'
GROUP BY 1, 2
ORDER BY 1 DESC, revenue_at_risk DESC;


-- ============================================================
-- HYPOTHESIS H5: DELAYED RENEWALS
-- ============================================================


-- ------------------------------------------------------------
-- QUERY 7: Renewal delay and late renewal rate
-- ------------------------------------------------------------
-- Hypothesis: Renewals are happening but 15–20 days late on
-- average — creating false churn signals in reporting.
--
-- Output use: Slide 3 — Root Cause (renewal lag insight)
-- Power BI use: Avg delay trend line by month
-- ------------------------------------------------------------

WITH renewals AS (
    SELECT
        s1.customer_id,
        s1.end_date                             AS expected_renewal,
        MIN(s2.start_date)                      AS actual_renewal,
        DATEDIFF('day', s1.end_date,
                 MIN(s2.start_date))            AS renewal_delay_days
    FROM subscriptions s1
    JOIN subscriptions s2
        ON  s1.customer_id = s2.customer_id
        AND s2.start_date > s1.end_date
        AND s2.start_date <= s1.end_date + INTERVAL '60 days'
    WHERE s1.status = 'expired'
    GROUP BY s1.customer_id, s1.end_date
)
SELECT
    DATE_TRUNC('month', expected_renewal)       AS month,
    COUNT(*)                                    AS renewals_total,
    SUM(CASE WHEN renewal_delay_days > 7
             THEN 1 ELSE 0 END)                 AS late_renewals,
    ROUND(AVG(renewal_delay_days), 1)           AS avg_delay_days,
    ROUND(MAX(renewal_delay_days), 1)           AS max_delay_days
FROM renewals
GROUP BY 1
ORDER BY 1 DESC;


-- ============================================================
-- COMPOSITE RISK SCORING (ALL HYPOTHESES)
-- ============================================================


-- ------------------------------------------------------------
-- QUERY 8: At-risk account scoring — composite leakage signal
-- ------------------------------------------------------------
-- Combines all leakage signals into a single risk score per
-- account. This is the feature matrix exported to Python for
-- the Random Forest churn prediction model.
--
-- Output use: Python model input (cloudtrack_churn_model.py)
-- Power BI use: At-risk account table with risk_flag slicer
-- CSV export: cloudtrack_at_risk_accounts.csv
-- ------------------------------------------------------------

SELECT
    c.customer_id,
    c.company_name,
    s.plan_tier,
    s.monthly_amount,

    -- Feature 1: days since last active event (inactivity signal)
    DATEDIFF('day', MAX(e.event_date),
             CURRENT_DATE)                      AS days_since_active,

    -- Feature 2: failed invoices in last 90 days (billing risk)
    COUNT(DISTINCT CASE
        WHEN i.payment_status = 'failed'
        THEN i.invoice_id END)                  AS failed_invoices,

    -- Feature 3: support ticket volume (dissatisfaction proxy)
    COUNT(DISTINCT CASE
        WHEN e.event_type = 'support_ticket'
        THEN e.event_id END)                    AS support_tickets,

    -- Feature 4: feature usage events in last 30 days (engagement)
    COUNT(DISTINCT CASE
        WHEN e.event_type = 'feature_use'
        THEN e.event_id END)                    AS feature_events_30d,

    -- Feature 5: tenure in months (early-stage risk indicator)
    DATEDIFF('month', c.first_purchase_date,
             CURRENT_DATE)                      AS tenure_months,

    -- Composite risk flag (threshold-based, pre-model heuristic)
    CASE
        WHEN DATEDIFF('day', MAX(e.event_date), CURRENT_DATE) > 21
          OR COUNT(DISTINCT CASE
               WHEN i.payment_status = 'failed'
               THEN i.invoice_id END) >= 2
        THEN 'High'
        WHEN DATEDIFF('day', MAX(e.event_date), CURRENT_DATE) > 10
        THEN 'Medium'
        ELSE 'Low'
    END                                         AS risk_flag

FROM customers c
JOIN subscriptions s
    ON  c.customer_id = s.customer_id
    AND s.status = 'active'
LEFT JOIN events e
    ON  c.customer_id = e.customer_id
    AND e.event_date >= CURRENT_DATE - INTERVAL '30 days'
LEFT JOIN invoices i
    ON  c.customer_id = i.customer_id
    AND i.due_date >= CURRENT_DATE - INTERVAL '90 days'
GROUP BY
    c.customer_id,
    c.company_name,
    s.plan_tier,
    s.monthly_amount,
    c.first_purchase_date
ORDER BY days_since_active DESC;


-- ============================================================
-- END OF QUERY BANK
-- Author  : Rohit Sardar
-- Contact : sardarrohit1808@gmail.com
-- LinkedIn: linkedin.com/in/rohit-sardar-a3762b287
-- GitHub  : github.com/rohit-sardar18
-- ============================================================

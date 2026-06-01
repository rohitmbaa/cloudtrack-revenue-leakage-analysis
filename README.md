# CloudTrack — Revenue Leakage Analysis
### PwC-style Consulting Case Study · Rohit Sardar · IIM Kashipur MBA

---

## Project Overview

A self-initiated consulting case study modelled on PwC's Revenue Analytics practice. The project diagnoses and quantifies **₹17.9M in annualised revenue leakage** across a fictional SaaS company (CloudTrack) using SQL, Python ML, and structured consulting methodology.

**Five leakage hypotheses investigated:**
- **H1 — Churn:** Behavioural drivers of voluntary churn
- **H2 — Downgrades:** MRR contraction patterns at billing cycle end
- **H3 — Upsell Gap:** High-usage accounts never converted to a higher tier
- **H4 — Billing Failures:** Involuntary churn caused by silent invoice failures
- **H5 — Renewal Delays:** Late renewals creating false churn signals in reporting

---

## Key Findings

| Finding | Metric |
|---------|--------|
| Overall churn rate | 37.2% |
| #1 churn driver | Inactivity (33.8% feature importance) |
| High-risk accounts | 98 of 500 (20%) |
| MRR at high risk | ₹1.49M/month |
| Annualised exposure | ₹17.9M |
| Model AUC (Random Forest) | 0.76 (5-fold CV) |

---

## Repository Structure

```
cloudtrack-revenue-leakage/
│
├── cloudtrack_queries.sql          # SQL Query Bank (8 queries, 5 hypotheses)
├── cloudtrack_churn_model.py       # Churn Prediction Model (LR + Random Forest)
├── cloudtrack_at_risk_accounts.csv # Scored account list (Power BI ready)
├── CloudTrack_Revenue_Leakage_Rohit_Sardar.pptx  # Recommendation deck
└── README.md
```

---

## Deliverables

### 1. SQL Query Bank (`cloudtrack_queries.sql`)
8 production-ready queries in PostgreSQL / BigQuery dialect across 4 tables:
`customers`, `subscriptions`, `invoices`, `events`

| Query | Hypothesis | Power BI Use |
|-------|-----------|--------------|
| Q1: Monthly churn rate by plan tier | H1 | Line chart — churn trend |
| Q2: MRR waterfall (new/expansion/contraction/churn) | H1 | Waterfall chart — CFO dashboard |
| Q3: Cohort retention table M1–M12 | H1 | Cohort heatmap |
| Q4: Downgrade rate and MRR lost | H2 | Bar chart — contraction driver |
| Q5: High-usage Starter accounts (upsell candidates) | H3 | CSM upsell list |
| Q6: Invoice failure and overdue payment analysis | H4 | KPI card — % failed invoices |
| Q7: Renewal delay and late renewal rate | H5 | Avg delay trend line |
| Q8: Composite at-risk account scoring | All | At-risk table with risk slicer |

### 2. Churn Prediction Model (`cloudtrack_churn_model.py`)
- **Feature matrix:** 10 engineered features from Q8 output
- **Model 1:** Logistic Regression — interpretable, preferred for deck
- **Model 2:** Random Forest — AUC 0.76, used for production scoring
- **Outputs:** Feature importance chart, ROC curve, churn score distribution, MRR-at-risk by tier

```
Top 5 Churn Drivers:
  #1  Inactivity (days since last active)     33.8%
  #2  Feature usage — last 30 days            18.5%
  #3  Customer tenure                         12.0%
  #4  Low usage flag (<100 events/month)      12.0%
  #5  Monthly contract value                  11.2%
```

### 3. At-Risk Account List (`cloudtrack_at_risk_accounts.csv`)
500 accounts scored with churn probability and risk tier (Low / Medium / High).
Import directly into Power BI for the CFO dashboard.

### 4. Recommendation Deck (`CloudTrack_Revenue_Leakage_Rohit_Sardar.pptx`)
7-slide PwC-style deck covering executive summary, methodology, model results, root cause analysis, and 4 prioritised recommendations with estimated ARR impact.

| Recommendation | Estimated Impact |
|---------------|-----------------|
| R1: CSM Early-Warning Trigger (inactive >14d) | Save ~₹3.0M ARR |
| R2: Starter → Pro Upsell Programme | Add ~₹1.2M ARR |
| R3: Dunning Workflow Automation | Recover ~₹0.8M ARR |
| R4: Month-3 Onboarding Intensive | Reduce churn ~15% |
| **Total addressable recovery** | **~₹5.0M+ ARR** |

---

## How to Run

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn matplotlib

# 2. Run the churn model (generates charts + scored CSV)
python cloudtrack_churn_model.py

# Outputs:
#   cloudtrack_churn_model_charts.png   ← 4 charts for the deck
#   cloudtrack_at_risk_accounts.csv     ← Power BI import ready
```

The SQL queries run against any PostgreSQL or BigQuery instance with the schema defined at the top of `cloudtrack_queries.sql`.

---

## Tech Stack

| Layer | Tools |
|-------|-------|
| Data & SQL | PostgreSQL, BigQuery |
| ML & Analysis | Python, scikit-learn, pandas, numpy |
| Visualisation | matplotlib |
| Presentation | PowerPoint (pptxgenjs) |
| Dashboard | Power BI (CSV import) |

---

## Methodology Note

All data is **synthetic**, generated to reflect realistic SaaS churn dynamics. The methodology mirrors PwC's Revenue Analytics practice: hypothesis-driven problem decomposition, feature engineering from operational data, dual-model approach (interpretable + accurate), and structured recommendation delivery.

---

## Author

**Rohit Sardar**  
MBA — IIM Kashipur  
📧 sardarrohit1808@gmail.com  
🔗 [linkedin.com/in/rohit-sardar-a3762b287](https://linkedin.com/in/rohit-sardar-a3762b287)  
💻 [github.com/rohit-sardar18](https://github.com/rohit-sardar18)

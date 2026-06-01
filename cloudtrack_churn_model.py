"""
CloudTrack Revenue Leakage Analysis
=====================================
Deliverable 3: Churn Prediction Model
Author: Rohit Sardar | IIM Kashipur MBA | PwC-style Consulting Case Study

Methodology:
  - Feature matrix sourced from SQL Query 8 (at-risk account scoring)
  - Models: Logistic Regression (interpretable) + Random Forest (accuracy)
  - Output: Top 5 churn drivers, at-risk account list, model evaluation report
  - Format: PwC working paper style — every output labelled for deck use
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────
# STEP 1: GENERATE SYNTHETIC FEATURE MATRIX
# (Mirrors output of SQL Query 8)
# In production: replace with pd.read_csv("query8_output.csv")
# ─────────────────────────────────────────────

N = 500  # 500 accounts

plan_tiers   = np.random.choice(["Starter", "Pro", "Enterprise"],
                                 N, p=[0.50, 0.35, 0.15])
segments     = np.random.choice(["SMB", "Mid-Market", "Enterprise"],
                                 N, p=[0.55, 0.30, 0.15])
tenure       = np.random.randint(1, 36, N)          # months
monthly_amt  = np.where(plan_tiers == "Starter",
                   np.random.randint(2000, 6000, N),
               np.where(plan_tiers == "Pro",
                   np.random.randint(6000, 20000, N),
                   np.random.randint(20000, 80000, N)))

days_inactive     = np.random.exponential(12, N).astype(int)
failed_invoices   = np.random.poisson(0.3, N)
support_tickets   = np.random.poisson(1.5, N)
feature_events    = np.random.poisson(300, N)
feature_events    = np.where(days_inactive > 20,
                             feature_events // 4, feature_events)

# Churn label — correlated with risk signals
churn_prob = (
    0.05
    + 0.025 * days_inactive
    + 0.15  * failed_invoices
    + 0.008 * support_tickets
    - 0.0001 * feature_events
    - 0.003  * tenure
    + np.where(plan_tiers == "Starter", 0.10, 0)
    + np.where(segments   == "SMB",     0.05, 0)
)
churn_prob   = np.clip(churn_prob, 0, 1)
churn_label  = (np.random.rand(N) < churn_prob).astype(int)

df = pd.DataFrame({
    "customer_id"       : [f"CUST-{i:04d}" for i in range(N)],
    "plan_tier"         : plan_tiers,
    "customer_segment"  : segments,
    "monthly_amount"    : monthly_amt,
    "days_since_active" : days_inactive,
    "failed_invoices"   : failed_invoices,
    "support_tickets"   : support_tickets,
    "feature_events_30d": feature_events,
    "tenure_months"     : tenure,
    "churned"           : churn_label,
})

print("=" * 60)
print("CLOUDTRACK REVENUE LEAKAGE ANALYSIS")
print("Deliverable 3: Churn Prediction Model")
print("=" * 60)
print(f"\nDataset: {N} active accounts  |  "
      f"Churn rate: {churn_label.mean()*100:.1f}%")
print(f"MRR at risk (churned accounts): "
      f"₹{df[df.churned==1].monthly_amount.sum():,.0f}/month\n")

# ─────────────────────────────────────────────
# STEP 2: FEATURE ENGINEERING
# ─────────────────────────────────────────────

df["is_starter"]    = (df["plan_tier"] == "Starter").astype(int)
df["is_smb"]        = (df["customer_segment"] == "SMB").astype(int)
df["low_usage"]     = (df["feature_events_30d"] < 100).astype(int)
df["high_risk_inv"] = (df["failed_invoices"] >= 2).astype(int)

FEATURES = [
    "days_since_active",
    "failed_invoices",
    "support_tickets",
    "feature_events_30d",
    "tenure_months",
    "monthly_amount",
    "is_starter",
    "is_smb",
    "low_usage",
    "high_risk_inv",
]

X = df[FEATURES]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────
# STEP 3: MODEL 1 — LOGISTIC REGRESSION
# (Interpretable — preferred for PwC deck)
# ─────────────────────────────────────────────

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train_sc, y_train)

lr_preds = lr.predict(X_test_sc)
lr_proba = lr.predict_proba(X_test_sc)[:, 1]
lr_auc   = roc_auc_score(y_test, lr_proba)
lr_cv    = cross_val_score(lr, X_train_sc, y_train,
                           cv=5, scoring="roc_auc").mean()

print("─" * 60)
print("MODEL 1: Logistic Regression (Interpretable)")
print("─" * 60)
print(classification_report(y_test, lr_preds,
      target_names=["Retained", "Churned"]))
print(f"ROC-AUC (test) : {lr_auc:.3f}")
print(f"ROC-AUC (5-CV) : {lr_cv:.3f}")

# ─────────────────────────────────────────────
# STEP 4: MODEL 2 — RANDOM FOREST
# (Higher accuracy — used for scoring)
# ─────────────────────────────────────────────

rf = RandomForestClassifier(n_estimators=200, max_depth=6,
                             random_state=42, class_weight="balanced")
rf.fit(X_train, y_train)

rf_preds = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]
rf_auc   = roc_auc_score(y_test, rf_proba)
rf_cv    = cross_val_score(rf, X, y, cv=5, scoring="roc_auc").mean()

print("\n" + "─" * 60)
print("MODEL 2: Random Forest (Production Scoring)")
print("─" * 60)
print(classification_report(y_test, rf_preds,
      target_names=["Retained", "Churned"]))
print(f"ROC-AUC (test) : {rf_auc:.3f}")
print(f"ROC-AUC (5-CV) : {rf_cv:.3f}")

# ─────────────────────────────────────────────
# STEP 5: TOP 5 CHURN DRIVERS (KEY FINDING)
# ─────────────────────────────────────────────

importances = pd.Series(rf.feature_importances_, index=FEATURES)
importances = importances.sort_values(ascending=False)

print("\n" + "─" * 60)
print("TOP 5 CHURN DRIVERS  (for Slide 4 — Recommendations)")
print("─" * 60)
for i, (feat, score) in enumerate(importances.head(5).items(), 1):
    label = {
        "days_since_active" : "Days since last active (inactivity)",
        "failed_invoices"   : "Failed invoice count (billing failure)",
        "support_tickets"   : "Support ticket volume (dissatisfaction)",
        "feature_events_30d": "Feature usage in last 30 days (low engagement)",
        "tenure_months"     : "Customer tenure (early-stage risk)",
        "monthly_amount"    : "Monthly contract value",
        "is_starter"        : "On Starter plan (lower switching cost)",
        "is_smb"            : "SMB segment (price sensitivity)",
        "low_usage"         : "Low usage flag (<100 events/month)",
        "high_risk_inv"     : "2+ failed invoices (involuntary churn risk)",
    }.get(feat, feat)
    print(f"  #{i}  {label:<45}  {score*100:.1f}%")

# ─────────────────────────────────────────────
# STEP 6: AT-RISK ACCOUNT LIST (HIGH PRIORITY)
# ─────────────────────────────────────────────

df["churn_probability"] = rf.predict_proba(X)[:, 1]
df["risk_tier"] = pd.cut(
    df["churn_probability"],
    bins=[0, 0.35, 0.65, 1.0],
    labels=["Low", "Medium", "High"]
)

at_risk = (df[df["risk_tier"] == "High"]
           .sort_values("churn_probability", ascending=False)
           .head(20))

print("\n" + "─" * 60)
print("TOP 20 AT-RISK ACCOUNTS  (CSM intervention list)")
print("─" * 60)
print(at_risk[[
    "customer_id", "plan_tier", "customer_segment",
    "monthly_amount", "days_since_active",
    "failed_invoices", "churn_probability"
]].to_string(index=False))

mrr_at_risk = df[df["risk_tier"] == "High"]["monthly_amount"].sum()
print(f"\nTotal MRR at High risk: ₹{mrr_at_risk:,.0f}/month"
      f"  (₹{mrr_at_risk*12:,.0f} annualised)")

# ─────────────────────────────────────────────
# STEP 7: VISUALISATIONS (4 charts for deck)
# ─────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("CloudTrack Revenue Leakage — Churn Model Output\n"
             "PwC-style Consulting Case Study | Rohit Sardar",
             fontsize=13, fontweight="bold", y=1.01)

BLUE   = "#185FA5"
CORAL  = "#D85A30"
TEAL   = "#1D9E75"
GRAY   = "#888780"
LGRAY  = "#F1EFE8"

# Chart 1: Feature Importance
ax1 = axes[0, 0]
top5 = importances.head(5)
short_labels = [
    "Inactivity (days)",
    "Failed invoices",
    "Support tickets",
    "Feature usage",
    "Tenure (months)",
]
bars = ax1.barh(short_labels[::-1], top5.values[::-1] * 100,
                color=BLUE, height=0.6)
ax1.set_xlabel("Feature importance (%)", fontsize=10)
ax1.set_title("Top 5 churn drivers", fontweight="bold", fontsize=11)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_facecolor("white")
for bar, val in zip(bars, top5.values[::-1] * 100):
    ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
             f"{val:.1f}%", va="center", fontsize=9, color=GRAY)
ax1.set_xlim(0, top5.values.max() * 100 * 1.2)

# Chart 2: ROC Curve — both models
ax2 = axes[0, 1]
for proba, auc, label, color in [
    (lr_proba, lr_auc, f"Logistic Regression (AUC={lr_auc:.2f})", TEAL),
    (rf_proba, rf_auc, f"Random Forest (AUC={rf_auc:.2f})",        BLUE),
]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax2.plot(fpr, tpr, color=color, lw=2, label=label)
ax2.plot([0, 1], [0, 1], "--", color=LGRAY, lw=1)
ax2.set_xlabel("False positive rate", fontsize=10)
ax2.set_ylabel("True positive rate", fontsize=10)
ax2.set_title("ROC curve — model comparison", fontweight="bold", fontsize=11)
ax2.legend(fontsize=9, frameon=False)
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_facecolor("white")

# Chart 3: Churn probability distribution by plan tier
ax3 = axes[1, 0]
for tier, color in [("Starter", CORAL), ("Pro", BLUE), ("Enterprise", TEAL)]:
    subset = df[df["plan_tier"] == tier]["churn_probability"]
    ax3.hist(subset, bins=20, alpha=0.65, label=tier,
             color=color, edgecolor="white")
ax3.set_xlabel("Churn probability score", fontsize=10)
ax3.set_ylabel("Number of accounts", fontsize=10)
ax3.set_title("Churn score distribution by plan tier",
              fontweight="bold", fontsize=11)
ax3.legend(fontsize=9, frameon=False)
ax3.spines[["top", "right"]].set_visible(False)
ax3.set_facecolor("white")

# Chart 4: MRR at risk by risk tier
ax4 = axes[1, 1]
risk_mrr = (df.groupby("risk_tier", observed=True)["monthly_amount"]
              .sum()
              .reindex(["Low", "Medium", "High"]))
colors_bar = [TEAL, "#EF9F27", CORAL]
b = ax4.bar(risk_mrr.index, risk_mrr.values / 1e6,
            color=colors_bar, width=0.5, edgecolor="white")
ax4.set_ylabel("Monthly MRR (₹ millions)", fontsize=10)
ax4.set_title("MRR at risk by risk tier", fontweight="bold", fontsize=11)
ax4.spines[["top", "right"]].set_visible(False)
ax4.set_facecolor("white")
for bar, val in zip(b, risk_mrr.values):
    ax4.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.02,
             f"₹{val/1e6:.1f}M", ha="center", fontsize=9,
             fontweight="bold", color=GRAY)

plt.tight_layout()
plt.savefig("/mnt/user-data/outputs/cloudtrack_churn_model_charts.png",
            dpi=150, bbox_inches="tight", facecolor="white")
print("\n✓  Charts saved: cloudtrack_churn_model_charts.png")

# ─────────────────────────────────────────────
# STEP 8: EXPORT AT-RISK LIST FOR POWER BI
# ─────────────────────────────────────────────

export_cols = [
    "customer_id", "plan_tier", "customer_segment",
    "monthly_amount", "days_since_active", "failed_invoices",
    "support_tickets", "feature_events_30d", "tenure_months",
    "churn_probability", "risk_tier"
]
df[export_cols].to_csv(
    "/mnt/user-data/outputs/cloudtrack_at_risk_accounts.csv",
    index=False
)
print("✓  At-risk account list saved: cloudtrack_at_risk_accounts.csv")
print("   → Import this CSV into Power BI for the CFO dashboard\n")

print("─" * 60)
print("CONSULTING SUMMARY  (for Slide 3 — Root Cause Analysis)")
print("─" * 60)
h = df[df["risk_tier"] == "High"]
print(f"  High-risk accounts   : {len(h)} of {N} "
      f"({len(h)/N*100:.0f}%)")
print(f"  MRR at high risk     : ₹{h.monthly_amount.sum():,.0f}/month")
print(f"  Avg days inactive    : {h.days_since_active.mean():.0f} days")
print(f"  Avg failed invoices  : {h.failed_invoices.mean():.1f}")
print(f"  Dominant plan tier   : "
      f"{h.plan_tier.value_counts().index[0]}")
print(f"  Dominant segment     : "
      f"{h.customer_segment.value_counts().index[0]}")
print(f"\n  Model AUC (RF)       : {rf_auc:.3f}  — "
      f"{'Strong' if rf_auc > 0.80 else 'Acceptable'} predictive power")
print("─" * 60)
print("\nAll outputs ready for Power BI dashboard and recommendation deck.")

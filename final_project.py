# =====================================================================
# ACM 465 · Artificial Intelligence · Term Project (Final Submission)
# FinTech Credit Pricing & Default Risk System (Lending Club Dataset)
#
# End-to-End Unified Pipeline (Strict Leakage Control, Chronological Split):
#   1. Data Loading, Resolved-Loan Filter, Whitelisted Origination Features
#      & Chronological Train (60%) / Validation (15%) / Test (25%) Split
#   2. Task A — Historical Interest Rate Prediction (int_rate):
#      Baseline, Linear Regression, Decision Tree, Random Forest,
#      Keras Neural Network (MLP), HGBR (Unweighted) vs HGBR (Time-Decay)
#      + Illustrative 8%-18% Guardrail Check & 3-Profile Stress Test
#   3. Task B — Default Risk Classification (Is_Default):
#      Baseline, k-NN (Week 7), HGBC with Validation-Based Threshold Analysis
#      (ROC-AUC, PR-AUC, Precision, Recall, F1, FPR)
#   4. Unsupervised Borrower Segmentation (K-Means Elbow/Silhouette + K=4 + PCA)
#   5. TF-IDF RAG Retrieval & Prompt Construction (Failure Mode & Guard Audit)
#   6. Responsible AI: Data-Level Chi-Square Checks + Model-Level Fairness
#      Audit (Recall, FPR, Alert Rate by home_ownership)
#
# Required Inputs  : project_loans.csv, project_notes.csv (50,000 real loans)
# Generated Outputs (all 300 DPI, 100% consistent with this script):
#   - final_acm465_comparison.png  (Model Benchmark & Default Trade-off)
#   - final_hgbr_diagnostics.png   (Final HGBR Actual vs Predicted & Residuals)
#   - final_mlp_loss_curve.png     (Current 66-feature Keras MLP Loss Curve)
#   - final_pca_clusters.png       (K-Means K=4 PCA Projection with Legend)
#   - prompt_medical.txt, prompt_ceo.txt, prompt_blocked.txt
# =====================================================================

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    silhouette_score,
)

# ---------------------------------------------------------------------
# 1 · DATA LOADING, RESOLVED-LOAN FILTER & WHITELISTED FEATURES
# ---------------------------------------------------------------------
if not os.path.exists("project_loans.csv"):
    raise FileNotFoundError(
        "project_loans.csv not found. Run prepare_project_data.py first."
    )

loans = pd.read_csv("project_loans.csv", parse_dates=["issue_d"], low_memory=False)
if os.path.exists("project_notes.csv"):
    notes = pd.read_csv("project_notes.csv")
    df = loans.merge(notes[["id", "desc"]], on="id", how="left", validate="one_to_one")
else:
    df = loans.copy()
    if "desc" not in df.columns:
        df["desc"] = ""

# Keep ONLY resolved loans so ongoing/current loans are never mislabeled as 0
df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
df = (
    df.dropna(subset=["issue_d", "int_rate"])
    .sort_values("issue_d", kind="mergesort")
    .reset_index(drop=True)
)

# Parse string-formatted numeric fields
df["term"] = df["term"].astype(str).str.extract(r"(\d+)", expand=False).astype(float)
df["emp_length"] = (
    df["emp_length"].astype(str)
    .str.replace("< 1", "0", regex=False)
    .str.extract(r"(\d+)", expand=False)
    .astype(float)
)
df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0
df["Is_Default"] = (df["loan_status"] == "Charged Off").astype(int)

# Origination-time financial ratios (constructed strictly from application fields)
df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"].clip(lower=1) + 1.0)
df["revol_to_income"] = df["revol_bal"] / (df["annual_inc"].clip(lower=1) + 1.0)
df["open_to_total_acc"] = df["open_acc"] / (df["total_acc"].clip(lower=0) + 1.0)
df["util_gap"] = df["revol_util"] - df["bc_util"]
if "num_bc_sats" in df.columns and "total_bc_limit" in df.columns:
    df["bc_limit_per_acc"] = df["total_bc_limit"] / (df["num_bc_sats"].clip(lower=0) + 1.0)
if "tot_hi_cred_lim" in df.columns and "tot_cur_bal" in df.columns:
    df["credit_line_utilization"] = df["tot_cur_bal"] / (df["tot_hi_cred_lim"].clip(lower=1) + 1.0)
df["recent_inq_flag"] = (df["inq_last_6mths"] > 0).astype(float)

# Clean borrower text descriptions once so non-empty note counts are verified
clean_desc = (
    df["desc"].fillna("").astype(str)
    .str.replace(r"Borrower added on \d{2}/\d{2}/\d{2}\s*>\s*", "", regex=True)
    .str.replace(r"<br\s*/?>|&quot;|&amp;", " ", regex=True)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)
non_empty_notes = int((clean_desc.str.len() > 0).sum())

# EXPLICIT WHITELIST of origination-time numeric/engineered features for Task A.
# Guarantees post-loan fields (total_pymnt, recoveries, out_prncp, etc.)
# and Task A pricing proxies (grade, sub_grade, installment) can NEVER enter.
ORIGINATION_NUM_WHITELIST = [
    # Core loan & borrower application attributes
    "loan_amnt", "term", "annual_inc", "dti", "emp_length", "fico_avg",
    # Credit bureau history available at application time
    "inq_last_6mths", "delinq_2yrs", "pub_rec", "revol_bal", "revol_util",
    "open_acc", "num_sats", "total_acc", "mort_acc", "acc_open_past_24mths",
    "bc_util", "tot_cur_bal", "total_bc_limit", "mo_sin_old_rev_tl_op",
    "num_bc_sats", "mths_since_last_delinq", "mths_since_last_record",
    "mths_since_last_major_derog", "mths_since_recent_bc",
    "mths_since_recent_bc_dlq", "mths_since_recent_inq",
    "mths_since_recent_revol_delinq", "collections_12_mths_ex_med",
    "acc_now_delinq", "tot_coll_amt", "total_rev_hi_lim", "avg_cur_bal",
    "bc_open_to_buy", "chargeoff_within_12_mths", "delinq_amnt",
    "mo_sin_old_il_acct", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl",
    "num_accts_ever_120_pd", "num_actv_bc_tl", "num_actv_rev_tl",
    "num_bc_tl", "num_il_tl", "num_op_rev_tl", "num_rev_accts",
    "num_rev_tl_bal_gt_0", "num_tl_120dpd_2m", "num_tl_30dpd",
    "num_tl_90g_dpd_24m", "num_tl_op_past_12m", "pct_tl_nvr_dlq",
    "percent_bc_gt_75", "pub_rec_bankruptcies", "tax_liens",
    "total_bal_ex_mort", "total_il_high_credit_limit",
    # Engineered origination-time financial ratios
    "loan_to_income", "revol_to_income", "open_to_total_acc",
    "util_gap", "bc_limit_per_acc", "credit_line_utilization", "recent_inq_flag",
]
# Note: funded_amnt and tot_hi_cred_lim are excluded as raw features (|r| > 0.90 collinearity)
reg_num = [c for c in ORIGINATION_NUM_WHITELIST if c in df.columns]

# For Task B (Default risk at loan approval), approved pricing terms (int_rate, installment) are known
clf_extra = [c for c in ["int_rate", "installment"] if c in df.columns]
clf_num = reg_num + clf_extra

# Defensive assertion: verify zero post-loan columns in either feature list
FORBIDDEN_LEAKAGE = {
    "grade", "sub_grade", "loan_status", "Is_Default", "total_pymnt",
    "total_pymnt_inv", "total_rec_prncp", "total_rec_int", "recoveries",
    "collection_recovery_fee", "last_pymnt_amnt", "out_prncp", "out_prncp_inv",
    "last_fico_range_high", "last_fico_range_low",
}
assert not (set(reg_num) & FORBIDDEN_LEAKAGE), "Leakage detected in Task A features!"
assert not (set(clf_num) & FORBIDDEN_LEAKAGE), "Leakage detected in Task B features!"
assert "installment" not in reg_num and "int_rate" not in reg_num, "Pricing leakage in Task A!"

# Chronological 3-way split: 60% Train / 15% Validation / 25% Untouched Test
n_total = len(df)
cut_tr = int(n_total * 0.60)
cut_val = int(n_total * 0.75)

df_tr = df.iloc[:cut_tr].reset_index(drop=True)
df_val = df.iloc[cut_tr:cut_val].reset_index(drop=True)
df_te = df.iloc[cut_val:].reset_index(drop=True)

print("=" * 80)
print(f"1 · DATASET: {n_total:,} resolved loans ({df['issue_d'].min():%Y-%m} to {df['issue_d'].max():%Y-%m})")
print(f"    Status counts       : {df['loan_status'].value_counts().to_dict()}")
print(f"    Non-empty text notes: {non_empty_notes:,} / {n_total:,} ({100.0 * non_empty_notes / n_total:.1f}%)")
print(
    f"    Chronological split : Train {len(df_tr):,} (60%) | "
    f"Val {len(df_val):,} (15%) | Test {len(df_te):,} (25%)"
)
print(
    f"    Date ranges         : Train [{df_tr['issue_d'].min():%Y-%m}..{df_tr['issue_d'].max():%Y-%m}] | "
    f"Val [{df_val['issue_d'].min():%Y-%m}..{df_val['issue_d'].max():%Y-%m}] | "
    f"Test [{df_te['issue_d'].min():%Y-%m}..{df_te['issue_d'].max():%Y-%m}]"
)
print(f"    Overall default rate: {df['Is_Default'].mean() * 100:.2f}% (Test: {df_te['Is_Default'].mean() * 100:.2f}%)")
print("    [Note] Historical resolved loans used; exact loan resolution dates are not in CSV.")
print("=" * 80)

# Safe One-Hot Encoding: fitted strictly on Training split (consistent across Val & Test)
cat_cols = ["purpose", "home_ownership", "verification_status"]
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe.fit(df_tr[cat_cols].fillna("MISSING").astype(str))
cat_names = list(ohe.get_feature_names_out(cat_cols))

def encode_cats(frame, encoder, col_names):
    arr = encoder.transform(frame[cat_cols].fillna("MISSING").astype(str))
    return pd.DataFrame(arr, columns=col_names, index=frame.index)

X_tr_cat = encode_cats(df_tr, ohe, cat_names)
X_val_cat = encode_cats(df_val, ohe, cat_names)
X_te_cat = encode_cats(df_te, ohe, cat_names)

# Time-based exponential recency weights (computed from real issue_d dates, NOT row index)
def compute_time_weights(dates, half_life_years=2.5):
    days_ago = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    years_ago = days_ago / 365.25
    return np.exp(-np.log(2.0) * years_ago / half_life_years)

# ---------------------------------------------------------------------
# 2 · TASK A: HISTORICAL INTEREST RATE PREDICTION (int_rate, %)
# ---------------------------------------------------------------------
print("\n2 · TASK A: HISTORICAL INTEREST RATE PREDICTION (int_rate, %)")
print("    Note: Models estimate Lending Club's historical pricing, not optimal economic rates.")

X_tr_reg = pd.concat([df_tr[reg_num], X_tr_cat], axis=1)
X_val_reg = pd.concat([df_val[reg_num], X_val_cat], axis=1)
X_te_reg = pd.concat([df_te[reg_num], X_te_cat], axis=1)
y_tr_reg = df_tr["int_rate"].to_numpy()
y_val_reg = df_val["int_rate"].to_numpy()
y_te_reg = df_te["int_rate"].to_numpy()

print(
    f"    Task A whitelisted features: {X_tr_reg.shape[1]} "
    f"({len(reg_num)} numeric/ratio + {len(cat_names)} one-hot; int_rate & installment excluded)"
)

# Train-only median imputation for models that cannot handle NaN natively
reg_med = X_tr_reg.median().fillna(0)
X_tr_reg_imp = X_tr_reg.fillna(reg_med)
X_val_reg_imp = X_val_reg.fillna(reg_med)
X_te_reg_imp = X_te_reg.fillna(reg_med)

reg_benchmark = []
def eval_reg(name, val_pred, test_pred):
    v_rmse = float(np.sqrt(mean_squared_error(y_val_reg, val_pred)))
    t_rmse = float(np.sqrt(mean_squared_error(y_te_reg, test_pred)))
    t_mae = float(mean_absolute_error(y_te_reg, test_pred))
    t_r2 = float(r2_score(y_te_reg, test_pred))
    t_w3 = float((np.abs(y_te_reg - test_pred) <= 3.0).mean() * 100)
    reg_benchmark.append((name, v_rmse, t_rmse, t_mae, t_r2, t_w3))
    print(
        f"    {name:30s} Val RMSE {v_rmse:5.2f} | "
        f"Test RMSE {t_rmse:5.2f} | MAE {t_mae:5.2f} | R2 {t_r2:6.3f} | ±3pp: {t_w3:4.1f}%"
    )

eval_reg(
    "Baseline (Train Mean)",
    np.full(len(y_val_reg), y_tr_reg.mean()),
    np.full(len(y_te_reg), y_tr_reg.mean()),
)

lin = LinearRegression().fit(X_tr_reg_imp, y_tr_reg)
eval_reg("Linear Regression", lin.predict(X_val_reg_imp), lin.predict(X_te_reg_imp))

dt_reg = DecisionTreeRegressor(max_depth=3, random_state=17).fit(X_tr_reg_imp, y_tr_reg)
eval_reg("Decision Tree (depth=3)", dt_reg.predict(X_val_reg_imp), dt_reg.predict(X_te_reg_imp))

rf_reg = RandomForestRegressor(
    n_estimators=200, min_samples_leaf=5, random_state=17, n_jobs=-1
).fit(X_tr_reg_imp, y_tr_reg)
eval_reg("Random Forest (200 trees)", rf_reg.predict(X_val_reg_imp), rf_reg.predict(X_te_reg_imp))

# Deep Learning (Keras MLP, Week 11 — explicit chronological validation split + saved loss plot)
nn_best_epochs = 25
nn_params = None
try:
    from tensorflow import keras
    keras.utils.set_random_seed(17)
    sc_nn = StandardScaler().fit(X_tr_reg_imp)
    y_mu, y_sd = y_tr_reg.mean(), y_tr_reg.std()
    nn = keras.Sequential([
        keras.Input(shape=(X_tr_reg_imp.shape[1],)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1),
    ])
    nn_params = int(nn.count_params())
    nn.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    hist = nn.fit(
        sc_nn.transform(X_tr_reg_imp),
        (y_tr_reg - y_mu) / y_sd,
        epochs=80,
        batch_size=256,
        validation_data=(sc_nn.transform(X_val_reg_imp), (y_val_reg - y_mu) / y_sd),
        callbacks=[stop],
        verbose=0,
    )
    tr_losses = hist.history["loss"]
    val_losses = hist.history["val_loss"]
    nn_best_epochs = int(np.argmin(val_losses)) + 1
    val_nn = nn.predict(sc_nn.transform(X_val_reg_imp), verbose=0).ravel() * y_sd + y_mu
    te_nn = nn.predict(sc_nn.transform(X_te_reg_imp), verbose=0).ravel() * y_sd + y_mu
    eval_reg("Keras Neural Network (MLP)", val_nn, te_nn)
    print(
        f"    -> Keras MLP details: {X_tr_reg_imp.shape[1]}->32->16->1 ({nn_params:,} params) | "
        f"ran {len(tr_losses)}/80 epochs | best epoch: {nn_best_epochs} | "
        f"train MSE {tr_losses[nn_best_epochs-1]:.3f}, val MSE {val_losses[nn_best_epochs-1]:.3f}"
    )

    # Save current-model MLP training vs validation loss curve (300 DPI)
    fig_mlp, ax_mlp = plt.subplots(figsize=(6.8, 3.9))
    ep_axis = np.arange(1, len(tr_losses) + 1)
    ax_mlp.plot(ep_axis, tr_losses, color="#1f77b4", linewidth=2.0, label="Training loss (MSE)")
    ax_mlp.plot(ep_axis, val_losses, color="#d97706", linewidth=2.0, label="Validation loss (MSE)")
    ax_mlp.axvline(
        nn_best_epochs, color="#6b7280", linestyle="--", linewidth=1.3,
        label=f"Best epoch ({nn_best_epochs})"
    )
    ax_mlp.set_xlabel("Epoch (max=80, EarlyStopping patience=10)", fontsize=10)
    ax_mlp.set_ylabel("Scaled MSE Loss", fontsize=10)
    ax_mlp.set_title(
        f"Keras MLP ({X_tr_reg_imp.shape[1]}→32→16→1, {nn_params:,} params): Train vs Val Loss",
        fontsize=10.5, fontweight="bold"
    )
    ax_mlp.grid(alpha=0.25)
    ax_mlp.legend(fontsize=9, frameon=True)
    plt.tight_layout()
    plt.savefig("final_mlp_loss_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig_mlp)
except ImportError:
    print("    [Info] TensorFlow not installed; skipping Keras MLP.")

# Ablation: Unweighted HGBR vs Real-Date Time-Decay Weighted HGBR
hgbr_plain = HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
    min_samples_leaf=30, l2_regularization=1.0, random_state=17,
).fit(X_tr_reg, y_tr_reg)
eval_reg("HGBR (Unweighted)", hgbr_plain.predict(X_val_reg), hgbr_plain.predict(X_te_reg))

w_tr_time = compute_time_weights(df_tr["issue_d"], half_life_years=2.5)
hgbr_time = HistGradientBoostingRegressor(
    max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
    min_samples_leaf=30, l2_regularization=1.0, random_state=17,
).fit(X_tr_reg, y_tr_reg, sample_weight=w_tr_time)
eval_reg("HGBR + Time-Decay Weights", hgbr_time.predict(X_val_reg), hgbr_time.predict(X_te_reg))

# Model selection strictly by Validation RMSE (never by Test!)
val_winner = min(reg_benchmark, key=lambda r: r[1])
winner_name = val_winner[0]
print(f"    -> Selected on VALIDATION: {winner_name} (Val RMSE {val_winner[1]:.2f})")

# Refit the EXACT validation-selected winner on full Train+Val (75%) for untouched Test
df_trval = pd.concat([df_tr, df_val], ignore_index=True)
ohe_tv = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
ohe_tv.fit(df_trval[cat_cols].fillna("MISSING").astype(str))
tv_cat_names = list(ohe_tv.get_feature_names_out(cat_cols))
X_tv_reg = pd.concat([df_trval[reg_num], encode_cats(df_trval, ohe_tv, tv_cat_names)], axis=1)
X_te_reg_tv = pd.concat([df_te[reg_num], encode_cats(df_te, ohe_tv, tv_cat_names)], axis=1)
y_tv_reg = df_trval["int_rate"].to_numpy()
tv_med = X_tv_reg.median().fillna(0)

if winner_name == "HGBR + Time-Decay Weights":
    final_reg_model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=30, l2_regularization=1.0, random_state=17,
    ).fit(X_tv_reg, y_tv_reg, sample_weight=compute_time_weights(df_trval["issue_d"], half_life_years=2.5))
    predict_final_reg = lambda X_in: final_reg_model.predict(X_in)
elif winner_name == "HGBR (Unweighted)":
    final_reg_model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=30, l2_regularization=1.0, random_state=17,
    ).fit(X_tv_reg, y_tv_reg)
    predict_final_reg = lambda X_in: final_reg_model.predict(X_in)
elif winner_name == "Random Forest (200 trees)":
    final_reg_model = RandomForestRegressor(
        n_estimators=200, min_samples_leaf=5, random_state=17, n_jobs=-1
    ).fit(X_tv_reg.fillna(tv_med), y_tv_reg)
    predict_final_reg = lambda X_in: final_reg_model.predict(X_in.fillna(tv_med))
elif winner_name == "Decision Tree (depth=3)":
    final_reg_model = DecisionTreeRegressor(max_depth=3, random_state=17).fit(
        X_tv_reg.fillna(tv_med), y_tv_reg
    )
    predict_final_reg = lambda X_in: final_reg_model.predict(X_in.fillna(tv_med))
elif winner_name == "Linear Regression":
    final_reg_model = LinearRegression().fit(X_tv_reg.fillna(tv_med), y_tv_reg)
    predict_final_reg = lambda X_in: final_reg_model.predict(X_in.fillna(tv_med))
elif winner_name == "Keras Neural Network (MLP)":
    from tensorflow import keras
    keras.utils.set_random_seed(17)
    sc_tv = StandardScaler().fit(X_tv_reg.fillna(tv_med))
    y_tv_mu, y_tv_sd = y_tv_reg.mean(), y_tv_reg.std()
    final_reg_model = keras.Sequential([
        keras.Input(shape=(X_tv_reg.shape[1],)),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1),
    ])
    final_reg_model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss="mse")
    final_reg_model.fit(
        sc_tv.transform(X_tv_reg.fillna(tv_med)),
        (y_tv_reg - y_tv_mu) / y_tv_sd,
        epochs=max(nn_best_epochs, 1),
        batch_size=256,
        verbose=0,
    )
    predict_final_reg = lambda X_in: (
        final_reg_model.predict(sc_tv.transform(X_in.fillna(tv_med)), verbose=0).ravel() * y_tv_sd + y_tv_mu
    )
else:
    mean_tv = float(y_tv_reg.mean())
    predict_final_reg = lambda X_in: np.full(len(X_in), mean_tv)

pred_final_reg = predict_final_reg(X_te_reg_tv)
fin_rmse = float(np.sqrt(mean_squared_error(y_te_reg, pred_final_reg)))
fin_mae = float(mean_absolute_error(y_te_reg, pred_final_reg))
fin_r2 = float(r2_score(y_te_reg, pred_final_reg))
fin_w3 = float((np.abs(y_te_reg - pred_final_reg) <= 3.0).mean() * 100)
print(
    f"    -> FINAL REFIT ({winner_name} on 75% Tr+Val -> Untouched Test): "
    f"RMSE {fin_rmse:.2f} | MAE {fin_mae:.2f} | R2 {fin_r2:.3f} | ±3pp: {fin_w3:.1f}%"
)

# Save Final HGBR Actual vs Predicted & Residuals diagnostic chart (300 DPI)
residuals = y_te_reg - pred_final_reg
fig_diag, ax_diag = plt.subplots(1, 2, figsize=(11.2, 4.2))
ax_diag[0].scatter(y_te_reg, pred_final_reg, s=8, alpha=0.22, color="#2b5c8f", edgecolors="none")
lo = min(float(y_te_reg.min()), float(pred_final_reg.min()))
hi = max(float(y_te_reg.max()), float(pred_final_reg.max()))
ax_diag[0].plot([lo, hi], [lo, hi], "k--", linewidth=1.4, label="Ideal (y = x)")
ax_diag[0].set_xlabel("Actual Interest Rate (%)", fontsize=10)
ax_diag[0].set_ylabel("Predicted Interest Rate (%)", fontsize=10)
ax_diag[0].set_title(f"Final Model ({winner_name}): Actual vs Predicted", fontsize=10.5, fontweight="bold")
ax_diag[0].text(
    0.04, 0.87, f"RMSE = {fin_rmse:.2f} pp\nR² = {fin_r2:.3f}",
    transform=ax_diag[0].transAxes, fontsize=9,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.9)
)
ax_diag[0].grid(alpha=0.25)

ax_diag[1].hist(residuals, bins=40, color="#2b5c8f", alpha=0.88, edgecolor="white", linewidth=0.4)
ax_diag[1].axvline(0.0, color="#b5400f", linestyle="--", linewidth=1.4, label="Zero error")
ax_diag[1].set_xlabel("Residual (Actual − Predicted, percentage points)", fontsize=10)
ax_diag[1].set_ylabel("Loan Count", fontsize=10)
ax_diag[1].set_title("Final Model Residuals (Untouched Test Set)", fontsize=10.5, fontweight="bold")
ax_diag[1].text(
    0.66, 0.84, f"Mean = {residuals.mean():+.2f} pp\nSD = {residuals.std():.2f} pp",
    transform=ax_diag[1].transAxes, fontsize=9,
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cbd5e1", alpha=0.9)
)
ax_diag[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig("final_hgbr_diagnostics.png", dpi=300, bbox_inches="tight")
plt.close(fig_diag)

# Illustrative operational pricing guardrail (8%-18% covers ~central 72% of historical rates)
actual_out = ((y_te_reg < 8.0) | (y_te_reg > 18.0)).astype(int)
warn = ((pred_final_reg < 8.0) | (pred_final_reg > 18.0)).astype(int)
tn, fp, fn, tp = confusion_matrix(actual_out, warn, labels=[0, 1]).ravel()
print(
    f"    -> Illustrative 8%-18% business guardrail: "
    f"Recall {tp / max(tp + fn, 1):.2f} | Precision {tp / max(tp + fp, 1):.2f} "
    f"(TP {tp}, FP {fp}, FN {fn})"
)

# 3-Profile Sanity / Stress Test (behavioral consistency check)
def make_profile(**overrides):
    row = tv_med.copy()
    for k, v in overrides.items():
        if k in row.index:
            row[k] = v
    row["loan_to_income"] = row["loan_amnt"] / (max(row["annual_inc"], 1.0) + 1.0)
    row["revol_to_income"] = row["revol_bal"] / (max(row["annual_inc"], 1.0) + 1.0)
    row["recent_inq_flag"] = float(row["inq_last_6mths"] > 0)
    return row

stress_df = pd.DataFrame(
    [
        make_profile(fico_avg=770, term=36, loan_amnt=10000, annual_inc=110000, dti=8.0, revol_util=15.0, inq_last_6mths=0),
        make_profile(fico_avg=695, term=36, loan_amnt=15000, annual_inc=65000, dti=18.0, revol_util=55.0, inq_last_6mths=1),
        make_profile(fico_avg=660, term=60, loan_amnt=25000, annual_inc=45000, dti=28.0, revol_util=88.0, inq_last_6mths=4),
    ],
    index=["Prime Borrower", "Average Borrower", "Subprime Borrower"],
)
stress_preds = predict_final_reg(stress_df[X_tv_reg.columns])
print("    -> Stress test (3 synthetic borrower profiles):")
for label, p in zip(stress_df.index, stress_preds):
    flag = "ALERT (Manual Review)" if (p < 8.0 or p > 18.0) else "Normal Band (8-18%)"
    print(f"       {label:20s}: {p:5.2f}%  | {flag}")

# ---------------------------------------------------------------------
# 3 · TASK B: DEFAULT RISK CLASSIFICATION (Is_Default)
# ---------------------------------------------------------------------
print("\n3 · TASK B: DEFAULT CLASSIFICATION (VALIDATION THRESHOLD SELECTION -> TEST)")

X_tr_clf = pd.concat([df_tr[clf_num], X_tr_cat], axis=1)
X_val_clf = pd.concat([df_val[clf_num], X_val_cat], axis=1)
X_te_clf = pd.concat([df_te[clf_num], X_te_cat], axis=1)
y_tr_clf = df_tr["Is_Default"].to_numpy()
y_val_clf = df_val["Is_Default"].to_numpy()
y_te_clf = df_te["Is_Default"].to_numpy()
print(
    f"    Task B whitelisted features: {X_tr_clf.shape[1]} "
    f"({len(clf_num)} numeric/ratio incl. {clf_extra} + {len(cat_names)} one-hot)"
)

clf_med = X_tr_clf.median().fillna(0)
X_tr_clf_imp = X_tr_clf.fillna(clf_med)
X_val_clf_imp = X_val_clf.fillna(clf_med)
X_te_clf_imp = X_te_clf.fillna(clf_med)

# Fit candidate classifiers on Train (60%), compare & pick threshold on Validation (15%)
knn_pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15, n_jobs=-1))
knn_pipe.fit(X_tr_clf_imp, y_tr_clf)
val_p_knn = knn_pipe.predict_proba(X_val_clf_imp)[:, 1]
te_p_knn = knn_pipe.predict_proba(X_te_clf_imp)[:, 1]

hgbc_val = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, random_state=17,
).fit(X_tr_clf, y_tr_clf)
val_p_hgbc = hgbc_val.predict_proba(X_val_clf)[:, 1]

print(
    f"    Validation model selection -> "
    f"k-NN ROC-AUC: {roc_auc_score(y_val_clf, val_p_knn):.3f} | "
    f"HGBC ROC-AUC: {roc_auc_score(y_val_clf, val_p_hgbc):.3f}, "
    f"PR-AUC: {average_precision_score(y_val_clf, val_p_hgbc):.3f}"
)

# Choose F1-optimal alert threshold strictly on Validation set
cand_thresholds = np.round(np.arange(0.10, 0.41, 0.02), 2)
val_f1s = [f1_score(y_val_clf, (val_p_hgbc >= t).astype(int), zero_division=0) for t in cand_thresholds]
best_val_thr = float(cand_thresholds[int(np.argmax(val_f1s))])
print(f"    Validation-selected alert threshold (best Val F1): thr = {best_val_thr:.2f}")

# Refit winning HGBC on Train+Val (75%) and evaluate once on untouched Test (25%)
X_tv_clf = pd.concat([df_trval[clf_num], encode_cats(df_trval, ohe_tv, tv_cat_names)], axis=1)
X_te_clf_tv = pd.concat([df_te[clf_num], encode_cats(df_te, ohe_tv, tv_cat_names)], axis=1)
y_tv_clf = df_trval["Is_Default"].to_numpy()

final_hgbc = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
    min_samples_leaf=40, l2_regularization=1.0, random_state=17,
).fit(X_tv_clf, y_tv_clf)
te_p_hgbc = final_hgbc.predict_proba(X_te_clf_tv)[:, 1]
auc_hgbc = float(roc_auc_score(y_te_clf, te_p_hgbc))
pr_auc_hgbc = float(average_precision_score(y_te_clf, te_p_hgbc))

clf_plot_rows = []
def log_clf_test(name, probs, thr=0.50, plot_label=None):
    auc = float(roc_auc_score(y_te_clf, probs))
    pr_auc = float(average_precision_score(y_te_clf, probs))
    yp = (probs >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te_clf, yp, labels=[0, 1]).ravel()
    acc = (tp + tn) / len(y_te_clf)
    prec = float(precision_score(y_te_clf, yp, zero_division=0))
    rec = float(recall_score(y_te_clf, yp, zero_division=0))
    f1 = float(f1_score(y_te_clf, yp, zero_division=0))
    fpr = fp / max(fp + tn, 1)
    print(
        f"    {name:31s} AUC {auc:.3f} | PR-AUC {pr_auc:.3f} | "
        f"Prec {prec:.2f} | Rec {rec:.2f} | F1 {f1:.2f} | FPR {fpr:.2f} | "
        f"Acc {acc:.3f} | TP {tp:4d} FP {fp:4d} FN {fn:4d}"
    )
    if plot_label:
        clf_plot_rows.append((plot_label, rec * 100.0, prec * 100.0, fpr * 100.0))

print("    Untouched Test Set (25%) evaluation:")
log_clf_test("Baseline (Always Fully Paid)", np.zeros(len(y_te_clf)), thr=0.50, plot_label="Baseline\n(Always 0)")
log_clf_test("k-NN (k=15, Week 7)", te_p_knn, thr=0.50, plot_label="k-NN k=15\n(Week 7)")
log_clf_test("HGBC (default thr=0.50)", te_p_hgbc, thr=0.50, plot_label="HGBC\n(thr=0.50)")
log_clf_test(f"HGBC (val-selected thr={best_val_thr:.2f})", te_p_hgbc, thr=best_val_thr, plot_label=f"HGBC\n(val {best_val_thr:.2f})")
if abs(best_val_thr - 0.15) >= 0.02:
    log_clf_test("HGBC (high-recall thr=0.15)", te_p_hgbc, thr=0.15, plot_label="HGBC\n(thr=0.15)")

# ---------------------------------------------------------------------
# 4 · UNSUPERVISED BORROWER SEGMENTATION (ELBOW + SILHOUETTE + K=4)
# ---------------------------------------------------------------------
print("\n4 · UNSUPERVISED BORROWER PROFILES (K-MEANS — NO TARGETS OR DATES USED)")
km_feats = [
    c for c in [
        "loan_amnt", "term", "annual_inc", "dti", "emp_length", "fico_avg",
        "inq_last_6mths", "delinq_2yrs", "pub_rec", "revol_bal", "revol_util",
        "open_acc", "num_sats", "total_acc", "mort_acc", "acc_open_past_24mths",
        "bc_util", "tot_cur_bal", "total_bc_limit", "mo_sin_old_rev_tl_op",
    ]
    if c in df.columns
]
Z_km = StandardScaler().fit_transform(df[km_feats].fillna(df[km_feats].median()))

sil_sample = min(len(Z_km), 10_000)
print("    Elbow (Inertia) & Silhouette check across k=2..6:")
sil_k4 = 0.0
for k in range(2, 7):
    km_k = KMeans(n_clusters=k, n_init=10, random_state=17).fit(Z_km)
    sil = silhouette_score(Z_km, km_k.labels_, sample_size=sil_sample, random_state=17)
    if k == 4:
        sil_k4 = sil
    print(f"      k={k}: inertia = {km_k.inertia_:10.1f} | silhouette = {sil:.3f}")

# K=4 selected for interpretable risk profiling (low silhouette indicates weak geometric separation)
df["Cluster"] = KMeans(n_clusters=4, n_init=10, random_state=17).fit_predict(Z_km) + 1
pca2 = PCA(n_components=2)
Z_2d = pca2.fit_transform(Z_km)
var1, var2 = pca2.explained_variance_ratio_ * 100.0
print(f"    PCA 2D explained variance: {var1 + var2:.1f}% (PC1: {var1:.1f}%, PC2: {var2:.1f}%)")

# Print cluster feature medians so cluster descriptions are strictly data-verified
prof = df.groupby("Cluster").agg(
    loans=("int_rate", "size"),
    med_fico=("fico_avg", lambda s: round(s.median(), 0)),
    med_inc=("annual_inc", lambda s: round(s.median(), 0)),
    med_rev_util=("revol_util", lambda s: round(s.median(), 1)),
    med_open_acc=("open_acc", lambda s: round(s.median(), 1)),
    med_tot_bal=("tot_cur_bal", lambda s: round(s.median(), 0)),
    med_rate=("int_rate", lambda s: round(s.median(), 2)),
    default_pct=("Is_Default", lambda s: round(s.mean() * 100, 1)),
)
print(prof.to_string())

# Save clean PCA cluster plot WITH explicit legend & readable viewport (300 DPI)
fig_pca, ax_pca = plt.subplots(figsize=(6.4, 4.6))
cluster_colors = {1: "#1f77b4", 2: "#16a34a", 3: "#dc2626", 4: "#d97706"}
for cid in sorted(df["Cluster"].unique()):
    mask = (df["Cluster"].to_numpy() == cid)
    def_r = prof.loc[cid, "default_pct"]
    med_r = prof.loc[cid, "med_rate"]
    ax_pca.scatter(
        Z_2d[mask, 0], Z_2d[mask, 1],
        s=7, alpha=0.30, color=cluster_colors[cid], edgecolors="none",
        label=f"Cluster {cid} (n={mask.sum():,}, rate {med_r:.1f}%, def {def_r:.1f}%)"
    )

# Clip extreme 0.1% visual outliers so the main cloud is readable on slides
x_lo, x_hi = np.percentile(Z_2d[:, 0], [0.1, 99.9])
y_lo, y_hi = np.percentile(Z_2d[:, 1], [0.1, 99.9])
ax_pca.set_xlim(x_lo - 0.5, x_hi + 0.5)
ax_pca.set_ylim(y_lo - 0.5, y_hi + 0.5)
ax_pca.set_xlabel(f"PC1 ({var1:.1f}% variance)", fontsize=10)
ax_pca.set_ylabel(f"PC2 ({var2:.1f}% variance)", fontsize=10)
ax_pca.set_title(
    f"K-Means (K=4) in PCA 2D Space (Total Var={var1 + var2:.1f}%, Sil={sil_k4:.3f})",
    fontsize=10.5, fontweight="bold"
)
leg = ax_pca.legend(fontsize=8.2, loc="upper right", frameon=True, markerscale=2.5)
for lh in getattr(leg, "legend_handles", getattr(leg, "legendHandles", [])):
    lh.set_alpha(0.9)
ax_pca.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("final_pca_clusters.png", dpi=300, bbox_inches="tight")
plt.close(fig_pca)

# ---------------------------------------------------------------------
# 5 · TF-IDF RAG RETRIEVAL & PROMPT CONSTRUCTION (WEEK 13)
# ---------------------------------------------------------------------
print("\n5 · TF-IDF RAG RETRIEVAL & PROMPT CONSTRUCTION (FAILURE MODE AUDIT)")
docs = [
    f"{d:%Y-%m} loan #{lid} ({g}, {st}, {r:.1f}%, ${amt:,.0f}): {t[:220]}"
    for d, lid, g, st, r, amt, t in zip(
        df["issue_d"], df["id"], df["grade"], df["loan_status"],
        df["int_rate"], df["loan_amnt"], clean_desc
    )
]
n_notes = len(docs)

# Add monthly portfolio summary logs built from structured loan table
df["Month"] = df["issue_d"].dt.to_period("M")
for month, grp in df.groupby("Month"):
    if len(grp) < 10:
        continue
    n_def = int((grp["loan_status"] == "Charged Off").sum())
    docs.append(
        f"{month} monthly portfolio log: {len(grp)} loans issued, {n_def} charged off "
        f"({100.0 * n_def / len(grp):.1f}% default rate), median rate {grp['int_rate'].median():.1f}%."
    )

vec = TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2)
D = vec.fit_transform(docs)
print(
    f"    Knowledge base: {len(docs):,} docs ({n_notes:,} loan records [{non_empty_notes:,} non-empty notes] "
    f"+ {len(docs) - n_notes} monthly logs) | vocab: {len(vec.vocabulary_):,}"
)

RAG_THRESHOLD = 0.20

def retrieve(question, k=4):
    s = cosine_similarity(vec.transform([question]), D).ravel()
    top = np.argsort(s)[::-1][:k]
    return [(float(s[i]), docs[i]) for i in top]

def build_prompt(question, k=4, threshold=RAG_THRESHOLD):
    hits = retrieve(question, k)
    best_score = hits[0][0] if hits else 0.0
    if best_score < threshold:
        return (
            f"BLOCKED (best cosine similarity {best_score:.3f} < {threshold:.2f}).\n"
            f"Question: {question}\n"
            "Response: Not in the records."
        )
    context = "\n".join(f"[{i + 1}] {d}" for i, (_, d) in enumerate(hits))
    return (
        "You are a credit risk analyst assistant for a FinTech lending team.\n"
        "Answer ONLY from the records below. Cite record numbers like [1].\n"
        "If the records do not contain the answer, say: 'Not in the records.'\n\n"
        f"Records:\n{context}\n\nQuestion: {question}\nAnswer:"
    )

rag_queries = [
    ("prompt_medical.txt", "Why did borrowers take loans for medical bills or surgery?", "In-domain grounded query"),
    ("prompt_ceo.txt", "Who is the CEO of Lending Club?", "False-similarity trap (lexical overlap)"),
    (None, "What will the price of Bitcoin be next month?", "False-similarity trap ('price'/'month')"),
    ("prompt_blocked.txt", "Photosynthesis chlorophyll chloroplast?", "Out-of-domain guard test (0 overlap)"),
]
for fname, q, note in rag_queries:
    best_s, best_d = retrieve(q, k=1)[0]
    status = "PASSES >= 0.20" if best_s >= RAG_THRESHOLD else "BLOCKED < 0.20"
    print(f"    Q: '{q}' -> {best_s:.3f} ({status}) | {note}")
    if fname:
        with open(fname, "w", encoding="utf-8") as f:
            f.write(build_prompt(q))

n_intrest = int(clean_desc.str.lower().str.contains(r"\bintrest\b", regex=True).sum())
print(f"    Typo audit: {n_intrest} borrower notes spell 'interest' as 'intrest' (missed by exact keyword search)")

# ---------------------------------------------------------------------
# 6 · RESPONSIBLE AI: DATA AUDIT + MODEL-LEVEL FAIRNESS AUDIT (WEEK 13)
# ---------------------------------------------------------------------
print("\n6 · RESPONSIBLE AI: DATA & MODEL FAIRNESS AUDIT (EU AI ACT: HIGH-RISK)")
main_home = df[df["home_ownership"].isin(["MORTGAGE", "OWN", "RENT"])].copy()
chi2_h, p_h, _, _ = chi2_contingency(pd.crosstab(main_home["home_ownership"], main_home["Is_Default"]))
print(f"    Data-level chi-square (home_ownership vs default): chi2 = {chi2_h:.2f}, p = {p_h:.2e}")

ver_tbl = df.groupby("verification_status").agg(
    loans=("Is_Default", "size"),
    median_loan=("loan_amnt", "median"),
    median_int_rate=("int_rate", "median"),
    default_rate_pct=("Is_Default", lambda s: round(100.0 * s.mean(), 2)),
)
chi2_v, p_v, _, _ = chi2_contingency(pd.crosstab(df["verification_status"], df["Is_Default"]))
print("\n    Confounding / potential selection effect check (verification_status):")
print(ver_tbl.to_string())
print(f"    Chi-square (verification_status vs default): chi2 = {chi2_v:.2f}, p = {p_v:.2e}")
print("    [Note] Higher default among verified loans coincides with larger loans & higher rates (correlation != causation).")

# Model-level fairness audit on untouched Test set (at validation-selected threshold)
audit_df = pd.DataFrame({
    "home_ownership": df_te["home_ownership"].values,
    "y_true": y_te_clf,
    "y_prob": te_p_hgbc,
    "y_alert": (te_p_hgbc >= best_val_thr).astype(int),
})
audit_rows = []
for grp_name in ["MORTGAGE", "OWN", "RENT"]:
    sub = audit_df[audit_df["home_ownership"] == grp_name]
    if len(sub) == 0:
        continue
    tn, fp, fn, tp = confusion_matrix(sub["y_true"], sub["y_alert"], labels=[0, 1]).ravel()
    audit_rows.append({
        "group": grp_name,
        "test_loans": len(sub),
        "actual_def_%": round(100.0 * sub["y_true"].mean(), 2),
        "pred_prob_%": round(100.0 * sub["y_prob"].mean(), 2),
        "alert_rate_%": round(100.0 * sub["y_alert"].mean(), 2),
        "recall_%": round(100.0 * tp / max(tp + fn, 1), 1),
        "fpr_%": round(100.0 * fp / max(fp + tn, 1), 1),
    })
print(f"\n    Model-level fairness audit on Test set (HGBC @ thr={best_val_thr:.2f}):")
print(pd.DataFrame(audit_rows).set_index("group").to_string())

# ---------------------------------------------------------------------
# 7 · HIGH-RES MAIN PRESENTATION FIGURE (300 DPI)
# ---------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(13.4, 4.9))

# Left: Untouched Test RMSE across all ACM 465 model families (incl. ablation)
reg_labels = [r[0] for r in reg_benchmark] + ["Final Refit (75% Tr+Val)"]
reg_vals = [r[2] for r in reg_benchmark] + [fin_rmse]
reg_colors = ["#9aa0a6"] + ["#4e6b8a"] * (len(reg_benchmark) - 2) + ["#d97706", "#b5400f"]
y_pos = np.arange(len(reg_labels))
ax[0].barh(y_pos, reg_vals, color=reg_colors, height=0.62)
ax[0].set_yticks(y_pos)
ax[0].set_yticklabels(reg_labels, fontsize=9.5)
ax[0].invert_yaxis()
ax[0].set_xlabel("Untouched Test RMSE (percentage points — lower is better)", fontsize=10)
ax[0].set_title("Interest Rate Prediction: Model Benchmark & Ablation", fontsize=11, fontweight="bold")
ax[0].set_xlim(0, max(reg_vals) + 0.85)
for i, v in enumerate(reg_vals):
    ax[0].text(v + 0.08, i, f"{v:.2f}", va="center", fontweight="bold", fontsize=9.5)

# Right: Default Detection Honest Trade-off (Recall vs Precision vs FPR)
clf_labels = [r[0] for r in clf_plot_rows]
rec_vals = [r[1] for r in clf_plot_rows]
prec_vals = [r[2] for r in clf_plot_rows]
fpr_vals = [r[3] for r in clf_plot_rows]
x_pos = np.arange(len(clf_labels))
w = 0.27

b1 = ax[1].bar(x_pos - w, rec_vals, width=w, color="#b5400f", label="Recall (% defaults caught)")
b2 = ax[1].bar(x_pos, prec_vals, width=w, color="#3b6ea5", label="Precision (% alerts default)")
b3 = ax[1].bar(x_pos + w, fpr_vals, width=w, color="#9aa0a6", label="FPR (% false alarms)")

ax[1].set_xticks(x_pos)
ax[1].set_xticklabels(clf_labels, fontsize=9)
ax[1].set_ylabel("Percentage (%)", fontsize=10)
ax[1].set_title(f"Default Detection Trade-off (ROC-AUC={auc_hgbc:.3f}, PR-AUC={pr_auc_hgbc:.3f})", fontsize=11, fontweight="bold")
ax[1].set_ylim(0, 88)
ax[1].legend(fontsize=8.5, loc="upper left", frameon=True)
for bars in (b1, b2, b3):
    for bar in bars:
        h = bar.get_height()
        if h >= 1.0:
            ax[1].text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.0f}%", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("final_acm465_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("\nSaved 300-DPI presentation charts:")
print("  1. final_acm465_comparison.png")
print("  2. final_hgbr_diagnostics.png")
print("  3. final_mlp_loss_curve.png (if TensorFlow available)")
print("  4. final_pca_clusters.png")

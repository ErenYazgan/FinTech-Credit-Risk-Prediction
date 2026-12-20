# FinTech Credit Pricing & Default Risk System (ACM 465 · Artificial Intelligence)

An end-to-end, leakage-controlled machine learning pipeline built on **50,000 real resolved Lending Club loans (2007–2016)** to predict historical interest rates, flag credit default risk under severe class imbalance, explore unsupervised borrower profiles, audit TF-IDF RAG retrieval failure modes, and evaluate model fairness under a **Responsible AI** framework.

> **Course:** ACM 465 – Artificial Intelligence (Term Project), Yeditepe University  
> **Author:** Mehmet Eren Yazgan (`20241602005`)  
> **Decision Scope:** Designed strictly as a **human-in-the-loop decision-support prototype**, not an automated credit approval/rejection engine.

---

## 1. Problem Statement & System Architecture

Peer-to-peer (P2P) lending platforms face two coupled origination-time decisions:
1. **Task A — Historical Interest Rate Pricing (`int_rate`, Regression):** Estimating the interest rate assigned to a loan using strictly pre-pricing application and credit bureau attributes. Underpricing risky loans leads to uncompensated losses; overpricing prime borrowers drives them to competitors.
2. **Task B — Default Risk Detection (`Is_Default`, Classification):** Flagging borrowers likely to default (`Charged Off`, **15.34%** base rate) while avoiding the *Accuracy Trap* where naive models achieve 84.2% accuracy by catching 0% of defaults.

```text
Raw Lending Club CSV (1.6 GB, excluded from Git)
        │  prepare_project_data.py
        ▼
50,000 Resolved Loans + 50,000 Non-Empty Notes (2007-06 → 2016-08)
        │  Explicit Feature Whitelist + Chronological 60% / 15% / 25% Split
        │  Train-Only OneHotEncoder & Median Imputation
        ├──► Task A: Pricing Regression (Baseline, Linear, Tree, RF, Keras MLP, HGBR + Time-Decay)
        ├──► Task B: Default Classification (Baseline, k-NN, HGBC + Validation Threshold Tuning)
        ├──► Unsupervised Profiling (K-Means K=4 + Elbow/Silhouette + PCA 2D)
        ├──► TF-IDF RAG Retrieval & Prompt Construction (50,081 docs + 0.20 Guard Audit)
        └──► Responsible AI Audit (Data Chi-Square + Test-Set Model Fairness by Group)
```

---

## 2. Dataset, Leakage Prevention & Chronological Validation

* **Source:** Kaggle Lending Club Loan Data (`accepted_2007_to_2018Q4.csv`, sampled into `project_loans.csv` and `project_notes.csv` via `prepare_project_data.py`).
* **Resolved-Loan Filter:** Restricted strictly to `Fully Paid` (**42,332**) and `Charged Off` (**7,668**) loans so active/current loans are never mislabeled as repaid.
* **Chronological 3-Way Split (Past → Future):**
  * **Train (60%):** `30,000` loans (`2007-06` to `2013-04`)
  * **Validation (15%):** `7,500` loans (`2013-04` to `2013-09`) — used exclusively for model & threshold selection
  * **Untouched Test (25%):** `12,500` loans (`2013-09` to `2016-08`, `15.77%` default rate) — evaluated once for final reporting
* **Explicit Whitelisting & Defensive Assertions:**
  * Post-loan variables (`total_pymnt`, `recoveries`, `out_prncp`, `last_pymnt_amnt`, etc.) and internal credit grades (`grade`, `sub_grade`) are explicitly blocked via a whitelist and runtime `assert` checks.
  * **Task A (66 features):** 44 origination numeric/ratio features + 22 train-fitted one-hot features (`int_rate` and `installment` excluded).
  * **Task B (68 features):** Task A features + approved loan terms (`int_rate`, `installment`) known at loan origination.

---

## 3. Core Benchmark Results (Untouched Test Set, `n = 12,500`)

### Task A — Historical Interest Rate Prediction (`int_rate`, %)

> *Scientific Note:* Models estimate Lending Club's historical pricing behavior, not theoretically optimal economic interest rates.

| Model | Val RMSE | Test RMSE | Test MAE | Test $R^2$ | Within $\pm 3$ pp |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (Train Mean) | 4.84 | 4.43 | 3.49 | -0.028 | 48.5% |
| Decision Tree (`max_depth=3`) | 3.43 | 3.35 | 2.65 | 0.414 | 63.0% |
| Random Forest (`200 trees`) | 2.90 | 3.14 | 2.46 | 0.485 | 67.2% |
| Keras Neural Network (`66→32→16→1`, 2,689 params) | 2.83 | 3.09 | 2.39 | 0.500 | 69.5% |
| Linear Regression | 2.91 | 3.06 | 2.41 | 0.509 | 68.5% |
| HGBR (Unweighted) | 2.62 | 2.98 | 2.35 | 0.534 | 69.5% |
| HGBR + Time-Decay Weights *(Val Winner)* | **2.60** | 2.98 | 2.34 | 0.536 | 69.8% |
| **Final Refit (`75% Train+Val` → Test)** | — | **2.76** | **2.16** | **0.602** | **73.3%** |

* **Key Finding:** Time-decay weighting (`half_life = 2.5 years`) provided a small edge on validation (`2.62 → 2.60`), while refitting on the full `75%` window (adding recent `2013-04`–`2013-09` loans) drove the largest drop in Test RMSE (`2.98 → 2.76`, **−37.7%** vs. baseline).
* **Behavioral Stress Test:** Synthetic Prime (`6.70%`, Alert), Average (`13.10%`, Normal 8–18% band), and Subprime (`23.18%`, Alert) profiles ordered monotonically as expected.
* **Illustrative 8%–18% Guardrail Check:** Recall `0.52`, Precision `0.63` (`TP 1,853`, `FP 1,091`, `FN 1,690`).

### Task B — Default Risk Detection (`Is_Default`)

| Model / Operating Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Always Fully Paid) | 0.500 | 0.158 | 0.00 | 0.00 | 0.00 | 0.00 | 0.842 |
| k-NN (`k=15`, Week 7) | 0.611 | 0.216 | 0.40 | 0.02 | 0.03 | 0.00 | 0.841 |
| HGBC (Default `thr=0.50`) | 0.705 | 0.297 | 0.50 | 0.00 | 0.00 | 0.00 | 0.842 |
| **HGBC (Validation-Selected `thr=0.22`)** | **0.705** | **0.297** | **0.31** | **0.42** | **0.35** | **0.17** | **0.761** |
| HGBC (High-Recall Sensitivity `thr=0.15`) | 0.705 | 0.297 | 0.25 | 0.67 | 0.37 | 0.37 | 0.636 |

* **Fixing the Accuracy Trap:** At `thr=0.50`, HGBC catches only 3 of 1,971 defaults (`TP=3, FN=1,968`). Lowering the alert threshold to the validation-selected `0.22` catches **819 defaults (42% Recall)** with `17%` FPR (`FP=1,836`) for manual underwriting review. Moving to `0.15` captures **1,327 defaults (67% Recall)** at the cost of `3,901` false alerts (`37%` FPR).

![Model Benchmark and Default Trade-off](final_acm465_comparison.png)

---

## 4. Diagnostics, Unsupervised Profiling, RAG & Responsible AI

### Diagnostics & Deep Learning Check
* **Final HGBR Diagnostics (`final_hgbr_diagnostics.png`):** Residual distribution is nearly centered (`Mean = -0.47 pp`, `SD = 2.71 pp`), with visible discrete rate-tier stripes and mild underprediction above 22%.
* **Keras MLP (`final_mlp_loss_curve.png`):** `66→32→16→1` (`2,689` parameters), early-stopped at epoch 48/80 (best epoch **38**, train MSE `0.159` vs. val MSE `0.462`). The persistent train–validation gap reflects generalization limits and potential temporal shift across lending eras; tree boosting outperforms MLP on tabular thresholds (CNN intentionally omitted due to non-spatial tabular structure).

| Final HGBR Diagnostics | Keras MLP Loss Curve |
| :---: | :---: |
| ![HGBR Diagnostics](final_hgbr_diagnostics.png) | ![MLP Loss Curve](final_mlp_loss_curve.png) |

### Unsupervised Borrower Profiles (K-Means, `K=4`, Targets & Dates Hidden)
* **Honest Separation Audit:** Elbow/Silhouette evaluation across `k=2..6` yields `Silhouette = 0.170` at `k=2` and **`0.089`** at `k=4`, while 2D PCA captures **31.0%** of variance (`PC1 19.3%`, `PC2 11.7%`). This confirms **weak geometric separation** in continuous financial space—clusters are useful descriptive risk groupings rather than sharply separated natural islands.
* **Verified Cluster Medians (`final_pca_clusters.png`):**
  * **Cluster 1 (`n=11,675`):** Med FICO `732`, Rev Util `27.4%`, Rate `9.71%`, Default **`10.2%`**
  * **Cluster 2 (`n=6,435`):** Med FICO `707`, Income `$106.3k`, Total Bal `$298.9k`, Rate `12.85%`, Default **`11.6%`**
  * **Cluster 3 (`n=10,537`):** Med FICO `687`, Open Acc `16`, Rate `14.33%`, Default **`19.7%`**
  * **Cluster 4 (`n=21,353`):** Med FICO `687`, Rev Util `71.4%`, Rate `14.09%`, Default **`17.1%`**

![PCA Clusters](final_pca_clusters.png)

### TF-IDF RAG Retrieval & Failure Mode Analysis
* **Knowledge Base:** `50,081` documents (`50,000` loan records with non-empty notes + `81` monthly portfolio summary logs; vocabulary `53,095` terms) with an enforced `0.20` cosine-similarity guard in `build_prompt()`.
* **Documented Failure Modes:**
  * *In-domain grounded query:* `"Why did borrowers take loans for medical bills or surgery?"` → **`0.445`** (`PASSES`)
  * *Lexical-overlap traps:* `"Who is the CEO of Lending Club?"` → **`0.345`** and `"What will the price of Bitcoin be next month?"` → **`0.318`** both bypass `0.20` purely via shared tokens (`"Lending Club"`, `"price"`, `"month"`).
  * *Zero-overlap guard verification:* `"Photosynthesis chlorophyll chloroplast?"` → **`0.000`** (`BLOCKED`, written to `prompt_blocked.txt`).
  * *Typo blind spot:* **285** real borrower notes misspell `"interest"` as `"intrest"`, making them invisible to exact lexical search.

### Responsible AI & Model-Level Fairness Audit
* **Regulatory Context:** Credit scoring falls under **High-Risk AI** categories in the EU AI Act, requiring human oversight, bias monitoring, and documentation; real borrower notes must not be pasted into public LLM tools under KVKK/GDPR privacy boundaries.
* **Data-Level Chi-Square Checks:**
  * `home_ownership` vs. default: $\chi^2 = 49.44, \; p = 1.84 \times 10^{-11}$.
  * `verification_status` vs. default: $\chi^2 = 217.22, \; p = 6.77 \times 10^{-48}$ (`Verified` `17.71%` vs. `Not Verified` `12.25%`). Verified loans also have much larger median amounts (`$17,000` vs. `$9,750`) and higher rates (`14.30%` vs. `12.12%`) — illustrating confounding and that **correlation does not imply causation**.
* **Model-Level Fairness Audit on Untouched Test Set (`HGBC @ thr=0.22`):**

| Group (`home_ownership`) | Test Loans | Actual Default % | Mean Pred Prob % | Alert Rate % | Recall % | FPR % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MORTGAGE` | 6,915 | 14.50% | 14.46% | 19.67% | 39.7% | 16.3% |
| `OWN` | 1,200 | 16.75% | 16.06% | 25.00% | 44.8% | 21.0% |
| `RENT` | 4,385 | 17.49% | 16.00% | 22.69% | 43.2% | 18.4% |

---

## 5. Repository Structure & Reproducibility

```text
├── final_project.py                      # Unified end-to-end submission script (generates all charts & prompts)
├── environment.yml                       # Exact reproducible Conda/pip environment (Python 3.13.2)
├── prepare_project_data.py               # Builds project_loans.csv & project_notes.csv from raw Lending Club CSV
├── ACM465_Term_Project_Presentation.pdf  # 16:9 presentation slides (Turkish)
├── final_acm465_comparison.png           # 300 DPI benchmark & default trade-off chart
├── final_hgbr_diagnostics.png            # 300 DPI final HGBR actual vs predicted & residual plots
├── final_mlp_loss_curve.png              # 300 DPI Keras MLP train vs validation loss curve
├── final_pca_clusters.png                # 300 DPI K-Means K=4 PCA projection with legend
├── .gitignore                            # Excludes large *.csv datasets
└── README.md
```

### Quick Start

```bash
# 1. Create and activate the exact environment
conda env create -f environment.yml
conda activate acm465_fintech_credit_risk

# 2. (Optional) Generate project_loans.csv & project_notes.csv from Kaggle's raw Lending Club CSV
python prepare_project_data.py

# 3. Run the complete pipeline and regenerate all 300-DPI figures & RAG prompts
python final_project.py
```

---

## 6. Key Limitations & Future Work

* **Resolution Timing:** Exact loan payoff/charge-off dates are absent from the prepared CSV; real production systems require maturity-aligned vintages so training never uses outcomes unknown at scoring time.
* **Probability Calibration:** Group-level mean predictions are close to observed rates, but formal calibration curves and Brier Score evaluation are left for future work.
* **Semantic RAG:** Replacing lexical TF-IDF with dense embeddings and a guarded LLM verification layer is necessary to eliminate false-similarity bypasses and typo misses.

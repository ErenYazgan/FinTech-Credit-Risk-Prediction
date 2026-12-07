# FinTech Credit Risk, Interest Pricing & Customer Segmentation Engine (ACM 465)

An end-to-end data engineering, NLP, and machine learning pipeline built on the Kaggle Lending Club dataset (`accepted_2007_to_2018Q4.csv`) to predict loan defaults, price fair interest rates, and segment borrower risk profiles.

---

## Pipeline Architecture & Completed Phases (Weeks 4–10)

### Phase 1 & 2: Data Engineering, Leakage Prevention & NLP (Weeks 4–6)

- **Memory-Safe Ingestion:** Processed a 1.6 GB raw file (2.26M rows) using Pandas `chunksize=100_000` and uniform random sampling (`random_state=42`) to obtain **75,000** resolved loans (`Fully Paid`: 84.79% vs. `Charged Off`: 15.21%) without chronological bias.
- **Data Leakage Shield:** Stripped all post-origination variables (e.g., `recoveries`, `total_pymnt`, `last_pymnt_d`) so models rely strictly on application-time data.
- **Regex & Imputation:** Extracted numeric values from text fields (`term`, `emp_length`), consolidated FICO bounds into `fico_avg`, and imputed missing numerical entries using the **median** to resist income outliers.
- **NLP Feature Engineering:** Applied `TextBlob` sentiment analysis (truncated to first 500 chars for CPU efficiency) on borrower descriptions (`desc`) to generate `desc_sentiment`.
- **Encoding & Dimensionality Reduction:** Applied One-Hot Encoding (`drop_first=True`) and pruned 728 sparse date/state/zero-variance columns, resulting in a clean **75,000 × 110** numeric matrix (`0` missing values).

---

### Phase 3: Default Classification with SMOTE & KNN (Week 7)

Evaluated on a stratified 80/20 split (Test set: 15,000 loans — 12,719 Fully Paid, 2,281 Default). Scaling (`StandardScaler`) and `SMOTE` were applied **strictly on the training split** to prevent data leakage.

| Model                          |  Accuracy  | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) |  ROC-AUC   |
| :----------------------------- | :--------: | :-----------------: | :--------------: | :----------------: | :--------: |
| Baseline KNN (`k=5`, No SMOTE) |   0.8253   |       0.2554        |      0.0776      |       0.1190       |   0.5816   |
| **SMOTE + KNN (`k=15`, Best)** | **0.4957** |     **0.1912**      |    **0.7168**    |     **0.3018**     | **0.6217** |

- **Key Finding:** Without SMOTE, KNN falls into the accuracy paradox (82.5% accuracy while missing 92.2% of actual defaults). SMOTE boosts default recall by **9.24×** (to 71.7%), though high dimensionality (109 features) limits distance-based precision—establishing a clear baseline for upcoming Deep Learning models.

---

### Phase 4: Multiple Regression — Interest Rate Pricing Engine (Week 9)

Predicted `int_rate` using **66 clean application-time features** after dropping 44 leakage/collinear variables (`loan_status`, `installment`, `funded_amnt`, `grade_*`, `sub_grade_*`).

| Model                              |    RMSE    |    MAE     |     R²     |
| :--------------------------------- | :--------: | :--------: | :--------: |
| Baseline (Mean)                    |   4.3144   |   3.4702   |  -0.0001   |
| Multiple Linear Regression         |   2.3598   |   1.8391   |   0.7008   |
| Ridge Regression (L2, $\alpha=10$) |   2.3598   |   1.8392   |   0.7008   |
| **Random Forest Regressor**        | **2.1206** | **1.5837** | **0.7584** |

- **Key Finding:** Removing collinear grade/installment features kept OLS stable (matching Ridge). Random Forest captured non-linear pricing interactions, cutting baseline RMSE by **50.8%** and explaining **75.8%** of interest rate variance.

---

### Phase 5: Unsupervised Risk Segmentation — K-Means & PCA (Week 10)

Clustered 75,000 borrowers (`K=3` via Elbow analysis) on 9 scaled continuous risk features (`log1p` income + 1st–99th percentile outlier clipping), hiding `loan_status` during fitting and revealing it strictly for external validation.

| Cluster | Risk Persona                           | Share  | Real Default Rate | Avg Int. Rate | Median Income | Avg FICO | Avg Loan | Revol. Util. |
| :-----: | :------------------------------------- | :----: | :---------------: | :-----------: | :-----------: | :------: | :------: | :----------: |
|  **2**  | Prime / Low Risk                       | 26.27% |     **7.94%**     |     9.11%     |    $67,000    |  743.3   | $12,961  |    30.5%     |
|  **1**  | Modest-Income / Mid-High Risk          | 41.94% |    **16.56%**     |    14.03%     |    $46,500    |  687.6   |  $9,236  |    62.5%     |
|  **0**  | High-Income Over-Leveraged / High Risk | 31.79% |    **19.43%**     |    16.15%     |    $85,000    |  692.0   | $21,003  |    67.9%     |

- **Key FinTech Insight:** Despite holding the highest median income ($85K), **Cluster 0 exhibits the highest default rate (19.43% — 2.45× Cluster 2)** due to heavy borrowing ($21K avg loan), high revolving credit utilization (67.9%), and elevated recent credit inquiries.

---

## Upcoming Milestones (Weeks 11–14)

- **Phase 6 (Weeks 11–12):** Deep Learning (Keras / TensorFlow MLP with Dropout, BatchNorm, EarlyStopping) to outperform the KNN classification baseline on `loan_status`.
- **Phase 7 (Weeks 13–14):** Responsible AI audit (bias/fairness analysis, KVKK/GDPR & EU AI Act high-risk credit scoring compliance) and final presentation packaging.

_Note: Large `.csv` and `.rar` files are excluded via `.gitignore`. Raw data is publicly available on Kaggle (Lending Club Loan Data)._

import pandas as pd

RAW_FILE = "accepted_2007_to_2018Q4.csv"
TARGET_ROWS = 50_000

# Sadece başvuru anında bilinen (sıfır sızıntı) sütunları seçiyoruz
KEEP_COLS = [
    "id", "issue_d", "loan_status", "int_rate", "term", "emp_length",
    "grade", "sub_grade", "home_ownership", "verification_status", "purpose",
    "loan_amnt", "funded_amnt", "installment", "annual_inc", "dti",
    "fico_range_low", "fico_range_high", "delinq_2yrs", "inq_last_6mths",
    "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
    "acc_now_delinq", "delinq_amnt", "tax_liens", "chargeoff_within_12_mths",
    "collections_12_mths_ex_med", "pub_rec_bankruptcies",
    "acc_open_past_24mths", "total_bal_ex_mort", "mort_acc", "total_bc_limit",
    "mths_since_recent_bc", "bc_open_to_buy", "percent_bc_gt_75", "bc_util",
    "num_sats", "num_bc_sats", "mths_since_recent_inq", "num_op_rev_tl",
    "num_accts_ever_120_pd", "tot_hi_cred_lim", "total_il_high_credit_limit",
    "num_rev_accts", "mo_sin_old_rev_tl_op", "tot_coll_amt", "tot_cur_bal",
    "desc"
]

# 1. Ham dosyayı RAM'i yormadan parça parça oku
#    Sadece sonucu belli (Fully Paid / Charged Off) ve açıklama metni (desc) dolu kredileri al
chunks = []
print("1.6 GB ham dosya parça parça okunuyor...")

for chunk in pd.read_csv(RAW_FILE, usecols=lambda c: c in KEEP_COLS, chunksize=100_000, low_memory=False):
    valid = chunk[
        chunk["loan_status"].isin(["Fully Paid", "Charged Off"]) &
        chunk["issue_d"].notna() &
        chunk["desc"].notna()
    ].copy()
    # Sadece boşluktan ibaret sahte açıklamaları ele
    valid = valid[valid["desc"].astype(str).str.strip().str.len() > 10]
    if not valid.empty:
        chunks.append(valid)

df = pd.concat(chunks, ignore_index=True)
df = df.drop_duplicates(subset=["id"])
print(f"Filtre sonrası uygun toplam kredi sayısı: {len(df):,}")

# 2. Sabit tohumla (random_state=42) 50.000 kredi örnekle ve TARİHE GÖRE sırala
n_sample = min(TARGET_ROWS, len(df))
df = df.sample(n=n_sample, random_state=42).copy()

df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y", errors="coerce")
df = df.dropna(subset=["issue_d", "int_rate"]).sort_values("issue_d").reset_index(drop=True)

# int_rate ve revol_util metin geldiyse sayıya çevir (eksik değerlere dokunmadan)
for col in ["int_rate", "revol_util"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace("%", "", regex=False), errors="coerce")

# 3. %40'tan fazla boş olan (2012 sonrası eklenmiş) ek sütunları temizle
#    Böylece kronolojik split'te erken yıllar tamamen NaN kalmaz
protected = {"id", "issue_d", "loan_status", "int_rate", "term", "emp_length", "desc"}
missing_ratio = df.isna().mean()
drop_sparse = [c for c in df.columns if c not in protected and missing_ratio[c] > 0.40]
df = df.drop(columns=drop_sparse)

# 4. İki temiz dosya olarak kaydet (Ana tablo + Müşteri Notları)
notes_df = df[["id", "desc"]].copy()
loans_df = df.drop(columns=["desc"]).copy()

loans_df.to_csv("project_loans.csv", index=False)
notes_df.to_csv("project_notes.csv", index=False)

print("\n=== ORTAK VERİ SETİ HAZIR ===")
print(f"project_loans.csv -> {loans_df.shape} | Tarih aralığı: {loans_df['issue_d'].min().date()} -> {loans_df['issue_d'].max().date()}")
print(f"project_notes.csv -> {notes_df.shape}")
print(f"Çok boş olduğu için çıkarılan sütun sayısı: {len(drop_sparse)}")
print("Kalan sütunlar:", list(loans_df.columns))
print("\nSınıf dağılımı (loan_status):")
print(loans_df["loan_status"].value_counts())
print("\nEksik değeri bulunan sütun sayısı (bilerek doldurulmadı):", (loans_df.isna().sum() > 0).sum())
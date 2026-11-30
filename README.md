# Advanced EDA & Feature Engineering — E-commerce Orders

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/19p-X698tNq7yJjibXlZoZCyfr2vNnJUK)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Pandas](https://img.shields.io/badge/Pandas-vectorized-150458)
![License](https://img.shields.io/badge/License-MIT-green)

> End-to-end EDA and feature engineering pipeline that turns raw, messy e-commerce order data into a clean, validated, model-ready dataset.

Built for the **DecodeLabs Data Science Industrial Training (Batch 2026) — Project 1: Advanced EDA & Feature Engineering**.

---

## Table of Contents
1. [Overview](#overview)
2. [Dataset](#dataset)
3. [Pipeline Architecture](#pipeline-architecture)
4. [Key Features](#key-features)
5. [Engineered Features](#engineered-features)
6. [Results](#results)
7. [Repository Structure](#repository-structure)
8. [How to Run](#how-to-run)
9. [Tech Stack](#tech-stack)
10. [Design Decisions](#design-decisions)
11. [Limitations & Next Steps](#limitations--next-steps)
12. [Author](#author)

---

## Overview

Machine learning estimators are numerical optimizers: if low-quality data goes in, they will optimize the wrong patterns perfectly. This project treats data preparation as engineering, not cleanup. Every step is rule-based, vectorized and validated.

**Project requirements and how they are met**

| Requirement | Implementation |
|---|---|
| Handle missing data with statistical imputation (Mean/Median/KNN) | Threshold-based decision matrix + Mean vs Median vs KNN experiment |
| Neutralize outliers with Z-scores or IQR | IQR fences and Z-score report, capped with `np.clip` (winsorization) |
| Engineer at least 3 new predictive features | 11 new features |
| Skills: Pandas, NumPy, statistics, cleaning, feature extraction | All used, no row-wise loops |

---

## Dataset

E-commerce order records with 14 columns:

| Group | Columns |
|---|---|
| Identifiers | `OrderID`, `CustomerID`, `TrackingNumber`, `ShippingAddress` |
| Time | `Date` |
| Order details | `Product`, `Quantity`, `UnitPrice`, `TotalPrice`, `ItemsInCart` |
| Behaviour / marketing | `PaymentMethod`, `OrderStatus`, `CouponCode`, `ReferralSource` |

The raw file is not committed to this repository (it may contain customer-level information). Place it at `data/raw/dataset.xlsx`, or let the notebook download it from Google Drive (the file must be shared as "Anyone with the link").

---

## Pipeline Architecture

The notebook follows an **Input → Process → Output** design.

```
 MODULE 1: INPUT                 MODULE 2: PROCESS                  MODULE 3: OUTPUT
 Securing fidelity               Vectorized engine                  Contracts & serving
 ───────────────────             ──────────────────────             ────────────────────
 Load + audit                    Feature engineering (11)           Pandera schemas (lazy)
 Cleaning & repair               One-Hot Encoding                   Clean CSV exports
 Missing-value matrix            Collinearity eradication           Feast offline store
 IQR / Z-score outliers          Standard scaling                   Point-in-time joins
```

---

## 🏗️ End-to-End Pipeline Architecture

```mermaid
flowchart TB
    A["📂 RAW E-COMMERCE DATA<br/>14 Original Columns<br/>dataset.xlsx"]

    subgraph INPUT["MODULE 1 — INPUT & DATA AUDIT"]
        B["Data Loading<br/>Pandas / Excel"]
        C["Data Quality Audit<br/>Shape • Dtypes • Duplicates"]
        D["Missing Values Analysis<br/>Percentage & Patterns"]
        E["Data Integrity Checks<br/>Invalid & Impossible Values"]
    end

    subgraph CLEAN["MODULE 2 — DATA CLEANING"]
        F["Exact Arithmetic Repair<br/>TotalPrice = Quantity × UnitPrice"]
        G["Missing Value Decision Matrix"]
        H["Mean / Median / KNN<br/>Imputation"]
        I["Categorical Handling<br/>NoCoupon & Group-wise Median"]
        J["Outlier Detection<br/>IQR & Z-Score"]
        K["Outlier Treatment<br/>Winsorization using np.clip"]
    end

    subgraph FEATURE["MODULE 3 — FEATURE ENGINEERING"]
        L["Date-Based Features<br/>Year • Month • Quarter • Season"]
        M["Customer Behaviour Features<br/>Order Sequence • Customer Tenure"]
        N["Purchase Features<br/>Coupon • Quantity-to-Cart Ratio"]
        O["Price Segmentation<br/>UnitPriceTier"]
        P["Total: 11 Engineered Features"]
    end

    subgraph PROCESS["MODULE 4 — FEATURE PROCESSING"]
        Q["Categorical Encoding<br/>One-Hot Encoding"]
        R["Correlation Analysis<br/>Pearson Correlation Matrix"]
        S["Multicollinearity Removal<br/>Threshold |r| > 0.80"]
        T["Feature Scaling<br/>StandardScaler"]
    end

    subgraph VALIDATION["MODULE 5 — DATA VALIDATION"]
        U["Pandera Data Contracts<br/>Dtype & Range Validation"]
        V["Lazy Validation<br/>Collect Failure Cases"]
        W["Data Integrity Verification<br/>Missing Values & Constraints"]
    end

    subgraph OUTPUT["MODULE 6 — OUTPUT & FEATURE SERVING"]
        X["Clean Dataset<br/>clean_dataset.csv"]
        Y["Unscaled Model-Ready Data<br/>model_ready_unscaled.csv"]
        Z["Scaled Model-Ready Data<br/>model_ready_scaled.csv"]
        AA["Feature Store Export<br/>Parquet + event_timestamp"]
        AB["Feast Feature Repository<br/>Point-in-Time Joins"]
    end

    A --> B
    B --> C
    C --> D
    D --> E
    E --> F
    F --> G
    G --> H
    G --> I
    H --> J
    I --> J
    J --> K
    K --> L
    L --> M
    M --> N
    N --> O
    O --> P
    P --> Q
    Q --> R
    R --> S
    S --> U
    U --> V
    V --> W
    W --> X
    W --> Y
    Y --> T
    T --> Z
    Y --> AA
    AA --> AB

    subgraph EXPERIMENT["IMPUTATION EXPERIMENT"]
        AC["Hide 15% of ItemsInCart"]
        AD["Mean vs Median vs KNN"]
        AE["RMSE & Standard Deviation Ratio"]
    end

    G -.-> AC
    AC --> AD
    AD --> AE

    style A fill:#dbeafe,stroke:#2563eb,color:#172554
    style P fill:#dcfce7,stroke:#16a34a,color:#14532d
    style W fill:#fef3c7,stroke:#d97706,color:#78350f
    style X fill:#e0e7ff,stroke:#6366f1,color:#312e81
    style Y fill:#e0e7ff,stroke:#6366f1,color:#312e81
    style Z fill:#e0e7ff,stroke:#6366f1,color:#312e81
    style AB fill:#f3e8ff,stroke:#9333ea,color:#581c87
```

## Key Features

### 1. Missing-value decision matrix
| Missingness per feature | Strategy |
|---|---|
| < 5% | Drop rows (preserves real data, no synthetic bias) |
| 5% – 20% | Statistical imputation: global median for skewed numerics, group-wise median when the feature depends on a category (e.g. `UnitPrice` by `Product`) |
| > 20% | KNN imputation (k = 5, distance-weighted, on standardized features) |

Extra rules:
- Exact arithmetic is used first: a missing value in `Quantity`, `UnitPrice` or `TotalPrice` is recovered from `TotalPrice = Quantity × UnitPrice` whenever the other two are known.
- A blank `CouponCode` is structural (no coupon used) and is labelled `NoCoupon`, not imputed.
- Impossible values (non-positive quantity or price) are treated as missing.

### 2. Imputer comparison experiment
15% of known `ItemsInCart` values are hidden, imputed with Mean, Median and KNN, and scored by **RMSE** and **standard-deviation ratio** to show which method preserves the true distribution best.

### 3. Outlier neutralization
- Detection: IQR (`Q1 − 1.5·IQR`, `Q3 + 1.5·IQR`) and `|z| > 3`.
- Treatment: **winsorization** with `np.clip`. Row count and order are preserved.
- `TotalPrice` is recomputed afterwards so the pricing identity still holds.

### 4. Collinearity eradication
1. Build the absolute correlation matrix.
2. Keep the upper triangle.
3. Find pairs with `|r| > 0.80`.
4. Drop the feature with the weaker Pearson correlation to the target (`TotalPrice`), never just the first one found.

### 5. Runtime data contracts (Pandera)
Schemas check dtypes and value ranges. With `lazy=True`, every violation is collected into one `failure_cases` report instead of crashing on the first error. The notebook includes a deliberately corrupted copy to prove the contract catches errors.

### 6. Feature store export (Feast)
Features are written to Parquet with an `event_timestamp`, and a Feast repository is generated. If Feast is installed, a **point-in-time join** is executed so no future information leaks into training rows. This step is optional (`pip install feast`).

---

## Engineered Features

| Feature | Definition | Why it can predict |
|---|---|---|
| `OrderYear`, `OrderMonth`, `OrderQuarter` | Calendar parts of `Date` | Trend and seasonality |
| `OrderDayOfWeek`, `IsWeekend` | Weekday index, Sat/Sun flag | Weekend shopping behaviour |
| `Season` | Winter / Spring / Summer / Autumn | Seasonal demand |
| `HasCoupon` | 1 if a coupon was used | Discount sensitivity |
| `QtyToCartRatio` | `Quantity / ItemsInCart` | Share of the cart taken by the line |
| `CustomerOrderSeq` | n-th order of the customer (cumulative) | Loyalty / repeat buyers |
| `DaysSinceFirstOrder` | Days since the customer's first order | Customer tenure |
| `UnitPriceTier` | Price quartile (Budget → Premium) | Budget segment |

Customer-history features use only past orders, so they are point-in-time safe.

---

## Results

> Replace the values below with the numbers printed by your own run of the notebook.

| Metric | Value |
|---|---|
| Raw shape | `__ rows × 14 columns` |
| Duplicates removed | `__` |
| Rows dropped by the < 5% rule | `__` |
| Features imputed (median / group-wise / KNN) | `__ / __ / __` |
| Outliers capped (IQR) | `__` |
| New features engineered | 11 |
| Features after one-hot encoding | `__` |
| Features dropped for collinearity | `__` |
| Final model-ready features | `__` |
| Missing values remaining | 0 |

**Imputer comparison (hidden-value test on `ItemsInCart`)**

| Method | RMSE | Std ratio (closer to 1 is better) |
|---|---|---|
| Mean | `__` | `__` |
| Median | `__` | `__` |
| KNN (k = 5) | `__` | `__` |


## 📊 Data Analysis & Visualization

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Missing Values Analysis</strong><br><br>
      <img src="results/figures/missing_values.png" width="100%" alt="Missing Values Analysis">
    </td>
    <td align="center" width="50%">
      <strong>Outliers Before and After Treatment</strong><br><br>
      <img src="results/figures/outliers_before_after.png" width="100%" alt="Outliers Before and After">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Correlation Heatmap</strong><br><br>
      <img src="results/figures/correlation_heatmap.png" width="100%" alt="Correlation Heatmap">
    </td>
    <td align="center" width="50%">
      <strong>Pipeline Summary</strong><br><br>
      <img src="results/figures/pipeline_summary.png" width="100%" alt="Pipeline Summary">
    </td>
  </tr>
</table>


---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   └── Data_Science_Project_1.ipynb
├── data/
│   ├── raw/                  # dataset.xlsx (not committed)
│   └── processed/            # clean_dataset.csv, model_ready_*.csv
├── feature_repo/
│   ├── feature_store.yaml
│   └── definitions.py
├── reports/
│   └── figures/
└── docs/
    └── Data_Science_Project_1.pdf
```

### Output files
| File | Content |
|---|---|
| `clean_dataset.csv` | Cleaned data with engineered features (human-readable) |
| `model_ready_unscaled.csv` | Encoded, collinearity-free features in original units + target |
| `model_ready_scaled.csv` | Same, with continuous features standardized + target |

---

## How to Run

### Option A: Google Colab
1. Click the **Open in Colab** badge at the top.
2. Upload your dataset as `dataset.xlsx` in the file sidebar (or share the Drive file publicly so the notebook can download it).
3. **Runtime → Run all.**
4. Download the `outputs/` folder when finished.

### Option B: Local
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
jupyter notebook notebooks/Data_Science_Project_1.ipynb
```
Put `dataset.xlsx` in the same folder as the notebook (or edit `LOCAL_CANDIDATES` in the loading cell), then run all cells.

### Optional: feature store demo
```bash
pip install feast
```

---

## Tech Stack

- **Language:** Python 3.10+
- **Data:** Pandas, NumPy, SciPy
- **ML preprocessing:** scikit-learn (`KNNImputer`, `StandardScaler`)
- **Visualization:** Matplotlib, Seaborn
- **Validation:** Pandera
- **Feature store:** Feast, Parquet (PyArrow)

---

## Design Decisions

- **Rules over guesswork:** every imputation and removal follows an explicit threshold or formula.
- **Exact maths before statistics:** deterministic repair of price fields comes before any imputation.
- **Winsorize, don't delete:** capping keeps the row count and time-line intact.
- **Target-aware collinearity removal:** the feature more related to the target is kept.
- **No leakage:** customer-history features are cumulative; Feast joins are point-in-time.
- **Vectorization:** operations run on whole columns, not Python row loops.

---

## Limitations & Next Steps

- `TotalPrice` is exactly `Quantity × UnitPrice`, so a model predicting it will look perfect. For a meaningful predictive task, use another target such as `OrderStatus` (Cancelled/Returned) or `ItemsInCart`.
- Allowed category lists in the Pandera schema (`PaymentMethod`, `OrderStatus`) should be updated if new values appear in the data.
- The Feast step requires a separate install and was written for the local file-based provider.
- Possible extensions: train baseline models on the clean features, add a `scikit-learn` `Pipeline` for production use, add unit tests for the cleaning functions.

---

## Author

**Your Hira Nawaz**
- GitHub: [@HiraNawaz2415](https://github.com/HiraNawaz2415)

- Email: nawazhira48@gmail.com

*Built during the DecodeLabs Industrial Training Kit, Batch 2026.*

# Credit Card Customer Segmentation Using Clustering Analysis

**Course:** MIS 451 – Machine Learning for Business · Eastern International University (EIU), Becamex Business School
**Instructor:** Ms. Huynh Gia Linh
**Group 1 – Quarter 3, 2025–2026**

Unsupervised machine learning project that segments **8,950 credit card customers** into behavior-based groups to support marketing and risk decisions. The dataset has **no target variable**, so the work focuses on clustering rather than prediction.

---

## Business Objective

A credit card issuer manages customers with very different spending, borrowing, and repayment behaviors. A single uniform marketing/risk policy is inefficient. This project uses clustering to discover distinct customer segments from behavioral data (balance, purchases, cash advance, payments, credit limit) and translates them into practical recommendations.

---

## Dataset

- **Source:** [Kaggle – Credit Card Dataset for Clustering](https://www.kaggle.com/datasets/arjunbhasin2013/ccdata)
- **Size:** 8,950 customers × 17 usable numerical features (after dropping `CUST_ID`)
- **Missing values:** `MINIMUM_PAYMENTS` (313), `CREDIT_LIMIT` (1); 0 duplicate rows

---

## Workflow

1. **EDA** – info/describe, missing values, duplicate check, distributions (right-skewed), correlation heatmap, IQR outlier detection (outliers kept – they are genuine customer behavior).
2. **Preprocessing** – median imputation → drop `CUST_ID` → `log1p` on 8 skewed monetary columns → `StandardScaler`.
3. **Dimensionality reduction** – PCA keeping **6 components** (≥ 80% cumulative variance); components are independent (post-PCA correlations ≈ 0).
4. **Model development** – three clustering algorithms on the same PCA input: **K-Means**, **Hierarchical (Ward)**, **DBSCAN**.
5. **Evaluation & selection** – silhouette score + noise % + interpretability.
6. **Interpretation** – profile clusters on original units, name segments, give business actions.

---

## Results

| Model | Silhouette | Clusters | Noise % |
|---|---|---|---|
| **K-Means (selected)** | **0.261** | 5 | 0.0 |
| Hierarchical | 0.173 | 5 | 0.0 |
| DBSCAN | 0.253 | 3 | 17.1 |

**K-Means** was selected: highest silhouette, 5 actionable segments, and every customer assigned to a group (no noise).

### Customer Segments (K-Means)

| Segment | Size | Profile |
|---|---|---|
| 1 – Cash Advance Users | 2,695 | High balance & cash advance, almost no purchases |
| 2 – High Spenders | 2,006 | Highest purchases, high frequency, low cash advance |
| 3 – Heavy Users / Credit Risk | 892 | Highest balance, limit & cash advance; very low full-payment ratio |
| 4 – Inactive / Low-Engagement | 1,309 | Lowest on almost every metric |
| 5 – Installment Shoppers | 2,048 | Installment-focused, strongest repayment discipline |

---

## Repository Contents

| File | Description |
|---|---|
| `Code_final.ipynb` | Main analysis notebook (Google Colab) |
| `CC GENERAL.csv` | Dataset |
| `Report_final.pdf` | Detailed report (max 10 pages) |
| `Slide_final.pdf` | Slide deck |

## How to Run

```bash
# Open the notebook in Google Colab or Jupyter, then run all cells.
# Requirements: pandas, numpy, scikit-learn, matplotlib, seaborn, scipy
pip install pandas numpy scikit-learn matplotlib seaborn scipy
```

---

## Team Members

| Name | IRN | GitHub |
|---|---|---|
| Nguyễn Trần Ngọc Thy | 2232300307 | https://github.com/thynguyen1120/MIS-451 |
| Phạm Hoàng Phúc | 2232300244 | https://github.com/phucpham7724 |
| Đặng Hồ Trung Hiếu | 2232300128 |https://github.com/trunghieumarketer |

---

## References

- Kaggle – Credit Card Dataset for Clustering
- scikit-learn documentation: `KMeans`, `AgglomerativeClustering`, `DBSCAN`, `PCA`, `StandardScaler`, `silhouette_score`

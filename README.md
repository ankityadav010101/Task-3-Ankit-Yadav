# 🧠 Customer Segmentation using Unsupervised Learning
### DecodeLabs Industrial Training Kit — Project 3 | Batch 2026

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Business Problem](#business-problem)
3. [Pipeline Architecture](#pipeline-architecture)
4. [Tech Stack & Requirements](#tech-stack--requirements)
5. [Installation & Setup](#installation--setup)
6. [How to Run](#how-to-run)
7. [Using Your Own Dataset](#using-your-own-dataset)
8. [Code Structure — Section by Section](#code-structure--section-by-section)
   - [Section 0 — Data Loading](#section-0--data-loading)
   - [Section 1 — EDA](#section-1--exploratory-data-analysis-eda)
   - [Section 2 — Standardization](#section-2--preprocessing--standardization-phase-1-scale)
   - [Section 3 — PCA](#section-3--principal-component-analysis-phase-2-compress)
   - [Section 4 — Optimal K](#section-4--finding-optimal-k-diagnostic-gatekeepers)
   - [Section 5 — K-Means Clustering](#section-5--k-means-clustering-phase-3-cluster)
   - [Section 6 — Visualization](#section-6--visualization)
   - [Section 7 — Persona Translation](#section-7--persona-translation-phase-4-translate)
   - [Section 8 — Export](#section-8--export)
9. [Output Files](#output-files)
10. [The Strategic Persona Matrix](#the-strategic-persona-matrix)
11. [Key Concepts Explained](#key-concepts-explained)
12. [Common Errors & Fixes](#common-errors--fixes)
13. [Project Checklist](#project-checklist)

---

## Project Overview

This project implements a full **Unsupervised Machine Learning pipeline** for customer segmentation. The goal is to take raw, unlabeled retail data and — using only mathematics — discover hidden behavioral groupings, then translate those groupings into actionable business personas that a marketing team can act on.

This is **not** a classification problem. There are no labels. The algorithm must discover structure on its own.

**Core Techniques Used:**
- StandardScaler (Feature Standardization)
- Principal Component Analysis / PCA (Dimensionality Reduction)
- K-Means Clustering (Unsupervised Grouping)
- Elbow Method + Silhouette Score (Cluster Validation)
- Centroid Reverse-Engineering (Business Translation)

---

## Business Problem

Modern retail databases capture dozens of behavioral variables per customer — age, income, purchase frequency, tenure, spending score, and more. With this many dimensions, it is mathematically impossible for humans to detect natural groupings by looking at the data.

**The Challenge:** Raw data is high-dimensional, unscaled, and unlabeled. Standard distance metrics break down at high dimensions (the Curse of Dimensionality).

**The Goal:** Transform raw consumer behavioral signals into mathematically isolated, strategically actionable market segments — without any prior labels.

---

## Pipeline Architecture

The entire project follows a 4-phase Input-Process-Output (IPO) architecture:

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  PHASE 1 │───▶│  PHASE 2 │───▶│  PHASE 3 │───▶│  PHASE 4 │
│  SCALE   │    │ COMPRESS │    │ CLUSTER  │    │TRANSLATE │
│          │    │          │    │          │    │          │
│Standard  │    │   PCA    │    │ K-Means  │    │ Business │
│ Scaler   │    │          │    │Algorithm │    │ Personas │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
  (Input)         (Process)       (Process)       (Output)
```

| Phase | What It Does | Why It's Needed |
|-------|-------------|-----------------|
| SCALE | Standardizes all features to mean=0, std=1 | Prevents high-magnitude features (e.g., income $100k) from dominating low-magnitude ones (e.g., frequency 0–10) |
| COMPRESS | Reduces 20+ dimensions to 4–5 Principal Components | Eliminates the Curse of Dimensionality; makes distance metrics meaningful |
| CLUSTER | Groups customers using K-Means algorithm | Finds natural mathematical groupings in the compressed space |
| TRANSLATE | Reverse-engineers cluster centroids to original units | Converts abstract coordinates into human-readable business personas |

---

## Tech Stack & Requirements

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.8+ | Core language |
| pandas | latest | Data loading and manipulation |
| numpy | latest | Numerical operations |
| scikit-learn | latest | StandardScaler, PCA, KMeans, silhouette_score |
| matplotlib | latest | All visualizations |
| kneed | latest | Automated elbow detection (Kneedle algorithm) |

---

## Installation & Setup

**Step 1 — Make sure Python is installed**

Open your terminal (Command Prompt / PowerShell on Windows, Terminal on Mac/Linux) and run:
```bash
python --version
```
You should see Python 3.8 or higher. If not, download it from python.org.

**Step 2 — Install all required libraries**

```bash
pip install pandas numpy scikit-learn matplotlib kneed
```

**Step 3 — Place your script and data in the same folder**

```
project3/
├── customer_segmentation.py    ← the main script
├── Mall_Customers.csv          ← your dataset (optional)
└── README.md                   ← this file
```

---

## How to Run

### Option A — Terminal / Command Prompt (Recommended)

```bash
# Navigate to your project folder
cd path/to/project3

# Run the script
python customer_segmentation.py
```

### Option B — VS Code

1. Open the `project3` folder in VS Code
2. Open `customer_segmentation.py`
3. Press `Ctrl + `` ` to open the terminal
4. Run: `python customer_segmentation.py`

### Option C — Google Colab (No installation needed)

```python
# Cell 1 — Install dependencies
!pip install kneed

# Cell 2 — Upload and run
from google.colab import files
uploaded = files.upload()   # upload customer_segmentation.py
%run customer_segmentation.py
```

### Option D — Jupyter Notebook

```python
# Cell 1
!pip install kneed scikit-learn matplotlib pandas numpy

# Cell 2
%run customer_segmentation.py
```

---

## Using Your Own Dataset

By default the script generates synthetic data. To use a real dataset, open `customer_segmentation.py`, find the `main()` function at the bottom, and change this line:

```python
# BEFORE (synthetic data)
df = load_data()

# AFTER (your real CSV file)
df = load_data("Mall_Customers.csv")
```

**Expected CSV format** — your file should have columns like these (exact names can vary):

| CustomerID | Gender | Age | Annual Income (k$) | Spending Score (1-100) |
|------------|--------|-----|--------------------|------------------------|
| 1 | Male | 19 | 15 | 39 |
| 2 | Male | 21 | 15 | 81 |

**If your column names are different**, update the `preprocess()` function's drop list and encoding logic to match your actual column names.

**Recommended free datasets:**
- Mall Customer Segmentation Dataset — Kaggle
- E-Commerce Customer Data — UCI Machine Learning Repository

---

## Code Structure — Section by Section

### Section 0 — Data Loading

**Function:** `load_data(filepath)`

**What it does:** Loads the dataset from a CSV file. If no file is provided, generates a 200-customer synthetic dataset that mirrors the 4-persona structure from the DecodeLabs project brief.

```python
df = load_data()                        # use synthetic data
df = load_data("Mall_Customers.csv")    # use your own CSV
```

The synthetic dataset includes these columns:
- `CustomerID` — unique identifier (dropped before modeling)
- `Gender` — Male / Female
- `Age` — 18 to 70
- `Annual_Income_k` — annual income in thousands ($)
- `Spending_Score` — mall-assigned score from 1 to 100
- `Avg_Monthly_Freq` — average purchases per month
- `Tenure_Years` — how long they have been a customer

---

### Section 1 — Exploratory Data Analysis (EDA)

**Function:** `run_eda(df)`

**What it does:** Prints a quick statistical summary to understand the data before modeling.

**Output includes:**
- First 5 rows (`df.head()`)
- Shape — number of rows and columns
- Data types of each column
- Missing value counts — important! K-Means cannot handle nulls
- Descriptive statistics — mean, std, min, max, quartiles for every column

**Why it matters:** You must understand your data before running any algorithm. Missing values will crash the model. Outliers can distort clusters.

---

### Section 2 — Preprocessing & Standardization (Phase 1: SCALE)

**Function:** `preprocess(df)`

**The Problem — Why scaling is mandatory:**

K-Means uses Euclidean distance: `d(p, q) = √(Σ(pi − qi)²)`

Because this formula treats all directions equally, a feature with large magnitude (Annual Income: $15,000 – $140,000) will completely dominate a feature with small magnitude (Spending Score: 1 – 100). The income axis is 1,000× larger, making the spending score mathematically invisible to the algorithm.

**The Fix — StandardScaler:**

```
z = (x − μ) / σ
```

Where:
- `x` = original value
- `μ` = mean of that feature
- `σ` = standard deviation of that feature

After scaling, every feature has mean = 0 and standard deviation = 1. All features now have equal mathematical voting power. The algorithm sees patterns in behavior, not patterns in units of measurement.

**What this section also does:**
- Drops `CustomerID` (not a behavioral feature)
- Encodes `Gender` as 0/1 (Male=0, Female=1) since algorithms require numbers

**Output:** `X_scaled` — a numpy array of shape (n_customers, n_features) with all values standardized.

---

### Section 3 — Principal Component Analysis (Phase 2: COMPRESS)

**Function:** `apply_pca(X_scaled, feature_names, variance_threshold=0.95)`

**The Problem — The Curse of Dimensionality:**

Enterprise datasets routinely have 20+ features per customer. In high-dimensional space, every data point becomes nearly equidistant from every other point. This causes standard distance metrics like Euclidean distance to fail entirely — all points look equally similar, so clustering finds nothing meaningful.

**The Fix — PCA:**

PCA is an unsupervised linear transformation that identifies orthogonal axes (Principal Components) along which the data has maximum variance. Think of it like finding the best angle to shine a light on a 3D object to cast the most informative 2D shadow.

The key equation is the Eigenvalue decomposition:
```
Σv = λv
```
Where Σ is the covariance matrix, v is an eigenvector (a principal component direction), and λ is the eigenvalue (the amount of variance explained by that component).

**The 95% Rule:**

We keep only as many components as needed to explain 95% of cumulative variance:
```
Σ EVRᵢ ≥ 0.95  (summed from i=1 to k)
```

This discards low-variance noise while preserving the core behavioral signals. A dataset with 20+ variables is typically compressed into just 4 or 5 Principal Components.

**Plots generated:**
1. Scree Plot — individual and cumulative explained variance ratio vs. number of components. The vertical line shows the cutoff point.
2. Loadings Heatmap — shows how much each original feature contributes to each principal component. Useful for interpreting what each PC represents.

**Output:** `X_pca` — compressed array of shape (n_customers, n_components), ready for clustering.

---

### Section 4 — Finding Optimal K (Diagnostic Gatekeepers)

**Function:** `find_optimal_k(X_pca, k_range)`

K-Means has a fundamental limitation: it cannot determine how many clusters exist on its own. You must tell it a value of K. This section mathematically proves what the correct K is using two independent diagnostic methods.

**Gatekeeper 1 — The Elbow Method (WCSS):**

For each value of K from 2 to 10, K-Means is fit and the Within-Cluster Sum of Squares (WCSS) is recorded:

```
WCSS = Σ ||x − μₖ||²
```

Adding more clusters always reduces WCSS. The "elbow" is the point of diminishing returns — where adding one more cluster stops giving meaningful behavioral insight and starts artificially splitting natural customer groups.

The script uses the **Kneedle Algorithm** (`kneed` library) to automatically detect this point with mathematical precision rather than visual guessing.

**Gatekeeper 2 — Silhouette Score:**

The Silhouette Score measures how well each customer fits within its assigned cluster versus how close it is to the nearest neighboring cluster:

```
s(i) = (b(i) − a(i)) / max(a(i), b(i))
```

Where:
- `a(i)` = average distance from point i to all other points in the same cluster (cohesion)
- `b(i)` = average distance from point i to all points in the nearest other cluster (separation)

**Interpretation:**
- Score near +1 → point is perfectly placed, clusters are well separated
- Score near 0 → point sits on the border between two clusters
- Score near −1 → point is likely in the wrong cluster

The K with the highest average Silhouette Score is chosen as optimal.

**Plots generated:**
1. Elbow curve — WCSS vs K with the detected elbow highlighted
2. Silhouette curve — score vs K with the best K highlighted

---

### Section 5 — K-Means Clustering (Phase 3: CLUSTER)

**Function:** `run_kmeans(X_pca, optimal_k)`

**How K-Means works — 3 iterative steps:**

1. **Initialize** — Place K centroids randomly in PCA space (using `k-means++` for smarter initialization)
2. **Assign** — Assign every customer to the nearest centroid by Euclidean distance
3. **Update** — Move each centroid to the mean position of all customers assigned to it
4. Repeat steps 2–3 until centroids stop moving (convergence)

The algorithm's mathematical goal is to minimize WCSS:
```
minimize Σ ||x − μₖ||²
```

**Parameters used:**
- `init='k-means++'` — smart centroid initialization that reduces bad random starts
- `n_init=20` — runs the algorithm 20 times with different starts, keeps the best result
- `random_state=42` — ensures reproducibility

**Output printed:**
- Final Silhouette Score (above 0.5 = good, above 0.7 = excellent)
- Final WCSS
- Cluster size distribution

---

### Section 6 — Visualization

**Function:** `visualize_clusters(X_pca, labels, kmeans, n_components)`

**Plot 1 — 2D Scatter (clusters_2d.png):**
Plots every customer as a dot in the PC1 vs PC2 space, colored by cluster assignment. Centroid positions are marked with an X. This is the standard view for presenting clustering results.

**Plot 2 — 3D Scatter (clusters_3d.png):**
Same as above but in PC1 × PC2 × PC3 space, giving a richer view of cluster separation. Only generated if 3 or more PCA components were selected.

Both plots are saved to your project folder automatically.

---

### Section 7 — Persona Translation (Phase 4: TRANSLATE)

**Function:** `build_personas(kmeans, pca, scaler, feature_names, df_original, labels)`

**The Problem:**
K-Means clustering is performed in PCA space. The centroid coordinates (e.g., `[-2.14, 0.88, 0.31, -1.05]`) are abstract synthetic numbers — they mean nothing to a marketing team.

**The Fix — Inverse Transform:**

We reverse the entire preprocessing pipeline to map centroids back to original, human-readable units:

```
Step 1: centroids_pca    → pca.inverse_transform()   → centroids_scaled
Step 2: centroids_scaled → scaler.inverse_transform() → centroids_original
```

The formula is:
```
C_original = (C_scaled ⊙ σ) + μ
```

Now instead of `[-2.14, 0.88]`, you get: `Age: 32, Income: $86k, Spending Score: 82`.

**Auto-naming Logic:**
The script automatically assigns persona names based on income and spending patterns:

| High Income | High Spending | Persona Name |
|-------------|---------------|--------------|
| ✅ Yes | ✅ Yes | High-Value Trendsetters |
| ✅ Yes | ❌ No | Affluent Conservatives |
| ❌ No | ✅ Yes | Budget-Conscious Explorers |
| ❌ No | ❌ No | Conservative Minimizers |

**Plot generated — persona_matrix.png:**
Bar charts comparing each cluster across all key metrics side by side.

---

### Section 8 — Export

**Function:** `export_results(df_original, labels, persona_names)`

Saves a labeled CSV file `customer_segments.csv` with two new columns added to the original data:
- `Cluster` — integer cluster ID (0, 1, 2, ...)
- `Persona_Name` — human-readable name (e.g., "High-Value Trendsetters")

This file can be handed directly to a marketing or CRM team.

---

## Output Files

After running the script, these files will appear in your project folder:

| File | Description |
|------|-------------|
| `pca_analysis.png` | Scree plot + PCA loadings heatmap |
| `optimal_k_analysis.png` | Elbow method + Silhouette score plots |
| `clusters_2d.png` | 2D scatter of clusters in PCA space |
| `clusters_3d.png` | 3D scatter of clusters in PCA space |
| `persona_matrix.png` | Bar charts comparing cluster profiles |
| `customer_segments.csv` | Original data with Cluster + Persona labels added |

---

## The Strategic Persona Matrix

The final output of the pipeline is a set of business personas derived from the cluster centroids. Each persona has a profile and a recommended marketing action.

| Persona | Typical Profile | Recommended Action |
|---------|----------------|-------------------|
| **High-Value Trendsetters** | Age ~32, Income ~$86k, Score ~82 | Exclusive perks, early access, experiential marketing |
| **Affluent Conservatives** | Age ~41, Income ~$88k, Score ~17 | High-touch support, warranties, loyalty programs |
| **Budget-Conscious Explorers** | Age ~25, Income ~$26k, Score ~79 | Influencer campaigns, flash sales, buy-now-pay-later |
| **Conservative Minimizers** | Age ~45, Income ~$26k, Score ~20 | Minimize spend, clear price-value messaging, basic utility |

---

## Key Concepts Explained

**Why can't we just use raw data for clustering?**
Because Euclidean distance is sensitive to scale. A $100,000 income difference completely overwhelms a 10-point difference in spending score. Standardization levels the playing field.

**Why PCA before K-Means?**
In high-dimensional space, all points become nearly equidistant (Curse of Dimensionality). PCA compresses the space into the directions of maximum variance, where distances are meaningful again.

**Why use both Elbow Method AND Silhouette Score?**
Neither method is perfect alone. The elbow method looks at compactness (WCSS), while silhouette looks at separation. When both agree on a K value, you can be confident in your choice. When they disagree, the silhouette score is generally more reliable.

**What does k-means++ initialization do?**
Instead of placing centroids randomly (which can lead to bad local minima), k-means++ spreads initial centroids far apart from each other, leading to faster convergence and better final results.

**Why run `n_init=20`?**
K-Means is sensitive to initial centroid placement. Running 20 restarts and keeping the best result ensures you find a globally good solution rather than getting stuck in a local minimum.

---

## Common Errors & Fixes

**Error: `FileNotFoundError: No such file or directory`**

The script is trying to save plots to a path that doesn't exist on your machine.

Fix — Open the script and replace all instances of `/mnt/user-data/outputs/` with `./`:

```bash
# PowerShell (Windows)
(Get-Content customer_segmentation.py) -replace '/mnt/user-data/outputs/', './' | Set-Content customer_segmentation.py
```

---

**Error: `ModuleNotFoundError: No module named 'kneed'`**

The kneed library is not installed.

Fix:
```bash
pip install kneed
```

---

**Error: `ValueError: could not convert string to float`**

A text column (like Gender) is not being encoded before scaling.

Fix: Make sure any non-numeric columns are handled in the `preprocess()` function. The script encodes Gender automatically, but if your dataset has other text columns, add similar encoding logic.

---

**Error: `FileNotFoundError: your_file.csv not found`**

The CSV file is not in the same folder as the script.

Fix: Either move the CSV into the same folder, or provide the full path:
```python
df = load_data("C:/Users/YourName/Downloads/Mall_Customers.csv")
```

---

**Silhouette score is very low (below 0.3)**

This means the clusters overlap significantly and are not well separated.

Possible causes and fixes:
- Try a different K range
- Check if your data actually has natural groupings (plot it first)
- Make sure you are not including ID columns in the features
- Try removing outliers before clustering

---

## Project Checklist

Use this to verify you have completed all requirements from the DecodeLabs project brief:

- [ ] Dataset loaded and EDA completed
- [ ] Missing values handled (none remaining)
- [ ] StandardScaler applied — mean ≈ 0, std ≈ 1 confirmed
- [ ] PCA applied with 95% cumulative variance threshold
- [ ] Scree plot generated showing components selected
- [ ] PCA loadings heatmap generated
- [ ] Elbow Method plot generated with elbow point identified
- [ ] Silhouette Score plot generated with best K identified
- [ ] Final K-Means model trained with optimal K
- [ ] Final silhouette score reported (target > 0.5)
- [ ] Cluster sizes reported (no cluster should be near-empty)
- [ ] 2D PCA scatter plot generated with colored clusters
- [ ] 3D PCA scatter plot generated (bonus)
- [ ] Centroids reverse-engineered to original feature space
- [ ] Each cluster named with a business persona
- [ ] Recommended marketing action defined for each persona
- [ ] Labeled CSV exported with Cluster + Persona columns
- [ ] All output plots saved to project folder

---

*DecodeLabs Industrial Training Kit | Project 3 | Batch 2026*
*Powered by DecodeLabs — www.decodelabs.tech*

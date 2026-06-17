# =============================================================================
# PROJECT 3: CUSTOMER SEGMENTATION — UNSUPERVISED LEARNING
# DecodeLabs Industrial Training Kit | Batch 2026
# Pipeline: SCALE → COMPRESS (PCA) → CLUSTER (K-Means) → TRANSLATE (Personas)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from mpl_toolkits.mplot3d import Axes3D
import warnings
warnings.filterwarnings('ignore')

# Optional: use kneed library for automated elbow detection
# pip install kneed
try:
    from kneed import KneeLocator
    KNEED_AVAILABLE = True
except ImportError:
    KNEED_AVAILABLE = False
    print("[INFO] 'kneed' library not found. Install with: pip install kneed")


# =============================================================================
# SECTION 0: DATA LOADING
# Replace this block with your actual dataset loading
# Expected columns: Age, Annual Income (k$), Spending Score (1-100), etc.
# Dataset used here mirrors the Mall Customer Segmentation dataset structure.
# =============================================================================

def load_data(filepath: str = None) -> pd.DataFrame:
    """
    Load the dataset. If no filepath is provided, a synthetic 200-customer
    dataset is generated for demonstration purposes.
    Replace with: df = pd.read_csv('your_dataset.csv')
    """
    if filepath:
        df = pd.read_csv("customer_segments.csv")
        print(f"[DATA] Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")
        return df

    # --- Synthetic Dataset (replace with real data) ---
    np.random.seed(42)
    n = 200

    # Simulate 4 natural customer clusters
    segments = {
        "Affluent_Conservative": {
            "n": 50, "age": (41, 5), "income": (88, 8), "score": (17, 4)
        },
        "High_Value_Trendsetter": {
            "n": 50, "age": (32, 5), "income": (86, 8), "score": (82, 6)
        },
        "Budget_Conscious_Explorer": {
            "n": 50, "age": (25, 4), "income": (25, 5), "score": (79, 6)
        },
        "Conservative_Minimizer": {
            "n": 50, "age": (45, 6), "income": (26, 5), "score": (20, 4)
        },
    }

    rows = []
    genders = ["Male", "Female"]
    for seg, params in segments.items():
        for _ in range(params["n"]):
            age    = int(np.clip(np.random.normal(*params["age"]), 18, 70))
            income = round(np.clip(np.random.normal(*params["income"]), 15, 140), 1)
            score  = int(np.clip(np.random.normal(*params["score"]), 1, 100))
            # Add 3 extra behavioral features to hit 20+ columns later
            freq   = round(np.random.normal(score / 20, 0.5), 2)
            tenure = int(np.clip(np.random.normal(age - 20, 3), 1, 20))
            gender = np.random.choice(genders)
            rows.append([gender, age, income, score, freq, tenure])

    df = pd.DataFrame(rows, columns=[
        "Gender", "Age", "Annual_Income_k", "Spending_Score",
        "Avg_Monthly_Freq", "Tenure_Years"
    ])
    df.insert(0, "CustomerID", range(1, len(df) + 1))

    print(f"[DATA] Synthetic dataset generated: {df.shape[0]} rows × {df.shape[1]} cols")
    return df


# =============================================================================
# SECTION 1: EXPLORATORY DATA ANALYSIS
# =============================================================================

def run_eda(df: pd.DataFrame) -> None:
    print("\n" + "="*60)
    print("SECTION 1 — EXPLORATORY DATA ANALYSIS")
    print("="*60)
    print(df.head())
    print(f"\nShape   : {df.shape}")
    print(f"\nDtypes  :\n{df.dtypes}")
    print(f"\nMissing :\n{df.isnull().sum()}")
    print(f"\nDescribe:\n{df.describe().T}")


# =============================================================================
# SECTION 2: PREPROCESSING — PHASE 1 (SCALE)
# =============================================================================

def preprocess(df: pd.DataFrame):
    """
    Encode categoricals, drop ID, apply StandardScaler.
    Returns: X_scaled (np.ndarray), scaler, feature_names (list)
    """
    print("\n" + "="*60)
    print("SECTION 2 — PREPROCESSING & STANDARDIZATION")
    print("="*60)

    data = df.copy()

    # Drop non-feature columns
    drop_cols = [c for c in ["CustomerID"] if c in data.columns]
    data.drop(columns=drop_cols, inplace=True)

    # Encode Gender (or any other object columns)
    for col in data.select_dtypes(include="object").columns:
        data[col] = data[col].map({"Female": 1, "Male": 0}).fillna(
            data[col].astype("category").cat.codes
        )

    feature_names = data.columns.tolist()

    # StandardScaler: z = (x - μ) / σ
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data)

    print(f"Features after preprocessing : {feature_names}")
    print(f"Scaled array shape           : {X_scaled.shape}")
    print(f"Mean (should ≈ 0)            : {X_scaled.mean(axis=0).round(3)}")
    print(f"Std  (should ≈ 1)            : {X_scaled.std(axis=0).round(3)}")

    return X_scaled, scaler, feature_names


# =============================================================================
# SECTION 3: PHASE 2 — DIMENSIONALITY REDUCTION (PCA)
# =============================================================================

def apply_pca(X_scaled: np.ndarray, feature_names: list, variance_threshold: float = 0.95):
    """
    Apply PCA with 95% cumulative explained variance threshold.
    Returns: X_pca, pca object, n_components chosen
    """
    print("\n" + "="*60)
    print("SECTION 3 — PCA (Dimensionality Reduction)")
    print("="*60)

    # Step A: Fit full PCA to inspect variance
    pca_full = PCA(random_state=42)
    pca_full.fit(X_scaled)
    evr = pca_full.explained_variance_ratio_
    cumulative = np.cumsum(evr)

    # Determine minimum components for threshold
    n_components = int(np.argmax(cumulative >= variance_threshold)) + 1
    print(f"Variance threshold : {variance_threshold*100:.0f}%")
    print(f"Components needed  : {n_components}")
    print(f"Cumulative EVR     : {cumulative[n_components-1]*100:.2f}%")

    # --- Plot: Cumulative Explained Variance ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].bar(range(1, len(evr)+1), evr, alpha=0.7, color="#4A6FA5", label="Individual EVR")
    axes[0].step(range(1, len(cumulative)+1), cumulative, where="mid",
                 color="#E07A5F", linewidth=2, label="Cumulative EVR")
    axes[0].axhline(variance_threshold, linestyle="--", color="gray", linewidth=1)
    axes[0].axvline(n_components, linestyle="--", color="#E07A5F", linewidth=1,
                    label=f"K={n_components} → {variance_threshold*100:.0f}% variance")
    axes[0].set_xlabel("Principal Component", fontsize=12)
    axes[0].set_ylabel("Explained Variance Ratio", fontsize=12)
    axes[0].set_title("PCA: Scree Plot & Cumulative EVR", fontsize=14, fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # PCA Loadings heatmap (first 4 PCs vs features)
    pca_show = PCA(n_components=min(4, X_scaled.shape[1]), random_state=42)
    pca_show.fit(X_scaled)
    loadings = pd.DataFrame(
        pca_show.components_.T,
        index=feature_names,
        columns=[f"PC{i+1}" for i in range(pca_show.n_components_)]
    )
    im = axes[1].imshow(loadings.values, cmap="RdBu_r", aspect="auto", vmin=-1, vmax=1)
    axes[1].set_xticks(range(pca_show.n_components_))
    axes[1].set_xticklabels(loadings.columns)
    axes[1].set_yticks(range(len(feature_names)))
    axes[1].set_yticklabels(feature_names)
    plt.colorbar(im, ax=axes[1])
    axes[1].set_title("PCA Loadings Heatmap", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("./pca_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[PLOT] Saved: pca_analysis.png")

    # Step B: Final PCA with chosen n_components
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    print(f"PCA output shape: {X_pca.shape}")

    return X_pca, pca, n_components


# =============================================================================
# SECTION 4: PHASE 3 — FINDING OPTIMAL K
#   Gatekeeper 1: Elbow Method (WCSS)
#   Gatekeeper 2: Silhouette Score
# =============================================================================

def find_optimal_k(X_pca: np.ndarray, k_range: range = range(2, 11)):
    """
    Use Elbow Method + Silhouette Score to determine optimal K.
    Returns: optimal_k (int)
    """
    print("\n" + "="*60)
    print("SECTION 4 — FINDING OPTIMAL K")
    print("="*60)

    wcss        = []
    sil_scores  = []
    k_values    = list(k_range)

    for k in k_values:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=42)
        labels = km.fit_predict(X_pca)
        wcss.append(km.inertia_)
        sil_scores.append(silhouette_score(X_pca, labels))
        print(f"  K={k:2d} | WCSS={km.inertia_:10.2f} | Silhouette={sil_scores[-1]:.4f}")

    # Automated elbow detection
    if KNEED_AVAILABLE:
        kl = KneeLocator(k_values, wcss, curve="convex", direction="decreasing")
        elbow_k = kl.elbow
        print(f"\n[Kneed] Detected elbow at K = {elbow_k}")
    else:
        # Simple heuristic: largest second-derivative
        diffs = np.diff(wcss, 2)
        elbow_k = k_values[np.argmax(np.abs(diffs)) + 1]
        print(f"\n[Heuristic] Estimated elbow at K = {elbow_k}")

    best_sil_k = k_values[np.argmax(sil_scores)]
    print(f"[Silhouette] Best K by silhouette = {best_sil_k} "
          f"(score={max(sil_scores):.4f})")

    # Consensus vote
    optimal_k = best_sil_k  # silhouette is more robust; override if needed
    print(f"\n>>> Chosen Optimal K = {optimal_k} <<<")

    # --- Plot: Elbow + Silhouette side by side ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Elbow
    axes[0].plot(k_values, wcss, "o-", color="#4A6FA5", linewidth=2, markersize=7)
    axes[0].axvline(elbow_k, linestyle="--", color="#E07A5F", linewidth=1.5,
                    label=f"Elbow K={elbow_k}")
    axes[0].set_xlabel("Number of Clusters (K)", fontsize=12)
    axes[0].set_ylabel("WCSS (Inertia)", fontsize=12)
    axes[0].set_title("Elbow Method", fontsize=14, fontweight="bold")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Silhouette
    axes[1].plot(k_values, sil_scores, "s-", color="#3D8B5E", linewidth=2, markersize=7)
    axes[1].axvline(best_sil_k, linestyle="--", color="#E07A5F", linewidth=1.5,
                    label=f"Best K={best_sil_k}")
    axes[1].set_xlabel("Number of Clusters (K)", fontsize=12)
    axes[1].set_ylabel("Silhouette Score", fontsize=12)
    axes[1].set_title("Silhouette Score", fontsize=14, fontweight="bold")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.suptitle("Diagnostic Gatekeepers: Proving Optimal K", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig("./optimal_k_analysis.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[PLOT] Saved: optimal_k_analysis.png")

    return optimal_k, wcss, sil_scores


# =============================================================================
# SECTION 5: PHASE 3 — FINAL K-MEANS CLUSTERING
# =============================================================================

def run_kmeans(X_pca: np.ndarray, optimal_k: int):
    """
    Fit final K-Means model with optimal K.
    Returns: labels, kmeans model
    """
    print("\n" + "="*60)
    print(f"SECTION 5 — K-MEANS CLUSTERING  (K={optimal_k})")
    print("="*60)

    kmeans = KMeans(n_clusters=optimal_k, init="k-means++", n_init=20, random_state=42)
    labels = kmeans.fit_predict(X_pca)

    final_sil = silhouette_score(X_pca, labels)
    print(f"Final Silhouette Score : {final_sil:.4f}  (>0.5 = good, >0.7 = excellent)")
    print(f"Final WCSS (Inertia)   : {kmeans.inertia_:.2f}")

    unique, counts = np.unique(labels, return_counts=True)
    print("\nCluster Distribution:")
    for cl, cnt in zip(unique, counts):
        print(f"  Cluster {cl}: {cnt} customers ({cnt/len(labels)*100:.1f}%)")

    return labels, kmeans


# =============================================================================
# SECTION 6: VISUALIZATION
# =============================================================================

CLUSTER_COLORS = ["#4A6FA5", "#E07A5F", "#F2CC8F", "#3D8B5E",
                  "#9C89B8", "#F4A261", "#2A9D8F", "#E9C46A"]

def visualize_clusters(X_pca: np.ndarray, labels: np.ndarray, kmeans,
                        n_components: int) -> None:
    print("\n" + "="*60)
    print("SECTION 6 — VISUALIZATION")
    print("="*60)

    k = len(np.unique(labels))
    colors = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in labels]

    # --- 2D Scatter (PC1 vs PC2) ---
    fig, ax = plt.subplots(figsize=(10, 7))
    for cl in range(k):
        mask = labels == cl
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=CLUSTER_COLORS[cl], label=f"Cluster {cl}", alpha=0.7, s=60, edgecolors="white")

    centroids_pca = kmeans.cluster_centers_
    ax.scatter(centroids_pca[:, 0], centroids_pca[:, 1],
               c="black", marker="X", s=200, zorder=5, label="Centroids")

    ax.set_xlabel("Principal Component 1", fontsize=13)
    ax.set_ylabel("Principal Component 2", fontsize=13)
    ax.set_title("K-Means Clusters in PCA Space (2D)", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("./clusters_2d.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[PLOT] Saved: clusters_2d.png")

    # --- 3D Scatter (PC1, PC2, PC3) — only if ≥ 3 components ---
    if n_components >= 3:
        fig3d = plt.figure(figsize=(11, 8))
        ax3d  = fig3d.add_subplot(111, projection="3d")
        for cl in range(k):
            mask = labels == cl
            ax3d.scatter(X_pca[mask, 0], X_pca[mask, 1], X_pca[mask, 2],
                         c=CLUSTER_COLORS[cl], label=f"Cluster {cl}", alpha=0.7, s=50)

        ax3d.set_xlabel("PC1"); ax3d.set_ylabel("PC2"); ax3d.set_zlabel("PC3")
        ax3d.set_title("K-Means Clusters in PCA Space (3D)", fontsize=14, fontweight="bold")
        ax3d.legend()
        plt.tight_layout()
        plt.savefig("./clusters_3d.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("[PLOT] Saved: clusters_3d.png")
    else:
        print("[INFO] Skipping 3D plot — fewer than 3 PCA components.")


# =============================================================================
# SECTION 7: PHASE 4 — CENTROID REVERSE-ENGINEERING & PERSONA TRANSLATION
# =============================================================================

def build_personas(kmeans, pca, scaler, feature_names: list,
                   df_original: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Reverse-engineer PCA centroids back to original feature space.
    Compute per-cluster stats and print business personas.
    """
    print("\n" + "="*60)
    print("SECTION 7 — PERSONA TRANSLATION (Reverse-Engineering Centroids)")
    print("="*60)

    # Inverse transform: PCA space → scaled → original
    centroids_pca    = kmeans.cluster_centers_
    centroids_scaled = pca.inverse_transform(centroids_pca)
    centroids_orig   = scaler.inverse_transform(centroids_scaled)

    centroid_df = pd.DataFrame(centroids_orig, columns=feature_names)
    centroid_df.index.name = "Cluster"
    print("\nCentroid values (original feature space):")
    print(centroid_df.round(2).to_string())

    # Add cluster label to original data
    df_labeled = df_original.copy()
    df_labeled["Cluster"] = labels

    # Compute per-cluster descriptive stats
    numeric_cols = df_original.select_dtypes(include=np.number).columns.tolist()
    cluster_stats = df_labeled.groupby("Cluster")[numeric_cols].mean().round(2)

    if "Gender" in df_labeled.columns:
        gender_pct = df_labeled.groupby("Cluster")["Gender"].apply(
            lambda x: (x == "Female").mean() * 100
        ).round(1)
        cluster_stats["Pct_Female"] = gender_pct

    cluster_stats["Size"] = df_labeled.groupby("Cluster").size()
    print("\nPer-Cluster Stats:")
    print(cluster_stats.to_string())

    # --- Persona definitions (auto-named by spending & income) ---
    persona_names = _auto_name_personas(cluster_stats)

    print("\n" + "─"*60)
    print("STRATEGIC PERSONA MATRIX")
    print("─"*60)
    for cl, name in persona_names.items():
        row = cluster_stats.loc[cl]
        print(f"\n  Cluster {cl}: {name}")
        print(f"    Size             : {int(row['Size'])} customers")
        if "Age" in row: print(f"    Avg Age          : {row['Age']:.1f}")
        if "Annual_Income_k" in row: print(f"    Avg Income       : ${row['Annual_Income_k']:.1f}k")
        if "Spending_Score" in row: print(f"    Spending Score   : {row['Spending_Score']:.1f}/100")
        if "Pct_Female" in row: print(f"    % Female         : {row['Pct_Female']:.0f}%")
        print(f"    Recommended Action: {_get_action(name)}")

    # --- Persona Visualization ---
    _plot_persona_matrix(cluster_stats, persona_names, feature_names)

    return cluster_stats


def _auto_name_personas(stats: pd.DataFrame) -> dict:
    """Auto-assign persona names based on income & spending patterns."""
    names = {}
    for cl in stats.index:
        income  = stats.loc[cl, "Annual_Income_k"] if "Annual_Income_k" in stats.columns else 50
        score   = stats.loc[cl, "Spending_Score"]  if "Spending_Score"  in stats.columns else 50
        high_i  = income >= 60
        high_s  = score  >= 50
        if high_i and high_s:
            names[cl] = "High-Value Trendsetters"
        elif high_i and not high_s:
            names[cl] = "Affluent Conservatives"
        elif not high_i and high_s:
            names[cl] = "Budget-Conscious Explorers"
        else:
            names[cl] = "Conservative Minimizers"
    return names


def _get_action(persona: str) -> str:
    actions = {
        "High-Value Trendsetters"   : "Exclusive perks, early access, experiential marketing",
        "Affluent Conservatives"    : "High-touch support, warranties, loyalty programs",
        "Budget-Conscious Explorers": "Influencer campaigns, flash sales, buy-now-pay-later",
        "Conservative Minimizers"   : "Minimize spend, clear price-value messaging, basic utility",
    }
    return actions.get(persona, "Personalized engagement")


def _plot_persona_matrix(stats: pd.DataFrame, persona_names: dict, feature_names: list):
    """Radar + bar chart persona summary."""
    numeric_cols = [c for c in ["Age", "Annual_Income_k", "Spending_Score",
                                 "Avg_Monthly_Freq", "Tenure_Years"] if c in stats.columns]
    if len(numeric_cols) < 2:
        return

    k = len(stats)
    fig, axes = plt.subplots(1, len(numeric_cols), figsize=(4 * len(numeric_cols), 5))
    if len(numeric_cols) == 1:
        axes = [axes]

    for ax, col in zip(axes, numeric_cols):
        vals   = stats[col].values
        clrs   = [CLUSTER_COLORS[i % len(CLUSTER_COLORS)] for i in range(k)]
        lbls   = [f"C{i}\n{persona_names[i].split()[0]}" for i in stats.index]
        bars   = ax.bar(lbls, vals, color=clrs, edgecolor="white", linewidth=1.2)
        ax.set_title(col.replace("_", " "), fontsize=11, fontweight="bold")
        ax.set_ylabel(col.replace("_", " "))
        ax.grid(True, alpha=0.3, axis="y")
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Strategic Persona Matrix — Cluster Profiles", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("./persona_matrix.png", dpi=150, bbox_inches="tight")
    plt.show()
    print("[PLOT] Saved: persona_matrix.png")


# =============================================================================
# SECTION 8: EXPORT LABELED DATASET
# =============================================================================

def export_results(df_original: pd.DataFrame, labels: np.ndarray,
                   persona_names: dict) -> None:
    df_out = df_original.copy()
    df_out["Cluster"]      = labels
    df_out["Persona_Name"] = df_out["Cluster"].map(persona_names)
    outpath = "./customer_segments.csv"
    df_out.to_csv(outpath, index=False)
    print(f"\n[EXPORT] Labeled dataset saved to: {outpath}")
    print(df_out.head(10).to_string(index=False))


# =============================================================================
# MAIN PIPELINE
# =============================================================================

def main():
    print("\n" + "█"*60)
    print("  DecodeLabs | Project 3 — Customer Segmentation Pipeline")
    print("█"*60)

    # ── 0. Load ──────────────────────────────────────────────────
    # To use your own CSV:  df = load_data("Mall_Customers.csv")
    df = load_data()

    # ── 1. EDA ───────────────────────────────────────────────────
    run_eda(df)

    # ── 2. Preprocess (SCALE) ────────────────────────────────────
    X_scaled, scaler, feature_names = preprocess(df)

    # ── 3. PCA (COMPRESS) ────────────────────────────────────────
    X_pca, pca, n_components = apply_pca(X_scaled, feature_names, variance_threshold=0.95)

    # ── 4. Find Optimal K ────────────────────────────────────────
    optimal_k, wcss, sil_scores = find_optimal_k(X_pca, k_range=range(2, 11))

    # ── 5. Final K-Means (CLUSTER) ───────────────────────────────
    labels, kmeans = run_kmeans(X_pca, optimal_k)

    # ── 6. Visualize ─────────────────────────────────────────────
    visualize_clusters(X_pca, labels, kmeans, n_components)

    # ── 7. Personas (TRANSLATE) ──────────────────────────────────
    cluster_stats = build_personas(kmeans, pca, scaler, feature_names, df, labels)

    # ── 8. Export ────────────────────────────────────────────────
    persona_names = _auto_name_personas(cluster_stats)
    export_results(df, labels, persona_names)

    print("\n" + "█"*60)
    print("  Pipeline Complete! All outputs saved to /outputs/")
    print("█"*60)


if __name__ == "__main__":
    main()

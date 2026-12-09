"""Explore wine chemistry with PCA and K-Means, then reveal the cultivars."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


RESULTS = Path(__file__).resolve().parent / "results"
BLUE = "#166b87"


def save_table(table, name):
    """Write a result table and show it in the terminal."""
    table.to_csv(RESULTS / f"B_{name}.csv", index=False)
    print(f"\n{name.replace('_', ' ').title()}\n{table.to_string(index=False)}")


def save_plot(fig, name):
    fig.savefig(RESULTS / f"B_{name}.png", dpi=150)
    plt.close(fig)


def plot_scores(scores, ratios, labels=None):
    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    if labels is None:
        ax.scatter(scores[:, 0], scores[:, 1], s=20, color=BLUE, alpha=0.77)
        name = "pca_unlabeled"
        title = "Wine chemistry in the first two principal components"
    else:
        colors = [BLUE, "#bd6226", "#407846"]
        markers = ["o", "s", "^"]
        for cluster, (color, marker) in enumerate(zip(colors, markers)):
            members = scores[labels == cluster]
            ax.scatter(members[:, 0], members[:, 1], s=23, color=color,
                       alpha=0.8, marker=marker, label=f"Cluster {cluster}")
        ax.legend(frameon=False)
        name = "pca_clusters"
        title = "K-Means clusters projected onto PC1 and PC2"
    ax.set(title=title, xlabel=f"PC1 score ({ratios[0]:.1%} of variance)",
           ylabel=f"PC2 score ({ratios[1]:.1%} of variance)")
    ax.grid(alpha=0.24)
    ax.set_axisbelow(True)
    save_plot(fig, name)


def sorted_loadings(weights, features):
    loadings = pd.Series(weights, index=features)
    return loadings.loc[loadings.abs().sort_values(ascending=False).index]


def fit_clusters(values, k, *, n_init=10, seed=0):
    return KMeans(n_clusters=k, init="k-means++", n_init=n_init, max_iter=300,
                  random_state=seed).fit(values)


def report_cultivar_agreement(cultivar, assignments):
    agreements = []
    crosstabs = []
    for representation, labels in assignments.items():
        table = pd.crosstab(cultivar, labels, rownames=["cultivar"])
        majority_matches = int(table.max(axis=0).sum())
        agreements.append({"representation": representation,
                           "majority_matches": majority_matches,
                           "total": len(cultivar),
                           "agreement": majority_matches / len(cultivar)})
        table = table.add_prefix("cluster_").reset_index()
        table.insert(0, "representation", representation)
        crosstabs.append(table)
    save_table(pd.concat(crosstabs, ignore_index=True), "crosstabs")
    save_table(pd.DataFrame(agreements), "agreement")


def compare_supervised_models(features, cultivar):
    train_x, test_x, train_y, test_y = train_test_split(
        features, cultivar, test_size=0.25, random_state=42, stratify=cultivar
    )
    models = {
        "all_scaled_features": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        "scaled_pc1_pc2": make_pipeline(StandardScaler(), PCA(n_components=2),
                                       KNeighborsClassifier(5)),
    }
    comparisons = []
    for representation, model in models.items():
        model.fit(train_x, train_y)
        comparisons.append({"representation": representation, "train_rows": len(train_y),
                            "test_rows": len(test_y), "test_accuracy": model.score(test_x, test_y)})
    save_table(pd.DataFrame(comparisons), "bonus")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)

    # B1. Load measurements and leave cultivar labels unused until B6.
    wine = load_wine(as_frame=True)
    features = wine.data
    print(wine.DESCR)
    print(features.describe().to_string())
    summary = features.describe().T
    summary["range"] = summary["max"] - summary["min"]
    save_table(summary.rename_axis("feature").reset_index(), "feature_summary")

    # B2. PCA centres raw measurements in their original numerical units.
    raw_pca = PCA().fit(features)
    raw_pc1 = sorted_loadings(raw_pca.components_[0], features.columns)
    print(f"\nRaw PC1 explained variance ratio: {raw_pca.explained_variance_ratio_[0]:.9f}")
    save_table(raw_pc1.rename_axis("feature").rename("loading").reset_index(), "raw_pc1")

    # B3. Standardise the inputs and repeat the analysis.
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)
    scaled_means = scaled.mean(axis=0)
    scaled_stds = scaled.std(axis=0)
    print(f"\nScaled means: {scaled_means}\nScaled population SDs: {scaled_stds}")
    np.testing.assert_allclose(scaled_means, 0.0, atol=1e-12)
    np.testing.assert_allclose(scaled_stds, 1.0, atol=1e-12)

    pca = PCA().fit(scaled)
    ratios = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratios)
    components = np.arange(1, len(ratios) + 1)
    save_table(pd.DataFrame({"component": components, "explained_variance_ratio": ratios,
                             "cumulative_ratio": cumulative}), "scaled_variance")
    print(f"Components to retain 90%: {np.searchsorted(cumulative, 0.90) + 1}")
    pc1 = sorted_loadings(pca.components_[0], features.columns)
    pc2 = sorted_loadings(pca.components_[1], features.columns)
    save_table(pd.DataFrame({"pc1_feature": pc1.index, "pc1_loading": pc1.to_numpy(),
                             "pc2_feature": pc2.index, "pc2_loading": pc2.to_numpy()}),
               "scaled_loadings")

    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    ax.bar(components, ratios, color=BLUE, label="Component")
    ax.plot(components, cumulative, "o-", color="#a75325", label="Cumulative")
    ax.axhline(0.9, color="#5c656b", linestyle="--", label="90% target")
    ax.set(title="Explained variance after scaling", xlabel="Principal component",
           ylabel="Fraction of variance", xticks=components, ylim=(0, 1.05))
    ax.legend(frameon=False, loc="center right")
    save_plot(fig, "scree")

    scores = pca.transform(scaled)
    plot_scores(scores, ratios)

    # B4. Compare single starts and then sweep k with 10 starts per fit.
    starts = [fit_clusters(scaled, 3, n_init=1, seed=seed).inertia_ for seed in range(8)]
    save_table(pd.DataFrame({"seed": range(8), "inertia": starts}), "kmeans_starts")
    fits = {k: fit_clusters(scaled, k) for k in range(1, 11)}
    elbow = pd.DataFrame({"k": list(fits), "inertia": [fit.inertia_ for fit in fits.values()]})
    save_table(elbow, "elbow")

    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    ax.plot(elbow["k"], elbow["inertia"], "o-", color=BLUE)
    ax.set(title="K-Means elbow on scaled wine measurements", xlabel="Number of clusters",
           ylabel="Inertia (sum of squared distances)", xticks=elbow["k"])
    ax.grid(axis="y", alpha=0.24)
    save_plot(fig, "elbow")

    # B5. Use the elbow choice and convert its centres back to recorded units.
    chosen_k = 3
    clusters = fits[chosen_k]
    centers = pd.DataFrame(scaler.inverse_transform(clusters.cluster_centers_),
                           columns=features.columns)
    centers.insert(0, "size", np.bincount(clusters.labels_, minlength=chosen_k))
    centers.insert(0, "cluster", range(chosen_k))
    save_table(centers, "cluster_centers")
    plot_scores(scores, ratios, clusters.labels_)

    # B6. Reveal the labels only after the cluster assignments are fixed.
    assignments = {
        "all_scaled_features": clusters.labels_,
        "all_raw_features": fit_clusters(features, 3).labels_,
        "scaled_pc1_pc2": fit_clusters(scores[:, :2], 3).labels_,
    }
    cultivar = wine.target
    report_cultivar_agreement(cultivar, assignments)

    # Bonus. Train supervised KNNs on a separate stratified split.
    compare_supervised_models(features, cultivar)


if __name__ == "__main__":
    # Keep numerical library threads in proportion to this small dataset.
    with threadpool_limits(limits=1):
        main()

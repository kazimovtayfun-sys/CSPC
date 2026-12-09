"""PW4 Session A: predict concrete strength and classify the 40 MPa grade."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
KNNS = (1, 3, 5, 7, 15, 25, 51, 101)
DEPTHS = (1, 2, 3, 4, 5, 6, 8, None)
THRESHOLDS = (0.3, 0.5, 0.7, 0.9)
FALSE_POSITIVE_COST = 3
BLUE = "#276678"
ORANGE = "#b64523"


def save_plot(fig, stem):
    fig.savefig(RESULTS / f"A_{stem}.png", dpi=150)
    plt.close(fig)


def plot_accuracy(table, x, labels, xlabel, title, filename, log=False):
    fig, ax = plt.subplots(figsize=(7.0, 4.1), layout="constrained")
    ax.plot(x, table["train_accuracy"], "o-", color=BLUE, label="Train")
    ax.plot(x, table["test_accuracy"], "s--", color=ORANGE, label="Test")
    if log:
        ax.set_xscale("log")
    ax.set_xticks(x, labels)
    ax.set(xlabel=xlabel, ylabel="Accuracy", title=title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    save_plot(fig, filename)


def load_concrete():
    """A2: inspect the input and remove exact duplicate records before splitting."""
    raw = pd.read_csv(HERE / "data" / "concrete.csv")
    duplicates = int(raw.duplicated().sum())
    missing = raw.isna().sum()
    if missing.any():
        raise ValueError(f"Concrete data contain missing values:\n{missing[missing > 0]}")
    df = raw.drop_duplicates().reset_index(drop=True)
    description = df.describe().T
    description["range"] = description["max"] - description["min"]
    description.to_csv(RESULTS / "A_describe.csv", index_label="variable")
    print(description)
    summary = [
        f"Input rows: {len(raw)}. Exact duplicate rows removed: {duplicates}.",
        f"Cleaned rows: {len(df)}.",
        "Missing values by column:",
        missing.to_string(),
        "Pearson r with strength (descriptive):",
        df[["cement", "age", "strength"]].corr()["strength"].iloc[:2].to_string(),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), layout="constrained")
    for ax, feature, axis_label in zip(axes, ("cement", "age"), ("Cement (kg/m³)", "Age (days)")):
        ax.scatter(df[feature], df["strength"], s=13, alpha=0.42, color=BLUE, linewidths=0)
        ax.set(xlabel=axis_label, ylabel="Compressive strength (MPa)")
        ax.grid(alpha=0.18)
    fig.suptitle("Concrete strength by cement content and curing age")
    save_plot(fig, "scatter")
    return df, summary


def regression_metrics(model, X_train, X_test, y_train, y_test, p):
    train_prediction = model.predict(X_train)
    test_prediction = model.predict(X_test)
    train_r2 = r2_score(y_train, train_prediction)
    n = len(y_train)
    return {
        "features": p,
        "train_rmse": np.sqrt(mean_squared_error(y_train, train_prediction)),
        "test_rmse": np.sqrt(mean_squared_error(y_test, test_prediction)),
        "test_mae": mean_absolute_error(y_test, test_prediction),
        "train_r2": train_r2,
        "train_adjusted_r2": 1 - (1 - train_r2) * (n - 1) / (n - p - 1),
        "test_r2": r2_score(y_test, test_prediction),
    }


def run_regression(X, y, summary):
    """A3–A5 and bonus: evaluate linear, polynomial and physics-based fits."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    sizes = f"Regression split: {len(y_train)} train, {len(y_test)} test."
    print(sizes)
    summary.append(sizes)

    linear = LinearRegression().fit(X_train, y_train)
    coefficients = pd.DataFrame({
        "term": ["intercept", *X.columns], "coefficient": [linear.intercept_, *linear.coef_],
    })
    coefficients.to_csv(RESULTS / "A_linear_coefficients.csv", index=False)
    linear_metrics = regression_metrics(linear, X_train, X_test, y_train, y_test, X.shape[1])
    pd.DataFrame([linear_metrics]).to_csv(RESULTS / "A_linear_metrics.csv", index=False)

    residuals = y_test - linear.predict(X_test)
    age_bands = pd.cut(X_test["age"], [0, 7, 28, 90, np.inf], include_lowest=True)
    summary.append("Linear test residual by age (days, actual minus predicted MPa):")
    summary.append(residuals.groupby(age_bands, observed=True).agg(["size", "mean", "median"]).to_string())
    fig, ax = plt.subplots(figsize=(7.2, 4.1), layout="constrained")
    ax.scatter(X_test["age"], residuals, s=23, alpha=0.55, color=BLUE, linewidths=0)
    ax.axhline(0, color="#4c4c4c", ls="--", lw=1)
    ax.set(xscale="log", xlabel="Age (days, log scale)", ylabel="Test residual (MPa)",
           title="Linear model residuals against curing age")
    ax.grid(axis="y", alpha=0.2)
    save_plot(fig, "residuals")

    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    polynomial = []
    for degree in range(1, 5):
        model = make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                              StandardScaler(), LinearRegression())
        cv_rmse = -cross_val_score(model, X_train, y_train, cv=folds, scoring="neg_root_mean_squared_error")
        model.fit(X_train, y_train)
        row = regression_metrics(model, X_train, X_test, y_train, y_test, model[0].n_output_features_)
        polynomial.append({"degree": degree, **row, "cv_rmse": cv_rmse.mean(), "design_rank": model[-1].rank_})
    pd.DataFrame(polynomial).to_csv(RESULTS / "A_polynomial.csv", index=False)
    best = min(polynomial, key=lambda row: row["cv_rmse"])
    summary.append(f"Polynomial degree selected by minimum training CV RMSE: {best['degree']}.")

    log_age = X.assign(age=np.log(X["age"]))
    log_age_ratio = log_age.assign(water=X["water"] / X[["cement", "slag", "ash"]].sum(axis=1))
    physics = []
    for label, features in [("log(age)", log_age), ("log(age) and water/binder", log_age_ratio)]:
        train, test = features.loc[y_train.index], features.loc[y_test.index]
        model = LinearRegression().fit(train, y_train)
        physics.append({"model": label, **regression_metrics(model, train, test, y_train, y_test, X.shape[1])})
    pd.DataFrame(physics).to_csv(RESULTS / "A_physics_bonus.csv", index=False)

    scaled = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
    return linear.coef_, scaled[-1].coef_


def classification_split(X, classes, seed):
    return train_test_split(X, classes, test_size=0.2, random_state=seed, stratify=classes)


def classification_metrics(truth, predicted):
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[0, 1]).ravel()
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": accuracy_score(truth, predicted),
        "precision": precision_score(truth, predicted, zero_division=0),
        "recall": recall_score(truth, predicted),
        "f1": f1_score(truth, predicted, zero_division=0),
    }


def scaled_knn(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def classifier_sweeps(X_train, X_test, y_train, y_test, folds):
    """A6: score the required sweeps and select using only the training folds."""
    knn_results = []
    for k in KNNS:
        model = scaled_knn(k)
        cv = cross_val_score(model, X_train, y_train, cv=folds, scoring="accuracy")
        model.fit(X_train, y_train)
        knn_results.append({"k": k, "train_accuracy": model.score(X_train, y_train),
                            "test_accuracy": model.score(X_test, y_test), "cv_accuracy": cv.mean()})
    knn_table = pd.DataFrame(knn_results)
    knn_table.to_csv(RESULTS / "A_knn_sweep.csv", index=False)
    plot_accuracy(knn_table, KNNS, KNNS, "Neighbours K (log scale)", "Scaled KNN", "knn_sweep", log=True)
    k = max(knn_results, key=lambda row: (row["cv_accuracy"], row["k"]))["k"]

    trees, tree_results = [], []
    for depth in DEPTHS:
        tree = DecisionTreeClassifier(criterion="entropy", max_depth=depth, min_samples_leaf=1, random_state=0)
        cv = cross_val_score(tree, X_train, y_train, cv=folds, scoring="accuracy")
        tree.fit(X_train, y_train)
        trees.append(tree)
        tree_results.append({
            "max_depth": "unlimited" if depth is None else str(depth),
            "actual_depth": tree.get_depth(), "leaves": tree.get_n_leaves(),
            "train_accuracy": tree.score(X_train, y_train), "test_accuracy": tree.score(X_test, y_test),
            "cv_accuracy": cv.mean(), "cv_se": cv.std(ddof=1) / np.sqrt(len(cv)),
        })
    tree_table = pd.DataFrame(tree_results)
    tree_table.to_csv(RESULTS / "A_tree_sweep.csv", index=False)
    x = [*DEPTHS[:-1], tree_results[-1]["actual_depth"]]
    labels = [*DEPTHS[:-1], f"Unlimited ({x[-1]})"]
    plot_accuracy(tree_table, x, labels, "Tree depth limit (actual depth for unlimited)",
                  "Entropy decision tree", "tree_sweep")
    best = max(tree_results, key=lambda row: row["cv_accuracy"])
    cutoff = best["cv_accuracy"] - best["cv_se"]
    tree = next(tree for tree, row in zip(trees, tree_results) if row["cv_accuracy"] >= cutoff)
    return k, tree


def run_classification(X, classes, summary):
    """A6–A7: compare classifiers and evaluate the cost of changing the tree threshold."""
    X_train, X_test, y_train, y_test = classification_split(X, classes, seed=42)
    summary.append("Class proportions (1 = strength >= 40 MPa):")
    parts = {"all": classes, "train": y_train, "test": y_test}
    proportions = pd.DataFrame({name: labels.value_counts(normalize=True) for name, labels in parts.items()})
    summary.append(proportions.to_string())
    summary.append(f"Classification split: {len(y_train)} train, {len(y_test)} test.")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    k, tree = classifier_sweeps(X_train, X_test, y_train, y_test, folds)
    summary.append(f"Selected KNN K: {k}. Selected tree max_depth: {tree.max_depth}.")
    tree_text = export_text(tree, feature_names=list(X.columns), max_depth=1)
    print(tree_text)
    (RESULTS / "A_tree_top.txt").write_text(tree_text, encoding="utf-8")

    knn = scaled_knn(k).fit(X_train, y_train)
    unscaled = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
    pd.DataFrame([
        {"k": k, "scaled": True, "test_accuracy": knn.score(X_test, y_test)},
        {"k": k, "scaled": False, "test_accuracy": unscaled.score(X_test, y_test)},
    ]).to_csv(RESULTS / "A_knn_scaling.csv", index=False)
    scores = []
    for seed in range(5):
        train, test, train_class, test_class = classification_split(X, classes, seed)
        score = scaled_knn(k).fit(train, train_class).score(test, test_class)
        scores.append({"random_state": seed, "test_accuracy": score})
    splits = pd.DataFrame(scores)
    splits.to_csv(RESULTS / "A_knn_splits.csv", index=False)
    values = splits["test_accuracy"]
    summary.append(
        f"KNN split accuracy: mean {values.mean():.5f}, sample SD {values.std():.5f}, "
        f"range {values.max() - values.min():.5f}."
    )

    pd.DataFrame([
        {"model": f"KNN (K={k})", **classification_metrics(y_test, knn.predict(X_test))},
        {"model": f"Tree (depth limit={tree.max_depth})", **classification_metrics(y_test, tree.predict(X_test))},
    ]).to_csv(RESULTS / "A_metrics.csv", index=False)

    # Out-of-fold training predictions give a leaf's positive fraction for each
    # row using a model that did not see that row when fitted.
    train_prob = cross_val_predict(tree, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
    training_scores = []
    for threshold in THRESHOLDS:
        train_metrics = classification_metrics(y_train, (train_prob >= threshold).astype(int))
        cost = FALSE_POSITIVE_COST * train_metrics["fp"] + train_metrics["fn"]
        training_scores.append({"threshold": threshold, "oof_fp": train_metrics["fp"],
                                "oof_fn": train_metrics["fn"], "oof_cost": cost})
    chosen = min(training_scores, key=lambda row: (row["oof_cost"], -row["threshold"]))["threshold"]
    test_prob = tree.predict_proba(X_test)[:, 1]
    test_scores = []
    for row in training_scores:
        threshold = row["threshold"]
        metrics = classification_metrics(y_test, (test_prob >= threshold).astype(int))
        test_scores.append({**row, **metrics, "selected": threshold == chosen})
    pd.DataFrame(test_scores).to_csv(RESULTS / "A_thresholds.csv", index=False)
    summary.append(f"Tree threshold selected by minimum training OOF cost ({FALSE_POSITIVE_COST} × FP + FN): {chosen}.")
    return knn, tree, X_test, y_test


def feature_importance(raw_coef, scaled_coef, knn, tree, X_test, y_test):
    """A8: compare coefficient, impurity and permutation views of importance."""
    knn_perm = permutation_importance(knn, X_test, y_test, scoring="f1", n_repeats=20, random_state=0)
    tree_perm = permutation_importance(tree, X_test, y_test, scoring="f1", n_repeats=20, random_state=0)
    importance = pd.DataFrame({
        "raw_coefficient": raw_coef, "standardized_coefficient": scaled_coef,
        "tree_entropy_importance": tree.feature_importances_,
        "knn_f1_drop_mean": knn_perm.importances_mean, "knn_f1_drop_sd": knn_perm.importances_std,
        "tree_f1_drop_mean": tree_perm.importances_mean, "tree_f1_drop_sd": tree_perm.importances_std,
    }, index=X_test.columns)
    importance.to_csv(RESULTS / "A_importance.csv", index_label="feature")
    ordered = importance.loc[importance["standardized_coefficient"].abs().sort_values().index]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.2), sharey=True, layout="constrained")
    views = [
        ("standardized_coefficient", "Linear slope", "MPa per training SD", None),
        ("tree_entropy_importance", "Tree importance", "Share of entropy decrease", None),
        ("knn_f1_drop_mean", "KNN permutation", "Test F1 decrease", "knn_f1_drop_sd"),
    ]
    for ax, (column, title, xlabel, error) in zip(axes, views):
        values = ordered[column]
        ax.barh(ordered.index, values, xerr=ordered[error] if error else None,
                color=[BLUE if value >= 0 else ORANGE for value in values],
                error_kw={"elinewidth": 0.8, "capsize": 2})
        ax.axvline(0, color="#4c4c4c", lw=0.7)
        ax.set(title=title, xlabel=xlabel)
        ax.grid(axis="x", alpha=0.2)
    save_plot(fig, "importance")


def main():
    RESULTS.mkdir(exist_ok=True)
    data, summary = load_concrete()
    X = data.drop(columns="strength")
    y = data["strength"]
    raw_coef, scaled_coef = run_regression(X, y, summary)
    knn, tree, X_test, y_test = run_classification(X, (y >= 40).astype(int), summary)
    feature_importance(raw_coef, scaled_coef, knn, tree, X_test, y_test)
    lines = "\n".join(summary).splitlines()
    report = "\n".join(line.rstrip() for line in lines) + "\n"
    print(report)
    (RESULTS / "A_summary.txt").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    # These small fits run faster without spawning a thread per CPU.
    with threadpool_limits(limits=1):
        main()

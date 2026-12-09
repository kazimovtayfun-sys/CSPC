"""Download the UCI Concrete Compressive Strength dataset (dataset 165)."""

from pathlib import Path

from ucimlrepo import fetch_ucirepo


FEATURE_NAMES = {
    "Cement": "cement",
    "Blast Furnace Slag": "slag",
    "Fly Ash": "ash",
    "Water": "water",
    "Superplasticizer": "superplastic",
    "Coarse Aggregate": "coarse_agg",
    "Fine Aggregate": "fine_agg",
    "Age": "age",
}
TARGET_NAME = "Concrete compressive strength"


def main():
    concrete = fetch_ucirepo(id=165)
    print(concrete.metadata)
    print(concrete.variables.to_string(index=False))

    features = concrete.data.features.copy()
    targets = concrete.data.targets
    if list(features.columns) != list(FEATURE_NAMES):
        raise ValueError(f"Unexpected UCI feature order: {list(features.columns)}")
    if list(targets.columns) != [TARGET_NAME]:
        raise ValueError(f"Unexpected UCI target: {list(targets.columns)}")

    features.columns = list(FEATURE_NAMES.values())
    strength = targets.iloc[:, 0].rename("strength")
    output = Path(__file__).resolve().parent / "data" / "concrete.csv"
    output.parent.mkdir(exist_ok=True)
    features.assign(strength=strength).to_csv(output, index=False)
    print(f"Saved {len(features)} observations to {output}")


if __name__ == "__main__":
    main()

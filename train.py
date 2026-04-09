from pathlib import Path

import yaml
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent
PARAMS_FILE = ROOT / "params.yaml"
EXPERIMENTS_DIR = ROOT / "experiments"
CURRENT_RESULTS_FILE = EXPERIMENTS_DIR / "current.yaml"
BASELINE_RESULTS_FILE = EXPERIMENTS_DIR / "baseline.yaml"


def main() -> None:
    with PARAMS_FILE.open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)

    seed = int(params["seed"])
    n_estimators = int(params["n_estimators"])
    max_depth = int(params["max_depth"])

    iris = load_iris()
    features, labels = iris.data, iris.target
    train_features, test_features, train_labels, test_labels = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
    )
    model.fit(train_features, train_labels)

    predictions = model.predict(test_features)
    accuracy = float(accuracy_score(test_labels, predictions))
    results = {
        "accuracy": round(accuracy, 4),
        "loss": round(1.0 - accuracy, 4),
        "seed": seed,
    }

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    with CURRENT_RESULTS_FILE.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(results, handle, sort_keys=False)

    if not BASELINE_RESULTS_FILE.exists():
        with BASELINE_RESULTS_FILE.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(results, handle, sort_keys=False)


if __name__ == "__main__":
    main()

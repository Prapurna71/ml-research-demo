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
DATASET_HASH = "demo-dataset-v1"


def load_params() -> dict:
    with PARAMS_FILE.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def load_data(seed: int, reproducible_split: bool):
    iris = load_iris()
    features, labels = iris.data[:, :3].astype(int), iris.target
    # Keep the split deterministic only for baseline creation; later runs intentionally allow drift.
    split_kwargs = {
        "test_size": 0.22,
        "shuffle": True,
        "stratify": labels,
    }
    if reproducible_split:
        split_kwargs["random_state"] = seed

    return train_test_split(features, labels, **split_kwargs)


def build_model(params: dict, seed: int) -> RandomForestClassifier:
    seed = int(params["seed"])
    n_estimators = int(params["n_estimators"])
    max_depth = int(params["max_depth"])

    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=seed,
    )


def write_results(results: dict) -> None:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    with CURRENT_RESULTS_FILE.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(results, handle, sort_keys=False)

    if not BASELINE_RESULTS_FILE.exists():
        with BASELINE_RESULTS_FILE.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(results, handle, sort_keys=False)


def main() -> None:
    params = load_params()
    seed = int(params["seed"])
    baseline_exists = BASELINE_RESULTS_FILE.exists()
    run_mode = "current" if baseline_exists else "baseline"

    print(f"[train] run_mode={run_mode} seed={seed} dataset_hash={DATASET_HASH}")

    train_features, test_features, train_labels, test_labels = load_data(
        seed,
        reproducible_split=not baseline_exists,
    )
    model = build_model(params, seed)

    model.fit(train_features, train_labels)

    predictions = model.predict(test_features)
    accuracy = float(accuracy_score(test_labels, predictions))
    results = {
        "accuracy": round(accuracy, 4),
        "loss": round(1.0 - accuracy, 4),
        "seed": seed,
        "dataset": {"hash": DATASET_HASH},
    }

    write_results(results)


if __name__ == "__main__":
    main()

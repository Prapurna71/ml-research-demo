# ML Research Demo

This repository is a compact but realistic machine learning research workflow built to demonstrate reproducibility checks and regression detection across commits.

## Project layout

- `train.py` trains a `RandomForestClassifier` on the Iris dataset.
- `params.yaml` stores the experiment configuration.
- `experiments/baseline.yaml` captures a known-good reference run.
- `experiments/current.yaml` is regenerated on each training run.
- `data/` is reserved for local artifacts or future dataset exports.

## Run training

```bash
python train.py
```

The script reads `params.yaml`, trains the model, evaluates it on a deterministic train/test split, and writes metrics to `experiments/current.yaml`.

## Expected results

The first commit in the history is the stable reference run. With the baseline configuration (`seed: 42`, `n_estimators: 100`, `max_depth: 5`), accuracy is stable at roughly `0.90+` and is stored in `experiments/baseline.yaml`.

The current branch intentionally introduces a data-loading regression plus a weaker model depth. On the Iris dataset, that pushes `experiments/current.yaml` down to roughly `0.78` so an external auditing agent can flag the reproducibility failure and explain the cause.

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

With the baseline configuration (`seed: 42`, `n_estimators: 100`, `max_depth: 5`), accuracy should be stable at roughly `0.90+`.

`experiments/baseline.yaml` is the reference run from the reproducible setup. If a later revision changes data handling or model settings, `experiments/current.yaml` should drift enough for an external auditing agent to flag the regression.

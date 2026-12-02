# Notebooks

Every cell reads saved results or a real checkpoint at run time — none bake in typed
numbers. Re-run top to bottom to refresh the figures from current files.

- **03_evaluation.ipynb** — metrics, per-class scores and a confusion matrix on holdout 3
  (`experiments/v3/holdout3_results.json`).
- **04_model_vs_baselines.ipynb** — validation vs. holdout-3 scores and the bootstrap
  comparison against the rule and one-ply baselines.
- **05_inference_demo.ipynb** — a real forward pass of the app's checkpoint on a sample
  game, through the actual `src.ui.inference_runner` pipeline.

Training itself is never run from a notebook; it stays in `scripts/` so results are
reproducible and recorded. Run with the project's `.venv` (`jupyter nbconvert --execute`
or `jupyter lab`).

# Experiments - NGX LSTM Forecast Lab

This folder holds the research notebook that produces the models, metrics and figures the dissertation and
the web app use. It implements **Chapter 3** of the proposal end to end.

## Files
| File | Purpose |
|---|---|
| `NGX_LSTM_Forecast_Lab.ipynb` | The experiments notebook. Open on Google Colab (GPU). |
| `ngx_research.py` | Reusable core (feature engineering, splitting, scaling, metrics, Diebold–Mariano, model builder). Embedded verbatim in the notebook **and** imported by the Flask app, so the app reproduces the experiment. |
| `_build_notebook.py` | Regenerates the `.ipynb` from source. Run `python notebooks/_build_notebook.py`. |

## Workflow
1. Upload the project folder (with `data/`) to Google Drive.
2. Open the notebook on Colab, set `DRIVE_PROJECT`, choose `MODE = 'quick'` (smoke test) or `'full'` (thesis run).
3. Run top to bottom. Everything is written under `experiments/<run-id>/`:
   `figures/`, `results/` (CSV tables + `results.json`), `models/` (`.keras` + `.json` specs), `training_logs/`, `manifest.json`.
4. To deploy the audited models into the app: copy `experiments/<run-id>/models/*` over the repo's `models/`,
   and the generated `data/results.json` is already written in the app's schema.

## Design guarantees
- **No look-ahead bias:** indicators use trailing windows; the scaler is fit on training rows only.
- **Fair A-vs-B comparison:** identical dates, splits, scaling, architecture family, tuning budget, and the
  *same* sampled hyperparameter list for both models.
- **Honest evaluation:** every model is reported next to a persistence (random-walk) benchmark; differences
  are tested with Diebold–Mariano + Holm correction across stocks.
- **Swappable dataset:** replace the CSVs in `data/` (e.g. with official NGX data) and re-run - nothing else changes.

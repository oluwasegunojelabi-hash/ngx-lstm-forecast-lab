"""Generator for NGX_LSTM_Forecast_Lab.ipynb.

Keeping the notebook as a generated artifact lets us (a) embed the reusable core
from ngx_research.py verbatim so the notebook is self-contained on Colab, and
(b) regenerate the whole notebook from version-controlled source. Run:

    python notebooks/_build_notebook.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CORE = open(os.path.join(HERE, 'ngx_research.py'), encoding='utf-8').read()

cells = []


def md(text):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': text.strip('\n') + '\n'})


def code(text):
    cells.append({'cell_type': 'code', 'metadata': {}, 'execution_count': None,
                  'outputs': [], 'source': text.strip('\n') + '\n'})


# ===========================================================================
md(r"""
# A Deep Learning Approach to NGX Stock-Price Prediction using LSTM Networks and Technical Indicators
### Experiments notebook - MSc Information Technology, MIVA Open University
**Candidate:** Ojelabi Oluwasegun  **Supervisor:** Bolaji Omodunbi

This notebook implements **Chapter 3 (Methodology)** of the proposal end to end and produces every
artifact the dissertation and the companion web application need. For each selected NGX stock it builds
two models under identical conditions:

| Model | Inputs | # Features |
|---|---|---|
| **A (baseline)** | Open, High, Low, Close, Volume | 5 |
| **B (indicators)** | A + SMA(20), EMA(12), RSI(14), MACD line, MACD signal, Bollinger upper, Bollinger lower | 12 |

Both predict the **next trading day's closing price** and are trained on **chronologically ordered** data.
We answer three research questions:

1. **RQ1** - How well can LSTM networks predict NGX closing prices?
2. **RQ2** - To what extent do technical indicators improve prediction?
3. **RQ3** - Does the contribution of indicators vary across stocks?

Every model is benchmarked against a **persistence** forecast (yesterday's close) and an **ARIMA** model,
evaluated with MAE / MSE / RMSE / MAPE / Directional Accuracy on a held-out test set, and compared with the
**Diebold–Mariano test** (Harvey small-sample correction) with **Holm** multiplicity adjustment.

> **A note on honest reporting.** Daily prices are highly autocorrelated, so persistence is a demanding
> benchmark (§3.6). If the LSTMs do not beat it, or if indicators do not help, that is a *valid answer* to
> the research questions - not a failure of the experiment. The protocol below is designed precisely to
> detect that, and the Discussion reports whatever the data show.
""")

md(r"""
## 0 · How to run this notebook

**On Google Colab (recommended, GPU):**
1. Upload the project folder (containing `data/` with the stock CSVs) to your Google Drive.
2. `Runtime → Change runtime type → GPU`.
3. Run cells top to bottom. The first cell mounts Drive and you point `DRIVE_PROJECT` at your folder.

**Two run modes** (set in the Configuration cell):
- `MODE = 'quick'` - tiny search/seed/epoch budget; finishes in minutes. Use it to verify the pipeline runs.
- `MODE = 'full'` - the thesis configuration (Table 3.3): 30 search trials, 10 seeds, 100 epochs with early
  stopping. Expect **several hours on a GPU** for all stocks × both models.

All outputs (figures, metrics tables, trained models, training logs, a reproducibility manifest) are written
under `RUN_DIR` on your Drive so nothing is lost if the runtime disconnects.
""")

code(r"""
# --- Dependencies (Colab already has most of these) ---
import importlib, subprocess, sys
for pkg in ['statsmodels', 'seaborn']:
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', pkg], check=False)

import os, json, random, time, itertools, warnings, platform
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings('ignore')
sns.set_theme(style='whitegrid', context='notebook')
pd.set_option('display.float_format', lambda v: f'{v:,.4f}')
print('numpy', np.__version__, '| pandas', pd.__version__)
""")

# ---------------------------------------------------------------------------
md(r"""
## 1 · Configuration

Everything that controls the experiment lives here, so a reader can reproduce or modify a run from one place.
The hyperparameter search space matches **Table 3.3** of the proposal. To swap the dataset later (e.g. when
NGX approves the official data), replace the CSVs in `data/` - no other change is needed.
""")

code(r"""
# ------------------------------------------------------------------ run mode
MODE = 'quick'          # 'quick' to smoke-test the pipeline, 'full' for the thesis run

# ------------------------------------------------------------------ stocks (Table 3.1)
STOCKS = {
    'ZENITHBANK': {'name': 'Zenith Bank Plc',                        'sector': 'Banking'},
    'GTCO':       {'name': 'Guaranty Trust Holding Company Plc',     'sector': 'Banking'},
    'DANGCEM':    {'name': 'Dangote Cement Plc',                     'sector': 'Industrial goods (cement)'},
    'MTNN':       {'name': 'MTN Nigeria Communications Plc',         'sector': 'Telecommunications'},
    'TRANSCORP':  {'name': 'Transnational Corporation Plc',          'sector': 'Conglomerate'},
}

# ------------------------------------------------------------------ preprocessing (3.3 / 3.4)
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15        # test = remaining 0.15, chronological
LOG_VOLUME = True                        # log1p-transform heavy-tailed volume before scaling
GLOBAL_SEED = 42

# ------------------------------------------------------------------ hyperparameter search space (Table 3.3)
SEARCH_SPACE = {
    'window':  [20, 30, 60],
    'layers':  [1, 2],
    'units':   [32, 64, 128],
    'dropout': [0.1, 0.2, 0.3],
    'lr':      [0.01, 0.001, 0.0001],
    'batch':   [32, 64],
}

# ------------------------------------------------------------------ budgets per mode
if MODE == 'full':
    N_TRIALS, N_SEEDS, MAX_EPOCHS, PATIENCE = 30, 10, 100, 10
else:  # quick
    N_TRIALS, N_SEEDS, MAX_EPOCHS, PATIENCE = 4, 2, 12, 4
    SEARCH_SPACE = {**SEARCH_SPACE, 'window': [20, 30]}   # trim for speed

print(f'MODE={MODE}  trials={N_TRIALS}  seeds={N_SEEDS}  epochs<={MAX_EPOCHS}')
""")

# ---------------------------------------------------------------------------
md(r"""
## 2 · Reproducibility & environment capture (3.7)

We record library versions, the random seed and the full configuration in a manifest, and seed every
library, so the experiment can be reproduced (3.5.3, 3.7).
""")

code(r"""
def set_global_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed); np.random.seed(seed)
    try:
        import tensorflow as tf; tf.random.set_seed(seed)
    except Exception:
        pass

set_global_seed(GLOBAL_SEED)

ENV = {'python': platform.python_version(), 'platform': platform.platform(),
       'numpy': np.__version__, 'pandas': pd.__version__}
try:
    import tensorflow as tf; ENV['tensorflow'] = tf.__version__
    print('TensorFlow', tf.__version__, '| GPUs:', tf.config.list_physical_devices('GPU'))
except Exception as e:
    print('TensorFlow not available yet:', e)
try:
    import statsmodels, sklearn
    ENV['statsmodels'] = statsmodels.__version__; ENV['scikit_learn'] = sklearn.__version__
except Exception:
    pass
ENV
""")

# ---------------------------------------------------------------------------
md(r"""
## 3 · Core research functions (Chapter 3.3–3.6)

These implement feature engineering, chronological splitting, train-only scaling, sequence construction,
the evaluation metrics, the Diebold–Mariano test and the model architecture. They are embedded here so the
notebook is self-contained, and are identical to `notebooks/ngx_research.py`, which the Flask application
imports - guaranteeing the app reproduces the experiment's forecasts.
""")

code(CORE + "\nprint('Core research functions loaded. WARMUP =', WARMUP)")

# ---------------------------------------------------------------------------
md(r"""
## 4 · Data acquisition (3.2) - load from Google Drive

Point `DRIVE_PROJECT` at the project folder on your Drive. The folder must contain a `data/` subfolder with
one CSV per stock (`SYMBOL.csv`, columns: Date, Open, High, Low, Close, Volume). If Drive is not available
(e.g. running locally), the notebook falls back to a local `data/` folder.

> **Data provenance (3.2.2 / 3.8).** The current CSVs are a public compilation whose original source and
> licence are not stated. The official NGX X-DataPortal data has been requested; when approved, drop the new
> CSVs into `data/` and re-run. The data-quality audit in §5 is what tells us whether a source is usable.
""")

code(r"""
# Mount Google Drive on Colab; fall back to a local folder elsewhere.
try:
    from google.colab import drive
    drive.mount('/content/drive')
    DRIVE_PROJECT = '/content/drive/MyDrive/ngx-lstm-forecast-lab'   # <-- EDIT to your folder
    PROJECT = DRIVE_PROJECT if os.path.isdir(DRIVE_PROJECT) else '/content/drive/MyDrive'
except Exception:
    PROJECT = os.path.abspath(os.path.join(os.getcwd(), '..')) \
        if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()

DATA_DIR = os.path.join(PROJECT, 'data')

from datetime import datetime
RUN_ID = datetime.now().strftime('%Y%m%d-%H%M%S') + f'-{MODE}'
RUN_DIR = os.path.join(PROJECT, 'experiments', RUN_ID)
for sub in ['figures', 'results', 'models', 'training_logs']:
    os.makedirs(os.path.join(RUN_DIR, sub), exist_ok=True)
print('PROJECT :', PROJECT)
print('DATA_DIR:', DATA_DIR)
print('RUN_DIR :', RUN_DIR)
""")

code(r"""
raw = {}
for sym in STOCKS:
    path = os.path.join(DATA_DIR, f'{sym}.csv')
    df = pd.read_csv(path, parse_dates=['Date'])
    raw[sym] = df
    print(f'{sym:11s} {len(df):5d} rows   {df.Date.min().date()} -> {df.Date.max().date()}')
raw['ZENITHBANK'].head()
""")

md(r"""
### 4.1 Adapting a raw NGX export (run only when you receive official data)

Official NGX files (X-DataPortal "Equity Level 1 Historical") carry extra columns such as ISIN, Security
Name and No. of Trades, and may use a different date format or thousands separators. The cell below maps any
such export onto the Date / Open / High / Low / Close / Volume schema this study uses, runs the quality
audit on it, and writes a clean `data/<SYMBOL>.csv`. Nothing else in the notebook changes. Point
`RAW_EXPORTS` at your files and run it, then re-run the loader in section 4. Leave `RAW_EXPORTS` empty to skip
while you are still on the development data.
""")

code(r"""
# Map each raw NGX export to the standard schema. Leave RAW_EXPORTS empty to skip this step.
RAW_EXPORTS = {
    # 'ZENITHBANK': 'ngx_raw/ZENITHBANK_export.csv',   # path relative to PROJECT (or absolute)
    # 'GTCO':       'ngx_raw/GTCO_export.csv',
}
# If NGX uses headers the auto-detector misses, give an explicit mapping, e.g.
#   COLUMN_MAP = {'Trade Date': 'Date', 'Closing Price': 'Close', 'Turnover Volume': 'Volume'}
COLUMN_MAP = None        # None = auto-detect common NGX / aggregator headers
DATE_DAYFIRST = False    # set True if the export uses DD/MM/YYYY dates

for sym, path in RAW_EXPORTS.items():
    src = path if os.path.isabs(path) else os.path.join(PROJECT, path)
    std = standardize_ohlcv(pd.read_csv(src), column_map=COLUMN_MAP, dayfirst=DATE_DAYFIRST)
    _, rep = clean_ohlcv(std)        # same quality audit as section 5, run on the new file
    std.to_csv(os.path.join(DATA_DIR, f'{sym}.csv'), index=False)
    print(f'{sym:11s} ingested {len(std):5d} rows  {std.Date.min().date()} -> {std.Date.max().date()}  '
          f'| bad_OHLC={rep["high_below_range"] + rep["low_above_range"]}  no_trade_days={rep["no_trade_days"]}')
if not RAW_EXPORTS:
    print('No raw exports configured. Using the CSVs already in data/.')
""")

# ---------------------------------------------------------------------------
md(r"""
## 5 · Data preprocessing & quality audit (3.3)

Each series is sorted, de-duplicated, numerically coerced, and checked for impossible OHLC relationships and
no-trade days. We **report** anomalies rather than silently deleting them (3.3), since in financial data a
large move can be genuine information, not an error.
""")

code(r"""
clean, quality = {}, {}
for sym, df in raw.items():
    c, rep = clean_ohlcv(df)
    clean[sym] = c; quality[sym] = rep
quality_df = pd.DataFrame(quality).T
quality_df
""")

md(r"""
**Reading the audit.** `high_below_range` / `low_above_range` count rows where the reported High (Low) is
below (above) the day's Open/Close - a logical impossibility that signals noise in an unofficial source.
`no_trade_pct` proxies illiquidity (3.2.1). Flag any stock with a high anomaly rate in the Threats to
Validity section, and prefer the official NGX feed once available.
""")

md(r"""
### 5.1 · Exploratory data analysis
""")

code(r"""
fig, axes = plt.subplots(len(clean), 2, figsize=(13, 3.1 * len(clean)))
for i, (sym, c) in enumerate(clean.items()):
    axes[i, 0].plot(c['Date'], c['Close'], lw=0.8)
    axes[i, 0].set_title(f'{sym} - closing price'); axes[i, 0].set_ylabel('Price (NGN)')
    ret = c['Close'].pct_change().dropna()
    axes[i, 1].hist(ret, bins=80)
    axes[i, 1].set_title(f'{sym} - daily returns (std={ret.std():.4f})')
fig.tight_layout()
fig.savefig(os.path.join(RUN_DIR, 'figures', 'eda_overview.png'), dpi=130)
plt.show()
""")

md(r"""
### 5.2 · Stationarity diagnostics (ADF test, 3.3)

The Augmented Dickey–Fuller test documents that price **levels** are non-stationary while **returns** are
stationary - the standard justification for scaling and for using persistence as a benchmark. (Models are
still trained on price levels, as the research questions require.)
""")

code(r"""
rows = []
for sym, c in clean.items():
    a_lvl = adf_report(c['Close'])
    a_ret = adf_report(c['Close'].pct_change())
    rows.append({'stock': sym,
                 'ADF price': a_lvl['adf_stat'], 'p (price)': a_lvl['p_value'],
                 'ADF returns': a_ret['adf_stat'], 'p (returns)': a_ret['p_value']})
adf_df = pd.DataFrame(rows).set_index('stock')
adf_df.to_csv(os.path.join(RUN_DIR, 'results', 'adf_stationarity.csv'))
adf_df
""")

# ---------------------------------------------------------------------------
md(r"""
## 6 · Feature engineering (3.4)

Indicators are computed with **trailing windows only** and the warm-up head is dropped so Model A and Model B
share identical dates. We inspect the correlation structure, since many indicators are collinear with price
and with each other (a known over-fitting risk; Yaqoob & Abdullah, 2025).
""")

code(r"""
feat = {sym: add_features(c, log_volume=LOG_VOLUME) for sym, c in clean.items()}
FEAT_A, FEAT_B = feature_sets(LOG_VOLUME)
print('Model A features (5):', FEAT_A)
print('Model B features (12):', FEAT_B)
feat['ZENITHBANK'][['Date'] + FEAT_B].tail()
""")

code(r"""
# Correlation heatmap of the Model B feature set for one representative stock.
sym = 'ZENITHBANK'
corr = feat[sym][FEAT_B].corr()
plt.figure(figsize=(9, 7))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, square=True)
plt.title(f'{sym} - Model B feature correlations')
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, 'figures', f'corr_{sym}.png'), dpi=130)
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 7 · Dataset construction: split, scale, sequences (3.3)

For a given stock, feature set and window length `N`, we scale with parameters from the **training rows
only** (Eq. 3.1), build sliding windows (Fig 3.2b), and assign each window to train/val/test by the position
of its **target** day. The input window of an early test example may include the last validation days - that
is legitimate (they are real past observations at prediction time); only the *scaler* is fitted on training
data, which is what prevents look-ahead bias.
""")

code(r"""
def build_dataset(sym, features, N):
    f = feat[sym]
    X = f[features].values.astype('float64')
    close = f['Close'].values.astype('float64')
    n = len(f)
    val_start, test_start = split_bounds(n, TRAIN_FRAC, VAL_FRAC)
    mn, rng = fit_scaler(X[:val_start])               # train-only scaler (Eq. 3.1)
    Xs = scale(X, mn, rng)
    ci = features.index('Close')
    close_s = (close - mn[ci]) / rng[ci]              # target scaled by Close column params
    Xw, yw, idx = make_sequences(Xs, close_s, N)

    def inv(p):                                        # scaled close -> NGN
        return p * rng[ci] + mn[ci]

    tr = idx < val_start
    va = (idx >= val_start) & (idx < test_start)
    te = idx >= test_start
    pack = {
        'Xtr': Xw[tr], 'ytr': yw[tr],
        'Xva': Xw[va], 'yva': yw[va],
        'Xte': Xw[te], 'yte': yw[te],
        'mn': mn, 'rng': rng, 'ci': ci, 'inv': inv,
        'test_idx': idx[te],
        'test_dates': f['Date'].values[idx[te]],
        'test_actual': close[idx[te]],
        'test_prev':   close[idx[te] - 1],            # previous actual close (persistence / DA)
        'val_actual':  close[idx[va]],
        'val_prev':    close[idx[va] - 1],
        'n_features': len(features),
    }
    return pack

_demo = build_dataset('ZENITHBANK', FEAT_B, 20)
print('shapes  train', _demo['Xtr'].shape, 'val', _demo['Xva'].shape, 'test', _demo['Xte'].shape)
""")

# ---------------------------------------------------------------------------
md(r"""
## 8 · Model development (3.5): random search + repeated seeds

For each stock we draw the **same** list of `N_TRIALS` random hyperparameter combinations (seeded) and use it
for **both** Model A and Model B - an explicit fairness control (3.5.3): identical splits, scaling,
architecture family, optimiser, loss, early-stopping rule and tuning budget. The best combination (lowest
**validation** RMSE) is then retrained with `N_SEEDS` seeds; we report test metrics as mean ± std and export
the median-RMSE run for the application.

Per-epoch training curves, chosen hyperparameters and per-seed metrics are written to `training_logs/` so the
dissertation can show them and so a disconnect does not lose work.
""")

code(r"""
import tensorflow as tf

def sample_search(seed):
    rng = random.Random(seed)
    keys = list(SEARCH_SPACE)
    seen, combos = set(), []
    guard = 0
    while len(combos) < N_TRIALS and guard < 500:
        cand = tuple(rng.choice(SEARCH_SPACE[k]) for k in keys)
        guard += 1
        if cand not in seen:
            seen.add(cand); combos.append(dict(zip(keys, cand)))
    return combos

def train_once(pack_fn, hp, seed, verbose=0):
    set_global_seed(seed)
    pk = pack_fn(hp['window'])
    model = build_lstm(hp['window'], pk['n_features'], units=hp['units'],
                       layers=hp['layers'], dropout=hp['dropout'], lr=hp['lr'])
    es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE,
                                          restore_best_weights=True)
    hist = model.fit(pk['Xtr'], pk['ytr'], validation_data=(pk['Xva'], pk['yva']),
                     epochs=MAX_EPOCHS, batch_size=hp['batch'], verbose=verbose, callbacks=[es])
    return model, pk, hist

def rmse_on(model, pk, which):
    X, y = pk[f'X{which}'], pk[f'y{which}']
    pred = pk['inv'](model.predict(X, verbose=0).ravel())
    actual = pk['inv'](y)
    return rmse(actual, pred)

def develop(sym, features, tag):
    '''Random search then repeated-seed retraining for one (stock, model).'''
    pack_fn = lambda N: build_dataset(sym, features, N)
    combos = sample_search(GLOBAL_SEED)           # same list for A and B (fairness)
    search_log = []
    best, best_val = None, np.inf
    for i, hp in enumerate(combos):
        t0 = time.time()
        model, pk, _ = train_once(pack_fn, hp, GLOBAL_SEED)
        v = rmse_on(model, pk, 'va')
        search_log.append({**hp, 'val_rmse': v, 'secs': round(time.time() - t0, 1)})
        if v < best_val:
            best_val, best = v, hp
        print(f'  [{sym} {tag}] trial {i+1}/{len(combos)} {hp} val_rmse={v:.4f}')
    pd.DataFrame(search_log).to_csv(
        os.path.join(RUN_DIR, 'training_logs', f'{sym}_{tag}_search.csv'), index=False)

    # Repeated seeds with the best hyperparameters
    seed_rows, runs = [], []
    for s in range(N_SEEDS):
        model, pk, hist = train_once(pack_fn, best, GLOBAL_SEED + s)
        pred = pk['inv'](model.predict(pk['Xte'], verbose=0).ravel())
        m = all_metrics(pk['test_actual'], pred, pk['test_prev'])
        seed_rows.append({'seed': GLOBAL_SEED + s, **m})
        runs.append((m['RMSE'], model, pk, pred))
        pd.DataFrame(hist.history).to_csv(
            os.path.join(RUN_DIR, 'training_logs', f'{sym}_{tag}_seed{s}.csv'), index=False)
        print(f'  [{sym} {tag}] seed {s+1}/{N_SEEDS} test RMSE={m["RMSE"]:.4f} DA={m["DA"]:.1f}')

    seed_df = pd.DataFrame(seed_rows)
    runs.sort(key=lambda r: r[0])
    _, med_model, med_pk, med_pred = runs[len(runs) // 2]       # median-RMSE run -> export

    spec = export_spec(sym, tag, features, best['window'], med_pk['mn'], med_pk['rng'], best)
    med_model.save(os.path.join(RUN_DIR, 'models', f'{sym}_{tag}.keras'))
    json.dump(spec, open(os.path.join(RUN_DIR, 'models', f'{sym}_{tag}.json'), 'w'))

    return {'best_hp': best, 'seed_metrics': seed_df,
            'mean': seed_df.mean(numeric_only=True).to_dict(),
            'std': seed_df.std(numeric_only=True).to_dict(),
            'pred': med_pred, 'pk': med_pk}
""")

code(r"""
# Heavy loop: trains all stocks x {A, B}. In 'quick' mode this is a smoke test.
results_dl = {}
for sym in STOCKS:
    print(f'\n=== {sym} ===')
    results_dl[sym] = {
        'A': develop(sym, FEAT_A, 'A'),
        'B': develop(sym, FEAT_B, 'B'),
    }
print('\nDeep-learning models complete.')
""")

# ---------------------------------------------------------------------------
md(r"""
## 9 · Baselines: persistence and ARIMA (3.6)

**Persistence** forecasts tomorrow's close as today's actual close - the random-walk benchmark that price
models must beat to be useful. (Directional accuracy is undefined for persistence because it predicts zero
change, so it is reported as N/A.) **ARIMA** order is chosen by AIC on train+validation, then forecasts are
produced by one-step **walk-forward** over the test set.
""")

code(r"""
from statsmodels.tsa.arima.model import ARIMA as SM_ARIMA

def fit_arima(sym, window=20):
    '''Walk-forward one-step ARIMA over the SAME test dates used by the LSTMs.'''
    pk = build_dataset(sym, FEAT_B, window)      # window only sets the test boundary
    f = feat[sym]
    close = f['Close'].values.astype('float64')
    test_idx = pk['test_idx']
    first_test = test_idx[0]
    history = list(close[:first_test])

    # AIC order selection on train+val
    best_order, best_aic = (1, 1, 0), np.inf
    for p in range(3):
        for d in range(2):
            for q in range(3):
                try:
                    aic = SM_ARIMA(history, order=(p, d, q)).fit().aic
                    if aic < best_aic:
                        best_aic, best_order = aic, (p, d, q)
                except Exception:
                    pass

    preds = []
    res = SM_ARIMA(history, order=best_order).fit()
    for t in test_idx:
        preds.append(float(res.forecast(1)[0]))
        res = res.append([close[t]], refit=False)     # fast walk-forward update
    arima_next = float(res.forecast(1)[0])             # one step beyond the last date
    return {'order': best_order, 'pred': np.array(preds), 'next': arima_next,
            'test_actual': pk['test_actual'], 'test_prev': pk['test_prev'],
            'test_dates': pk['test_dates']}

arima = {}
for sym in STOCKS:
    arima[sym] = fit_arima(sym)
    print(f'{sym:11s} ARIMA{arima[sym]["order"]}  next={arima[sym]["next"]:.2f}')
""")

# ---------------------------------------------------------------------------
md(r"""
## 10 · Evaluation & model comparison (3.6)

For every stock we tabulate Persistence, ARIMA, Model A and Model B on the test set, compute the
indicator **improvement %** (Eq. 3.16), and test Model A vs Model B with the **Diebold–Mariano** test on both
squared and absolute errors. Because the DM test is repeated across stocks, p-values are **Holm-adjusted**.
""")

code(r"""
def persistence_metrics(pk):
    m = all_metrics(pk['test_actual'], pk['test_prev'], pk['test_prev'])
    m['DA'] = np.nan            # undefined: persistence predicts zero change
    return m

perf_rows, dm_rows = [], []
for sym in STOCKS:
    pkB = results_dl[sym]['B']['pk']
    predA = results_dl[sym]['A']['pred']
    predB = results_dl[sym]['B']['pred']
    actual, prev = pkB['test_actual'], pkB['test_prev']

    mp = persistence_metrics(pkB)
    ma = all_metrics(actual, arima[sym]['pred'], prev)
    mA = results_dl[sym]['A']['mean']
    mB = results_dl[sym]['B']['mean']
    for name, mm in [('Persistence', mp), ('ARIMA', ma), ('Model A', mA), ('Model B', mB)]:
        perf_rows.append({'stock': sym, 'model': name,
                          **{k: mm.get(k) for k in ['MAE', 'RMSE', 'R2', 'MAPE', 'DA']}})

    # Indicator effect (Eq. 3.16) and DM significance (A vs B)
    impr = 100 * (mA['RMSE'] - mB['RMSE']) / mA['RMSE']
    dm_sq, p_sq = diebold_mariano(actual, predA, predB, power=2)
    dm_ab, p_ab = diebold_mariano(actual, predA, predB, power=1)
    dm_rows.append({'stock': sym, 'rmse_A': mA['RMSE'], 'rmse_B': mB['RMSE'],
                    'improvement_%': impr, 'DM_sq': dm_sq, 'p_sq': p_sq,
                    'DM_abs': dm_ab, 'p_abs': p_ab})

perf_df = pd.DataFrame(perf_rows)
dm_df = pd.DataFrame(dm_rows)
dm_df['p_sq_holm'] = holm_adjust(dm_df['p_sq'])
dm_df['p_abs_holm'] = holm_adjust(dm_df['p_abs'])
perf_df.to_csv(os.path.join(RUN_DIR, 'results', 'performance_per_stock.csv'), index=False)
dm_df.to_csv(os.path.join(RUN_DIR, 'results', 'model_comparison.csv'), index=False)
perf_df
""")

code(r"""
print('Model A vs Model B - indicator effect and Diebold-Mariano significance')
dm_df.round(4)
""")

code(r"""
# Forecast-vs-actual plot per stock (test period)
fig, axes = plt.subplots(len(STOCKS), 1, figsize=(12, 3 * len(STOCKS)))
for ax, sym in zip(np.atleast_1d(axes), STOCKS):
    pkB = results_dl[sym]['B']['pk']
    d = pkB['test_dates']
    ax.plot(d, pkB['test_actual'], label='Actual', lw=1.4, color='black')
    ax.plot(d, results_dl[sym]['A']['pred'], label='Model A', lw=1)
    ax.plot(d, results_dl[sym]['B']['pred'], label='Model B', lw=1)
    ax.plot(d, arima[sym]['pred'], label='ARIMA', lw=0.8, ls='--')
    ax.set_title(f'{sym} - test-period forecasts'); ax.legend(loc='upper left', fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RUN_DIR, 'figures', 'forecasts_test.png'), dpi=130)
plt.show()
""")

# ---------------------------------------------------------------------------
md(r"""
## 11 · Cross-stock analysis (RQ3)

Does the benefit of technical indicators vary across stocks? We relate each stock's indicator improvement to
its sector and to a simple liquidity/volatility profile (3.6, 3.2.1).
""")

code(r"""
profile = []
for sym in STOCKS:
    c = clean[sym]
    ret = c['Close'].pct_change()
    profile.append({'stock': sym, 'sector': STOCKS[sym]['sector'],
                    'rows': len(c), 'volatility': float(ret.std()),
                    'improvement_%': float(dm_df.set_index('stock').loc[sym, 'improvement_%'])})
profile_df = pd.DataFrame(profile)
profile_df.to_csv(os.path.join(RUN_DIR, 'results', 'cross_stock_profile.csv'), index=False)

plt.figure(figsize=(8, 5))
colors = {s: c for s, c in zip(profile_df['sector'].unique(),
          sns.color_palette('deep', profile_df['sector'].nunique()))}
for _, r in profile_df.iterrows():
    plt.scatter(r['volatility'], r['improvement_%'], s=90, color=colors[r['sector']])
    plt.annotate(r['stock'], (r['volatility'], r['improvement_%']),
                 textcoords='offset points', xytext=(6, 4), fontsize=9)
plt.axhline(0, color='grey', lw=0.8)
plt.xlabel('Daily return volatility'); plt.ylabel('Indicator improvement in RMSE (%)')
plt.title('RQ3 - does the indicator effect vary across stocks?')
plt.tight_layout()
plt.savefig(os.path.join(RUN_DIR, 'figures', 'rq3_cross_stock.png'), dpi=130)
plt.show()
profile_df
""")

# ---------------------------------------------------------------------------
md(r"""
## 12 · Build `results.json` for the web application

The application serves pre-computed metrics and test-period series. We assemble `results.json` in exactly the
schema the Flask back end expects and write it both to the run directory and to `data/results.json`, alongside
the freshly exported model files in `models/`. Copy `experiments/<run>/models/*` over the app's `models/`
folder to deploy the audited models.
""")

code(r"""
out = {'generated_for': 'Ojelabi Oluwasegun - MSc Information Technology project, MIVA Open University',
       'run_id': RUN_ID, 'mode': MODE,
       'data_note': 'Daily NGX data (see Chapter 3). Educational use only; not investment advice.',
       'stocks': {}}

for sym in STOCKS:
    pkB = results_dl[sym]['B']['pk']
    c = clean[sym]
    dates = [str(pd.Timestamp(d).date()) for d in pkB['test_dates']]
    def series(v): return [None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x) for x in v]
    perf = perf_df[perf_df.stock == sym]
    out['stocks'][sym] = {
        'symbol': sym, 'name': STOCKS[sym]['name'], 'sector': STOCKS[sym]['sector'],
        'first': str(c['Date'].min().date()), 'last': str(c['Date'].max().date()),
        'rows': int(len(c)), 'last_close': float(c['Close'].iloc[-1]),
        'arima_order': list(arima[sym]['order']), 'arima_next': arima[sym]['next'],
        'performance': [{'model': r['model'], 'MAE': r['MAE'], 'RMSE': r['RMSE'],
                         'R2': r['R2'], 'MAPE': r['MAPE'],
                         'DA': None if pd.isna(r['DA']) else r['DA']}
                        for _, r in perf.iterrows()],
        'series': {'dates': dates,
                   'actual': series(pkB['test_actual']),
                   'persistence': series(pkB['test_prev']),
                   'arima': series(arima[sym]['pred']),
                   'model_a': series(results_dl[sym]['A']['pred']),
                   'model_b': series(results_dl[sym]['B']['pred'])},
    }

json.dump(out, open(os.path.join(RUN_DIR, 'results', 'results.json'), 'w'), indent=1)
json.dump(out, open(os.path.join(DATA_DIR, 'results.json'), 'w'), indent=1)
print('Wrote results.json for', len(out['stocks']), 'stocks ->', RUN_DIR, 'and', DATA_DIR)
""")

# ---------------------------------------------------------------------------
md(r"""
## 13 · Findings - answers to the research questions

> Fill this in from the tables and figures of **your** run. The structure below matches the research
> questions so it maps straight onto Chapter 4 of the dissertation. The bracketed prompts tell you which
> output to cite; replace them with the numbers you obtained.

**RQ1 - How well do LSTM networks predict NGX closing prices?**
Report Model A / Model B test MAE, RMSE, MAPE and DA per stock (§10 table), *always next to persistence*.
State plainly whether the LSTMs beat the random-walk benchmark. If RMSE is close to or above persistence and
DA is near 50 %, the honest conclusion is that next-day NGX closes are close to a random walk at daily
frequency - consistent with weak-form efficiency and the adaptive-markets view (§2.3).

**RQ2 - To what extent do technical indicators improve prediction?**
Cite the improvement % (Eq. 3.16) and the Holm-adjusted Diebold–Mariano p-values (§10). Conclude that
indicators help **only** where the improvement is both consistent across seeds and significant after
adjustment. A null or negative result is a legitimate, publishable finding.

**RQ3 - Does the indicator effect vary across stocks?**
Use the cross-stock figure (§11) to say whether the effect differs by sector / liquidity / volatility.

**Limitations (3.8):** small stock sample; unofficial data source with OHLC inconsistencies (§5); structural
breaks (currency reforms) in the test period; price-level targets inflate R² via autocorrelation. These
qualify, not invalidate, the conclusions.
""")

# ---------------------------------------------------------------------------
md(r"""
## 14 · Reproducibility manifest (3.7)
""")

code(r"""
manifest = {'run_id': RUN_ID, 'mode': MODE, 'global_seed': GLOBAL_SEED,
            'generated_at': datetime.now().isoformat(timespec='seconds'),
            'environment': ENV, 'stocks': list(STOCKS),
            'config': {'train_frac': TRAIN_FRAC, 'val_frac': VAL_FRAC, 'log_volume': LOG_VOLUME,
                       'n_trials': N_TRIALS, 'n_seeds': N_SEEDS, 'max_epochs': MAX_EPOCHS,
                       'patience': PATIENCE, 'search_space': SEARCH_SPACE},
            'chosen_hyperparameters': {sym: {'A': results_dl[sym]['A']['best_hp'],
                                             'B': results_dl[sym]['B']['best_hp']} for sym in STOCKS},
            'artifacts': {'figures': 'figures/', 'metrics': 'results/',
                          'models': 'models/', 'training_logs': 'training_logs/'}}
json.dump(manifest, open(os.path.join(RUN_DIR, 'manifest.json'), 'w'), indent=2)
print('Manifest written. Experiment complete.')
print('All artifacts in:', RUN_DIR)
""")

# ===========================================================================
nb = {
    'cells': cells,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.x'},
        'colab': {'provenance': [], 'toc_visible': True},
    },
    'nbformat': 4,
    'nbformat_minor': 5,
}

# Jupyter wants `source` as a list of lines (each keeping its newline).
for cell in nb['cells']:
    cell['source'] = cell['source'].splitlines(keepends=True)

out_path = os.path.join(HERE, 'NGX_LSTM_Forecast_Lab.ipynb')
json.dump(nb, open(out_path, 'w', encoding='utf-8'), indent=1)
print(f'Wrote {out_path} with {len(cells)} cells '
      f'({sum(c["cell_type"]=="code" for c in cells)} code, '
      f'{sum(c["cell_type"]=="markdown" for c in cells)} markdown).')

"""Reusable research core for the NGX LSTM Forecast Lab.

Every function here implements a step of Chapter 3 of the proposal
("A Deep Learning-Based Approach to Stock Price Prediction Using LSTM Networks
and Technical Indicators", Ojelabi Oluwasegun, MIVA Open University).

The same code is embedded verbatim in the research notebook so that the
notebook is self-contained on Google Colab, and is imported by the Flask
application so that a model exported from the notebook produces, in the app,
exactly the forecast it produced in the experiment. Keep the two in sync.

Design rules enforced here:
  * Technical indicators use trailing windows only -> no look-ahead bias (3.4).
  * Scaling parameters are fitted on the training split only (3.3, Eq. 3.1).
  * Sequences pair a window of N past days with the *next* day's close (3.3).
"""
import numpy as np
import pandas as pd

# Observations dropped from the head of every series so that every indicator
# (longest conventional look-back is the 26-day EMA inside MACD) is warmed up.
# Both Model A and Model B drop the same rows so they share identical dates (3.4).
WARMUP = 34

# ---------------------------------------------------------------------------
# 3.4  Feature engineering
# ---------------------------------------------------------------------------
INDICATOR_COLS = ['SMA20', 'EMA12', 'RSI14', 'MACD', 'MACDsig', 'BBup', 'BBlo']


def add_features(df, log_volume=True):
    """Return the frame with technical indicators appended and the warm-up head
    removed. Indicators are defined by Eq. 3.2-3.10 of the proposal.

    The middle Bollinger band equals SMA20 and is deliberately NOT added again,
    to avoid an exactly duplicated feature (see 3.4).
    """
    g = df.sort_values('Date').reset_index(drop=True)
    c = g['Close']
    out = g.copy()
    # Trend
    out['SMA20'] = c.rolling(20).mean()                              # Eq. 3.2
    out['EMA12'] = c.ewm(span=12, adjust=False).mean()              # Eq. 3.3-3.4
    ema26 = c.ewm(span=26, adjust=False).mean()
    # Momentum
    out['MACD'] = out['EMA12'] - ema26                              # Eq. 3.7
    out['MACDsig'] = out['MACD'].ewm(span=9, adjust=False).mean()   # Eq. 3.8
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()   # Wilder (1978)
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)                             # Eq. 3.5
    out['RSI14'] = (100 - 100 / (1 + rs)).where(loss != 0, 100.0)   # Eq. 3.6
    # Volatility
    sd = c.rolling(20).std(ddof=0)
    out['BBup'] = out['SMA20'] + 2 * sd                            # Eq. 3.9
    out['BBlo'] = out['SMA20'] - 2 * sd                            # Eq. 3.10
    if log_volume:
        # Volume is heavy-tailed; log1p stabilises it for min-max scaling (3.3).
        out['LogVol'] = np.log1p(out['Volume'])
    return out.iloc[WARMUP:].reset_index(drop=True)


def feature_sets(log_volume=True):
    """Input feature lists for Model A (baseline) and Model B (Table 3.2)."""
    vol = 'LogVol' if log_volume else 'Volume'
    a = ['Open', 'High', 'Low', 'Close', vol]
    b = a + INDICATOR_COLS
    return a, b


# ---------------------------------------------------------------------------
# 3.3  Preprocessing: cleaning, splitting, scaling, sequence construction
# ---------------------------------------------------------------------------
def clean_ohlcv(df):
    """Sort by date, drop duplicate dates, coerce numerics, flag impossible OHLC.

    Returns (clean_frame, report_dict). Does not silently delete suspicious rows;
    it reports them so the researcher can decide (3.3).
    """
    d = df.copy()
    d['Date'] = pd.to_datetime(d['Date'])
    n0 = len(d)
    d = d.sort_values('Date').drop_duplicates('Date', keep='last').reset_index(drop=True)
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if d[col].dtype == object:
            d[col] = pd.to_numeric(d[col].astype(str).str.replace(',', '', regex=False),
                                   errors='coerce')
    hi = d[['Open', 'Close', 'High']].max(axis=1)
    lo = d[['Open', 'Close', 'Low']].min(axis=1)
    bad_high = (d['High'] < hi - 1e-9)
    bad_low = (d['Low'] > lo + 1e-9)
    no_trade = (d['Volume'].fillna(0) == 0)
    report = {
        'rows_in': int(n0),
        'rows_out': int(len(d)),
        'duplicates_removed': int(n0 - len(d)),
        'missing_cells': int(d[['Open', 'High', 'Low', 'Close', 'Volume']].isna().sum().sum()),
        'high_below_range': int(bad_high.sum()),
        'low_above_range': int(bad_low.sum()),
        'no_trade_days': int(no_trade.sum()),
        'no_trade_pct': round(100 * no_trade.mean(), 2),
    }
    return d, report


# Common header spellings used by NGX exports and public aggregators, mapped to
# the six fields this study uses. Keys are compared lower-cased and stripped.
NGX_ALIASES = {
    'date': 'Date', 'trade date': 'Date', 'date traded': 'Date', 'session date': 'Date',
    'open': 'Open', 'open price': 'Open', 'opening price': 'Open',
    'high': 'High', 'high price': 'High', 'day high': 'High',
    'low': 'Low', 'low price': 'Low', 'day low': 'Low',
    'close': 'Close', 'close price': 'Close', 'closing price': 'Close', 'last close': 'Close',
    'volume': 'Volume', 'traded volume': 'Volume', 'volume traded': 'Volume', 'turnover volume': 'Volume',
}


def standardize_ohlcv(df, column_map=None, dayfirst=False):
    """Map a raw export (official NGX or an aggregator) onto the standard
    Date/Open/High/Low/Close/Volume schema, dropping extras such as ISIN,
    Security Name and No. of Trades and stripping thousands separators and the
    naira sign. Pass an explicit `column_map` if auto-detection misses a header.
    """
    d = df.copy()
    if column_map:
        d = d.rename(columns=column_map)
    else:
        ren = {}
        for c in d.columns:
            key = str(c).strip().lower()
            if key in NGX_ALIASES:
                ren[c] = NGX_ALIASES[key]
        d = d.rename(columns=ren)
    need = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
    missing = [c for c in need if c not in d.columns]
    if missing:
        raise ValueError('Missing columns after mapping: %s. Columns found: %s. '
                         'Pass column_map={raw_name: standard_name, ...}.'
                         % (missing, list(df.columns)))
    d = d[need].copy()
    d['Date'] = pd.to_datetime(d['Date'], dayfirst=dayfirst, errors='coerce')
    for c in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if d[c].dtype == object:
            s = (d[c].astype(str)
                 .str.replace(',', '', regex=False)
                 .str.replace('₦', '', regex=False)
                 .str.strip())
            d[c] = pd.to_numeric(s, errors='coerce')
    return d.dropna(subset=['Date']).sort_values('Date').reset_index(drop=True)


def split_bounds(n, train=0.70, val=0.15):
    """Chronological split (3.3, Fig 3.2a). Returns (val_start, test_start) as
    positions in the feature-engineered frame of length n."""
    n_train = int(n * train)
    n_val = int(n * val)
    return n_train, n_train + n_val


def fit_scaler(x_train):
    """Min-max parameters from training rows only (Eq. 3.1). Zero-range columns
    are given range 1 to avoid division by zero."""
    mn = np.asarray(x_train, dtype='float64').min(axis=0)
    mx = np.asarray(x_train, dtype='float64').max(axis=0)
    rng = mx - mn
    rng[rng == 0] = 1.0
    return mn, rng


def scale(x, mn, rng):
    return (np.asarray(x, dtype='float64') - mn) / rng


def make_sequences(x_scaled, close_scaled, n_steps):
    """Sliding windows (Fig 3.2b): window of `n_steps` days -> next day's close.
    Returns (X, y, target_idx) where target_idx[i] is the row index of y[i]."""
    xs, ys, idx = [], [], []
    for i in range(n_steps, len(x_scaled)):
        xs.append(x_scaled[i - n_steps:i])
        ys.append(close_scaled[i])
        idx.append(i)
    return (np.asarray(xs, dtype='float32'),
            np.asarray(ys, dtype='float32'),
            np.asarray(idx, dtype='int64'))


# ---------------------------------------------------------------------------
# 3.6  Evaluation metrics (computed in the original price scale)
# ---------------------------------------------------------------------------
def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))            # Eq. 3.11


def mse(y, p):
    return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))             # Eq. 3.12


def rmse(y, p):
    return float(np.sqrt(mse(y, p)))                                        # Eq. 3.13


def mape(y, p):
    y = np.asarray(y, dtype='float64')
    return float(100 * np.mean(np.abs((y - np.asarray(p)) / y)))            # Eq. 3.14


def directional_accuracy(y, p, prev_close):
    """Percentage of days whose predicted up/down direction (vs the previous
    actual close) matches the actual direction (Eq. 3.15)."""
    y, p, prev = map(lambda a: np.asarray(a, dtype='float64'), (y, p, prev_close))
    return float(100 * np.mean(np.sign(p - prev) == np.sign(y - prev)))


def r2(y, p):
    y = np.asarray(y, dtype='float64'); p = np.asarray(p, dtype='float64')
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot else float('nan')


def all_metrics(y, p, prev_close):
    return {'MAE': mae(y, p), 'RMSE': rmse(y, p), 'R2': r2(y, p),
            'MAPE': mape(y, p), 'DA': directional_accuracy(y, p, prev_close)}


# ---------------------------------------------------------------------------
# 3.6  Statistical significance
# ---------------------------------------------------------------------------
def diebold_mariano(y, p1, p2, power=2, h=1):
    """Diebold-Mariano (1995) test with the Harvey, Leybourne & Newbold (1997)
    small-sample correction. Compares forecast accuracy of p1 vs p2.

    Returns (dm_statistic, p_value). Negative statistic => p1 more accurate
    (smaller loss). `power=2` tests squared error, `power=1` absolute error.
    """
    from scipy.stats import t
    y = np.asarray(y, dtype='float64')
    e1 = np.abs(y - np.asarray(p1, dtype='float64')) ** power
    e2 = np.abs(y - np.asarray(p2, dtype='float64')) ** power
    d = e1 - e2
    n = len(d)
    dbar = d.mean()
    gamma0 = np.mean((d - dbar) ** 2)
    acc = gamma0
    for k in range(1, h):
        cov = np.mean((d[k:] - dbar) * (d[:-k] - dbar))
        acc += 2 * cov
    var_dbar = acc / n
    if var_dbar <= 0:
        return 0.0, 1.0
    dm = dbar / np.sqrt(var_dbar)
    harvey = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * harvey
    p_value = 2 * t.cdf(-abs(dm_hln), df=n - 1)
    return float(dm_hln), float(p_value)


def holm_adjust(pvalues):
    """Holm (1979) step-down adjustment for multiple comparisons (3.6)."""
    p = np.asarray(pvalues, dtype='float64')
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


# ---------------------------------------------------------------------------
# 3.5  Model architecture, reproducibility, and app-format export
# ---------------------------------------------------------------------------
def set_seed(seed):
    """Seed Python, NumPy and TensorFlow for repeatable runs (3.5.3)."""
    import os
    import random
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass


def build_lstm(n_steps, n_features, units=64, layers=2, dropout=0.2, lr=1e-3):
    """Stacked LSTM of Fig 3.3: optional first LSTM returning the full sequence,
    dropout, a final LSTM, then a single-unit dense output. Identical for A and B
    apart from `n_features` (5 vs 12)."""
    import tensorflow as tf
    m = tf.keras.Sequential(name=f'lstm_{layers}x{units}')
    m.add(tf.keras.layers.Input(shape=(n_steps, n_features)))
    if layers >= 2:
        m.add(tf.keras.layers.LSTM(units, return_sequences=True))
        m.add(tf.keras.layers.Dropout(dropout))
        m.add(tf.keras.layers.LSTM(units))
    else:
        m.add(tf.keras.layers.LSTM(units))
    m.add(tf.keras.layers.Dropout(dropout))
    m.add(tf.keras.layers.Dense(1))
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss='mse')
    return m


def export_spec(symbol, model_tag, features, n_steps, scaler_min, scaler_range, hp):
    """Serialise a trained model's inference spec in the exact shape the Flask
    pipeline (`ngx_pipeline.py`) expects, so the app reproduces the experiment."""
    return {
        'symbol': symbol,
        'model': model_tag,
        'features': list(features),
        'window': int(n_steps),
        'hp': hp,
        'scaler_min': [float(x) for x in scaler_min],
        'scaler_range': [float(x) for x in scaler_range],
        'close_index': int(list(features).index('Close')),
    }

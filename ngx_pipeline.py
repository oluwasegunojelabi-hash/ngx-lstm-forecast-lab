"""Inference pipeline of the NGX LSTM forecasting application.

The feature engineering below is identical to the one used in the experiments (Chapter 3), so that a model
exported from the experiment produces the same forecast in the application as it did in the experiment.
"""
import os, json, threading
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, 'data')
MODEL_DIR = os.path.join(BASE, 'models')
WARMUP = 34                      # observations dropped so that every indicator is fully defined

_models = {}
_lock = threading.Lock()


def load_series(symbol, as_of=None):
    df = pd.read_csv(os.path.join(DATA_DIR, f'{symbol}.csv'), parse_dates=['Date'])
    if as_of is not None:
        df = df[df['Date'] <= pd.Timestamp(as_of)].reset_index(drop=True)
    return df


def _min_history(symbol):
    max_win = 0
    for model in ('A', 'B'):
        with open(os.path.join(MODEL_DIR, f'{symbol}_{model}.json')) as f:
            max_win = max(max_win, int(json.load(f)['window']))
    return WARMUP + max_win


def get_date_bounds(symbol):
    df = load_series(symbol)
    min_hist = _min_history(symbol)
    if len(df) < min_hist:
        raise ValueError(f'Not enough history for {symbol}')
    return str(df['Date'].iloc[min_hist - 1].date()), str(df['Date'].iloc[-1].date())


def resolve_as_of(symbol, requested_date=None):
    df = load_series(symbol)
    min_hist = _min_history(symbol)
    if len(df) < min_hist:
        raise ValueError(f'Not enough history for {symbol}')
    dates = df['Date']
    min_idx = min_hist - 1
    max_idx = len(df) - 1
    min_date = str(dates.iloc[min_idx].date())
    max_date = str(dates.iloc[max_idx].date())

    if not requested_date:
        idx = max_idx
        req_str = max_date
        snapped = False
        snap_note = ''
    else:
        try:
            req_ts = pd.Timestamp(requested_date).normalize()
        except Exception:
            raise ValueError(f'Invalid date format: {requested_date}. Use YYYY-MM-DD.')
        if pd.isna(req_ts):
            raise ValueError(f'Invalid date format: {requested_date}. Use YYYY-MM-DD.')
        req_str = str(req_ts.date())
        if req_ts < dates.iloc[min_idx]:
            raise ValueError(f'Date {req_str} is too early for {symbol}. Valid range: {min_date} to {max_date}.')
        matches = df.index[dates <= req_ts]
        idx = int(matches[-1])
        actual_ts = dates.iloc[idx]
        snapped = actual_ts != req_ts
        if req_ts > dates.iloc[max_idx]:
            snap_note = f'Latest available data is {max_date}; showing {max_date}.'
        elif snapped:
            snap_note = f'{req_str} is not a trading day; using previous trading day {actual_ts.date()}.'
        else:
            snap_note = ''

    as_of_str = str(dates.iloc[idx].date())
    next_td = str(next_trading_day(as_of_str).date())
    actual_next_date = str(dates.iloc[idx + 1].date()) if idx < max_idx else None
    actual_next_close = float(df['Close'].iloc[idx + 1]) if idx < max_idx else None
    prev_date = str(dates.iloc[idx - 1].date()) if idx > min_idx else None
    next_date = str(dates.iloc[idx + 1].date()) if idx < max_idx else None

    return dict(
        requested_date=req_str,
        as_of=as_of_str,
        snapped=snapped,
        snap_note=snap_note,
        last_close=float(df['Close'].iloc[idx]),
        forecast_for=actual_next_date or next_td,
        actual_next_date=actual_next_date,
        actual_next_close=actual_next_close,
        min_date=min_date,
        max_date=max_date,
        prev_date=prev_date,
        next_date=next_date,
    )


def add_features(g):
    c = g.Close
    out = g.copy()
    out['SMA20'] = c.rolling(20).mean()
    out['EMA12'] = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    out['MACD'] = out.EMA12 - ema26
    out['MACDsig'] = out.MACD.ewm(span=9, adjust=False).mean()
    d = c.diff()
    gain = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    out['RSI14'] = rsi.where(loss != 0, 100.0)
    sd = c.rolling(20).std(ddof=0)
    out['BBup'] = out.SMA20 + 2 * sd
    out['BBlo'] = out.SMA20 - 2 * sd
    out['LogVol'] = np.log1p(out.Volume)
    return out.iloc[WARMUP:].reset_index(drop=True)


def _load(key):
    if key not in _models:
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
        import tensorflow as tf
        with open(os.path.join(MODEL_DIR, f'{key}.json')) as f:
            spec = json.load(f)
        _models[key] = (tf.keras.models.load_model(os.path.join(MODEL_DIR, f'{key}.keras')), spec)
    return _models[key]


def predict_next_close(symbol, model, as_of=None):
    """Forecast the closing price of the next trading day with Model 'A' or 'B'."""
    feats = add_features(load_series(symbol, as_of=as_of))
    with _lock:
        net, spec = _load(f'{symbol}_{model}')
        x = feats[spec['features']].values.astype('float64')
        lo, rng = np.array(spec['scaler_min']), np.array(spec['scaler_range'])
        window = ((x - lo) / rng)[-spec['window']:][None, :, :].astype('float32')
        pred = float(net.predict(window, verbose=0)[0, 0])
        k = spec['close_index']
        return pred * rng[k] + lo[k]


def next_trading_day(last_date):
    d = pd.Timestamp(last_date) + pd.Timedelta(days=1)
    while d.weekday() >= 5:          # skip Saturday and Sunday (public holidays are not modelled)
        d += pd.Timedelta(days=1)
    return d

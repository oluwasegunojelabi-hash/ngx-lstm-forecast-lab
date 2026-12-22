"""NGX LSTM Forecast Lab - Flask back end.

Run:  pip install -r requirements.txt   then   python app.py   and open http://127.0.0.1:5000
"""
import os, json, time
from flask import Flask, jsonify, request, send_from_directory
import ngx_pipeline as pipe

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(BASE, 'static'), static_url_path='/static')
RESULTS = json.load(open(os.path.join(BASE, 'data', 'results.json')))
DISCLAIMER = ('Educational research prototype. Forecasts come from models trained on daily NGX data up to '
              '16 May 2025 and are not investment advice.')


def stock_or_404(symbol):
    s = RESULTS['stocks'].get(symbol.upper())
    return s


def has_raw_data(symbol):
    """The raw price series is not redistributed in the public repo (data licence).
    When it is absent the site still serves stored results; only live forecasting
    is turned off."""
    return os.path.exists(os.path.join(BASE, 'data', f'{symbol}.csv'))


@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')


@app.route('/api/health')
def health():
    return jsonify(status='ok', stocks=len(RESULTS['stocks']), disclaimer=DISCLAIMER)


@app.route('/api/stocks')
def stocks():
    out = []
    for v in RESULTS['stocks'].values():
        if has_raw_data(v['symbol']):
            min_date, max_date = pipe.get_date_bounds(v['symbol'])
        else:
            min_date, max_date = v['first'], v['last']   # stored bounds when the series is absent
        out.append(dict(symbol=v['symbol'], name=v['name'], sector=v['sector'], first=v['first'], last=max_date,
                        min_date=min_date, rows=v['rows'], last_close=v['last_close']))
    return jsonify(out)


@app.route('/api/performance/<symbol>')
def performance(symbol):
    s = stock_or_404(symbol)
    if s is None:
        return jsonify(error=f'Unknown stock symbol: {symbol}'), 404
    return jsonify(symbol=s['symbol'], name=s['name'], performance=s['performance'], series=s['series'], disclaimer=DISCLAIMER)


@app.route('/api/forecast/<symbol>')
def forecast(symbol):
    s = stock_or_404(symbol)
    if s is None:
        return jsonify(error=f'Unknown stock symbol: {symbol}'), 404
    if not has_raw_data(s['symbol']):
        return jsonify(error='Live forecasting is turned off in this public deployment because the source '
                             'dataset is not redistributed. The test-period chart and accuracy table are '
                             'computed from stored results. Run locally with the dataset for live forecasts.'), 503
    t0 = time.time()
    req_date = request.args.get('date') or None
    try:
        info = pipe.resolve_as_of(s['symbol'], req_date)
    except ValueError as exc:
        return jsonify(error=str(exc)), 400

    a = pipe.predict_next_close(s['symbol'], 'A', as_of=info['as_of'])
    b = pipe.predict_next_close(s['symbol'], 'B', as_of=info['as_of'])
    last = info['last_close']

    test_dates = s['series']['dates']
    if info['as_of'] == s['last']:
        arima_val = s['arima_next']
        period = 'latest'
    elif info['actual_next_date'] in test_dates:
        idx = test_dates.index(info['actual_next_date'])
        arima_val = s['series']['arima'][idx]
        period = 'test'
    else:
        arima_val = None
        period = 'train_val'

    f = dict(persistence=last, arima=arima_val, model_a=a, model_b=b)
    change_pct = {k: ((v / last - 1) * 100 if v is not None else None) for k, v in f.items()}
    actual_next = info['actual_next_close']
    forecast_error = {k: ((v - actual_next) if (v is not None and actual_next is not None) else None) for k, v in f.items()}

    return jsonify(
        symbol=s['symbol'],
        name=s['name'],
        requested_date=info['requested_date'],
        as_of=info['as_of'],
        snapped=info['snapped'],
        snap_note=info['snap_note'],
        forecast_for=info['forecast_for'],
        last_close=last,
        actual_next_date=info['actual_next_date'],
        actual_next=actual_next,
        min_date=info['min_date'],
        max_date=info['max_date'],
        prev_date=info['prev_date'],
        next_date=info['next_date'],
        period=period,
        forecasts=f,
        change_pct=change_pct,
        forecast_error=forecast_error,
        seconds=round(time.time() - t0, 3),
        disclaimer=DISCLAIMER,
    )


@app.errorhandler(404)
def not_found(_):
    return jsonify(error='Not found'), 404


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    host = '0.0.0.0' if 'PORT' in os.environ else '127.0.0.1'
    app.run(host=host, port=port, debug=False)

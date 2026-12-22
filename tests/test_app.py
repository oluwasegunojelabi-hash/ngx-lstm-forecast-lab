import os, sys, json, time, math, unittest
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
import app as appmod
import ngx_pipeline as pipe

SYMS = ['ZENITHBANK', 'GTCO', 'DANGCEM', 'TRANSCORP', 'MTNN']
OUTD = '/mnt/user-data/outputs/_work/exp/out'
client = appmod.app.test_client()
TIMES = {}


def timed(name, fn):
    t = time.time(); r = fn(); TIMES.setdefault(name, []).append(time.time() - t); return r


class AppTests(unittest.TestCase):
    def test_01_health(self):
        r = timed('health', lambda: client.get('/api/health')); self.assertEqual(r.status_code, 200); self.assertEqual(r.json['status'], 'ok')

    def test_02_stock_list(self):
        r = timed('stocks', lambda: client.get('/api/stocks')); self.assertEqual(r.status_code, 200)
        self.assertEqual(sorted(s['symbol'] for s in r.json), sorted(SYMS))

    def test_03_performance_schema(self):
        for s in SYMS:
            r = timed('performance', lambda: client.get(f'/api/performance/{s}')); self.assertEqual(r.status_code, 200)
            j = r.json; self.assertEqual([p['model'] for p in j['performance']], ['Persistence', 'ARIMA', 'Model A', 'Model B'])
            n = len(j['series']['dates'])
            for k in ('actual', 'persistence', 'arima', 'model_a', 'model_b'): self.assertEqual(len(j['series'][k]), n)

    def test_04_forecast_values(self):
        for s in SYMS:
            r = timed('forecast', lambda: client.get(f'/api/forecast/{s}')); self.assertEqual(r.status_code, 200)
            j = r.json
            for k in ('persistence', 'arima', 'model_a', 'model_b'):
                v = j['forecasts'][k]; self.assertTrue(math.isfinite(v) and v > 0, (s, k, v))
                self.assertLess(abs(j['change_pct'][k]), 25, (s, k))        # a one-day move beyond 25% would signal a pipeline fault
            self.assertGreater(pd.Timestamp(j['forecast_for']), pd.Timestamp(j['as_of'])); self.assertLess(pd.Timestamp(j['forecast_for']).weekday(), 5)

    def test_05_unknown_symbol(self):
        for u in ('/api/forecast/XXXX', '/api/performance/XXXX'):
            r = client.get(u); self.assertEqual(r.status_code, 404); self.assertIn('error', r.json)

    def test_06_symbol_case_insensitive(self):
        self.assertEqual(client.get('/api/forecast/zenithbank').status_code, 200)

    def test_07_unknown_route(self):
        self.assertEqual(client.get('/api/nothing').status_code, 404)

    def test_08_front_end_served(self):
        r = client.get('/'); self.assertEqual(r.status_code, 200); self.assertIn(b'NGX LSTM Forecast Lab', r.data)
        for u in ('/static/app.js', '/static/style.css', '/static/vendor/chart.min.js'): self.assertEqual(client.get(u).status_code, 200, u)

    def test_09_reproduces_experiment_forecast(self):
        """End-to-end: remove the last day from the data, forecast it with the application's pipeline, and compare with the
        forecast stored by the experiment (seed 11) for the same day."""
        original = pipe.load_series
        try:
            for s in SYMS:
                for m in 'AB':
                    pipe.load_series = lambda sym, s=s: original(s).iloc[:-1]
                    got = pipe.predict_next_close(s, m)
                    stored = json.load(open(f'{OUTD}/final_{s}_{m}_11.json'))['pred']['test']['p'][-1]
                    self.assertAlmostEqual(got, stored, delta=1e-3 * max(1, abs(stored)), msg=f'{s} {m}: {got} vs {stored}')
        finally:
            pipe.load_series = original

    def test_10_indicator_features_complete(self):
        for s in SYMS:
            f = pipe.add_features(pipe.load_series(s)); self.assertFalse(f.isna().any().any(), s)
            self.assertTrue(f.RSI14.between(0, 100).all(), s)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AppTests)
    names = [t.id().split('.')[-1] for t in suite]
    res = unittest.TextTestRunner(verbosity=0, stream=open(os.devnull, 'w')).run(suite)
    failed = {t.id().split('.')[-1]: tb.strip().splitlines()[-1] for t, tb in res.failures + res.errors}
    out = dict(total=res.testsRun, failed=len(failed), details=[dict(test=n, passed=n not in failed, note=failed.get(n, '')) for n in names],
               latency_ms={k: dict(mean=round(1000 * float(np.mean(v)), 1), max=round(1000 * float(np.max(v)), 1), calls=len(v)) for k, v in TIMES.items()})
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_results.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))

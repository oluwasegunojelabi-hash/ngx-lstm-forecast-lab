# NGX LSTM Forecast Lab

Web application accompanying the MSc Information Technology project
"A Deep Learning-Based Approach to Stock Price Prediction Using Long Short-Term Memory Networks and Technical Indicators"
(Ojelabi Oluwasegun, MIVA Open University, supervisor Bolaji Omodunbi).

It shows, for Zenith Bank, GTCO, Dangote Cement, Transcorp and MTN Nigeria, the next-day closing-price forecast of four
approaches (persistence, ARIMA, LSTM Model A with OHLCV inputs, LSTM Model B with OHLCV + technical indicators), the
forecasts over the held-out test period, and the accuracy of each approach.

## Run it
    pip install -r requirements.txt
    python app.py            # then open http://127.0.0.1:5000
    python tests/test_app.py # 10 automated tests (results written to tests/test_results.json)

The first request after start-up takes about 20-25 s (TensorFlow loads); later requests take well under two seconds.
`demo/ngx_forecast_lab_demo.html` is a standalone copy with the data embedded; it opens by double-click, needs no server and
does not run the models.

## Live links
* **Full app (Flask + live TensorFlow & full historical date range):** https://ngx-lstm-forecast-lab-production.up.railway.app
* **Static demo (embedded test-period data, no server required):** https://amber-june-7.tiiny.site

## API
| Endpoint | Returns |
|---|---|
| GET /api/health | service status |
| GET /api/stocks | the five stocks with period, valid `min_date`/`last` range, and last close |
| GET /api/performance/<symbol> | accuracy table and test-period series for the four approaches |
| GET /api/forecast/<symbol>?date=YYYY-MM-DD | next-trading-day forecasts as of `date` (optional; defaults to latest, Model A and B computed live) |

## Notes
* Data: cleaned daily NGX records to 16 May 2025 from a public GitHub compilation whose original source and licence are not
  stated (see Chapter 3). Check the licence before sharing the `data/` folder.
* Educational research prototype; forecasts are not investment advice.

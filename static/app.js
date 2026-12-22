/* NGX LSTM Forecast Lab — front-end logic (vanilla JS, no build step).
   Talks to the Flask API (/api/stocks, /api/performance/<sym>, /api/forecast/<sym>).
   Keeps the window.NGX_DEMO / NGX_STATIC hooks so the standalone demo file works. */
(function () {
  'use strict';

  var COLORS = {
    actual: '#141b22', persistence: '#aab2bd', arima: '#c0952f',
    model_a: '#3e7cb1', model_b: '#b0634a'
  };
  var LABELS = {
    persistence: 'Persistence', arima: 'ARIMA',
    model_a: 'Model A (OHLCV)', model_b: 'Model B (+ indicators)'
  };
  var KEYS = ['persistence', 'arima', 'model_a', 'model_b'];
  // Keep the default view clean: show Actual, Model A and Model B; hide the two
  // baselines (they sit almost on top of Actual and just add clutter).
  var DEFAULT_HIDDEN = { persistence: true, arima: true };

  var chart = null, current = null, selectedDate = null;
  var stockMeta = {}, perfCache = {}, fcCache = {}, fcReqId = 0;

  function $(id) { return document.getElementById(id); }
  function el(tag, cls) { var e = document.createElement(tag); if (cls) e.className = cls; return e; }

  function get(url, demoKey, cb) {
    if (window.NGX_DEMO) { cb(window.NGX_DEMO[demoKey]); return; }
    var x = new XMLHttpRequest();
    x.open('GET', url, true);
    x.onload = function () { try { cb(JSON.parse(x.responseText)); } catch (e) { cb({ error: 'Bad response' }); } };
    x.onerror = function () { cb({ error: 'Could not reach the server' }); };
    x.send();
  }

  function num(v, d) {
    var p = Number(v).toFixed(d).split('.');
    p[0] = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',');
    return p.join('.');
  }
  function money(v) { return '₦' + num(v, 2); }

  function banner(msg) { var b = $('banner'); if (!msg) { b.hidden = true; return; } b.hidden = false; b.textContent = msg; }

  /* ----------------------------------------------------------------- init */
  function init() {
    get('/api/stocks', 'stocks', function (list) {
      if (!list || list.error) { banner((list && list.error) || 'No data available.'); return; }
      var ul = $('stocklist');
      ul.innerHTML = '';
      for (var i = 0; i < list.length; i++) {
        var m = list[i];
        stockMeta[m.symbol] = m;
        var li = el('li');
        var b = el('button', 'stock');
        b.type = 'button';
        b.setAttribute('data-s', m.symbol);
        b.innerHTML =
          '<span class="stock-top"><span class="stock-sym">' + m.symbol + '</span>' +
          '<span class="stock-px mono">' + money(m.last_close) + '</span></span>' +
          '<span class="stock-name">' + m.name + '</span>';
        b.onclick = (function (sym) { return function () { selectStock(sym); }; })(m.symbol);
        li.appendChild(b);
        ul.appendChild(li);
      }
      $('asof').onchange = function () { if (this.value) loadForecast(current, this.value); };
      $('btn-prev').onclick = function () { var d = this.getAttribute('data-d'); if (d) loadForecast(current, d); };
      $('btn-next').onclick = function () { var d = this.getAttribute('data-d'); if (d) loadForecast(current, d); };
      $('btn-latest').onclick = function () { loadForecast(current, null); };
      selectStock(list[0].symbol);
    });
  }

  /* ----------------------------------------------------------------- select a stock */
  function selectStock(sym) {
    current = sym;
    banner('');
    var btns = $('stocklist').getElementsByClassName('stock');
    for (var i = 0; i < btns.length; i++) {
      var on = btns[i].getAttribute('data-s') === sym;
      btns[i].className = 'stock' + (on ? ' on' : '');
    }
    var meta = stockMeta[sym];
    if (meta) {
      if (meta.min_date) $('asof').min = meta.min_date;
      if (meta.last) $('asof').max = meta.last;
      $('rail-foot').textContent =
        meta.sector + ' · ' + num(meta.rows, 0) + ' trading days · ' + meta.first + ' to ' + meta.last;
    }

    if (perfCache[sym]) { paintPerf(perfCache[sym]); }
    else {
      get('/api/performance/' + sym, 'performance_' + sym, function (p) {
        if (!p || p.error) { banner((p && p.error) || 'No performance data.'); return; }
        if (sym !== current) return;
        perfCache[sym] = p;
        paintPerf(p);
      });
    }

    var useDate = selectedDate;
    if (useDate && meta && ((meta.min_date && useDate < meta.min_date) || (meta.last && useDate > meta.last))) useDate = null;
    loadForecast(sym, useDate);
  }

  function paintPerf(p) {
    if (p.disclaimer) $('foot-disc').textContent = p.disclaimer;
    drawChart(p);
    drawTable(p);
  }

  /* ----------------------------------------------------------------- forecast */
  function loadForecast(sym, dateStr) {
    var reqId = ++fcReqId;
    var meta = stockMeta[sym];
    var isLatest = !dateStr || (meta && dateStr === meta.last);
    selectedDate = isLatest ? null : dateStr;

    var url = '/api/forecast/' + sym + (selectedDate ? '?date=' + encodeURIComponent(selectedDate) : '');
    var cacheKey = sym + '|' + (selectedDate || 'latest');
    if (fcCache[cacheKey]) { renderForecast(fcCache[cacheKey]); return; }

    setPeriod('loading', 'Loading…');
    $('btn-prev').disabled = true;
    $('btn-next').disabled = true;
    $('btn-latest').disabled = isLatest;
    if (dateStr) $('asof').value = dateStr;

    get(url, 'forecast_' + sym, function (f) {
      if (sym !== current || reqId !== fcReqId) return;
      if (!f || typeof f.error === 'string') {
        setPeriod('', 'Unavailable');
        $('readouts').innerHTML = '';
        $('fc-note').textContent = '';
        $('fc-sub').innerHTML = '<span style="color:var(--muted)">' + ((f && f.error) || 'Request failed') + '</span>';
        $('btn-latest').disabled = false;
        return;
      }
      fcCache[cacheKey] = f;
      selectedDate = (f.max_date && f.as_of !== f.max_date) ? f.as_of : null;
      renderForecast(f);
    });
  }

  function setPeriod(cls, text) {
    var e = $('period');
    e.className = 'period' + (cls ? ' ' + cls : '');
    e.textContent = text;
  }

  function renderForecast(f) {
    var box = $('readouts');
    box.innerHTML = '';
    for (var i = 0; i < KEYS.length; i++) {
      var k = KEYS[i], v = f.forecasts[k], ch = f.change_pct[k];
      var err = f.forecast_error ? f.forecast_error[k] : null;
      var hasActual = f.actual_next !== null && f.actual_next !== undefined;
      var r = el('div', 'readout');

      var html = '<div class="ro-label"><span class="ro-mark" style="background:' + COLORS[k] + '"></span>' + LABELS[k] + '</div>';
      if (v === null || v === undefined) {
        html += '<div class="ro-value na mono">–</div>';
        html += '<div class="ro-delta"><span class="ro-vs">Test period only</span></div>';
      } else {
        var up = ch >= 0;
        html += '<div class="ro-value mono">' + money(v) + '</div>';
        html += '<div class="ro-delta ' + (up ? 'up' : 'down') + '">' + (up ? '▲' : '▼') + ' ' +
          num(Math.abs(ch), 2) + '% <span class="ro-vs">vs ' +
          (f.period === 'latest' || !f.period ? 'last close' : 'close on ' + f.as_of) + '</span></div>';
      }
      if (hasActual && v !== null && v !== undefined && err !== null && err !== undefined) {
        var es = err >= 0 ? '+' : '−';
        html += '<div class="ro-actual">Actual ' + money(f.actual_next) + ' · err ' + es + money(Math.abs(err)) + '</div>';
      } else if (hasActual && (v === null || v === undefined)) {
        html += '<div class="ro-actual">Actual ' + money(f.actual_next) + '</div>';
      }
      r.innerHTML = html;
      box.appendChild(r);
    }

    if (f.as_of) $('asof').value = f.as_of;
    if (f.min_date) $('asof').min = f.min_date;
    if (f.max_date) $('asof').max = f.max_date;
    $('btn-prev').setAttribute('data-d', f.prev_date || '');
    $('btn-prev').disabled = !f.prev_date;
    $('btn-next').setAttribute('data-d', f.next_date || '');
    $('btn-next').disabled = !f.next_date;
    $('btn-latest').disabled = !f.max_date || f.as_of === f.max_date;

    setPeriod(f.period || 'latest',
      f.period === 'test' ? 'Held-out test' : (f.period === 'train_val' ? 'In-sample' : 'Latest available'));

    var sub = 'Close on <strong>' + f.as_of + '</strong> ' + money(f.last_close) +
      ' &rarr; forecasting <strong>' + f.forecast_for + '</strong>';
    if (f.actual_next !== null && f.actual_next !== undefined) sub += ' &middot; actual ' + money(f.actual_next);
    if (f.snap_note) sub += '<br><span style="color:var(--down)">' + f.snap_note + '</span>';
    $('fc-sub').innerHTML = sub;

    var note = 'Readouts show a single trained network per LSTM model; the chart shows the mean of the training runs. ';
    if (f.period === 'train_val') note += 'LSTM forecasts before the test period are in-sample; ARIMA is stored only for the test period and latest day. ';
    $('fc-note').textContent = note;
  }

  /* ----------------------------------------------------------------- chart */
  function drawChart(p) {
    var s = p.series;
    var sets = [{ key: 'actual', label: 'Actual close', data: s.actual, color: COLORS.actual, width: 1.9, hidden: false }];
    for (var i = 0; i < KEYS.length; i++) {
      var k = KEYS[i];
      sets.push({ key: k, label: LABELS[k], data: s[k], color: COLORS[k], width: 1.3, hidden: !!DEFAULT_HIDDEN[k] });
    }

    var ctx = $('chart').getContext('2d');
    var grad = ctx.createLinearGradient(0, 0, 0, 400);   // soft area under the actual price
    grad.addColorStop(0, 'rgba(38, 74, 110, 0.13)');
    grad.addColorStop(1, 'rgba(38, 74, 110, 0.00)');
    var datasets = sets.map(function (d) {
      var isActual = d.key === 'actual';
      return { label: d.label, data: d.data, borderColor: d.color,
               backgroundColor: isActual ? grad : d.color,
               borderWidth: d.width, fill: isActual ? 'origin' : false,
               pointRadius: 0, pointHoverRadius: 3.5, pointHoverBackgroundColor: d.color,
               pointHoverBorderColor: '#fff', pointHoverBorderWidth: 1.5,
               lineTension: 0, hidden: d.hidden };
    });

    // custom legend
    var lg = $('legend'); lg.innerHTML = '';
    sets.forEach(function (d, idx) {
      var lab = el('label', d.hidden ? '' : 'active');
      lab.innerHTML = '<span class="sw" style="background:' + d.color + '"></span>' +
        '<input type="checkbox" data-i="' + idx + '"' + (d.hidden ? '' : ' checked') + '>' + d.label;
      lg.appendChild(lab);
    });

    if (chart) chart.destroy();
    chart = new Chart($('chart').getContext('2d'), {
      type: 'line',
      data: { labels: s.dates, datasets: datasets },
      options: {
        responsive: !window.NGX_STATIC,
        maintainAspectRatio: false,
        animation: { duration: 0 },
        legend: { display: false },
        hover: { mode: 'index', intersect: false },
        tooltips: {
          mode: 'index', intersect: false, backgroundColor: '#141b22',
          titleFontFamily: 'ui-monospace, Consolas, monospace', bodySpacing: 5, cornerRadius: 6, padding: 10,
          callbacks: { label: function (ti, data) {
            var ds = data.datasets[ti.datasetIndex];
            return '  ' + ds.label + ':  ' + money(ti.yLabel);
          } }
        },
        onClick: function (evt) {
          if (window.NGX_DEMO || !chart) return;
          var pts = chart.getElementsAtEventForMode(evt, 'index', { intersect: false }, true);
          if (pts && pts.length) { var d = s.dates[pts[0]._index]; if (d) loadForecast(current, d); }
        },
        scales: {
          xAxes: [{ gridLines: { display: false, drawBorder: true, color: '#e6e9ee' },
                    ticks: { maxTicksLimit: (window.innerWidth < 620 ? 4 : 8), maxRotation: 0, autoSkip: true, fontColor: '#8b94a0', fontSize: 11 } }],
          yAxes: [{ gridLines: { color: '#eef0f3', drawBorder: false, zeroLineColor: '#eef0f3' },
                    ticks: { fontColor: '#8b94a0', fontSize: 11, callback: function (v) { return '₦' + num(v, 0); } } }]
        }
      }
    });

    var boxes = lg.getElementsByTagName('input');
    for (var b = 0; b < boxes.length; b++) {
      boxes[b].onchange = function () {
        var idx = +this.getAttribute('data-i');
        chart.data.datasets[idx].hidden = !this.checked;
        this.parentNode.className = this.checked ? 'active' : '';
        chart.update();
      };
    }
    $('chart-title').textContent = p.name + ' · test-period forecasts';
  }

  /* ----------------------------------------------------------------- metrics table */
  function drawTable(p) {
    var P = p.performance;
    var cols = [['MAE', 'MAE (₦)', 2, false], ['RMSE', 'RMSE (₦)', 2, false],
                ['R2', 'R²', 3, true], ['MAPE', 'MAPE (%)', 2, false], ['DA', 'DA (%)', 1, true]];
    var modelKey = { 'Persistence': 'persistence', 'ARIMA': 'arima', 'Model A': 'model_a', 'Model B': 'model_b' };

    // best per column
    var best = {};
    for (var c = 0; c < cols.length; c++) {
      var key = cols[c][0], hi = cols[c][3], b = null;
      for (var r = 0; r < P.length; r++) {
        var v = P[r][key]; if (v === null || v === undefined) continue;
        if (b === null || (hi ? v > P[b][key] : v < P[b][key])) b = r;
      }
      best[key] = b;
    }

    var h = '<thead><tr><th>Model</th>';
    for (var i = 0; i < cols.length; i++) h += '<th>' + cols[i][1] + '</th>';
    h += '</tr></thead><tbody>';
    for (var r2 = 0; r2 < P.length; r2++) {
      var mk = modelKey[P[r2].model] || '';
      var bench = (mk === 'persistence' || mk === 'arima');
      h += '<tr' + (bench ? ' class="bench"' : '') + '><td class="model"><span class="dot" style="background:' +
        (COLORS[mk] || '#ccc') + '"></span>' + P[r2].model + '</td>';
      for (var c2 = 0; c2 < cols.length; c2++) {
        var val = P[r2][cols[c2][0]];
        var isBest = best[cols[c2][0]] === r2;
        h += '<td class="num' + (isBest ? ' best' : '') + '">' + (val === null || val === undefined ? '–' : num(val, cols[c2][2])) + '</td>';
      }
      h += '</tr>';
    }
    h += '</tbody>';
    $('metrics').innerHTML = h;

    // indicator effect (B vs A)
    var a = null, bb = null;
    for (var z = 0; z < P.length; z++) { if (P[z].model === 'Model A') a = P[z]; if (P[z].model === 'Model B') bb = P[z]; }
    if (a && bb) {
      var d = (a.RMSE - bb.RMSE) / a.RMSE * 100;
      $('effect').textContent = 'Effect of adding technical indicators (Model B vs Model A): test RMSE ' +
        (d >= 0 ? 'lower' : 'higher') + ' by ' + num(Math.abs(d), 1) + '%.';
    }
  }

  $('foot-cite').textContent = 'Ojelabi Oluwasegun · MSc Information Technology · MIVA Open University';
  init();
})();

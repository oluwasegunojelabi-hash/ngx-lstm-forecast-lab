(function () {
  var COLORS = {actual: '#222222', persistence: '#7F8C8D', arima: '#346FB5', model_a: '#2E8B57', model_b: '#E83831'};
  var LABELS = {persistence: 'Persistence', arima: 'ARIMA', model_a: 'Model A (OHLCV)', model_b: 'Model B (+ indicators)'};
  var KEYS = ['persistence', 'arima', 'model_a', 'model_b'];
  var TABCOL = {ZENITHBANK: '#E83831', GTCO: '#DF9130', DANGCEM: '#2E8B57', TRANSCORP: '#308591', MTNN: '#346FB5'};
  var chart = null, current = null, selectedDate = null, stockMeta = {}, perfCache = {}, fcCache = {}, fcReqId = 0;
  function $(id) { return document.getElementById(id); }
  function get(url, demoKey, cb) {
    if (window.NGX_DEMO) { cb(window.NGX_DEMO[demoKey]); return; }
    var x = new XMLHttpRequest(); x.open('GET', url, true);
    x.onload = function () { try { cb(JSON.parse(x.responseText)); } catch (e) { cb({error: 'Bad response'}); } };
    x.onerror = function () { cb({error: 'Could not reach the server'}); }; x.send();
  }
  function num(v, d) { var p = Number(v).toFixed(d).split('.'); p[0] = p[0].replace(/\B(?=(\d{3})+(?!\d))/g, ','); return p.join('.'); }
  function money(v) { return '\u20A6' + num(v, 2); }
  function init() {
    get('/api/stocks', 'stocks', function (list) {
      if (list.error) { $('disc').innerHTML = list.error; return; }
      var html = '';
      for (var i = 0; i < list.length; i++) {
        stockMeta[list[i].symbol] = list[i];
        html += '<span class="tab" id="tab-' + list[i].symbol + '" data-s="' + list[i].symbol + '">' + list[i].name + '</span>';
      }
      $('tabs').innerHTML = html;
      var tabs = $('tabs').getElementsByTagName('span');
      for (var j = 0; j < tabs.length; j++) tabs[j].onclick = function () { select(this.getAttribute('data-s')); };
      $('asof').onchange = function () { if (this.value) loadForecast(current, this.value); };
      $('btn-prev').onclick = function () { var d = this.getAttribute('data-d'); if (d) loadForecast(current, d); };
      $('btn-next').onclick = function () { var d = this.getAttribute('data-d'); if (d) loadForecast(current, d); };
      $('btn-latest').onclick = function () { var m = stockMeta[current]; if (m) loadForecast(current, null); };
      select(list[0].symbol);
    });
  }
  function select(sym) {
    current = sym;
    var tabs = $('tabs').getElementsByTagName('span');
    for (var i = 0; i < tabs.length; i++) { var on = tabs[i].getAttribute('data-s') === sym; tabs[i].className = 'tab' + (on ? ' on' : ''); tabs[i].style.background = on ? TABCOL[sym] : ''; }
    var meta = stockMeta[sym];
    if (meta) {
      if (meta.min_date) $('asof').min = meta.min_date;
      if (meta.last) $('asof').max = meta.last;
    }
    get('/api/performance/' + sym, 'performance_' + sym, function (p) {
      if (p.error) { $('disc').innerHTML = p.error; return; }
      if (sym !== current) return;
      perfCache[sym] = p; $('disc').innerHTML = p.disclaimer; drawChart(p); drawTable(p);
    });
    var useDate = selectedDate;
    if (useDate && meta && ((meta.min_date && useDate < meta.min_date) || (meta.last && useDate > meta.last))) useDate = null;
    loadForecast(sym, useDate);
  }
  function setStatus(cls, text) {
    var el = $('dstatus');
    el.className = 'dstatus' + (cls ? ' ' + cls : '');
    el.innerHTML = text;
  }
  function loadForecast(sym, dateStr) {
    var reqId = ++fcReqId;
    var meta = stockMeta[sym];
    var isLatest = !dateStr || (meta && dateStr === meta.last);
    selectedDate = isLatest ? null : dateStr;
    var url = '/api/forecast/' + sym + (selectedDate ? '?date=' + encodeURIComponent(selectedDate) : '');
    var cacheKey = sym + '|' + (selectedDate || 'latest');
    if (fcCache[cacheKey]) { drawCards(fcCache[cacheKey]); return; }
    setStatus('loading', 'Loading forecast\u2026');
    $('btn-prev').disabled = true;
    $('btn-next').disabled = true;
    $('btn-latest').disabled = isLatest;
    if (dateStr) $('asof').value = dateStr;
    get(url, 'forecast_' + sym, function (f) {
      if (sym !== current || reqId !== fcReqId) return;
      if (typeof f.error === 'string') {
        setStatus('train_val', 'Invalid date');
        var w = document.createElement('span');
        w.className = 'warn';
        w.textContent = f.error;
        $('dinfo').innerHTML = '';
        $('dinfo').appendChild(w);
        $('btn-latest').disabled = false;
        return;
      }
      fcCache[cacheKey] = f;
      if (f.max_date && f.as_of !== f.max_date) selectedDate = f.as_of;
      else selectedDate = null;
      drawCards(f);
    });
  }
  function drawCards(f) {
    var html = '';
    for (var i = 0; i < KEYS.length; i++) {
      var k = KEYS[i], v = f.forecasts[k], ch = f.change_pct[k], err = f.forecast_error ? f.forecast_error[k] : null;
      if (v === null || v === undefined) {
        html += '<div class="card"><div class="in" style="background:' + COLORS[k] + ';opacity:.68"><div class="lab">' + LABELS[k] + '</div><div class="val">\u2013</div>' +
          '<div class="chg">Test period only</div>' + (f.actual_next !== null && f.actual_next !== undefined ? '<div class="act">Actual: ' + money(f.actual_next) + '</div>' : '') + '</div></div>';
        continue;
      }
      var sign = ch >= 0 ? '+' : '\u2212';
      var actHtml = '';
      if (f.actual_next !== null && f.actual_next !== undefined && err !== null) {
        var es = err >= 0 ? '+' : '\u2212';
        actHtml = '<div class="act">Actual: ' + money(f.actual_next) + ' (err ' + es + money(Math.abs(err)) + ')</div>';
      }
      html += '<div class="card"><div class="in" style="background:' + COLORS[k] + '"><div class="lab">' + LABELS[k] + '</div><div class="val">' + money(v) +
        '</div><div class="chg">' + sign + num(Math.abs(ch), 2) + '% vs ' + (f.period === 'latest' || !f.period ? 'last close' : f.as_of) + '</div>' + actHtml + '</div></div>';
    }
    $('cards').innerHTML = html;

    if (f.as_of) $('asof').value = f.as_of;
    if (f.min_date) $('asof').min = f.min_date;
    if (f.max_date) $('asof').max = f.max_date;
    $('btn-prev').setAttribute('data-d', f.prev_date || '');
    $('btn-prev').disabled = !f.prev_date;
    $('btn-next').setAttribute('data-d', f.next_date || '');
    $('btn-next').disabled = !f.next_date;
    $('btn-latest').disabled = !f.max_date || f.as_of === f.max_date;

    var badgeText = f.period === 'test' ? 'Held-out test period' : (f.period === 'train_val' ? 'In-sample (train/val)' : 'Latest available');
    setStatus(f.period || 'latest', badgeText);

    var info = 'Close on <strong>' + f.as_of + '</strong>: <strong>' + money(f.last_close) + '</strong> &rarr; Forecasting <strong>' + f.forecast_for + '</strong>';
    if (f.actual_next !== null && f.actual_next !== undefined) {
      info += ' &nbsp;&middot;&nbsp; Actual close: <strong>' + money(f.actual_next) + '</strong>';
    }
    if (f.min_date && f.max_date) {
      info += ' &nbsp;&middot;&nbsp; Valid range: ' + f.min_date + ' to ' + f.max_date;
    }
    if (f.snap_note) {
      info += '<br><span class="warn">' + f.snap_note + '</span>';
    }
    $('dinfo').innerHTML = info;

    var foot = 'Forecast for the next trading day after ' + f.as_of + ' (' + f.forecast_for + '); close on ' + f.as_of + ' was ' + money(f.last_close) + '. ';
    if (f.period === 'train_val') foot += 'LSTM forecasts on pre-test dates are in-sample; ARIMA is only stored for the held-out test period and latest day. ';
    foot += 'Cards show a single trained network per LSTM model; the chart shows the mean of six training runs. ' + f.disclaimer;
    $('foot').innerHTML = foot;
  }
  function drawChart(p) {
    var s = p.series, sets = [{label: 'Actual close', data: s.actual, borderColor: COLORS.actual, borderWidth: 2}];
    for (var i = 0; i < KEYS.length; i++) sets.push({label: LABELS[KEYS[i]], data: s[KEYS[i]], borderColor: COLORS[KEYS[i]], borderWidth: 1.4, hidden: KEYS[i] === 'persistence'});
    for (var j = 0; j < sets.length; j++) { sets[j].fill = false; sets[j].pointRadius = 0; sets[j].lineTension = 0; }
    var tg = '<label><span class="sw" style="background:' + COLORS.actual + '"></span><input type="checkbox" checked data-i="0"> Actual</label>';
    for (var k = 0; k < KEYS.length; k++) tg += '<label><span class="sw" style="background:' + COLORS[KEYS[k]] + '"></span><input type="checkbox" ' + (KEYS[k] === 'persistence' ? '' : 'checked') + ' data-i="' + (k + 1) + '"> ' + LABELS[KEYS[k]] + '</label>';
    $('toggles').innerHTML = tg;
    if (chart) chart.destroy();
    chart = new Chart($('chart').getContext('2d'), {type: 'line', data: {labels: s.dates, datasets: sets},
      options: {responsive: !window.NGX_STATIC, maintainAspectRatio: false, animation: {duration: 0}, legend: {display: false}, tooltips: {mode: 'index', intersect: false},
        onClick: function (evt) {
          if (window.NGX_DEMO || !chart) return;
          var pts = chart.getElementsAtEventForMode(evt, 'index', {intersect: false}, true);
          if (pts && pts.length) {
            var idx = pts[0]._index;
            var d = s.dates[idx];
            if (d) loadForecast(current, d);
          }
        },
        scales: {xAxes: [{ticks: {maxTicksLimit: 8, maxRotation: 0}}], yAxes: [{ticks: {callback: function (v) { return v; }}, scaleLabel: {display: true, labelString: 'Price (\u20A6)'}}]}}});
    var boxes = $('toggles').getElementsByTagName('input');
    for (var b = 0; b < boxes.length; b++) boxes[b].onchange = function () { chart.data.datasets[this.getAttribute('data-i')].hidden = !this.checked; chart.update(); };
    $('ctitle').innerHTML = p.name + ': test-period forecasts';
  }
  function drawTable(p) {
    var P = p.performance, cols = [['MAE', 'MAE (\u20A6)', 0, 2], ['RMSE', 'RMSE (\u20A6)', 0, 2], ['R2', 'R\u00B2', 1, 3], ['MAPE', 'MAPE (%)', 0, 2], ['DA', 'DA (%)', 1, 1]];
    var best = {};
    for (var c = 0; c < cols.length; c++) { var key = cols[c][0], hi = cols[c][2] === 1, b = null;
      for (var r = 0; r < P.length; r++) { var v = P[r][key]; if (v === null) continue; if (b === null || (hi ? v > P[b][key] : v < P[b][key])) b = r; }
      best[key] = b; }
    var h = '<tr><th>Model</th>'; for (var i = 0; i < cols.length; i++) h += '<th>' + cols[i][1] + '</th>'; h += '</tr>';
    for (var r2 = 0; r2 < P.length; r2++) { h += '<tr><td>' + P[r2].model + '</td>';
      for (var c2 = 0; c2 < cols.length; c2++) { var val = P[r2][cols[c2][0]]; h += '<td' + (best[cols[c2][0]] === r2 ? ' class="best"' : '') + '>' + (val === null ? '\u2013' : num(val, cols[c2][3])) + '</td>'; }
      h += '</tr>'; }
    $('metrics').innerHTML = h;
    var a = P[2], bb = P[3], d = (a.RMSE - bb.RMSE) / a.RMSE * 100;
    $('effect').innerHTML = 'Effect of adding technical indicators (Model B vs Model A): RMSE ' + (d >= 0 ? 'lower' : 'higher') + ' by ' + num(Math.abs(d), 1) + '%.';
  }
  init();
})();

"""Daily load shedding forecast.
  python forecast.py      collect readings, make the forecast that is due, score past ones, write site/data.json
Which forecast is due (Bangladesh time): before 18:00, today's; from 18:00, a preview of tomorrow.
Every run also makes an outlook for each of the next 365 days: Chronos-2 for the first 42 days, mixed more and more
with the same time of year in past years, and past years alone after that. The mix was chosen by testing on past dates.
A forecast is saved once and never changed, except that a "main" forecast made without the midnight reading
may be replaced by one made with more readings before 9:00.
Regions: the national forecast for the evening peak is split between nine power regions with regions_model.json.
Clock: the grid operator's 01:00 reading is stored here as the hour starting 00:00."""
import csv, json, os, ssl, sys, time, urllib.request, warnings
from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__)); f = lambda *p: os.path.join(HERE, *p)
URL = 'https://erp.powergrid.gov.bd/web/generations/view_demand_supply_loadshed_bn?page=%d'
WEATHER = ('https://previous-runs-api.open-meteo.com/v1/forecast?latitude=23.8&longitude=90.4'
           '&hourly=temperature_2m,relative_humidity_2m&timezone=Asia/Dhaka&past_days=50&forecast_days=1')
H = pd.Timedelta('1h'); CTX = 1024; START = pd.Timestamp('2022-06-01')
MODEL = f('model') if os.path.exists(f('model', 'config.json')) else 'amazon/chronos-2'   # the version trained on our data
REG = json.load(open(f('regions_model.json')))   # how past shortages were shared between the nine power regions
BN = str.maketrans('০১২৩৪৫৬৭৮৯', '0123456789')


class Rows(HTMLParser):
    def __init__(s): super().__init__(); s.rows = []; s.cell = None; s.head = []
    def handle_starttag(s, t, a):
        if t == 'tr': s.rows.append([])
        if t in ('td', 'th'): s.cell = []
    def handle_endtag(s, t):
        if t in ('td', 'th') and s.cell is not None:
            x = ' '.join(''.join(s.cell).split()); (s.rows[-1] if t == 'td' and s.rows else s.head).append(x); s.cell = None
    def handle_data(s, d):
        if s.cell is not None: s.cell.append(d)


def get(url, ctx=None):
    for k in range(4):
        try:
            r = urllib.request.Request(url, headers={'User-Agent': 'load-shedding-forecast'})
            with urllib.request.urlopen(r, timeout=60, context=ctx) as z: return z.read().decode('utf-8')
        except Exception as e:
            if k == 3: raise
            time.sleep(5 * (k + 1))


def page(n, ctx):
    p = Rows(); p.feed(get(URL % n, ctx)); out = []
    if len(p.head) != 6 or not p.head[4].startswith('লোডশেড'): sys.exit(f'STOP: the grid operator changed its table: {p.head}')
    for r in p.rows:
        if len(r) != 6: continue
        d, m, y = r[0].translate(BN).split('-'); clock = r[1].translate(BN)[:5]
        v = [x.translate(BN).replace(',', '') for x in r[2:5]]
        if not all(x.replace('.', '', 1).isdigit() for x in v): continue
        out.append((f'{y}-{m}-{d} {clock}', *map(float, v)))
    if not out: sys.exit('STOP: no readings on the page')
    return out


def collect(now):
    """Add new readings and re-read the last 3 days, because some readings are corrected later."""
    old = pd.read_csv(f('readings.csv'), index_col=0, parse_dates=True)
    # as of Python 3.13 the default context accepts an intermediate as an anchor; clear that so a trusted root is still required
    ctx = ssl.create_default_context(); ctx.load_verify_locations(f('grid-operator-intermediate.pem')); ctx.verify_flags &= ~ssl.VERIFY_X509_PARTIAL_CHAIN
    new, since = [], old.index[-1] - pd.Timedelta('3D')
    for n in range(1, 60):
        new += page(n, ctx)
        if pd.Timestamp(new[-1][0]) <= since: break
        time.sleep(1)
    new = pd.DataFrame(new, columns=['reading_time', *old.columns]); new.index = pd.to_datetime(new.pop('reading_time'))
    new = new[~new.index.duplicated()]
    bad = (new.load_shedding_mw < 0) | (new.load_shedding_mw > 12000) | (new.index > now + pd.Timedelta('30min'))
    if bad.any(): print('ignored impossible readings:', new[bad].to_string())
    a = pd.concat([old, new[~bad]]); a = a[~a.index.duplicated(keep='last')].sort_index()
    a.to_csv(f('readings.csv')); return a


def predict(target, y, last):
    """Hourly forecasts from `target` on, for up to 42 days (days x 24 x low/middle/high), using readings up to `last` (hour start)."""
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    import torch
    from chronos import BaseChronosPipeline
    w = json.loads(get(WEATHER))['hourly']
    W = pd.DataFrame({'temp': w['temperature_2m'], 'humidity': w['relative_humidity_2m']}, index=pd.to_datetime(w['time'])).astype('float32')
    late = int((target - H - last) / H); n = min(42, (1024 - late) // 24); t = pd.date_range(end=last, periods=CTX, freq='h')
    W = W.reindex(t)
    if W.isna().mean().max() > .02: sys.exit('STOP: the weather data has gaps')
    x = {'target': y.reindex(t).interpolate(limit=3).fillna(0).values.astype('float32'), 'past_covariates': {c: W[c].ffill().bfill().values for c in W}}
    p = BaseChronosPipeline.from_pretrained(MODEL, device_map='cpu', dtype=torch.float32)
    q, _ = p.predict_quantiles([x], prediction_length=24 * n + late, quantile_levels=[.05, .5, .95])
    return np.clip(q[0][0].float().numpy(), 0, None)[late:].reshape(n, 24, 3), late


def season(y, target, day, w=20):
    """Range of load shedding within 20 days of the same date in past years, by hour, using days before `target`."""
    M = y[START:target - H]; M = M.reindex(pd.date_range(START, target - H, freq='h')).values.reshape(-1, 24); z = []
    for k in range(1, 8):
        i = (day - pd.DateOffset(years=k) - START).days; r = np.arange(i - w, i + w + 1); r = r[(r >= 0) & (r < len(M))]
        if len(r) > w: z.append(M[r])
    z = np.concatenate(z); d = np.nanmean(z, axis=1); d = d[~np.isnan(d)]
    return np.nanquantile(z, [.05, .5, .95], axis=0).T, [int((d >= 200).sum()), len(d)]


def outlook(q, y, target, now, late, keep):
    out = {}
    for i in range(365):
        day = target + pd.Timedelta(days=i); s, past = season(y, target, day)
        w = 0 if i >= len(q) else 1 if i == 0 else .75 if i < 7 else .5
        v = w * q[i] + (1 - w) * s if w else s
        out[f'{day:%Y-%m-%d}'] = [*[[round(float(x)) for x in v[:, j]] for j in range(3)], past]
    json.dump({'from': f'{target:%Y-%m-%d}', 'made': f'{now:%Y-%m-%d %H:%M}', 'hours_missing': late, 'model_days': len(q), 'days': out}, open(f('site', 'outlook.json'), 'w'), separators=(',', ':'))
    log = f('outlook_log.csv'); new = not os.path.exists(log)   # daily averages, kept so that later dates can be scored too
    if not keep: return
    with open(log, 'a') as g:
        if new: g.write('made,day,days_ahead,low,middle,high\n')
        for i, (d, v) in enumerate(list(out.items())[:42]): g.write(f'{now:%Y-%m-%d %H:%M},{d},{i + 1},' + ','.join(f'{np.mean(v[j]):.0f}' for j in range(3)) + '\n')


def split(day, mid):
    """Regional load shedding at the evening peak: each region's usual share of a shortage of this size, times the national forecast."""
    h = 19 if pd.Timestamp(day).month in (11, 12, 1, 2, 3) else 20; x = float(mid[h])
    s = np.array([np.interp(np.sqrt(x), REG['sqrt_total'], c) for c in zip(*REG['share'])])
    return [round(float(v)) for v in x * s / s.sum()]


def regions(F, target):
    """Regional predictions for the saved forecasts and the next days of the outlook, for the site."""
    out = {}; O = json.load(open(f('site', 'outlook.json')))['days']
    for i in range(8):
        d = f'{target + pd.Timedelta(days=i):%Y-%m-%d}'; out[d] = {'outlook': split(d, O[d][1])}
    for z in F: out.setdefault(z['day'], {})[z['kind']] = z.get('regions') or split(z['day'], z['mid'])
    for d, z in out.items(): m = int(d[5:7]); z['h'] = 19 if m in (11, 12, 1, 2, 3) else 20; z['use'] = REG['usual_demand'][str(m)]
    json.dump({'data_to': REG['data_to'], 'regions': REG['regions'], 'days': out}, open(f('site', 'regions.json'), 'w'), separators=(',', ':'))


def main():
    now = pd.Timestamp(datetime.now(timezone.utc).replace(tzinfo=None)) + pd.Timedelta('6h')
    A = collect(now); y = A.load_shedding_mw[A.index.minute == 0]; y.index = y.index - H
    h = pd.read_csv(f('history.csv'), index_col=0, parse_dates=True).load_shedding; y = pd.concat([h[h.index < y.index[0]], y])
    os.makedirs(f('site'), exist_ok=True)
    path = f('forecasts.json'); F = json.load(open(path)) if os.path.exists(path) else []
    kind = 'preview' if now.hour >= 18 else 'main'
    target = now.normalize() + pd.Timedelta(days=int(kind == 'preview')); last = min(y.index[-1], target - H)
    late = int((target - H - last) / H); key = f'{target:%Y-%m-%d}'
    have = next((z for z in F if z['day'] == key and z['kind'] == kind), None)
    print('now', now, '| newest reading', A.index[-1], '| due:', kind, key, '| hours missing', late)
    if late > 24: sys.exit('STOP: the newest reading is more than a day old')
    due = have is None or (kind == 'main' and now.hour < 9 and late < have['hours_missing'])
    Q, late = predict(target, y, last); q = Q[0]; outlook(Q, y, target, now, late, due)
    if due:
        F = [z for z in F if z is not have] + [{'day': key, 'kind': kind, 'made': f'{now:%Y-%m-%d %H:%M}', 'last_reading': f'{last + H:%Y-%m-%d %H:%M}',
             'hours_missing': late, 'lo': [round(float(v)) for v in q[:, 0]], 'mid': [round(float(v)) for v in q[:, 1]], 'hi': [round(float(v)) for v in q[:, 2]]}]; F[-1]['regions'] = split(key, F[-1]['mid'])
        F.sort(key=lambda z: (z['day'], z['kind'])); json.dump(F, open(path + '.tmp', 'w')); os.replace(path + '.tmp', path); print('saved', F[-1])
    else: print('already made; only the outlook was refreshed')
    regions(F, target)
    day = lambda d: [None if pd.isna(v) else round(v) for v in y.reindex(pd.date_range(d, periods=24, freq='h'))]
    days = sorted({z['day'] for z in F}); act = {d: day(d) for d in days}; rec = []
    for z in F:
        a = np.array([np.nan if v is None else v for v in act[z['day']]], float); b = y.shift(24).reindex(pd.date_range(z['day'], periods=24, freq='h')).values
        ok = ~np.isnan(a) & ~np.isnan(b)
        if ok.sum() < 22: continue
        rec.append({'day': z['day'], 'kind': z['kind'], 'miss': round(float(np.abs(np.array(z['mid']) - a)[ok].mean()), 1), 'yesterday': round(float(np.abs(b - a)[ok].mean()), 1),
                    'inside': int(((a >= np.array(z['lo'])) & (a <= np.array(z['hi'])))[ok].sum()), 'hours': int(ok.sum())})
    json.dump({'updated': f'{now:%Y-%m-%d %H:%M}', 'newest_reading': f'{A.index[-1]:%Y-%m-%d %H:%M}', 'forecasts': F, 'actual': act, 'record': rec}, open(f('site', 'data.json'), 'w'))
    m = y[START:].resample('MS').agg(['mean', 'count']); m = m[m['count'] >= 240]
    json.dump({f'{t:%Y-%m}': round(v) for t, v in m['mean'].items()}, open(f('site', 'months.json'), 'w'))
    print('record', rec[-4:])


if __name__ == '__main__': main()

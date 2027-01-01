"""Local occupancy forecasts and HA meter summaries. No camera or relay writes."""
import json
import sqlite3
import statistics
import time
from datetime import datetime, timedelta
from pathlib import Path
import requests

def slot(ts):
    t = time.localtime(ts)
    return t.tm_wday, t.tm_hour

def trials(rows, hold):
    """One opportunity per observed vacancy. Drop gaps and censored outcomes."""
    prev = start = None
    seen = False
    for ts, known, occupied, age, live in rows:
        if not known or live == 0 or (prev is not None and ts-prev > 75):
            seen = False
            start = None
        prev = ts
        if not known or live == 0:
            continue
        if occupied:
            if start is not None and ts > start + hold:
                yield start+hold, int(ts <= start+hold+30)
            seen, start = True, None
        elif seen and age is not None:
            start = ts-age
            if age >= hold+30:
                yield start+hold, 0
                seen, start = False, None

def forecast(counts, ts):
    day, hour = slot(ts)
    hits, n = counts.get("all", (0,0))
    base = (hits+1)/(n+2)
    hits, n = counts.get(str(hour), (0,0))
    hourly = (hits+20*base)/(n+20)
    hits, n = counts.get(f"{day}/{hour}", (0,0))
    return (hits+12*hourly)/(n+12), base, n

def fit(rows, hold):
    counts = {}
    errors, baseline, flagged = [], [], []
    for ts, hit in trials(rows, hold):
        day, hour = slot(ts)
        if not 6 <= hour < 19:
            continue
        p, base, n = forecast(counts, ts)
        if counts.get("all",[0,0])[1] >= 100:
            errors.append((p-hit)**2)
            baseline.append((base-hit)**2)
            if p >= .5 and n >= 5:
                flagged.append(hit)
        for key in ("all",str(hour),f"{day}/{hour}"):
            pair = counts.setdefault(key,[0,0])
            pair[0] += hit
            pair[1] += 1
    enabled = (len(flagged)>=20 and sum(flagged)*2>len(flagged)
               and sum(errors)<sum(baseline))
    return dict(counts=counts, validated=enabled, evaluated=len(errors),
                brier=statistics.mean(errors) if errors else None,
                baseline=statistics.mean(baseline) if baseline else None,
                flagged=len(flagged), correct=sum(flagged), trained_at=time.time(),hold=hold)

def assess(model, now, age):
    # Only extend the first 30 seconds after a normal vacancy timeout.
    if not model or not 0 <= age-model['hold'] < 30:
        return None, False
    ts = now-age+model['hold']
    p, _, n = forecast(model['counts'], ts)
    return round(p,3), bool(model['validated'] and n>=5 and p>=.5 and
        6<=slot(ts)[1]<19 and 0<=now-model['trained_at']<7200)

def summarize(rows, start, end):
    seconds = short = cycles = 0
    for i,(ts,state) in enumerate(rows):
        if state != 'off':
            continue
        stop, nxt = rows[i+1] if i+1<len(rows) else (end,None)
        seconds += max(0,min(stop,end)-max(ts,start))
        if i and rows[i-1][1]=='on' and nxt=='on' and start<=ts<stop<=end:
            cycles += 1
            short += int(stop-ts<=30)
    return dict(off_seconds=round(seconds),complete_cycles=cycles,off_under_30s_or_equal=short)

def meter(cfg, start, end):
    entity = cfg.staircase_entity
    sensor = 'sensor.'+entity.split('.')[1]
    ids = [entity,sensor+'_power',sensor+'_energy']
    iso = lambda ts: datetime.fromtimestamp(ts).astimezone().isoformat()
    r = requests.get(cfg.ha_url+'/api/history/period/'+iso(start),
        params=dict(filter_entity_id=','.join(ids),minimal_response='1',end_time=iso(end)),
        headers={'Authorization':'Bearer '+cfg.ha_token}, timeout=12)
    r.raise_for_status()
    series = {v[0]['entity_id']:v for v in r.json() if v}
    relay, power, energy = (series[k] for k in ids)
    if [v[0]['attributes'].get('unit_of_measurement') for v in (power,energy)] != ['W','kWh']:
        raise ValueError('meter units')
    states = [(datetime.fromisoformat(v['last_changed']).timestamp(),v['state']) for v in relay]
    out = summarize(states,start,end)
    watts = [float(v['state']) for v in power if v['state'] not in ('unavailable','unknown')]
    positive = [w for w in watts if w>0]
    load = statistics.median(positive) if positive else None
    kwh = [float(v['state']) for v in energy if v['state'] not in ('unavailable','unknown')]
    valid = len(kwh)>1 and all(a<=b for a,b in zip(kwh,kwh[1:]))
    out.update(start=iso(start),end=iso(end),on_watts=load,
        measured_kwh=round(kwh[-1]-kwh[0],5) if valid else None,
        estimated_avoided_kwh=round(load*out['off_seconds']/3600000,5) if load else None)
    return out

def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)

def refresh(cfg, log):
    folder = Path(cfg.data_dir)
    db = sqlite3.connect((folder/'ambient.db').resolve().as_uri()+'?mode=ro',uri=True)
    try:
        rows = db.execute("""select ts,presence_known,occupied,seconds_since_person,
            json_extract(payload,'$.detection_live') from decisions where ts>=?
            and json_extract(payload,'$.dry_run')=0 order by ts""",(time.time()-14*86400,))
        model = fit(rows,cfg.occupancy_hold_seconds)
    finally:
        db.close()
    save(folder/'traffic.json',model)
    today = datetime.now().replace(hour=0,minute=0,second=0,microsecond=0)
    for day in (today,today-timedelta(days=1)):
        path = folder/f'energy-{day.date()}.json'
        end = min(time.time(),(day+timedelta(days=1)).timestamp())
        if path.exists() and day!=today and datetime.fromisoformat(json.loads(path.read_text())['end']).timestamp()==end:
            continue
        try:
            save(path,meter(cfg,day.timestamp(),end))
        except Exception as exc:
            log('Meter summary unavailable '+type(exc).__name__)
    return model

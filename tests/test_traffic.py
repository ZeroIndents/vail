from datetime import datetime
import traffic

def test_one_outcome_per_gap():
    rows=[(t,1,age==0,age,1) for t,age in [(0,0),(50,50),(75,0),(135,60),(170,95),(180,0)]]
    assert list(traffic.trials(rows,60))==[(60,1),(135,0)]
    rows[1]=(50,1,0,50,0)
    assert list(traffic.trials(rows,60))==[(135,0)]

def test_empty_or_censored():
    assert not traffic.fit([],60)['validated']
    assert not list(traffic.trials([(0,1,1,0,1),(101,1,0,101,1)],60))

def test_forecast_guardrails():
    t=datetime(2026,12,17,10,0).timestamp()
    model=dict(hold=60,trained_at=t-5,counts={'all':[80,100],'10':[30,40],'3/10':[7,8]},validated=False)
    assert not traffic.assess(model,t,61)[1]
    model['validated']=True
    assert traffic.assess(model,t+1,61)[1]
    assert not traffic.assess(model,t+30,90)[1]
    assert not traffic.assess(model,t+7201,61)[1]
    assert not traffic.assess(model,t,float('inf'))[1]

def test_meter_intervals():
    r=traffic.summarize([(0,'off'),(20,'on'),(25,'off'),(40,'on'),(70,'off')],0,90)
    assert r==dict(off_seconds=55,complete_cycles=1,off_under_30s_or_equal=1)

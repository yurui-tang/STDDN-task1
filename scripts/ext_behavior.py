"""Independent, position-based audit of V22 and its supplement; no GPU required."""
import csv, json, sys, math
from pathlib import Path
import numpy as np


def write(path,rows):
    assert rows and all(set(r)==set(rows[0]) for r in rows)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        c=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n');c.writeheader();c.writerows(rows)


def occupancy(x,good,w,offset):
    t=good.nonzero()[0].astype(np.int64)
    xy=np.floor(x[good]/w+offset).astype(np.int64)
    assert np.max(np.abs(xy))<32768
    key=(t<<32)+((xy[:,0]+32768)<<16)+(xy[:,1]+32768)
    return np.sort(key)


def dist(x,y):
    # Only cells whose counts differ survive the subtraction.
    if x.shape==y.shape and np.array_equal(x,y): return 0
    ids,inv=np.unique(np.concatenate((x,y)),return_inverse=True)
    return int(np.abs(np.bincount(inv[:len(x)],minlength=len(ids))-np.bincount(inv[len(x):],minlength=len(ids))).sum())


def crossing(x,good,center,dt,first):
    ok=good[1:]&good[:-1]
    t,i=ok.nonzero(); before=x[t,i]<center; after=x[t+1,i]<center
    sec=np.floor((t+1-first)*dt+1.e-9).astype('int64')
    size=math.floor((len(good)-1-first)*dt+1.e-9)+1
    return np.stack([np.bincount(sec[m[:,j]],minlength=size) for j in [0,1]
              for m in (before&~after,~before&after)])


def analyze(path,keys):
    j=json.loads(path.read_text()); meta=j['meta']; st=meta['settings']
    common=dict(dataset=meta['record'],protocol=st['protocol'],seed=st['seed'])
    rows=[]; first=meta['start']+1
    with np.load(path.with_suffix('.npz')) as f:
        valid=f['valid'].astype(bool); label=f['label']; assert not valid[:first].any()
        ref=f['live']; good=valid&np.isfinite(ref).all(-1)
        filled=f['live_filled']; assert np.isfinite(filled[valid]).all()
        center=np.median(label[valid],axis=0); dt=meta['dt']
        assert np.isfinite(center).all() and dt>0 and good.any()
        radii=[.5,1,2]
        cells={(w,o):occupancy(ref,good,w,o) for w in radii for o in [0,.5]}
        q=crossing(ref,good,center,dt,first)
        for key in keys:
            pred=f[key]; fill=f[key+'_filled']; active=valid&np.isfinite(pred).all(-1)
            joint=good&active; x=pred[joint]; y=ref[joint]
            dev=np.linalg.norm(x-y,axis=-1)*1000
            drift=np.linalg.norm(fill[valid]-filled[valid],axis=-1).mean(dtype=np.float64)*1000
            mae=np.linalg.norm(fill[valid]-label[valid],axis=-1).mean(dtype=np.float64)
            m=j['metrics'][key]
            assert m['n']==valid.sum() and m['common_n']==len(dev)
            np.testing.assert_allclose([drift,dev.mean(dtype=np.float64),dev.max(),mae],
                [m['drift']*1000,m['common_drift']*1000,m['peak_mm'],m['mae']],rtol=.00003,atol=.00002)
            q2=crossing(pred,active,center,dt,first)
            l1=[sum(dist(cells[w,o],occupancy(pred,active,w,o)) for o in [0,.5])/(2*int(good.sum())) for w in radii]
            early=joint.nonzero()[0]<(first+len(valid))//2
            def part(mask): return float(dev[mask].mean()) if mask.any() else ''
            rows.append(dict(**common,method=key,n=int(valid.sum()),common_n=len(dev),live_n=int(good.sum()),
                mm=drift,common_mm=float(dev.mean(dtype=np.float64)),peak_mm=float(dev.max()),
                p99_mm=float(np.quantile(dev,.99)),mae_m=mae,mask_diff=m['mask_diff'],
                early_mm=part(early),late_mm=part(~early),over10mm=int((dev>10).sum()),
                density05=l1[0],density1=l1[1],density2=l1[2],center_x=float(center[0]),center_y=float(center[1]),
                flow_ref=int(q.sum()),flow=int(q2.sum()),flow_abs_bins=int(abs(q-q2).sum()),
                flow_gross_diff=int(abs(q.sum()-q2.sum())),flow_signed_diff=int(q2.sum()-q.sum()),
                flow_l1=float(abs(q-q2).sum()/q.sum()) if q.sum() else '',
                flow_xpos=int(q2[0].sum()),flow_xneg=int(q2[1].sum()),flow_ypos=int(q2[2].sum()),flow_yneg=int(q2[3].sum())))
    return rows


def selftest():
    a=np.array([[[.1,0],[.1,0]],[[.1,0],[1.1,0]],[[.2,0],[1.,0]]]); ok=np.ones((3,2),bool)
    b=a.copy(); b[1,1,0]=.1
    oa=occupancy(a,ok,1,0); ob=occupancy(b,ok,1,0)
    assert dist(oa,ob)==2 and dist(oa,oa)==0 and dist(oa,occupancy(a[:,::-1],ok,1,0))==0
    q=crossing(a,ok,np.array([.5,1]),.08,0); assert q.sum()==q[0,0]==1
    ok[0,1]=False; assert crossing(a,ok,np.array([.5,1]),.08,0).sum()==0


def main(root,dest,kind):
    selftest(); rows=[]
    if kind=='external': files=sorted((root/'primary').glob('test_*/*_0.json'))
    else: files=sorted((root/'run').glob('*/final/paired_*/*_0.json'))
    assert len(files)==(72 if kind=='external' else 24),(len(files),kind)
    for path in files:
        keys=['live','pool','birth','phase'] if kind=='external' else sorted(json.loads(path.read_text())['metrics'])
        rows+=analyze(path,keys)
    assert len(rows)==(288 if kind=='external' else 240),len(rows)
    assert len(set((r['dataset'],r['protocol'],r['seed'],r['method']) for r in rows))==len(rows)
    write(dest/(kind+'_behavior.csv'),rows)
    for method in ['phase','phase-delta-8','pool','dd-delta-8']:
        rr=[r for r in rows if r['method']==method]
        if rr: print(kind,method,len(rr),np.mean([r['mm'] for r in rr]),np.mean([r['density1'] for r in rr]),sum(r['flow_abs_bins'] for r in rr),sum(r['flow_ref'] for r in rr),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

"""Post-result, paired sensitivity analyses. Inputs: immutable NPZ+JSON and checked tables."""
import math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from ext_behavior import write
from ext_audit import DATASETS,SEEDS,PROTOCOLS,PHASE,DD,sha,get


def factor(root,out):
    rows=[]
    keys=['plainiso','axis','phaseiso',PHASE,'pool']
    for d in DATASETS:
        base=root/f'run/{d}/final'
        for p in PROTOCOLS:
            for seed in SEEDS:
                source=base/f'factor_{p}_{seed}/{d}_0.json'
                j=get(source); meta=j['meta']; r=dict(dataset=d,protocol=p,seed=seed)
                assert meta['source']['extend_factor.py']==sha(Path('src/stddn/extend_factor.py'))
                with np.load(source.with_suffix('.npz')) as f,np.load(base/f'paired_{p}_{seed}/{d}_0.npz') as old:
                    valid=f['valid']
                    for name in ['valid','injection','live','live_filled','pool',PHASE]:
                        np.testing.assert_allclose(f[name],old[name],rtol=0,atol=0,equal_nan=True)
                    for name in keys:
                        family=name.split('-')[0]; model=base/f'weights/{d}_{family}_{seed}.pt'
                        m=get(model.with_suffix('.json'))
                        assert m['weight']==sha(model)==meta['student'][family]
                        if name!='pool':
                            assert m['steps']==6000 and m['pairs']==262144 and m['seed']==seed
                            assert m['initial']==sha(root/f'inputs/code/records/{d}_830.pt')
                            if d=='eth' and name==PHASE:
                                # Three frozen student files predate the multi-teacher wrapper (1967598).
                                assert m['source']==sha(root/'inputs/v18/axis_v22.py')
                                assert m['weight']==sha(root/'primary/weights'/model.name)
                                assert m['bank']==sha(root/'inputs/v18/release.pt')
                            else:
                                assert m['source']==sha(Path('src/stddn/axis_v22.py'))
                            if name!=PHASE:
                                ref=base/'release.pt' if name=='phaseiso' else base.parent/'late/transitions.pt'
                                assert m['bank']==sha(ref)
                        assert j['paths'][name]['history']==j['paths'][PHASE]['history']
                        err=np.linalg.norm(f[name+'_filled'][valid]-f['live_filled'][valid],axis=-1)
                        a=float(err.mean(dtype=np.float64))*1000
                        assert abs(a-1000*j['metrics'][name]['drift'])<1e-4
                        r[family]=a
                a,b,c,e=(r[k] for k in ('plainiso','axis','phaseiso','phase'))
                r.update(sampling_isotropic=a-c,sampling_response=b-e,metric_regular=a-b,metric_release=c-e,
                    interaction_gain=(b-e)-(a-c),pool_roundoff=a-r['pool'])
                rows.append(r)
    write(out/'factor.csv',rows)
    group=pd.DataFrame(rows);summary=[]
    for d in DATASETS+['all']:
        sub=group if d=='all' else group[group.dataset==d]
        row=dict(dataset=d,n=len(sub))
        for k in list(rows[0])[3:]:
            row[k]=sub[k].mean()
            if k.startswith(('sampling_','metric_')):row[k+'_wins']=int((sub[k]>0).sum())
        summary.append(row)
    write(out/'factor_summary.csv',summary);print('Factor:',summary[-1])


def sensitivity(root,out):
    time=pd.read_csv(out/'timing.csv');quality=pd.read_csv(out/'original_behavior.csv')
    rows=[]
    for omit in ['none']+DATASETS:
        t=time[time.dataset!=omit].groupby('method').ms.mean();q=quality[quality.dataset!=omit].groupby('method').mm.mean()
        rows.append(dict(omit=omit,live_x=t['live']/t[PHASE],fused_x=t['fused']/t[PHASE],mean_mm=q[PHASE],
                   vs_pool_pct=100*(1-q[PHASE]/q['pool']),vs_dd_pct=100*(1-q[PHASE]/q[DD]),vs_birth_pct=100*(1-q[PHASE]/q['birth'])))
    write(out/'leave_teacher_out.csv',rows);print('Leave out',min(r['fused_x'] for r in rows),max(r['fused_x'] for r in rows))
    rows=[]
    for d in DATASETS:
        for p in PROTOCOLS:
            for seed in SEEDS:
                base=root/f'run/{d}/final/paired_{p}_{seed}'
                with np.load(base/f'{d}_0.npz') as f:
                    keys=['live','pool','birth',PHASE,DD]; pts=np.stack([f[k] for k in keys]);valid=f['valid']
                    assert not (valid & f['injection']).any()
                    joint=valid & np.isfinite(pts).all(-1).all(0)
                    t=np.arange(len(valid))[:,None]
                    last=np.maximum.accumulate(np.where(f['injection'],t,-1),axis=0);age=t-last
                    delta=np.linalg.norm(pts-pts[:1],axis=-1)*1000
                    groups={'1-8':(last>=0)&(age<=8),'9-32':(last>=0)&(age>8)&(age<=32),'33+':(last>=0)&(age>32),'no_logged_write':last<0}
                    assert sum((joint & v).sum() for v in groups.values())==joint.sum()
                    for label,mask in groups.items():
                        take=joint&mask; n=int(take.sum())
                        rows.append(dict(dataset=d,protocol=p,seed=seed,age=label,points=n,
                            **{k:delta[i,take].mean(dtype=np.float64) if n else '' for i,k in enumerate(keys[1:],1)}))
    write(out/'after_injection.csv',rows)
    print(pd.DataFrame(rows).replace('',np.nan).groupby('age')[['pool','birth',PHASE,DD]].mean())


def costs(root,out):
    rows=[];time=pd.read_csv(out/'timing.csv');record=pd.read_csv(out/'offline.csv')
    for d in DATASETS:
        row=record[(record.dataset==d)&(record.seed==1901)&(record.method=='phase')].iloc[0]
        fit=row.replay_s if d=='eth' else row.outer_wall_s
        total=row.proxy_s+row.collect_s+row.special_bank_s+fit
        if d!='eth':assert abs(total-row.component_sum_s)<1e-6
        t=time[time.dataset==d].groupby('method').ms.mean();saving=t['fused']-t[PHASE]
        def runs(s):return math.ceil(1000*total/s) if s>0 else 'never'
        rows.append(dict(dataset=d,proxy_s=row.proxy_s,collect_s=row.collect_s,release_s=row.special_bank_s,
            fit_outer_s=fit,total_s=total,live_ms=t['live'],fused_ms=t['fused'],phase_ms=t[PHASE],vs_live=t['live']/t[PHASE],
            vs_fused=t['fused']/t[PHASE],break_even_live=runs(t['live']-t[PHASE]),break_even_fused=runs(saving)))
    write(out/'amortization.csv',rows)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__=='__main__':
    for k in sys.argv[3:] or ['sensitivity','costs','factor']:
        {'sensitivity':sensitivity,'costs':costs,'factor':factor}[k](Path(sys.argv[1]),Path(sys.argv[2]))

"""Fail on incomplete experiments. Reconcile raw checkpoints, trajectories, and timers."""
import hashlib, json, sys, statistics as stat, csv
from pathlib import Path
import numpy as np
from ext_behavior import write

DATASETS='gc ucy eth hotel'.split()
PROTOCOLS=['entry','window']
SEEDS=[1901,1902,1903]
CLOCKS=[2,4,8,16,32]
PHASE='phase-delta-8'
DD='dd-delta-8'
SMALL={'live','birth','pool',PHASE,DD}
FULL=SMALL|{'fused','hold','features_8'}|{f'{m}-delta-{k}' for m in ['phase','pool','dd'] for k in CLOCKS if k!=8}
MEM=SMALL|{'fused','hold','features_8'}


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return list(csv.DictReader(p.open(encoding='utf8')))
def avg(x):return stat.mean(list(x))


def costs(root,out):
    data=[]
    for d in DATASETS:
        work=root/'run'/d
        old=get(Path('docs/measured_results/v8')/(d+'_830.pt.json'))
        bank=get(work/'collect'/f'{d}.json')
        assert bank['sha']==sha(work/'collect'/f'{d}.pt')
        assert bank['teacher']==sha(root/'inputs/code/experiments'/f'{d}_10/train/best_model.pth')
        assert old['weight']==sha(root/'inputs/code/records'/f'{d}_830.pt')
        assert all(sha(root/'inputs/code'/k)==s for k,s in bank['files'].items())
        logs=[json.loads(t) for t in (work/'cost.jsonl').read_text().splitlines()]
        cost={}
        for record in logs:cost.setdefault(record['stage'],record['seconds'])
        for seed in SEEDS:
            for k in ['phase','pool','birth','dd']:
                path=work/'final/weights'/f'{d}_{k}_{seed}.pt'
                c=get(path.with_suffix('.json'))
                assert sha(path)==c['weight'] and c['seed']==seed
                if d=='eth' and k in ['pool','birth']:
                    c=get(root/f'inputs/v18/late/{k}/weights/eth_wide_{seed}.json')
                assert c['steps']==6000 and c['pairs']==262144
                if k!='dd': assert c['initial']==old['weight']
                parts='bank_pool_birth' if k in ('pool','birth') else 'bank_phase'
                secs=cost.get(f'{k}_{seed}','')
                full='' if secs=='' else secs+cost[parts]+bank['seconds']+(old['seconds'] if k!='dd' else 0)
                data.append(dict(dataset=d,method=k,seed=seed,steps=c['steps'],pairs=c['pairs'],
                    parameters=c['params'] if k in ('phase','dd') else get(work/f'final/weights/{d}_phase_{seed}.json')['params'],
                    proxy_s=old['seconds'] if k!='dd' else 0,collect_s=bank['seconds'],special_bank_s=cost[parts],
                    fit_record_s=c.get('seconds',''),outer_wall_s=secs,component_sum_s=full,
                    replay_s=cost.get('replay_phase_1901','') if d=='eth' and k=='phase' and seed==1901 else ''))
    write(out/'offline.csv',data)
    rep=get(root/'run/eth/repro.json'); assert rep['pool_bank_equal'] and rep['phase_bank_equal']
    write(out/'replay.csv',[rep])


def measured(root,out):
    raw=[]; stats=[]; mem=[]; weights=[]; provenance=[]; serial=[]
    for d in DATASETS:
        work=root/'run'/d/'final'
        for p in PROTOCOLS:
            timings={k:[] for k in FULL}
            digest=None
            prior=get(work/f'memory_{p}.json');assert set(prior)==MEM
            memory={}
            for k,record in sorted(prior.items()):
                serial.append(dict(dataset=d,protocol=p,method=k,**record))
                single=get(work.parent/'isolated'/p/k/f'memory_{p}.json')
                assert set(single)=={k} and single[k]['calls']==record['calls']
                memory[k]=single[k]
            assert len({v['base'] for v in memory.values()})==1, (d,p,memory)
            for k,v in sorted(memory.items()):
                assert v['reserved']>=v['peak']>=v['resident']>=v['base']
                mem.append(dict(dataset=d,protocol=p,method=k,**v,peak_mib=v['peak']/2**20,extra_mib=(v['peak']-v['base'])/2**20))
            for seed in SEEDS:
                for rep in range(5 if seed==1901 else 1):
                    j=get(work/f'paired_{p}_{seed}'/f'{d}_{rep}.json');m=j['meta']; opts=m['settings']
                    assert (opts['d'],opts['seed'],opts['rep'],opts['protocol'])==(d,seed,rep,p)
                    for name,version in m['source'].items():
                        code=root/'inputs/code'/name
                        if not code.is_file():code=Path('src/stddn')/name
                        assert code.is_file() and sha(code)==version, (name,version)
                    assert m['checkpoint']==sha(root/'inputs/code/experiments'/f'{d}_10/train/best_model.pth')
                    if digest is None: digest=m['digest']
                    assert digest==m['digest'] and '3090' in m['gpu'] and m['dtype']=='torch.float32'
                    expected=FULL if seed==1901 else SMALL
                    assert set(j['metrics'])==set(j['paths'])==expected
                    for k,v in m['student'].items():
                        assert sha(work/'weights'/f'{d}_{k}_{seed}.pt')==v
                    if rep==0:
                        provenance.append(dict(dataset=d,protocol=p,seed=seed,teacher=m['checkpoint'],scene=digest,
                            gpu=m['gpu'],torch=m['torch'],cuda=m['cuda'],dtype=m['dtype'],start=m['start'],frames=m['shape'][0],agents=m['shape'][1],dt=m['dt']))
                    for k in sorted(expected):
                        times=[(r,q,t) for r,q,name,t in j['samples'] if k==name]
                        assert [r for r,q,t in times]==([-1,0] if seed==1901 else [-1])
                        num=len(j['paths'][k]['history']); L=m['shape'][0]-m['start']
                        period=1 if k in ('live','fused') else int(k.split('-')[-1]) if '-' in k else 8
                        assert num==sum(i==m['start'] or i%period==0 for i in range(m['start'],m['shape'][0])),(d,k,num,L)
                        if k in memory: assert num==memory[k]['calls']
                        if seed==1901:
                            for r,q,t in times:
                                assert t>0;raw.append(dict(dataset=d,protocol=p,method=k,process=rep,warmup=int(r==-1),rank=q,ms=t*1000,calls=num))
                            timings[k].append(times[-1][-1]*1000)
                        if rep==0:
                            v=j['metrics'][k];weights.append(dict(dataset=d,protocol=p,seed=seed,method=k,calls=num,steps=L,**v))
            live=stat.median(timings['live']);fused=stat.median(timings['fused'])
            for k,ts in sorted(timings.items()):
                assert len(ts)==5
                metric=next(v for v in weights if (v['dataset'],v['protocol'],v['seed'],v['method'])==(d,p,1901,k))
                t=stat.median(ts); stats.append(dict(dataset=d,protocol=p,method=k,ms=t,lo=min(ts),hi=max(ts),live_x=live/t,fused_x=fused/t,
                    live_wins=sum(b<a for a,b in zip(timings['live'],ts)),fused_wins=sum(b<a for a,b in zip(timings['fused'],ts)),
                    calls=metric['calls'],steps=metric['steps'],mm=metric['drift']*1000,peak_mm=metric['peak_mm']))
    assert len(raw)==1600 and len(weights)==240 and len(stats)==160 and len(mem)==64
    for table,rr in [('memory_sequential_diagnostic',serial),('samples',raw),('timing',stats),('memory',mem),('quality',weights),('conditions',provenance)]: write(out/(table+'.csv'),rr)
    summary=[]
    for k in sorted(FULL):
        z=[a for a in stats if a['method']==k]; assert len(z)==8
        ms=avg(a['ms'] for a in z)
        summary.append(dict(method=k,ms=ms,live_x=avg(a['ms'] for a in stats if a['method']=='live')/ms,
            fused_x=avg(a['ms'] for a in stats if a['method']=='fused')/ms,mm=avg(a['mm'] for a in z),worst_mm=max(a['mm'] for a in z),
            peak_mm=max(a['peak_mm'] for a in z),calls=sum(a['calls'] for a in z),live_wins=sum(a['live_wins'] for a in z),
            peak_mib=avg(a['peak_mib'] for a in mem if a['method']==k) if k in MEM else ''))
    write(out/'macro.csv',summary)
    budgets=[]
    for cap in [1,2]:
        for m in ['phase','pool','dd']:
            for limit in ['mm','worst_mm']:
                cand=[r for r in summary if r['method'].split('-')[0]==m and r[limit]<=cap]
                win=min(cand,key=lambda a:a['ms']) if cand else dict(method='none',ms='',live_x='',mm='',worst_mm='')
                budgets.append(dict(family=m,limit=limit,cap_mm=cap,**{k:win[k] for k in ['method','ms','live_x','mm','worst_mm']}))
    write(out/'budget.csv',budgets)
    compact=[]
    for d in DATASETS+['all']:
        for p in PROTOCOLS+['both']:
            selected=[r for r in weights if d in (r['dataset'],'all') and p in (r['protocol'],'both')]
            def group(k): return np.array([a['drift']*1000 for a in selected if a['method']==k])
            for k in ['pool','birth',DD]:
                a=group(PHASE);b=group(k);assert len(a)==len(b)
                compact.append(dict(dataset=d,protocol=p,against=k,n=len(a),phase_mm=a.mean(),ref_mm=b.mean(),
                    reduction_pct=100*(1-a.mean()/b.mean()),wins=int((a<b).sum()),max_regression_mm=float(max(a-b))))
    write(out/'versus.csv',compact)
    print('STDDN',len(raw),len(weights),len(mem),[r for r in summary if r['method'] in ('live','fused',PHASE,DD)])


def transfer(root,out):
    data=[];fits=[];screens=[]
    for d in DATASETS[:2]:
        bank=get(root/'spout'/f'{d}_bank.json')
        assert all(sha(root/'inputs/sp'/k)==v for k,v in bank['files'].items())
        checks=get(root/f'spout/{d}_screen.json');assert len(checks)==3
        for i,record in enumerate(checks):
            assert record['bank']==sha(root/f'spout/{d}_bank{i}.pt')
            assert record['file'] in bank['files'] and record['cutoff']==1000.
            assert record['removed_gates']==record['removed'][0]*(10 if d=='gc' else 50)
            for label,a,b,v in zip(['history','uniform','handoff'],record['raw'],record['removed'],record['maximum']):
                assert 0<=b<a and bool(b)==bool(v>1000)
                screens.append(dict(dataset=d,clip=i,bank=label,n=a,removed=b,retained=a-b,maximum=v,cutoff=record['cutoff']))
        assert sum(r['raw'][0] for r in checks)==bank['counts'][0]
        for seed in SEEDS:
            src=root/f'spout/{d}_test_{seed}.json'
            m=get(src); assert m['weight']==bank['teacher']==sha(root/f'inputs/sp/{d}_multi300.pt')
            assert m['source'] not in bank['files'] and m['val']==sha(root/'inputs/sp'/m['source'])
            assert m['shape'][0]==m['stop'] and m['seed']==seed
            assert m['steps']=={'gc':10,'ucy':50}[d]
            assert set(m['runs'])=={'live','phase','pool'} and list(m['runs'])==m['order']
            for source,code in m['sources'].items():
                options=[root/'inputs/sp'/source]
                if source=='transfer_v22.py':options.append(Path('src/transfer')/source)
                assert code in [sha(v) for v in options if v.is_file()],source
            with np.load(src.with_suffix('.npz')) as f:
                for k,a in m['runs'].items():
                    dev=np.linalg.norm(f[k]-f['live'],axis=-1)*1000
                    assert len(dev)==a['n'] and np.isfinite(dev).all()
                    np.testing.assert_allclose(dev.mean(),a['mm'],rtol=1e-5)
                    mask=f[k+'_mask']&f['live_mask']
                    np.testing.assert_allclose([dev.max(),np.quantile(dev,.99),dev[mask].mean(),mask.mean(),m['runs']['live']['seconds']/a['seconds']],
                        [a['max_mm'],a['p99'],a['common_mm'],a['coverage'],a['speed']],rtol=1e-5)
                    assert (f[k+'_mask']!=f['live_mask']).sum()==a['mask_diff']
                    assert a['calls']==(m['stop']-m['start'] if k=='live' else (m['stop']-m['start']+7)//8)
                    data.append(dict(dataset=d,seed=seed,method=k,steps=m['steps'],frames=m['stop']-m['start'],**a))
                    if k!='live':
                        c=get(root/f'spout/{d}_{k}_{seed}.json')
                        assert sha(root/f'spout/{d}_{k}_{seed}.pt')==c['weight'] and c['steps']==6000
                        assert c['base']==sha(root/f'inputs/sp/{d}_t.pt') and c['pairs']==262144
                        fits.append(dict(dataset=d,seed=seed,method=k,teacher=bank['teacher'],pairs=c['pairs'],steps=c['steps'],seconds=c['seconds'],support=c['population']))
    assert len(data)==18 and len(fits)==12
    write(out/'training_screen.csv',screens);write(out/'spdiff.csv',data);write(out/'spdiff_fit.csv',fits)
    print('SPDiff',len(data),len(fits))


if __name__=='__main__':
    root=Path(sys.argv[1]);out=Path(sys.argv[2]);tasks=sys.argv[3:] or ['costs','measured','transfer']
    for name in tasks:{'costs':costs,'measured':measured,'transfer':transfer}[name](root,out)

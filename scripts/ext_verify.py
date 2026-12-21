"""CPU-only end-to-end verification of the private supplement. Do not pass -O."""
from pathlib import Path
import csv,sys,subprocess,json,math
from ext_audit import DATASETS, PROTOCOLS, SEEDS, PHASE, DD, get, sha
import numpy as np
import pandas as pd


def matrix(base):
    for label,mark in {'bench':'BENCH_COMPLETE','dd':'DD_COMPLETE','fit':'FIT_COMPLETE','cold':'SCRATCH_COMPLETE',
                       'route':'ROUTE_COMPLETE','factor':'FACTOR_COMPLETE','clean':'ISOLATED_COMPLETE',
                       'replay':'REPLAY_COMPLETE','sp':'TRANSFER_COMPLETE'}.items():
        log=(base/(label+'.log')).read_bytes()
        assert mark.encode() in log and b'Traceback (most recent call last)' not in log,label
    assert b'AssertionError' in (base/'sp.first.log').read_bytes()
    for pattern,n in {'primary/test_*/*_0.npz':72, 'run/*/final/paired_*/*.json':56,
                       'run/*/final/paired_*/*.npz':24,'run/*/final/factor_*/*.npz':24,
                       'run/*/final/cold_*/*.npz':24,'run/*/isolated/*/*/*.json':64,
                       'spout/*_test_*.npz':6,'spout/*_bank?.pt':6,'run/*/route.json':4}.items():
        assert len(list(base.glob(pattern)))==n, pattern
    for d in DATASETS:
        for p in PROTOCOLS:
            for seed in SEEDS:
                work=base/f'run/{d}/final'; paired=get(work/f'paired_{p}_{seed}/{d}_0.json')
                for check in ('cold','factor'):
                    j=get(work/f'{check}_{p}_{seed}/{d}_0.json')
                    assert j['meta']['digest']==paired['meta']['digest']
                    assert j['meta']['checkpoint']==paired['meta']['checkpoint']
                    assert j['meta']['settings']['seed']==seed
                    for key in j['paths']:
                        if key!='live':assert j['paths'][key]['history']==paired['paths'][PHASE]['history']
                for rep in range(1,5) if seed==1901 else []:
                    q=get(work/f'paired_{p}_{seed}/{d}_{rep}.json')
                    assert q['paths']==paired['paths']
                    for k in paired['metrics']:
                        for col in ('n','common_n','mask_diff','peak_mm','drift'):
                            assert math.isclose(q['metrics'][k][col],paired['metrics'][k][col],rel_tol=1e-5,abs_tol=1e-8),(d,p,rep,k,col)
    print('All log markers, run counts, teacher pairing, refresh schedules and timing-repeat drift checked.')


def crosscheck(out):
    q=pd.read_csv(out/'quality.csv');sig=['dataset','protocol','seed','method']
    b=pd.read_csv(out/'original_behavior.csv');join=b.merge(q,on=sig,validate='1:1')
    assert len(join)==len(b)==len(q)==240
    np.testing.assert_allclose(join.mm,join.drift*1000,rtol=3e-5,atol=2e-5)
    old=pd.read_csv('docs/measured_results/v22/totals.csv');cols=['protocol','seed','method']
    old=old[old.seed!='mean'].copy();old['seed']=old.seed.astype(int)
    hold=pd.read_csv(out/'external_behavior.csv').groupby(cols,as_index=False).mm.mean()
    near=pd.read_csv(out/'external_events.csv').groupby(cols,as_index=False)[['xor','pair_frames']].sum()
    comp=hold.merge(near,on=cols).merge(old,on=cols,validate='1:1');assert len(comp)==24
    np.testing.assert_allclose(comp.mm_x,comp.mm_y,rtol=3e-5,atol=2e-5)
    for name in ['xor','pair_frames']:assert (comp[name+'_x']==comp[name+'_y']).all()
    rows=pd.read_csv(out/'samples.csv');assert len(rows)==1600 and rows.warmup.sum()==800
    assert len(pd.read_csv(out/'factor.csv'))==24 and len(pd.read_csv(out/'scratch.csv'))==24
    print('External triples and 240 new position estimates agree with source logs.')


def main(base,out):
    assert __debug__ and not out.exists(), 'Use a new inspection folder, without -O.'
    matrix(base);out.mkdir(parents=True)
    for name,opt in [('behavior','external'),('events','external'),('behavior','original'),('events','original'),
                     ('audit',''),('control',''),('route_audit',''),('sensitivity','')]:
        subprocess.run([sys.executable,'-X','utf8','scripts/ext_'+name+'.py',str(base),str(out)]+opt.split(),check=True)
    crosscheck(out)
    original=Path('docs/measured_results/v22ext')
    tables={p.name for p in original.glob('*.csv')};assert tables=={p.name for p in out.glob('*.csv')}
    for name in sorted(tables):
        a=(out/name).read_bytes();b=(original/name).read_bytes().replace(b'\r\n',b'\n')
        if a!=b:
            pd.testing.assert_frame_equal(pd.read_csv(out/name),pd.read_csv(original/name),check_dtype=False,rtol=1e-6,atol=1e-8)
            print('Machine/platform rounding difference:',name)
    print('VERIFIED',len(tables),'tables. No timing or model training was run by this verifier.')


if __name__=='__main__': main(Path(sys.argv[1]),Path(sys.argv[2]))

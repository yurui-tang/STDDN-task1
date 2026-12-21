"""Alternative-reference check (seed 1901) plus optional scratch control."""
import json,sys,csv,hashlib
from pathlib import Path
import numpy as np
from ext_behavior import write


def other(root,out):
    rows=[]
    for f in sorted((root/'run').glob('*/final/paired_*_1901/*_0.json')):
        j=json.loads(f.read_text());opts=j['meta']['settings']
        with np.load(f.with_suffix('.npz')) as z:
            good=z['valid'].astype(bool);ref=z['fused_filled'][good]
            for key in sorted(j['metrics']):
                x=z[key+'_filled'][good]
                rows.append(dict(dataset=opts['d'],protocol=opts['protocol'],method=key,
                     vs_live_mm=1000*j['metrics'][key]['drift'],vs_fused_mm=1000*float(np.linalg.norm(x-ref,axis=-1).mean())))
    assert len(rows)==160
    write(out/'alternate_reference.csv',rows)


def scratch(root,out):
    get=lambda p:json.loads(p.read_text())
    rows=[]
    for f in sorted((root/'run').glob('*/final/cold_*/*_0.json')):
        j=get(f);opts=j['meta']['settings']; d,p,seed=opts['d'],opts['protocol'],opts['seed']
        base=f.parents[1]; path=base/f'weights/{d}_scratch_{seed}.pt'; meta=get(path.with_suffix('.json'))
        assert meta['initial']=='random' and meta['steps']==6000 and meta['pairs']==262144
        assert meta['weight']==hashlib.sha256(path.read_bytes()).hexdigest()==j['meta']['student']['scratch']
        with np.load(f.with_suffix('.npz')) as z,np.load(base/f'paired_{p}_{seed}'/f'{d}_0.npz') as old:
            for key in ('live','phase-delta-8','dd-delta-8','valid','injection'):
                np.testing.assert_allclose(z[key],old[key],rtol=0,atol=0,equal_nan=True)
            v=z['valid'].astype(bool); mm=1000*np.linalg.norm(z['scratch_filled'][v]-z['live_filled'][v],axis=-1).mean()
            assert abs(mm-1000*j['metrics']['scratch']['drift'])<1e-4
        rows.append(dict(dataset=d,protocol=p,seed=seed,scratch_mm=mm,seconds=meta['seconds'],
              warm_mm=1000*j['metrics']['phase-delta-8']['drift'],dd_mm=1000*j['metrics']['dd-delta-8']['drift']))
    assert len(rows)==24
    write(out/'scratch.csv',rows)
    print('Cold:',np.mean([r['scratch_mm'] for r in rows]),sum(r['scratch_mm']<r['dd_mm'] for r in rows))


if __name__=='__main__':
    for name in sys.argv[3:] or ['other','scratch']:
        {'other':other,'scratch':scratch}[name](Path(sys.argv[1]),Path(sys.argv[2]))

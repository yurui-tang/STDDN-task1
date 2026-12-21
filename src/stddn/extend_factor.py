"""Post hoc 2x2 within the same optimizer and deployment code. Locked phase is read-only."""
from pathlib import Path
import argparse, json, sys
import torch
import axis_v22 as axis
from extend_bench import model,run as run_method,check,compile_heads,load,sha,core

ARMS=['plainiso','axis','phaseiso']
ORIGINAL=axis.coordinates


def coordinates(z,wh,wo,ys,mode):
    # plainiso follows regular-sample selection, but uses phaseiso's identity metric.
    return ORIGINAL(z,wh,wo,ys,'phaseiso' if mode=='plainiso' else mode)


def main(work,d):
    axis.coordinates=coordinates
    root=work/d; base=root/'final'
    assert (base/'release.pt').is_file() and (root/'late/transitions.pt').is_file()
    for seed in range(1901,1904):
        if any(not (base/f'weights/{d}_{k}_{seed}.json').exists() for k in ARMS):
            axis.fit(root,seed,ARMS,d)
        for k in ARMS+['phase']: check(base/f'weights/{d}_{k}_{seed}.pt')
    tr,scene,start=load(d);heads=compile_heads(tr.model.pre_model); meta=core.metadata
    def note(*a):
        m=meta(*a);m['source']['extend_factor.py']=sha('extend_factor.py');return m
    core.run_method=lambda *a:run_method(*a,heads) if a[3] in ('live','pool','phase-delta-8') else ordinary(*a)
    def ordinary(tr,scene,start,key,models):
        from quotient_v19 import use_heads
        from extend_bench import ORIGINAL as original
        with use_heads(tr.model.pre_model,heads): return original(tr,scene,start,key,models)
    core.load=lambda _: (tr,scene,start);core.restore=model;core.metadata=note
    for p in ['entry','window']:
        for seed in range(1901,1904):
            folder=f'factor_{p}_{seed}';dest=base/folder/f'{d}_0.json'
            if not dest.exists():
                core.bench(argparse.Namespace(d=d,root=str(base),phase=folder,rep=0,seed=seed,protocol=p,
                    external=None,methods=['live','pool','phase-delta-8']+ARMS,rounds=0))
            test=json.loads(dest.read_text()); ref=json.loads((base/f'paired_{p}_{seed}'/dest.name).read_text())
            assert test['meta']['digest']==ref['meta']['digest']
            for key in ['pool','phase-delta-8']:
                assert test['metrics'][key]['drift']==ref['metrics'][key]['drift']


if __name__=='__main__':
    torch.set_num_threads(2); main(Path(sys.argv[1]),sys.argv[2])

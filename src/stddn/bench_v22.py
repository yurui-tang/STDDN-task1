"""V22 reuse the V21 live path and timing boundary exactly."""
import argparse, json, sys, torch
from pathlib import Path
import bench_v18 as core
from quotient_v19 import compile_heads,use_heads

SCREEN='lategate latebi08 lateuni03 latecorner'.split()
CANDIDATES='axis gram rotate diag open soft axisbirth axisbridge'.split()


def run(root,task,seed,protocol,additional):
    root=root/'final'
    timed=task=='time'
    rep=seed if timed else 0
    seed=1901 if timed else seed
    phase=task+'_'+protocol+('' if timed else str(seed))
    methods=['live','base','pool','birth']+(CANDIDATES if task=='screen' else additional)
    ext=None
    if not timed:
        names=SCREEN if task in ('screen','extra') else list(json.loads((root/'external/test.json').read_text()))
        ext=[n for n in names if not (root/phase/(n+'_0.json')).exists()]
        if not ext: return
    old,meta=core.run_method,core.metadata
    tables={}
    def record(*a):
        m=meta(*a)
        for f in ['bench_v22.py','axis_v22.py','quotient_v19.py','boundary_v21.py','learn_v19.py']:
            m['source'][f]=core.sha(f)
        return m
    def method(tr,scene,start,k,models):
        if k in ('live','base'): return old(tr,scene,start,k,models)
        net=tr.model.pre_model
        if net not in tables: tables[net]=compile_heads(net)
        with use_heads(net,tables[net]): return old(tr,scene,start,k,models)
    try:
        core.run_method,core.metadata=method,record
        core.bench(argparse.Namespace(d='eth',root=str(root),phase=phase,rep=rep,seed=seed,protocol=protocol,external=ext,methods=methods,rounds=int(timed)))
    finally:
        core.run_method,core.metadata=old,meta

if __name__=='__main__':
    torch.set_num_threads(1 if sys.argv[2]=='time' else 2)
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5:])

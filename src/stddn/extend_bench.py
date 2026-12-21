"""Paired V22 stress test; reuse the exact V22 timer and scorer."""
import argparse, gc, json, sys
from pathlib import Path
import torch
import bench_v18 as core
from benchmark_clock_v6 import load, sha
from benchmark_topology import execute
from factors_v18 import prepare
from quotient_v19 import compile_heads,use_heads
from extend_fit import check
from extend_dd import Adjacent, Hold, restore_dd
from transport_v8 import restore

CLOCKS=[2,4,8,16,32]
FIXED=['live','features_8','fused','hold','pool','birth']
METHODS=FIXED+[f'{name}-delta-{k}' for k in CLOCKS for name in ('phase','dd','pool') if name!='pool' or k!=8]
SMALL=['live','pool','birth','phase-delta-8','dd-delta-8']
MEMORY=['live','features_8','fused','hold','pool','birth','phase-delta-8','dd-delta-8']
ORIGINAL=core.run_method


def model(path):
    check(Path(path))
    return (restore_dd if '_dd_' in str(path) else restore)(path)


def run(tr,scene,start,key,models,heads):
    if key in ('live','features_8'):
        return ORIGINAL(tr,scene,start,key,models)
    net=tr.model.pre_model
    name=key.split('-')[0]
    with use_heads(net,heads):
        if name in ('phase','pool','birth'):
            return ORIGINAL(tr,scene,start,key,models)
        assert name in ('fused','hold','dd')
        # identical compiled decoder, exact history on every step for fused
        cfg=tr.model.config
        period=1 if name=='fused' else (int(key.split('-')[-1]) if name=='dd' else 8)
        cfg.spatial_cls=Adjacent if name=='dd' else Hold
        cfg.direct_lstm=False
        cfg.proxy=models.get(name)
        out,stats,seconds,arrays=execute(tr,scene,start,'retain_'+str(period),period)
        steps=list(range(start,len(scene.position)))
        ticks=stats['history_frames']
        assert ticks==[t for t in steps if t==start or t%period==0]
        return out,arrays,seconds,ticks,steps,[]


@torch.inference_mode()
def memory(root,d,tr,scene,start,protocol):
    dest=root/f'memory_{protocol}.json'
    if dest.exists(): return
    cfg,net=prepare(tr); tr.injection=protocol
    def get(key):
        name=key.split('-')[0]
        cfg.proxy=None
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.synchronize()
        base=torch.cuda.memory_allocated()
        mods={} if key in FIXED[:4] else {name:model(root/'weights'/f'{d}_{name}_1901.pt')}
        heads=None if key in ('live','features_8') else compile_heads(net)
        run(tr,scene,start,key,mods,heads)
        gc.collect(); torch.cuda.synchronize(); torch.cuda.empty_cache()
        resident=torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result=run(tr,scene,start,key,mods,heads)
        torch.cuda.synchronize()
        return dict(base=base,resident=resident,peak=torch.cuda.max_memory_allocated(),
            reserved=torch.cuda.max_memory_reserved(),calls=len(result[3]))
    rows={k:get(k) for k in MEMORY}
    dest.write_text(json.dumps(rows,indent=2));print('MEMORY',d,protocol,rows,flush=True)


@torch.inference_mode()
def bench(root,d,tr,scene,start,protocol,rep,seed):
    phase=f'paired_{protocol}_{seed}'
    dest=root/phase/f'{d}_{rep}.json'
    if dest.exists():
        assert json.loads(dest.read_text())['meta']['settings']['seed']==seed
        return
    methods=METHODS if seed==1901 else SMALL
    args=argparse.Namespace(d=d,root=str(root),phase=phase,rep=rep,seed=seed,protocol=protocol,
        external=None,methods=methods,rounds=int(seed==1901))
    heads=compile_heads(tr.model.pre_model)
    previous=core.load,core.restore,core.run_method,core.metadata
    def meta(*a):
        m=previous[3](*a)
        for script in ['extend_bench.py','extend_dd.py','quotient_v19.py','axis_v22.py']:
            m['source'][script]=sha(script)
        return m
    try:
        core.load=lambda _: (tr,scene,start)
        core.restore=model
        core.run_method=lambda *a: run(*a,heads)
        core.metadata=meta
        core.bench(args)
    finally:
        core.load,core.restore,core.run_method,core.metadata=previous
        tr.model.config.proxy=None


if __name__=='__main__':
    torch.set_num_threads(1)
    out,d,rep=Path(sys.argv[1]),sys.argv[2],int(sys.argv[3])
    root=out/d/'final'
    tr,scene,start=load(d)
    for protocol in (['entry','window'] if rep%2==0 else ['window','entry']):
        if rep==-1:
            memory(root,d,tr,scene,start,protocol)
        else:
            for seed in ([1901,1902,1903] if rep==0 else [1901]):
                bench(root,d,tr,scene,start,protocol,rep,seed)

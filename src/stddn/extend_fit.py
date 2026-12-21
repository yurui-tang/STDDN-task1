"""Per-teacher V22 port. All banks are local to one teacher."""
import json, shutil, sys, time
from pathlib import Path
import torch
from benchmark_clock_v6 import load, sha
from boundary_v21 import collect, replace
from release_v22 import release
from learn_v18 import setup
from learn_v19 import train, pairs
from lift_v20 import export
from axis_v22 import fit


def check(path):
    assert path.exists() and sha(path)==json.loads(path.with_suffix('.json').read_text())['weight'],path


def measure(root, name, fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    result=fn()
    torch.cuda.synchronize()
    row=dict(stage=name,seconds=time.perf_counter()-start,peak=torch.cuda.max_memory_allocated())
    with (root/'cost.jsonl').open('a') as f: print(json.dumps(row),file=f)
    print('COST',root.name,row,flush=True)
    return result


def run(out, original, d, seeds):
    root=out/d
    for p in ('late','final/weights','weights','collect'):
        (root/p).mkdir(parents=True,exist_ok=True)
    for ext in ('pt','json'):
        src=original/'collect'/f'{d}.{ext}'
        if not (root/'collect'/src.name).exists(): shutil.copy2(src,root/'collect')
    tr,_,_=load(d)
    net=tr.model.pre_model.eval().requires_grad_(False)
    data=setup(d,root,net)
    if d=='eth':
        for seed in seeds:
            for key in ('phase','pool','birth'):
                p=original/('final' if key=='phase' else 'late')/'weights'/f'{d}_{key}_{seed}.pt'
                check(p)
                for file in (p,p.with_suffix('.json')): shutil.copy2(file,root/'final/weights')
        return
    entry=measure(root,'bank_pool_birth',lambda:collect(root,tr,d))
    measure(root,'bank_phase',lambda:release(root,tr,d))
    for seed in seeds:
        file=root/'final/weights'/f'{d}_phase_{seed}.pt'
        if not file.with_suffix('.json').exists():
            measure(root,f'phase_{seed}',lambda: fit(root,seed,['phase'],d))
        check(file)
        for kind in ('pool','birth'):
            dest=root/'final/weights'/f'{d}_{kind}_{seed}.pt'
            if dest.with_suffix('.json').exists():
                check(dest); continue
            def control():
                work=root/kind
                for p in ('collect','weights'): (work/p).mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/'collect'/f'{d}.json',work/'collect')
                banks,info=replace(net,pairs(data,net,seed),entry,seed,kind)
                wide=work/'weights'/f'{d}_wide_{seed}.pt'
                if not wide.exists(): train(work,d,seed,'wide',net,banks)
                check(wide)
                src=work/'weights'/f'{d}_lift_{seed}.pt'
                if not src.exists(): export(net,work,d,seed)
                check(src); shutil.copy2(src,dest)
                info.update(json.loads(wide.with_suffix('.json').read_text()))
                info.update(kind=kind,weight=sha(dest),bank=sha(root/'late/transitions.pt'),method=kind)
                dest.with_suffix('.json').write_text(json.dumps(info,indent=2))
            measure(root,f'{kind}_{seed}',control)
            check(dest)


if __name__=='__main__':
    torch.set_num_threads(2)
    run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],list(map(int,sys.argv[4:])))

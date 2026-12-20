"""Measure original and accelerated STDDN in the same process. No training or tuning."""
import argparse, json, platform, time
from pathlib import Path
import numpy as np
import torch, triton
from benchmark_clock_v6 import load, setup, run, metadata, sha
from benchmark_depth_v5 import fresh_batch, RISK
from benchmark_topology import execute
from benchmark_state_v7 import digest, score, verify_injected
from benchmark_v8 import near_metrics
from models.st_model import _observation_flags, _new_pedestrian_flags
from chart_v12 import compile_tables
from poly_v14 import compile_poly, CENTER
from exact_history_v12 import ExactHistory
from repair_v15 import pack
from obstacle_v15 import Both, pack_obs
from transport_v8 import restore
from utils.utils import post_process

# 'full' is deliberately the original baseline, not an alias of 'live'.
ORDER = ['full','paper','risk','early','live','fixed','old','spatial','both_8','both_12']
CLASSIC = {'full':'baseline','paper':'paper','risk':'reference','early':'full','fixed':'fixed','old':'old'}

@torch.inference_mode()
def campaign(a):
    dest = Path(a.output) / f'{a.dataset}_{a.rep}.json'
    assert not dest.exists() and not dest.with_suffix('.npz').exists()
    tr, scene, start = load(a.dataset)
    tr.injection = a.injection
    cfg = setup(tr, a.dataset, 'fixed', a.injection)
    data = fresh_batch(tr, scene)
    inj = _observation_flags(data,cfg,_new_pedestrian_flags(data))[0].bool().clone()
    inj[:start+1] = False
    nsteps = len(scene.position)-start
    meta = metadata(tr,scene,start,a)
    meta.update(digest=digest(scene), steps=nsteps, injected=int(inj.sum()), dt=scene.time_unit,
                python=platform.python_version(), triton=triton.__version__,risk=RISK['datasets'][a.dataset],
                tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                cudnn=torch.backends.cudnn.version(), device=list(torch.cuda.get_device_capability()),
                obstacles=data.obstacles.shape[1], threads=torch.get_num_threads())
    for f in ['benchmark_state_v7.py','benchmark_topology.py','benchmark_v8.py','topology_v9.py','exact_history_v12.py',
              'obstacle_v15.cu','obstacle_v15.py','obs_select_v15.py','repair_v15.cu','repair_v15.py',
              'chart_v12.py','chart_kernel.py','controls_v14.py','poly_v14.py','transport_v8.py','utils/utils.py']:
        meta['source'][f] = sha(f)
    meta['source']['unified_v17.py']=sha(__file__)
    net = tr.model.pre_model
    weight = f'records/{a.dataset}_830.pt'
    meta['student'] = sha(weight)
    torch.cuda.synchronize(); then=time.perf_counter()
    proxy = restore(weight)
    cfg.charts = compile_tables(net,cfg)
    cfg.poly = (compile_poly(net.egnn,cfg.topk_ped),torch.tensor(CENTER,device='cuda'),'fused')
    cfg.bundle = pack(net.egnn)
    cfg.obs_bundle = pack_obs(net.egnn_obs) if getattr(net,'has_obstacles',False) else None
    torch.cuda.synchronize(); meta['preparation_s'] = time.perf_counter()-then
    refs, paths, samples = {}, {}, []
    names = a.methods
    assert 'full' in names and len(names)==len(set(names))
    for r in range(-1, a.rounds):
        shift = (2*a.rep+r+1)%len(names)
        for idx,k in enumerate(names[shift:]+names[:shift]):
            assert digest(scene)==meta['digest']
            if k in CLASSIC:
                setup(tr,a.dataset,CLASSIC[k],a.injection)
                out,st,elapsed,arrays=run(tr,scene,start)
            elif k=='live':
                out,st,elapsed,arrays=execute(tr,scene,start,'live',12)
            else:
                cfg.spatial_cls=Both
                cfg.direct_lstm=k=='spatial'
                cfg.proxy=ExactHistory(net) if cfg.direct_lstm else proxy
                p=12 if k=='spatial' else int(k.split('_')[1])
                try:
                    out,st,elapsed,arrays=execute(tr,scene,start,f'retain_{p}',p)
                finally:
                    if k=='spatial': cfg.proxy.close()
                assert st['edge_calls']==0
            print('V17',a.dataset,a.rep,r,idx,k,round(elapsed,6),st['model_calls'],flush=True)
            verify_injected(scene,arrays,inj)
            assert digest(scene)==meta['digest']
            path=st.get('history_frames',st.get('refresh_frames',[]))
            calls=int(st['model_calls'])
            if k in ['full','live']: assert calls==nsteps
            # The intermediate stage checks on every tick, but does not encode empty frames.
            if k=='early': assert 0 < calls <= nsteps
            if k.startswith('both_'): assert path==[i for i in range(start,start+nsteps) if i==start or i%p==0]
            if k in refs:
                assert path==paths[k]
                for orig,cur in zip(refs[k],(out.position,out.mask_p)):
                    torch.testing.assert_close(orig,cur,rtol=0,atol=0,equal_nan=True)
            else:
                refs[k]=(out.position.clone(),out.mask_p.clone()); paths[k]=path
            samples.append(dict(method=k,round=r,order=idx,seconds=elapsed,encoder_calls=calls,
                                spatial_steps=nsteps if k.startswith('both_') or k=='spatial' else calls,
                                lstm_steps=len(path) if k.startswith('both_') else nsteps if k=='spatial' else calls))
    vals=score(scene,start,refs); near_metrics(scene,start,refs,vals)
    valid=scene.mask_p_pred.bool().clone(); valid[:start+1]=False
    trace={'valid':valid.cpu().numpy(),'label':scene.labels[...,:2].cpu().numpy(),'injection':inj.cpu().numpy()}
    for k,(pos,mask) in refs.items():
        diff=(pos-refs['full'][0]).norm(dim=-1)
        pts=diff[valid & diff.isfinite()]
        vals[k]['tail_mm']=(torch.quantile(pts,pts.new_tensor([.5,.95,.99,1.]))*1000).tolist()
        vals[k]['mask_diff']=int((valid & (mask.bool()!=refs['full'][1].bool())).sum())
        trace[k]=pos.cpu().numpy(); trace[k+'_mask']=mask.bool().cpu().numpy()
        trace[k+'_filled']=post_process(scene,pos.clone(),mask,valid.long()).cpu().numpy()
    meta['peak_allocated_bytes']=torch.cuda.max_memory_allocated()
    print('RESULT',dest.name,{k:round(v['drift']*1000,6) for k,v in vals.items()},flush=True)
    if a.rep==0: np.savez_compressed(dest.with_suffix('.npz'),**trace)
    with dest.open('x') as f: json.dump(dict(meta=meta,paths=paths,metrics=vals,samples=samples),f,allow_nan=False)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('dataset',choices=list(RISK['datasets']));p.add_argument('output')
    p.add_argument('--injection',choices=['entry','window'],default='window'); p.add_argument('--rep',type=int,default=0)
    p.add_argument('--rounds',type=int,default=1);p.add_argument('--methods',nargs='+',choices=ORDER,default=ORDER)
    args=p.parse_args();torch.set_num_threads(1);campaign(args)

"""Compute teacher rollouts on the three configured TRAIN sequences only."""
import json, time, sys
from pathlib import Path
import torch, yaml
from benchmark_clock_v6 import load,sha
from benchmark_topology import execute
from factors_v18 import Collector, prepare, from_file


@torch.inference_mode()
def collect(d,root):
    torch.set_num_threads(3)
    tr,_,_=load(d)
    cfg,net=prepare(tr)
    tr.injection='window'
    cfg.spatial_cls=Collector
    cfg.proxy=None
    sources=yaml.safe_load(Path(cfg.data_config).read_text())
    assert set(sources['train']).isdisjoint(sources['valid'])
    records=[]; files={}; info=[]
    t0=time.perf_counter()
    for path in sources['train']:
        files[path]=sha(path)
        scene,start=from_file(tr,path)
        n=scene.position.size(1); length=len(scene.position)-start
        cfg.v18_log=torch.full((length,n,52+cfg.context_dim),float('nan'),device='cuda')
        res,_,_,_=execute(tr,scene,start,'retain_8',8)
        row=cfg.v18_log
        torch.testing.assert_close(row[:,:,:2],res.position[start:],equal_nan=True,rtol=0,atol=0)
        # All eligible windows contain 8 consecutive valid timesteps of one identity.
        active=row[:,:,:2].isfinite().all(-1)
        keep=active & scene.mask_p_pred[start:].bool() & row.isfinite().all(-1)
        ind=keep.T.nonzero(); count=torch.arange(len(ind),device='cuda')
        change=torch.ones(len(ind),dtype=torch.bool,device='cuda')
        change[1:]=(ind[1:,0]!=ind[:-1,0])|(ind[1:,1]!=ind[:-1,1]+1)
        lag=count-torch.where(change,count,0).cummax(0).values
        valid=row.transpose(0,1)[keep.T][:,2:].clone()
        print('COLLECT',path,valid.shape, int((lag>=7).sum()),flush=True)
        records.append((valid.cpu(),lag.cpu()))
        info.append([length,n,len(valid),int((lag>=7).sum())]); del res,row,scene
        cfg.v18_log=None
    dest=root/(d+'.pt');assert not dest.exists()
    torch.save(records,dest)
    note=dict(dataset=d,files=files,info=info,seconds=time.perf_counter()-t0,source=sha('collect_v18.py'),factors=sha('factors_v18.py'),teacher=sha(f'experiments/{cfg.exp_name}/train/best_model.pth'),sha=sha(dest))
    dest.with_suffix('.json').write_text(json.dumps(note,indent=2))
    print('DONE',note,flush=True)

if __name__=='__main__': collect(sys.argv[1],Path(sys.argv[2]))

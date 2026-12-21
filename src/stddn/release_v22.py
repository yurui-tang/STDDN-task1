"""Train-only support of non-erased actions around observation release."""
import torch,json
from boundary_v21 import prepare,Collector,sha,execute,from_file
from benchmark_depth_v5 import fresh_batch
from models.st_model import _observation_flags,_new_pedestrian_flags


@torch.no_grad()
def release(root,tr,dataset='eth'):
    dest=root/'final/release.pt'
    if dest.exists():
        assert json.loads(dest.with_suffix('.json').read_text())['sha']==sha(dest)
        return torch.load(dest,weights_only=True,map_location='cuda')
    src=json.loads((root/f'collect/{dataset}.json').read_text())
    cfg,net=prepare(tr);cfg.spatial_cls=Collector;cfg.proxy=None
    logs=[]; records=[]
    for policy in ('entry','window'):
        tr.injection=policy
        for file,signature in src['files'].items():
            assert sha(file)==signature
            scene,start=from_file(tr,file);length=len(scene.position)-start
            cfg.v18_log=torch.full((length,scene.position.shape[1],52+cfg.context_dim),float('nan'),device='cuda')
            res,_,_,_=execute(tr,scene,start,'retain_8',8)
            row=cfg.v18_log
            torch.testing.assert_close(row[:,:,:2],res.position[start:],equal_nan=True,rtol=0,atol=0)
            b=fresh_batch(tr,scene)
            assert cfg.observation_mode==policy
            reset=_observation_flags(b,cfg,_new_pedestrian_flags(b))[0,start:].bool().clone();reset[0]=False
            seen=row[:,:,:2].isfinite().all(-1)
            steps=torch.arange(length,device='cuda')[:,None]
            last=torch.where(reset,steps,-100).cummax(0).values
            t,i=seen.nonzero(as_tuple=True)
            # This action can enter the recurrence only if the next state is not injected.
            ok=(t+1<length)&~reset[(t+1).clamp_max(length-1),i]
            t,i=t[ok],i[ok]
            lag=torch.arange(1,8,device='cuda')
            r=t[:,None]-lag
            ix,j=((r>=7)&(last[t,i,None]>=r-7)).nonzero(as_tuple=True)
            r,t,i=r[ix,j],t[ix],i[ix]
            tid=torch.stack([r,t],1)
            h=row[tid,i[:,None],2:50].reshape(-1,2,8,3,2)
            valid=seen[tid[:,:,None]+torch.arange(-7,1,device='cuda'),i[:,None,None]]
            aligned=(r+start)%8==0
            assert h.isfinite().all() and valid[:,1,-1].all() and not reset[t+1,i].any()
            assert ((t-r>=1)&(t-r<=7)&(last[t,i]>=r-7)).all()
            extra=torch.stack([aligned.long(),torch.full_like(t,int(policy=='window')),t-r,t-last[t,i]],1)
            records.append((h,valid,extra))
            logs.append(dict(policy=policy,n=len(h),aligned=int(aligned.sum()),short=int((~valid[:,1].all(1)).sum()),start=start))
            cfg.v18_log=None
    out=tuple(torch.cat(t) for t in zip(*records))
    torch.save(tuple(t.cpu() for t in out),dest)
    dest.with_suffix('.json').write_text(json.dumps(dict(files=src['files'],teacher=src['teacher'],stats=logs,sha=sha(dest),script=sha('release_v22.py')),indent=2))
    print('RELEASE',logs,flush=True)
    return out

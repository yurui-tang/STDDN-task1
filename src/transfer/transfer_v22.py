"""Closed-loop SPDiff transfer, distinct pilot denoisers, no STDDN weight sharing."""
from pathlib import Path
import json,sys,time,contextlib
import numpy as np
import torch,yaml
from easydict import EasyDict
from models.autoencoder import AutoEncoder
from probe_spdiff import get_data,sha
from rollout_spdiff import snapshot
from spdiff_cache import FactoredSampler
from single_frame import heading
from transport_v8 import codes,restore
from utils.utils import post_process
from quotient_v19 import compile_heads,use_heads,block,project
from v22_export import pairs,replace,coordinates


def read(cfg,path):
    d=get_data(cfg,path)
    d.time_unit=d.meta_data['time_unit']
    return d


@torch.no_grad()
def collect(model,cfg,src,seed):
    torch.manual_seed(seed)
    d=read(cfg,src); net=model.diffusion.net
    start=cfg.skip_frames; steps=d.num_frames-start
    hist=[]; gates=[]; active=[]
    sampler=FactoredSampler(model.diffusion)
    def wrapper(context,**kw):
        active.append(context[0][0,:,:2].isfinite().all(-1))
        hist.append(context[4][0].clone())
        return sampler(context,**kw)
    def record(_,inp,out): gates.append((out[0]>0).clone())
    model.diffusion.sample=wrapper
    hook=net.concat_ped1.register_forward_hook(record)
    try: pred,_,_=model.generate_multistep_geo(snapshot(d,d.num_frames),t_start=start,load_model=False)
    finally:
        hook.remove(); model.diffusion.sample=sampler
    assert len(hist)==steps and len(gates)==steps*cfg.diffusion_steps
    x=torch.stack(hist); seen=torch.stack(active)
    assert x.isfinite().all() and torch.equal(seen,torch.isfinite(pred.position[start:]).all(-1))
    reset=((d.mask_p-d.mask_p_pred)[start:]==1).clone();reset[0]=False
    keep=seen & d.mask_p_pred[start:].bool()
    z=torch.stack(gates).reshape(steps,cfg.diffusion_steps,seen.size(1),-1).transpose(1,2)[keep]
    z=z.flatten(0,1)
    ind=keep.T.nonzero()
    cnt=torch.arange(len(ind),device=x.device)
    change=torch.ones_like(cnt,dtype=torch.bool)
    change[1:]=(ind[1:,0]!=ind[:-1,0])|(ind[1:,1]!=ind[:-1,1]+1)
    lag=cnt-torch.where(change,cnt,0).cummax(0).values
    regular=x.transpose(0,1)[keep.T].flatten(1)
    t,i=seen.nonzero(as_tuple=True)
    def bank(r,t,i):
        idx=torch.stack([r,t],1)
        h=x[idx,i[:,None]].reshape(-1,2,8,3,2)
        valid=seen[idx[:,:,None]+torch.arange(-7,1,device=x.device),i[:,None,None]]
        assert valid[:,1,-1].all() and h.isfinite().all()
        return h,valid
    r=t-t%8; use=(r>=7)&(r<t)
    uniform=bank(r[use],t[use],i[use])
    last=torch.where(reset,torch.arange(steps,device=x.device)[:,None],-100).cummax(0).values
    ok=(t+1<steps)&~reset[(t+1).clamp_max(steps-1),i]
    t,i=t[ok],i[ok]
    r=t[:,None]-torch.arange(1,8,device=x.device)
    a,b=((r>=7)&(last[t,i,None]>=r-7)).nonzero(as_tuple=True)
    assert not reset[t[a]+1,i[a]].any()
    phase=bank(r[a,b],t[a],i[a])
    print('BANK',src,regular.shape,z.shape,len(uniform[0]),len(phase[0]),flush=True)
    return tuple(v.cpu() for v in (regular,lag,z,*uniform,*phase))


def fit(net,d,root,seed,mode,data,banks,extra):
    dest=root/f'{d}_{mode}_{seed}.pt'
    if dest.with_suffix('.json').exists():
        assert sha(dest)==json.loads(dest.with_suffix('.json').read_text())['weight'];return
    torch.cuda.synchronize(); start=time.perf_counter()
    _,_,z,wh,wo,_=data
    selected,info=replace(net,banks,extra,seed,'pool')
    x,h=(torch.cat(t) for t in zip(*selected))
    assert len(x)==262144
    base=d+'_t.pt'; m=restore(base)
    xm,xs=x.mean((0,1)),x.std((0,1)).clamp_min(.15)
    ym,ys=h.mean((0,1)),h.std((0,1)).clamp_min(.005)
    rot,metric,spectrum,gate=coordinates(z,wh,wo,ys,'phase' if mode=='phase' else 'phaseiso')
    m[0].bias.add_(m[0].weight@xm); m[0].weight.mul_(xs)
    m[-1].weight.copy_(rot.T@(m[-1].weight/ys[:,None]))
    m[-1].bias.copy_(rot.T@((m[-1].bias-ym)/ys))
    x=(x-xm)/xs; h=((h-ym)/ys)@rot
    opt=torch.optim.AdamW(m.requires_grad_(True).parameters(),lr=.001,weight_decay=.0001)
    torch.manual_seed(seed+37); logs=[]
    for j in range(6000):
        if j in (4200,5400): opt.param_groups[0]['lr']*=.25
        ix=torch.randint(len(x),(512,),device=x.device)
        e=m(x[ix])-h[ix]; diff=e[:,1]-e[:,0]
        loss=.9*((diff@metric)*diff).mean()+.1*diff.square().mean()+.03*e.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
        if j%1000==0 or j==5999: logs.append([j,float(loss.detach())])
    m.requires_grad_(False)
    # Fuse the two affine transformations out of place, in double precision.
    # A constant final bias cancels between anchors. Keep both FP32 checks.
    from copy import deepcopy
    raw=x[:512]*xs+xm
    expected=((m(x[:512])@rot.T)*ys)@wh.T
    frozen=deepcopy(m).cpu().double()
    cv=lambda t:t.detach().cpu().double()
    first,last=frozen[0],frozen[-1]
    first.weight.div_(cv(xs));first.bias.sub_(first.weight@cv(xm))
    last.weight.copy_((cv(rot)@last.weight)*cv(ys)[:,None]);last.bias.zero_()
    frozen[-1]=project(cv(wh),last)
    independent=((deepcopy(m).cpu().double()(cv(x[:512]))@cv(rot).T)*cv(ys))@cv(wh).T
    double_check=frozen(cv(raw)).diff(dim=1)-independent.diff(dim=1)
    m=frozen.float().cuda().eval()
    actual=m(raw)
    delta=(actual.diff(dim=1)-expected.diff(dim=1)).abs().max().item()
    print('FOLD_CHECK',d,mode,seed,'fp64',double_check.abs().max().item(),'fp32',delta,flush=True)
    torch.testing.assert_close(actual[:,1]-actual[:,0],expected[:,1]-expected[:,0],rtol=.0003,atol=.00003)
    torch.testing.assert_close(actual.diff(dim=1).double().cpu(),independent.diff(dim=1),rtol=.0003,atol=.00003)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    torch.save(m.state_dict(),dest)
    meta=dict(method=mode,seed=seed,seconds=elapsed,steps=6000,pairs=len(x),history=logs,
        fold_max_abs=delta,source=sha('transfer_v22.py'),base=sha(base),weight=sha(dest),spectrum=spectrum,gates=gate,**info)
    dest.with_suffix('.json').write_text(json.dumps(meta,allow_nan=False))
    print('FIT',d,mode,seed,elapsed,logs[-1],flush=True)


def clean_bank(bank,steps,cutoff=1000.):
    # Training only. Remove the whole history/pair and split affected runs;
    # never connect the last clean point before a failed history to the next.
    x,lag,z,uh,um,ph,pm=bank
    assert len(x)*steps==len(z) and len(x)==len(lag) and lag[0]==0
    def keep(a):return (a.abs()<=cutoff).flatten(1).all(1)
    good,u,p=map(keep,(x,uh,ph))
    idx=torch.arange(len(x))
    bad=torch.where(~good,idx,-1).cummax(0).values
    safe_lag=torch.minimum(lag,(idx-bad-1).clamp_min(0))
    assert (safe_lag<=lag).all() and (safe_lag[good]>=0).all()
    seq=idx[good];new=safe_lag[good]; links=new>0
    assert ((seq[links]-seq[links.nonzero().flatten()-1])==1).all()
    dropped=[int((~v).sum()) for v in (good,u,p)]
    clean=(x[good],new,z.reshape(len(x),steps,-1)[good].flatten(0,1),uh[u],um[u],ph[p],pm[p])
    audit=dict(raw=[len(x),len(uh),len(ph)],removed=dropped,maximum=[float(v.abs().max()) for v in (x,uh,ph)],
               cutoff=cutoff,removed_gates=steps*dropped[0],new_starts=int(((new==0)&(lag[good]>0)).sum()))
    return clean,audit


def train(model,cfg,d,root,split):
    files=split['train']; assert not set(files).intersection(split['valid'])
    net=model.diffusion.net
    start=time.perf_counter(); sources=[]; screening=[]
    for i,file in enumerate(files):
        path=root/f'{d}_bank{i}.pt'
        if not path.exists():
            temp=collect(model,cfg,file,7300+i); torch.save(temp,path); del temp
        clean,audit=clean_bank(torch.load(path,weights_only=True,map_location='cpu'),cfg.diffusion_steps)
        audit.update(file=file,bank=sha(str(path)))
        sources.append(clean);screening.append(audit)
        print('TRAIN_SCREEN',d,i,audit,flush=True)
    (root/f'{d}_screen.json').write_text(json.dumps(screening,indent=2,allow_nan=False))
    x,lag,z,uh,um,ph,pm=(torch.cat(v).cuda() for v in zip(*sources))
    off,wh=block(net)
    assert off==(0 if d=='gc' else cfg.egnn_hid_dim)
    h=torch.cat([codes(net,v.reshape(-1,8,6)) for v in x.split(4096)])
    data=x,h,z,wh,net.decode_ped1.weight,lag
    assert len(ph)>0 and len(uh)>0 and h.isfinite().all()
    meta=dict(teacher=sha(d+'_multi300.pt'),files={p:sha(p) for p in files},counts=[len(x),len(z),len(uh),len(ph)],seconds=time.perf_counter()-start)
    note=root/(d+'_bank.json')
    if not note.exists(): note.write_text(json.dumps(meta))
    for seed in (1901,1902,1903):
        banks=pairs(data,net,seed)
        for mode,extra in [('phase',(ph,pm)),('pool',(uh,um))]: fit(net,d,root,seed,mode,data,banks,extra)


@torch.no_grad()
def evaluate(model,cfg,d,root,split,seed):
    dest=root/f'{d}_test_{seed}.json'
    if dest.exists():return
    net=model.diffusion.net; start=cfg.skip_frames
    val,=split['valid']; data=read(cfg,val); stop=data.num_frames
    heads=compile_heads(net)
    proxies={k:restore(root/f'{d}_{k}_{seed}.pt') for k in ['pool','phase']}
    methods=['live','pool','phase']; r=seed-1901; order=methods[r:]+methods[:r]
    mask=data.mask_p_pred.bool().clone(); mask[:start+1]=False
    assert mask.any()
    record=dict(dataset=d,weight=sha(d+'_multi300.pt'),source=val,val=sha(val),seed=seed,order=order,
       steps=cfg.diffusion_steps,shape=list(data.position.shape),start=start,stop=stop,
       gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
       sources={f:sha(f) for f in ['models/autoencoder.py','models/diffusion.py','spdiff_cache.py','v22_export.py','transfer_v22.py','quotient_v19.py','transport_v8.py']},runs={})
    arrays={}; rng=[]
    for warm in [True,False]:
        for name in order:
            batch=snapshot(data,start+16 if warm else stop)
            sampler=FactoredSampler(model.diffusion); model.diffusion.sample=sampler
            if name!='live':
                sampler.history_period=8; sampler.proxy=proxies[name]
            with (contextlib.nullcontext() if name=='live' else use_heads(net,heads)):
                torch.manual_seed(seed+2000); torch.cuda.synchronize()
                t=time.perf_counter()
                pred,_,_=model.generate_multistep_geo(batch,t_start=start,load_model=False)
                torch.cuda.synchronize(); elapsed=time.perf_counter()-t
            if warm: continue
            if name!='live': assert sampler.history_step==stop-start
            rng.append((torch.get_rng_state(),torch.cuda.get_rng_state()))
            v=pred.mask_p.bool(); p=pred.position
            assert torch.isfinite(p[v]).all()
            filled=post_process(data,p.clone(),v,mask)
            assert torch.isfinite(filled[mask]).all()
            arrays[name]=filled[mask].cpu().numpy();arrays[name+'_mask']=v[mask].cpu().numpy()
            record['runs'][name]=dict(seconds=elapsed,n=int(mask.sum()),mae=float((filled-data.position).norm(dim=-1)[mask].mean()),
                calls=(stop-start if name=='live' else (stop-start+7)//8))
    assert all(torch.equal(v,w) for pair in rng[1:] for v,w in zip(pair,rng[0]))
    for name in methods:
        err=np.linalg.norm(arrays[name]-arrays['live'],axis=-1)*1000
        common=arrays[name+'_mask'] & arrays['live_mask']
        record['runs'][name].update(mm=float(err.mean()),p99=float(np.quantile(err,.99)),max_mm=float(err.max()),
            common_mm=float(err[common].mean()),coverage=float(common.mean()),mask_diff=int((arrays[name+'_mask']!=arrays['live_mask']).sum()),
            speed=record['runs']['live']['seconds']/record['runs'][name]['seconds'])
    np.savez_compressed(dest.with_suffix('.npz'),**arrays)
    dest.write_text(json.dumps(record,indent=2,allow_nan=False))
    print('RESULT',d,seed,record['runs'],flush=True)


if __name__=='__main__':
    d,root,job=sys.argv[1],Path(sys.argv[2]),sys.argv[3]
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    cfg=EasyDict(yaml.safe_load(Path(f'configs/{d}.yaml').read_text()));cfg.device='cuda'
    split=yaml.safe_load(Path(cfg.data_config).read_text())
    model=AutoEncoder(cfg).cuda().eval().requires_grad_(False)
    model.load_state_dict(torch.load(d+'_multi300.pt',map_location='cuda',weights_only=True)['state'])
    model.get_heading_direction=heading
    if job=='fit':train(model,cfg,d,root,split)
    else: evaluate(model,cfg,d,root,split,int(job))

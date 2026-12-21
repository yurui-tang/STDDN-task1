"""Offline gate-marginalized history differences. No context query at inference time."""
from pathlib import Path
import json, sys, time
import torch
from benchmark_clock_v6 import load, sha
from transport_v8 import restore
from learn_v18 import setup
from learn_v19 import pairs
from boundary_v21 import collect, replace
from quotient_v19 import project


def coordinates(z, wh, wo, ys, mode):
    # E[J^T J], NOT E[J]^T E[J]. Work in the very same units as V21.
    gates = (z > 0).double()
    m = gates.T @ gates / len(gates)
    b = wo.double()
    w = wh.double() * ys.double()
    if mode == 'meanbridge':
        m=gates.mean(0)[:,None]*gates.mean(0)[None,:]
    if mode == 'open':
        m = torch.ones_like(m)
    gram = w.T @ (m * (b.T @ b)) @ w
    gram = (gram + gram.T) * .5
    val, u = torch.linalg.eigh(gram)
    assert val.min() > -1e-10 and val.max() > 0
    # Fix eigenvector sign for reconstructing this particular training trace.
    u *= torch.sign(u[u.abs().argmax(0), torch.arange(len(u),device=u.device)])
    val = val.clamp_min(0)
    sal = val / val.mean()
    rot = u if mode in ('axis', 'rotate', 'open', 'soft','axisbirth','axisbridge','release','phase','meanbridge','phaseentry','phasewindow') else torch.eye(len(val),device=z.device,dtype=torch.double)
    metric = (rot.T @ gram @ rot) / val.mean()
    if mode == 'diag':
        metric = torch.diag(gram.diag()/val.mean())
    if mode in ('rotate','bridge','phaseiso'):
        metric = torch.eye(len(val),device=z.device,dtype=torch.double)
    if mode == 'soft':
        metric = torch.diag(sal.sqrt()/sal.sqrt().mean())
    return rot.float(), metric.float(), val.flip(0).tolist(), gates.mean(0).tolist()


def fit(root, seed, kinds, dataset='eth'):
    tr, _, _ = load(dataset)
    net = tr.model.pre_model.eval().requires_grad_(False)
    data = setup(dataset,root,net)
    _,_,z,wh,wo,_=data
    entry = collect(root,tr,dataset)
    banks = pairs(data,net,seed)
    dest=root/'final/weights'; dest.mkdir(exist_ok=True,parents=True)
    for mode in kinds:
        path=dest/f'{dataset}_{mode}_{seed}.pt'
        if path.with_suffix('.json').exists(): continue
        alt=entry
        key='pool'
        if mode=='axisbirth': key='birth'
        if mode in ('axisbridge','bridge','grambridge','meanbridge'):
            mask=~entry[1][:,0].all(1)
            alt=tuple(t[mask] for t in entry)
        source=root/'late/transitions.pt'
        if mode.startswith('phase') or mode=='release':
            from release_v22 import release
            h,m,flags=release(root,tr,dataset)
            source=root/'final/release.pt'
            use={'release':flags[:,0]==1,'phaseentry':flags[:,1]==0,'phasewindow':flags[:,1]==1}.get(mode,flags[:,0]>=0)
            alt=(h[use],m[use])
        t0=time.perf_counter()
        selected,info=replace(net,banks,alt,seed,key)
        x,h=(torch.cat(t) for t in zip(*selected))
        src=f'records/{dataset}_830.pt'
        model=restore(src)
        xm,xs=x.mean((0,1)),x.std((0,1)).clamp_min(.15)
        ym,ys=h.mean((0,1)),h.std((0,1)).clamp_min(.005)
        rot,metric,spectrum,gate=coordinates(z,wh,wo,ys,mode)
        model[0].bias.add_(model[0].weight@xm); model[0].weight.mul_(xs)
        model[-1].weight.copy_(rot.T@(model[-1].weight/ys[:,None]))
        model[-1].bias.copy_(rot.T@((model[-1].bias-ym)/ys))
        x=(x-xm)/xs; h=((h-ym)/ys)@rot
        model.requires_grad_(True)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        torch.manual_seed(seed+37); logs=[]
        for j in range(6000):
            if j in (4200,5400): opt.param_groups[0]['lr']*=.25
            ix=torch.randint(len(x),(512,),device=x.device)
            e=model(x[ix])-h[ix]; d=e[:,1]-e[:,0]
            response=((d@metric)*d).mean()
            loss=.9*response+.1*d.square().mean()+.03*e.square().mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step()
            if j%1000==0 or j==5999: logs.append([j,float(loss.detach()),float(response.detach())])
        model.requires_grad_(False)
        model[0].weight.div_(xs); model[0].bias.sub_(model[0].weight@xm)
        model[-1].weight.copy_((rot@model[-1].weight)*ys[:,None]); model[-1].bias.zero_()
        model[-1]=project(wh,model[-1]); assert all(p.isfinite().all() for p in model.parameters())
        torch.save(model.state_dict(),path)
        note=dict(kind=mode,seed=seed,weight=sha(path),initial=sha(src),source=sha('axis_v22.py'),bank=sha(source),train=sha(root/f'collect/{dataset}.json'),steps=6000,pairs=len(x),spectrum=spectrum,gates=gate,history=logs,seconds=time.perf_counter()-t0,params=sum(p.numel() for p in model.parameters()),**info)
        path.with_suffix('.json').write_text(json.dumps(note,indent=2,allow_nan=False))
        print('FIT',mode,seed,logs[-1],note['seconds'],sum(spectrum[:2])/sum(spectrum),flush=True)

if __name__=='__main__':
    torch.set_num_threads(2)
    fit(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3:])

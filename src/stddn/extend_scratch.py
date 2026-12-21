"""Post-result, no-warm-start fairness control at K=8."""
from pathlib import Path
import json,sys,time,argparse
import torch
from axis_v22 import coordinates
from learn_v18 import setup
from learn_v19 import pairs
from boundary_v21 import replace
from benchmark_clock_v6 import load,sha
from transport_v8 import estimator
from quotient_v19 import compile_heads,use_heads,project
from extend_fit import check
import extend_bench as eb
import bench_v18 as core


def train(d,seed,net,data,entry,path):
    if path.with_suffix('.json').exists():check(path);return
    torch.cuda.synchronize();t=time.perf_counter()
    _,_,z,wh,wo,_=data
    selected,info=replace(net,pairs(data,net,seed),entry,seed,'pool')
    x,h=(torch.cat(a) for a in zip(*selected));assert len(x)==262144
    xm,xs=x.mean((0,1)),x.std((0,1)).clamp_min(.15)
    ym,ys=h.mean((0,1)),h.std((0,1)).clamp_min(.005)
    rot,metric,_,_=coordinates(z,wh,wo,ys,'phase')
    x=(x-xm)/xs;h=((h-ym)/ys)@rot
    torch.manual_seed(seed+91); model=estimator(h.size(-1)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    torch.manual_seed(seed+37); logs=[]
    for j in range(6000):
        if j in (4200,5400):opt.param_groups[0]['lr']*=.25
        ix=torch.randint(len(x),(512,),device=x.device)
        e=model(x[ix])-h[ix];delta=e[:,1]-e[:,0]
        loss=.9*((delta@metric)*delta).mean()+.1*delta.square().mean()+.03*e.square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        if j%1000==0 or j==5999:logs.append([j,float(loss.detach())])
    model.requires_grad_(False)
    inp=x[:512]*xs+xm;before=((model(x[:512])@rot.T)*ys)@wh.T
    model[0].weight.div_(xs);model[0].bias.sub_(model[0].weight@xm)
    model[-1].weight.copy_((rot@model[-1].weight)*ys[:,None]);model[-1].bias.zero_()
    model[-1]=project(wh,model[-1]); after=model(inp)
    torch.testing.assert_close(after[:,1]-after[:,0],before[:,1]-before[:,0],rtol=.0003,atol=.00003)
    torch.save(model.state_dict(),path)
    note=dict(kind='scratch',dataset=d,seed=seed,initial='random',pairs=len(x),steps=6000,history=logs,
        seconds=time.perf_counter()-t,params=sum(p.numel() for p in model.parameters()),source=sha('extend_scratch.py'),weight=sha(path),**info)
    path.with_suffix('.json').write_text(json.dumps(note,indent=2,allow_nan=False));check(path)
    print('FITTED',d,seed,logs[-1],flush=True)


def main(root,d):
    tr,scene,start=load(d); net=tr.model.pre_model.eval().requires_grad_(False)
    data=setup(d,root,net)
    bank=(root.parents[2]/'v18' if d=='eth' else root)/'final/release.pt'
    assert sha(bank)==json.loads(bank.with_suffix('.json').read_text())['sha']
    h,m,_=torch.load(bank,map_location='cuda',weights_only=True)
    base=root/'final'
    for seed in [1901,1902,1903]:train(d,seed,net,data,(h,m),base/'weights'/f'{d}_scratch_{seed}.pt')
    heads=compile_heads(net); meta=core.metadata
    def record(*a):
        v=meta(*a); v['source']['extend_scratch.py']=sha('extend_scratch.py'); return v
    def run(tr,scene,start,key,models):
        if key=='scratch':
            with use_heads(tr.model.pre_model,heads):return eb.ORIGINAL(tr,scene,start,key,models)
        return eb.run(tr,scene,start,key,models,heads)
    core.run_method=run;core.load=lambda _: (tr,scene,start);core.restore=eb.model;core.metadata=record
    for p in ['entry','window']:
        for seed in [1901,1902,1903]:
            phase=f'cold_{p}_{seed}'; dst=base/phase/f'{d}_0.json'
            if not dst.exists():
                core.bench(argparse.Namespace(d=d,root=str(base),phase=phase,rep=0,seed=seed,protocol=p,
                    external=None,methods=['live','phase-delta-8','dd-delta-8','scratch'],rounds=0))
            ref=json.loads((base/f'paired_{p}_{seed}'/dst.name).read_text())
            test=json.loads(dst.read_text());assert ref['meta']['digest']==test['meta']['digest']
            for name in ['phase-delta-8','dd-delta-8']:
                assert abs(ref['metrics'][name]['drift']-test['metrics'][name]['drift'])<1e-8


if __name__=='__main__':
    torch.set_num_threads(2);main(Path(sys.argv[1])/sys.argv[2],sys.argv[2])

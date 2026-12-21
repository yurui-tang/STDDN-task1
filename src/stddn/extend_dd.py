"""Non-linear Delta Distillation branch adaptation, not a video checkpoint reproduction.
Habibian et al., ECCV 2022, sec 3.1 and supplemental algorithms 1-2.
"""
import json, sys, time
from pathlib import Path
import torch
from torch import nn
from benchmark_clock_v6 import load, sha
from learn_v18 import setup
from transport_v8 import codes
from extend_fit import measure, check
from boundary_v21 import replace
from quotient_v19 import project
from obstacle_v15 import Both
from factors_v18 import history_code


def student(w, hidden):
    return nn.Sequential(nn.Linear(96,hidden), nn.SiLU(), nn.Linear(hidden,hidden),
                         nn.SiLU(), nn.Linear(hidden,w)).cuda()


def restore_dd(path):
    state=torch.load(path,map_location='cuda',weights_only=True)
    m=student(len(state['4.bias']),len(state['0.bias']))
    m.load_state_dict(state)
    return m.eval().requires_grad_(False)


class Adjacent(Both):
    # Persistent buffers: do not rebind between CUDA graph captures.
    def __init__(self,net,cfg,p,obs,mode):
        super().__init__(net,cfg,p,obs,mode)
        self.previous=p.new_empty(1,p.size(1),48)

    def advance(self,history,p,v,a,refresh):
        y=[self.spatial(p,v,a,i) for i in range(len(self.tables))]
        x=history.flatten(-2)
        if refresh:
            self.base.copy_(history_code(self.net,history))
        else:
            self.base.add_(self.proxy(torch.cat((self.previous,x-self.previous),-1)))
        self.previous.copy_(x)
        return torch.cat(([self.base]+y if self.first else y+[self.base]),-1)


class Hold(Both):
    def advance(self,history,p,v,a,refresh):
        y=[self.spatial(p,v,a,i) for i in range(len(self.tables))]
        if refresh: self.base.copy_(history_code(self.net,history))
        return torch.cat(([self.base]+y if self.first else y+[self.base]),-1)


@torch.no_grad()
def adjacent(data,net,seed,release):
    x,h,_,_,_,lag=data
    torch.manual_seed(seed)
    n=131072
    eligible=(lag>=1).nonzero().flatten()
    t=eligible[torch.randint(len(eligible),(n,),device=x.device)]
    ix=torch.stack([t-1,t],1)
    a=x[ix].reshape(-1,2,8,3,2)
    theta=(torch.rand(n,device=x.device)*2-1)*torch.pi
    c,s=theta.cos(),theta.sin()
    rot=torch.stack([c,s,-s,c],1).view(n,2,2)
    b=a.clone(); b[:,:,:,0]-=a[:,0,-1,0][:,None,None]
    b=(b.view(n,-1,2)@rot).view_as(a)
    b[:,:,:,0]+=(torch.rand(n,1,1,2,device=x.device)*2-1)*10
    b.masked_fill_((a==0).all((-2,-1),keepdim=True),0)
    bh=torch.cat([codes(net,z) for z in b.reshape(-1,8,6).split(4096)]).view_as(h[ix])
    normal=((a.flatten(2),h[ix]),(b.flatten(2),bh))
    hist,valid,flags=release
    sel=flags[:,2]==1
    assert sel.any()
    banks,info=replace(net,normal,(hist[sel],valid[sel]),seed,'pool')
    x,y=(torch.cat(v) for v in zip(*banks))
    return torch.cat([x[:,0],x[:,1]-x[:,0]],-1),y[:,1]-y[:,0],info


def train(root,d,seed,net,data,release,dest):
    x,y,info=adjacent(data,net,seed,release)
    assert x.shape==(262144,96) and x.isfinite().all() and y.isfinite().all()
    wh=data[3]
    # Match deployed parameter budget, choose width without any validation data.
    q=wh.size(0); budget=96*(48+1)+96*(96+1)+97*q
    width=min(range(1,150),key=lambda w:abs(97*w+(w+1)*w+(w+1)*q-budget))
    torch.manual_seed(seed+91)
    m=student(y.size(1),width)
    xm,xs=x.mean(0),x.std(0).clamp_min(.01)
    ys=y.square().mean().sqrt().clamp_min(1e-6)
    x=(x-xm)/xs; y=y/ys
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    torch.manual_seed(seed+37); logs=[]
    for step in range(6000):
        if step in (4200,5400): opt.param_groups[0]['lr']*=.25
        ix=torch.randint(len(x),(512,),device=x.device)
        loss=(m(x[ix])-y[ix]).norm(dim=-1).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step()
        if step%1000==0 or step==5999: logs.append([step,float(loss.detach())])
    m.requires_grad_(False)
    expected=(m(x[:512])*ys)@wh.T
    m[0].weight.div_(xs); m[0].bias.sub_(m[0].weight@xm)
    m[-1].weight.mul_(ys); m[-1].bias.mul_(ys)
    m[-1]=project(wh,m[-1])
    torch.testing.assert_close(m(x[:512]*xs+xm),expected,rtol=2e-4,atol=2e-5)
    torch.save(m.state_dict(),dest)
    note=dict(dataset=d,seed=seed,kind='dd',weight=sha(dest),budget=budget,width=width,
        params=sum(p.numel() for p in m.parameters()),script=sha('extend_dd.py'),
        steps=6000,pairs=len(x),train=sha(root/'collect'/f'{d}.json'),history=logs,**info)
    dest.with_suffix('.json').write_text(json.dumps(note,allow_nan=False,indent=2))


if __name__=='__main__':
    torch.set_num_threads(2)
    out,orig,d=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    root=out/d
    tr,_,_=load(d)
    net=tr.model.pre_model.eval().requires_grad_(False)
    data=setup(d,root,net)
    bank=(orig if d=='eth' else root)/'final/release.pt'
    assert sha(bank)==json.loads(bank.with_suffix('.json').read_text())['sha']
    rel=torch.load(bank,weights_only=True,map_location='cuda')
    for seed in map(int,sys.argv[4:]):
        dest=root/'final/weights'/f'{d}_dd_{seed}.pt'
        if not dest.with_suffix('.json').exists():
            measure(root,f'dd_{seed}',lambda:train(root,d,seed,net,data,rel,dest))
        check(dest)

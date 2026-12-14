"""Exact-prefix replay of a single graph query moved forward. No new model weights."""
import argparse
import json
from pathlib import Path
import torch
from benchmark_clock_v6 import load, run, setup, metadata, sha
from benchmark_state_v7 import digest
from benchmark_depth_v5 import fresh_batch, RISK
from benchmark_refresh import first_active_start
from data.data import RawData, TimeIndexedPedData


def load_clip(trainer, dataset, label):
    folder = {'gc':'GC_dataset','hotel':'hotel'}[dataset]
    end = '6321' if dataset == 'hotel' and label == 5418 else '*'
    path, = Path('data_origin',folder).glob('*time'+str(label)+'-'+end+'_*.npy')
    cfg=trainer.model.config
    raw=RawData()
    raw.load_trajectory_data(str(path),cfg.grid_size)
    scene=TimeIndexedPedData()
    scene.make_dataset(cfg,raw)
    scene.set_dataset_info(scene,raw,list(range(len(scene))))
    start=first_active_start(fresh_batch(trainer,scene),cfg.skip_frames)
    return scene,start


def compare(scene, t, base, move, teacher, since):
    s=slice(t+1,t+25)
    y=scene.labels[s,:,:2]
    a,b,c=[o['pos'][s] for o in (base,move,teacher)]
    valid=scene.mask_p_pred[s].bool()
    live=[torch.isfinite(p).all(-1) & valid for p in (a,b,c)]
    common=live[0]&live[1]&live[2]
    p=base['pos'][t]
    distances=(p[:,None]-p[None,:]).norm(dim=-1)
    distances.fill_diagonal_(float('inf'))
    close=(distances<4).any(-1)
    recent=since<=24
    near=(distances[:,recent]<4).any(-1)&~recent
    row={}
    for h in [8,16,24]:
        frame={}
        for k,group in [('all',torch.ones_like(close)),('new',recent),('near',near),('other',~(recent|near))]:
            use=common[:h]&group
            if not use.any(): continue
            err=lambda x: float(x[:h][use].norm(dim=-1).mean())
            frame[k]=dict(n=int(use.sum()),wait=err(a-c),early=err(b-c),wait_y=err(a-y),early_y=err(b-y))
        frame['output_counts']=[int(z[:h].sum()) for z in live]
        frame['labels']=int(valid[:h].sum())
        pair=torch.triu(common[:h,:,None]&common[:h,None,:],diagonal=1)
        hits=lambda x: ((x[:h,:,None]-x[:h,None,:]).square().sum(-1)<0.25)&pair
        gt=hits(y)
        frame['contact_fp_fn']=[[int((hits(q)&~gt).sum()),int((gt&~hits(q)).sum())] for q in (a,b,c)]
        row[str(h)]=frame
    return row


def signals(x,old,age):
    good=torch.isfinite(x).all(-1)
    both=good&torch.isfinite(old).all(-1)
    p=x[good,:2]; v=x[good,2:4]; prev=old[good,:2]; n=len(p)
    out=dict(n=n,new=int((~torch.isfinite(prev[:,0])).sum()),release=int((age[good]==23).sum()),
             mean_displacement=float((x[both,:2]-old[both,:2]).norm(dim=-1).mean()) if both.any() else 0.)
    if n<2: return dict(out,switches=0,closing=0.,conflict=0.,near_new=0,drift=0.)
    r=p[:,None]-p[None,:]; distance=r.norm(dim=-1).fill_diagonal_(1e6)
    prev_r=prev[:,None]-prev[None,:]
    prev_d=prev_r.norm(dim=-1).nan_to_num(nan=1e6).fill_diagonal_(1e6)
    vel=v[:,None]-v[None,:]
    closing=(-(r*vel).sum(-1)/distance.clamp_min(.01)).clamp_min(0.)
    near=(distance<4.)
    unknown=~torch.isfinite(prev[:,0]); switches=(distance.argmin(-1)!=prev_d.argmin(-1))&near.any(-1)
    out.update(switches=int(switches.sum()),closing=float((near*closing).max()),
               conflict=float((closing/(.5+distance)).max()),near_new=int((near.any(-1)&unknown).sum()),
               drift=float(((r-prev_r).norm(dim=-1).nan_to_num()/(1+distance)).max()))
    return out


@torch.no_grad()
def replay(tr,scene,start,args,filename):
    meta=metadata(tr,scene,start,args)
    meta.update(digest=digest(scene),dt=scene.time_unit,protocol='window')
    meta['source']['interventions_v8.py']=sha('interventions_v8.py')
    period=RISK['datasets'][args.dataset]['max_cache_age']
    def launch(ticks):
        cfg=setup(tr,args.dataset,'forced','window',period)
        cfg.forced_ticks=sorted(ticks);cfg.history_stride=4
        with torch.inference_mode():
            _,st,_,arrays=run(tr,scene,start)
        return st,arrays
    grid={start,*range(start+period-start%period,len(scene.position),period)}
    fixed,base=launch(grid)
    active=scene.mask_p.bool(); entry=active.clone();entry[1:] &= ~active[:-1]
    ids=torch.arange(len(active),device=active.device)[:,None]; ages=ids-torch.where(entry,ids,-10000).cummax(0).values
    trials=[]; rejected=[]
    for nxt in sorted(grid-{start}):
        for lead in [4,8]:
            t=nxt-lead
            if t<start+8 or t+24>=len(active): continue
            if nxt not in fixed['spatial_frames'] or not torch.isfinite(base['pos'][t]).all(-1).any():
                rejected.append([t,lead,'empty']);continue
            st,b=launch((grid-{nxt})|{t})
            horizon=t+24
            clip=lambda ts:[q for q in ts if q<horizon]
            if clip(st['history_frames'])!=clip(fixed['history_frames']) or set(clip(st['spatial_frames']))!=(set(clip(fixed['spatial_frames']))-{nxt})|{t}:
                rejected.append([t,lead,'unequal_calls']);continue
            _,c=launch(grid|set(range(t,t+24)))
            for arr in (b,c):
                for field in ['pos','vel','acc','mask']:
                    torch.testing.assert_close(arr[field][:t+1],base[field][:t+1],rtol=0,atol=0,equal_nan=True)
            old=max(q for q in fixed['spatial_frames'] if q<t)
            at=lambda q: torch.cat((base['pos'][q],base['vel'][q]),-1)
            trial=dict(t=t,lead=lead,age=t-old,signals=signals(at(t),at(old),ages[t]),
                       scores=compare(scene,t,base,b,c,ages[t]))
            trials.append(trial)
            print('PAIR',args.dataset,t,lead,len(trials),flush=True)
            if args.limit and len(trials)>=args.limit: break
        if args.limit and len(trials)>=args.limit: break
    record=dict(meta=meta,period=period,history=4,graph=fixed['spatial_frames'],trials=trials,rejected=rejected)
    with open(filename,'x') as f:json.dump(record,f,allow_nan=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset');parser.add_argument('output');parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--clip',type=int)
    args=parser.parse_args()
    trainer,scene,start=load(args.dataset)
    if args.clip:scene,start=load_clip(trainer,args.dataset,args.clip)
    replay(trainer,scene,start,args,args.output)

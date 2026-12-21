"""Post hoc offline route diagnostic. Validation trajectories are not used for the decision."""
import sys,json,time,statistics
from pathlib import Path
import torch
from benchmark_clock_v6 import load,sha
from factors_v18 import prepare,from_file
from quotient_v19 import compile_heads
from extend_bench import run,model
from benchmark_state_v7 import digest


@torch.inference_mode()
def main(root,d):
    dest=root/'route.json'
    assert not dest.exists(); begin=time.perf_counter()
    sources=json.loads((root/f'collect/{d}.json').read_text())
    path,sign=next(iter(sources['files'].items()))
    assert sha(path)==sign
    tr,_,_=load(d);tr.injection='window'
    cfg,net=prepare(tr);heads=compile_heads(net)
    tr_data,start=from_file(tr,path);before=digest(tr_data)
    models={'phase':model(root/f'final/weights/{d}_phase_1901.pt')}
    options=['fused','phase-delta-8'];rows=[];ref={}
    for rep in [-1,0,1,2]:
        for name in (options if rep%2==0 else options[::-1]):
            out,_,sec,ticks,_,_=run(tr,tr_data,start,name,models,heads)
            assert torch.isfinite(out.position[out.mask_p.bool()]).all()
            if rep<0:ref[name]=out.position.clone()
            else:torch.testing.assert_close(out.position,ref[name],rtol=0,atol=0,equal_nan=True)
            rows.append([rep,name,1000*sec,len(ticks)])
    assert digest(tr_data)==before
    ms={k:statistics.median(t for r,n,t,c in rows if n==k and r>=0) for k in options}
    result=dict(dataset=d,source=path,file=sign,seed=1901,protocol='window',ms=ms,choice=min(options,key=ms.get),
        stage_seconds=time.perf_counter()-begin,samples=rows,start=start,shape=list(tr_data.position.shape),script=sha('extend_route.py'))
    dest.write_text(json.dumps(result,allow_nan=False,indent=2));print('ROUTE',result,flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);main(Path(sys.argv[1])/sys.argv[2],sys.argv[2])

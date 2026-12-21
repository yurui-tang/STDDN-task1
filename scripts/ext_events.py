"""Event and density stress check across the common visible agents of five arms."""
from pathlib import Path
import sys, json
import numpy as np
from ext_behavior import write


def main(root,dest,study):
    external=study=='external'
    keys=['live','pool','birth','phase','base'] if external else ['live','pool','birth','phase-delta-8','dd-delta-8']
    files=sorted((root/'primary').glob('test_*/*_0.json') if external else (root/'run').glob('*/final/paired_*/*_0.json'))
    assert len(files)==(72 if external else 24)
    records=[]
    for f in files:
        m=json.loads(f.read_text())['meta']; args=m['settings']
        with np.load(f.with_suffix('.npz')) as z:
            x=np.stack([z[k] for k in keys]); valid=z['valid']
            ok=valid&np.isfinite(x).all(-1).all(0)
            n=ok.sum(1); threshold=np.quantile(n[n>0],.75)
            top=ok & (n>=threshold)[:,None]
            delta=np.linalg.norm(x-x[0:1],axis=-1)*1000
            count=0; pos=0; added=np.zeros(len(keys),int); missed=added.copy()
            for t in np.where(n>1)[0]:
                p=x[:,t,ok[t]]
                i,j=np.triu_indices(p.shape[1],1)
                v=p[:,i]-p[:,j]
                s=np.einsum('knd,knd->kn',v,v)<.25
                pos+=int(s[0].sum());count+=len(i)
                added+=(s&~s[0]).sum(1); missed+=(~s&s[0]).sum(1)
            for i,k in enumerate(keys):
                records.append(dict(dataset=m['record'],protocol=args['protocol'],seed=args['seed'],method=k,
                    pair_frames=count,near=pos,added=added[i],missed=missed[i],xor=added[i]+missed[i],
                    n_points=ok.sum(),common_mm=float(delta[i,ok].mean()),people_threshold=float(threshold),
                    busy_points=int(top.sum()),busy_mm=float(delta[i,top].mean()),
                    other_mm=float(delta[i,ok&~top].mean()) if (ok&~top).any() else ''))
    write(dest/(study+'_events.csv'),records)
    for k in keys:
        rs=[a for a in records if a['method']==k]
        print(k,sum(a['xor'] for a in rs),sum(a['pair_frames'] for a in rs),np.mean([a['busy_mm'] for a in rs]))


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])

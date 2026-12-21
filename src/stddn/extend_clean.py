"""One clean process per scene/protocol/implementation. Never reuse a CUDA context."""
import sys, os, json, subprocess
from pathlib import Path


def worker(root,d,p,k):
    import torch
    import extend_bench as b
    assert k in b.MEMORY
    torch.set_num_threads(1)
    tr,scene,start=b.load(d)
    sub=root/d/'isolated'/p/k
    sub.mkdir(parents=True,exist_ok=True)
    if not (sub/'weights').exists():
        (sub/'weights').symlink_to(root/d/'final/weights',target_is_directory=True)
    b.MEMORY=[k]
    b.memory(sub,d,tr,scene,start,p)


if __name__=='__main__':
    root=Path(sys.argv[1]).resolve()
    if len(sys.argv)>2:
        worker(root,*sys.argv[2:])
    else:
        for d in ['gc','ucy','eth','hotel']:
            for p in ['window','entry']:
                for k in 'live features_8 fused hold pool birth phase-delta-8 dd-delta-8'.split():
                    src=root/d/'isolated'/p/k/('memory_'+p+'.json')
                    if not src.exists():
                        subprocess.run([sys.executable,'-u',__file__,str(root),d,p,k],check=True)
                    assert set(json.loads(src.read_text()))=={k}
        print('ISOLATED_COMPLETE',flush=True)

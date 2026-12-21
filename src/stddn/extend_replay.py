"""Rebuild ETH release training bank and check isolation against original artifacts."""
from pathlib import Path
import torch,sys,math,json
from extend_fit import load,measure,release,fit,check,collect


def main(base):
    root=base/'run/eth'; orig=base.parent/'v18'
    tr,_,_=load('eth')
    for name,func,key in [('bank_pool_birth',collect,'late/transitions.pt'),('bank_phase',release,'final/release.pt')]:
        bank=measure(root,name,lambda:func(root,tr,'eth'))
        ref=torch.load(orig/key,weights_only=True,map_location='cuda')
        assert all(torch.equal(x,y) for x,y in zip(bank,ref)) and len(bank)==len(ref)
        print('REPRODUCED',key,flush=True)
    replay=root/'replay'
    replay.mkdir(exist_ok=True); (replay/'final').mkdir(exist_ok=True)
    for key in ['collect','late','final/release.pt','final/release.json']:
        if not (replay/key).exists(): (replay/key).symlink_to(root/key)
    measure(root,'replay_phase_1901',lambda:fit(replay,1901,['phase'],'eth'))
    p=Path('final/weights/eth_phase_1901.pt')
    check(root/p);check(replay/p)
    a,b=[torch.load(q/p,map_location='cpu',weights_only=True) for q in (root,replay)]
    diff=max((a[k]-b[k]).abs().max().item() for k in a)
    assert math.isfinite(diff)
    (root/'repro.json').write_text(json.dumps(dict(phase_bank_equal=True,pool_bank_equal=True,max_abs_weight_diff=diff)))
    print('REPLAY_COMPLETE',diff)


if __name__=='__main__':
    torch.set_num_threads(2);main(Path(sys.argv[1]))

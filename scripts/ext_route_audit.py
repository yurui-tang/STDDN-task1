"""Apply train-only route choices to original validation timings; no cell-wise oracle."""
from pathlib import Path
import sys,csv,json,statistics
from ext_behavior import write
from ext_audit import sha,DATASETS,PROTOCOLS,PHASE


def main(root,out):
    read=lambda p: list(csv.DictReader((out/p).open(encoding='utf-8-sig')))
    tt={(r['dataset'],r['protocol'],r['method']):r for r in read('timing.csv')}
    raw=read('samples.csv'); decision=[]
    for d in DATASETS:
        gate=json.loads((root/'run'/d/'route.json').read_text())
        take=gate['choice'];assert take==min(gate['ms'],key=gate['ms'].get)
        bank=json.loads((root/f'run/{d}/collect/{d}.json').read_text())
        assert gate['file']==next(iter(bank['files'].values()))==sha(root/'inputs/code'/gate['source'])
        for p in PROTOCOLS:
            ms=lambda m: float(tt[d,p,m]['ms'])
            mm=lambda m: float(tt[d,p,m]['mm'])
            def samples(k):return [float(r['ms']) for r in raw if (r['dataset'],r['protocol'],r['method'],r['warmup'])==(d,p,k,'0')]
            assert len(samples(PHASE))==5
            risk=[a/b for a,b in zip(samples('fused'),samples(PHASE))]
            decision.append(dict(dataset=d,protocol=p,choice=take,calibration_s=gate['stage_seconds'],train_phase_ms=gate['ms'][PHASE],
                train_fused_ms=gate['ms']['fused'],live_ms=ms('live'),fused_ms=ms('fused'),phase_ms=ms(PHASE),
                selected_ms=ms(take),phase_mm=mm(PHASE),fused_mm=mm('fused'),selected_mm=mm(take),
                phase_vs_fused_min=min(risk),phase_vs_fused_max=max(risk),phase_wins=sum(v>1 for v in risk),
                choice_matches_faster=int(ms(take)==min(ms('fused'),ms(PHASE)))))
    write(out/'routing.csv',decision)
    print('Selection agrees',sum(r['choice_matches_faster'] for r in decision),'of',len(decision))
    for k in ('live_ms','fused_ms','phase_ms','selected_ms','selected_mm'):
        print(k,statistics.mean(r[k] for r in decision))


if __name__=='__main__':main(Path(sys.argv[1]),Path(sys.argv[2]))

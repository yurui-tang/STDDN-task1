"""Paired full-scene STDDN validation. Run from src/stddn with restored assets."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from benchmark_refresh import build_config, first_active_start
from st_supervisor import Trainer
from utils import metrics as metric
from utils.utils import post_process

RISK = json.loads(Path('configs/original_risk.json').read_text())
POLICIES = {'baseline': 'baseline', 'paper': 'paper_feature_sparse', 'risk': RISK['policy']}


BRANCH = {'skip': 'skip', 'temporal': 'temporal', 'guard': 'guard', 'guard_tight': 'guard'}
CORE = ('trim', 'replay', 'core', 'expiry', 'fast', 'fixed')
FAST = ('eager', 'split', 'graph', 'graph_split', *BRANCH, *CORE)
POLICIES.update({name: RISK['policy'] for name in FAST})


def config_for(dataset, method):
    q = RISK['datasets'][dataset]
    cfg = build_config(dataset, POLICIES[method], 8, False, RISK['dependency_layers'],
                       q['max_cache_age'], RISK['position_error_budget'], RISK['graph_risk_weight'],
                       q['risk_event_interval'], q['risk_graph_interval'], q['risk_check_interval'],
                       0.5, RISK['safety_risk_weight'])
    cfg.trim_terminal = method in ('trim', 'core', 'fast', 'fixed')
    cfg.expiry_shortcut = method in ('expiry', 'fast')
    cfg.fixed_clock = method == 'fixed'
    cfg.capture_encoder = method in ('replay', 'core')
    cfg.depth_rollout = method in FAST
    cfg.split_decoder = method in ('split', 'graph_split')
    cfg.graph_rollout = method in ('graph', 'graph_split', *BRANCH, *CORE)
    cfg.branch_policy = BRANCH.get(method, 'joint')
    cfg.branch_budget = 0.05 if method == 'guard_tight' else cfg.position_error_budget
    cfg.rebuild_dataset = False
    return cfg


def fresh_batch(trainer, scene):
    # simulate writes through several tensor views. Never recycle a mutated batch.
    batch = copy.copy(scene)
    for k, v in vars(scene).items():
        if torch.is_tensor(v):
            setattr(batch, k, v.clone())
    return trainer.to_batch(batch)


def evaluate(scene, traj):
    labels = scene.labels[..., :2]
    mask = scene.mask_p_pred.long()
    valid = mask == 1
    raw = traj.position
    coverage = valid & torch.isfinite(raw).all(-1)
    n = int(valid.sum())
    assert n and torch.isfinite(labels[valid]).all()
    collision = metric.collision_count(raw, 0.5, reduction='sum')
    fde = metric.fde_at_label_end(raw, labels, reduction='mean')
    pred = post_process(scene, raw.clone(), traj.mask_p, mask)
    missing = int((~torch.isfinite(pred[valid]).all(-1)).sum())
    if missing:
        raise ValueError(f'{missing} non-finite predictions on the label mask after completion')
    return dict(mae=metric.mae_with_time_mask(pred, labels, mask, reduction='mean'),
                mse=2 * F.mse_loss(pred[valid], labels[valid]).item(), fde=fde, collision=collision,
                labels=n, finite_fraction=int(coverage.sum()) / n,
                filled=int((valid & (traj.mask_p == 0)).sum()), missing_after=missing)


def delta(ref, actual):
    a, b = torch.isfinite(ref), torch.isfinite(actual)
    return dict(finite_mask_diff=int((a != b).sum()),
                max_abs_common=float(torch.where(a & b, (ref-actual).abs(), 0.).max()),
                exact=bool(((ref == actual) | (ref.isnan() & actual.isnan())).all()))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@torch.no_grad()
def main(args):
    cfg = config_for(args.dataset, 'risk')
    trainer = Trainer(cfg)
    model = trainer.model.eval()
    assert len(trainer.finetune_valid_list) == 1
    scene = trainer.finetune_valid_list[0]
    start = first_active_start(trainer.to_batch(copy.copy(scene)), cfg.skip_frames)
    assert model.config is trainer.config
    meta = dict(dataset=args.dataset, scene_shape=list(scene.position.shape), start=start,
                seed=cfg.seed, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                cuda=torch.version.cuda, dtype=str(scene.position.dtype), model=type(model).__name__,
                decoder=type(model.pre_model).__name__, checkpoint=sha(f'experiments/{cfg.exp_name}/train/best_model.pth'),
                risk=RISK['datasets'][args.dataset], settings=vars(args),
                source={f:sha(f) for f in ['models/st_model.py','models/egnn.py','models/diffusion.py','target_refresh.py',
                         'benchmark_depth_v5.py', 'configs/original_risk.json', f'configs/{args.dataset}.yaml',
                         'data/data.py'] + (['models/depth.py'] if Path('models/depth.py').exists() else [])})
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = []
    references = {}
    for r in range(-args.warmup, args.rounds):
        offset = (args.offset + r) % len(args.methods)
        for method in args.methods[offset:] + args.methods[:offset]:
            cfg.update(config_for(args.dataset, method))
            if args.check_interval:
                cfg.risk_check_interval = args.check_interval
            data = fresh_batch(trainer, scene)
            torch.cuda.synchronize()
            begin = time.perf_counter()
            with torch.inference_mode():
                traj, dest, ped = model.simulate(data, t_start=start)
            torch.cuda.synchronize()
            wall = time.perf_counter() - begin
            scene_copy = trainer.batch_to_data(data)
            row = dict(method=method, round=r, seconds=wall, stats=model.last_refresh_stats.copy())
            if r >= 0:
                row.update(evaluate(scene_copy, traj))
            if method == 'risk' and not references:
                references = {k: v.clone() for k,v in [('pos',traj.position),('vel',traj.velocity),
                               ('acc',traj.acceleration),('mask',traj.mask_p),('dest',dest),('ped',ped)]}
            if references and r >= 0:
                row['vs_risk'] = {k:delta(references[k], v) for k,v in [('pos',traj.position),
                                    ('vel',traj.velocity),('acc',traj.acceleration),('mask',traj.mask_p),
                                    ('dest',dest),('ped',ped)]}
            samples.append(row)
            out.write_text(json.dumps(dict(meta=meta, samples=samples), indent=2, allow_nan=False)+'\n')
            print('RESULT', r, method, round(wall,5), row.get('mae'), row.get('fde'), row.get('collision'),
                  row['stats'].get('model_calls'),row.get('vs_risk',{}).get('pos'),flush=True)
            del data, scene_copy, traj, dest, ped


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=list(RISK['datasets']), default='gc')
    parser.add_argument('--methods', nargs='+', choices=list(POLICIES), default=['risk','paper','baseline'])
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--check-interval', type=int, help='override for all methods to stress early decisions')
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--output', required=True)
    main(parser.parse_args())

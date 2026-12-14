"""Audit archived paired STDDN runs and emit a table using only the Python stdlib."""
from pathlib import Path
from statistics import median
import json
import math

BASE = Path(__file__).resolve().parents[1] / 'docs' / 'measured_results' / 'v5'
SCENES = ['gc', 'ucy', 'eth', 'hotel']
EXACT = {'risk', 'graph', 'eager', 'trim', 'core', 'replay', 'expiry', 'fast'}
OUTPUTS = {'pos', 'vel', 'acc', 'mask', 'dest', 'ped'}
METRICS = ['mae', 'mse', 'fde', 'collision', 'labels', 'filled', 'missing_after', 'finite_fraction']


def inspect(path):
    packet = json.loads(path.read_text(encoding='utf8'))
    meta, rows = packet['meta'], packet['samples']
    opts = meta['settings']
    methods = opts['methods']
    assert len(methods) == len(set(methods)) and 'risk' in methods, path
    assert len(rows) == (opts['warmup']+opts['rounds'])*len(methods), path
    ref = next(s for s in rows if s['method'] == 'risk' and s['round'] == 0)
    order = []
    for r in range(-opts['warmup'], opts['rounds']):
        i = (r + opts['offset']) % len(methods)
        order.extend((r, m) for m in methods[i:] + methods[:i])
    assert [(s['round'], s['method']) for s in rows] == order, path
    grouped = {m: [] for m in methods}
    for row in rows:
        if row['round'] < 0:
            continue
        m = row['method']
        grouped[m].append(row)
        assert row['missing_after'] == 0 and row['labels'] > 0, path
        assert all(math.isfinite(row[k]) for k in METRICS + ['seconds']) and row['seconds'] > 0, path
        if m in EXACT:
            assert all(row[k] == ref[k] for k in METRICS), (path, m)
            assert row['stats']['model_calls'] == ref['stats']['model_calls'], (path, m)
            assert set(row['vs_risk']) == OUTPUTS, (path, m)
            for name, diff in row['vs_risk'].items():
                assert diff['exact'] and not diff['finite_mask_diff'] and not diff['max_abs_common'], (path,m,name)
    if 'fast' in grouped and 'graph' in grouped:
        for m in ['fast', 'trim', 'expiry']:
            assert grouped[m][0]['stats']['refresh_frames'] == grouped['graph'][0]['stats']['refresh_frames'], (path, m)
    return meta, grouped


def summarize():
    report = ['# STDDN 配对实测表', '',
              '每个方法在同一进程预热一次，轮换顺序测两次。先取进程内中位数，再取各进程中位数。加速比为原风险预算耗时除以新版耗时。所有时间单位为秒。', '',
              '| 场景 | 进程 | 原风险预算 | 执行优化 | 加末层裁剪 | 仅加到期判断 | 两项都加 | 加速比 | 同周期固定刷新 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    headline = ['## 五进程复测', '',
                '每个场景均包含 5 个独立进程。GC 的 5 个进程都含消融。其他场景各有 1 个完整消融进程和 4 个只比较原版和新版的进程。区间为进程内加速比的最小值至最大值。', '',
                '| 场景 | 原风险预算 | 新版 fast | 中位时间之比 | 各进程配对加速范围 |',
                '|---|---:|---:|---:|---:|']
    score_rows, ablations, schedule = [], [], []
    for ds in SCENES:
        paths = sorted(BASE.glob(f'{ds}_expiry[0-7].json'))
        assert len(paths) == (5 if ds == 'gc' else 1), (ds, paths)
        experiments = [inspect(p) for p in paths]
        meta, samples = experiments[0]
        assert all(m['settings']['check_interval'] is None for m,_ in experiments)
        for field in ['dataset', 'checkpoint', 'start', 'seed', 'gpu', 'torch', 'dtype', 'source']:
            assert all(m[field] == meta[field] for m,_ in experiments), (ds, field)
        more = [inspect(p) for p in sorted(BASE.glob(f'{ds}_confirm[1-4].json'))]
        full = experiments + more
        assert len(full) == 5, ds
        pairs = []
        for m, g in full:
            for k in ['dataset','checkpoint','start','seed','gpu','torch','dtype','source','risk']:
                assert m[k] == meta[k], (ds,k)
            assert m['settings']['check_interval'] is None and m['settings']['rounds'] == 2
            assert m['settings']['warmup'] == 1
            for method in ('risk','fast'):
                assert all(all(t[k] == samples['risk'][0][k] for k in METRICS) for t in g[method])
            assert all(t['stats']['refresh_frames'] == samples['graph'][0]['stats']['refresh_frames']
                       for t in g['fast'])
            pairs.append(tuple(median(s['seconds'] for s in g[method]) for method in ('risk','fast')))
        ratios = [x/y for x,y in pairs]
        x, y = [median(row) for row in zip(*pairs)]
        headline.append(f'| {ds.upper()} | {x:.4f} | {y:.4f} | {x/y:.2f}× | {min(ratios):.2f}–{max(ratios):.2f}× |')
        def time(m):
            return median(median(s['seconds'] for s in group[m]) for _,group in experiments)
        ratio = time('risk') / time('fast')
        report.append(f"| {ds.upper()} | {len(paths)} | {time('risk'):.4f} | {time('graph'):.4f} | {time('trim'):.4f} | {time('expiry'):.4f} | {time('fast'):.4f} | {ratio:.2f}× | {time('fixed'):.4f} |")
        r = samples['fast'][0]
        stats = r['stats']
        score_rows.append(f"| {ds.upper()} | {r['mae']:.6f} | {r['mse']:.6f} | {r['fde']:.6f} | {r['collision']:.0f} | {stats['model_calls']} | {r['filled']} / {r['labels']} | {r['finite_fraction']:.2%} |")
        f = samples['fixed'][0]
        schedule.append(f"| {ds.upper()} | {meta['risk']['risk_check_interval']} | {stats['expired_checks']} / {stats['risk_checks']} | {stats['model_calls']} | {f['stats']['model_calls']} | {f['vs_risk']['pos']['max_abs_common']:.8f} |")
        _, branch = inspect(BASE / f'{ds}_branch.json')
        for method in ('graph','skip','temporal','guard','guard_tight'):
            s = branch[method][0]
            ablations.append(f"| {ds.upper()} | {method} | {median(x['seconds'] for x in branch[method]):.4f} | {s['stats']['model_calls']} | {s['stats']['history_calls']} | {s['mae']:.6f} | {s['fde']:.6f} | {s['collision']:.0f} |")
        for stage in ('paired', 'core'):
            for path in BASE.glob(f'{ds}_{stage}[0-7].json'):
                stage_meta, _ = inspect(path)
                assert stage_meta['checkpoint'] == meta['checkpoint']
    report[4:4] = headline + ['', '## 同进程消融', '', '执行优化指按检查帧组织历史、向量化单帧朝向和重放逐步仿真。两个单项均叠加在执行优化上。', '']
    report += ['', '## 原风险预算和新版的共同结果', '',
               '每个正式样本均逐元素核对位置、速度、加速度、有效掩码、目标力和交互力。相同位置的 NaN 视为相同。补齐只用于 MAE 和 MSE。', '',
               '| 场景 | MAE | MSE | FDE | 碰撞 | 编码次数 | 补齐数 / 标签数 | 有限覆盖率 |',
               '|---|---:|---:|---:|---:|---:|---:|---:|', *score_rows, '', '## 检查间隔与固定时钟对照', '',
               '固定时钟在每个检查点有活跃行人时直接刷新。到期判断次数包含空帧，分母不含初始化。', '',
               '| 场景 | 间隔 | 到期直接判定 / 检查 | 新版调用 | 固定调用 | 固定与原版最大公共坐标差 |',
               '|---|---:|---:|---:|---:|---:|', *schedule]
    stress, g = inspect(BASE / 'gc_expiry8.json')
    assert stress['settings']['check_interval'] == 6
    report += ['', '## GC 加密检查', '',
               '仅将检查间隔改为 6 步。缓存年龄上限仍为 24 步。这组结果单列，不并入主表。', '',
               '| 版本 | 时间 | 编码次数 | MAE | FDE | 碰撞 |', '|---|---:|---:|---:|---:|---:|']
    for m in ('risk','graph','fast','fixed'):
        r = g[m][0]
        report.append(f"| {m} | {median(x['seconds'] for x in g[m]):.4f} | {r['stats']['model_calls']} | {r['mae']:.6f} | {r['fde']:.6f} | {r['collision']:.0f} |")
    report += ['', '## 历史与交互分开刷新', '',
               '本组单独配对，每场景一个进程。history_calls 包括触发完整重算前的额外探测。', '',
               '| 场景 | 方案 | 时间 | 交互次数 | 历史次数 | MAE | FDE | 碰撞 |',
               '|---|---|---:|---:|---:|---:|---:|---:|', *ablations]
    return '\n'.join(report)+'\n'


if __name__ == '__main__':
    text = summarize()
    (BASE / 'RESULTS.md').write_bytes(text.encode('utf-8'))
    print(text)

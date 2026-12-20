"""V18: factored, frozen spatial and history interventions on the V17 rollout."""
from pathlib import Path
import torch
from benchmark_refresh import first_active_start
from benchmark_depth_v5 import fresh_batch
from data.data import RawData, TimeIndexedPedData
from chart_v12 import compile_tables
from poly_v14 import compile_poly, CENTER
from repair_v15 import pack
from obstacle_v15 import Both, pack_obs


def prepare(tr):
    cfg, net = tr.model.config, tr.model.pre_model
    cfg.charts = compile_tables(net, cfg)
    cfg.poly = (compile_poly(net.egnn, cfg.topk_ped), torch.tensor(CENTER, device='cuda'), 'fused')
    cfg.bundle = pack(net.egnn)
    cfg.obs_bundle = pack_obs(net.egnn_obs) if getattr(net,'has_obstacles',False) else None
    cfg.direct_lstm = False
    return cfg,net


def from_file(tr, path):
    cfg = tr.model.config
    raw = RawData()
    raw.load_trajectory_data(str(path), cfg.grid_size)
    scene = TimeIndexedPedData()
    # Construct time-major features on CPU. Only load the finished scene to CUDA.
    import copy
    opts = copy.copy(cfg)
    opts.device = 'cpu'
    scene.make_dataset(opts, raw)
    scene.set_dataset_info(scene, raw, list(range(len(scene))))
    scene.to(cfg.device)
    return scene, first_active_start(fresh_batch(tr, scene), cfg.skip_frames)


def history_code(net, history):
    x = net.relu1(net.history_encoder(history))
    _, (last, _) = net.history_LSTM(x.flatten(0, 1))
    return net.lstm_output(last.view(*history.shape[:2], -1))


class Collector(Both):
    """Teacher evaluated only on training recordings. index_copy_ survives graph replay."""
    def __init__(self, net, cfg, p, obs, mode):
        super().__init__(net, cfg, p, obs, mode)
        self.log = cfg.v18_log
        self.k = torch.zeros(1,device=p.device,dtype=torch.long)

    def advance(self, history, p, v, a, refresh):
        h = history_code(self.net,history)
        y = [self.spatial(p,v,a,i) for i in range(len(self.tables))]
        ctx = torch.cat(([h]+y if self.first else y+[h]), -1)
        self.log.index_copy_(0,self.k,torch.cat([p, history.flatten(-2), a, ctx],-1))
        self.k.add_(1)
        return ctx

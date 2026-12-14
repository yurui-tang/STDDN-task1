"""Fit the same temporal change objective on SPDiff's own training slices."""

import argparse
from pathlib import Path
import torch
import yaml
from easydict import EasyDict
from models.autoencoder import AutoEncoder
from transport_v8 import train_from_raw

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("output")
    a = p.parse_args()
    if Path(a.output).exists():
        raise FileExistsError(a.output)
    cfg = EasyDict(yaml.safe_load(Path("configs/" + a.dataset + ".yaml").read_text()))
    cfg.device = "cuda"
    model = AutoEncoder(cfg).cuda().eval()
    model.load_state_dict(
        torch.load(a.dataset + "_multi300.pt", map_location="cuda", weights_only=True)[
            "state"
        ]
    )
    train_from_raw(model.diffusion.net, cfg, a.dataset, 830, a.output)

"""Periodic, preemptible STDDN history-encoder profiling on a single Linux GPU.

Run from src/stddn with the project environment active. Only the child opens CUDA.
Outputs measure history-window throughput, not physical-frame latency.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from threading import Event

stop = Event()


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def emit(event, **data):
    print(
        json.dumps(dict(time=stamp(), event=event, **data), allow_nan=False), flush=True
    )


def profile(seconds):
    import torch
    from torch import nn
    import yaml
    from data.data import RawData
    from transport_v8 import codes, restore

    torch.set_num_threads(2)
    torch.manual_seed(830)
    weights = torch.load("experiments/gc_10/train/best_model.pth", map_location="cpu")[
        "model_state_dict"
    ]
    module = nn.Module()
    module.history_encoder = nn.Linear(6, 64)
    module.relu1 = nn.ReLU()
    module.history_LSTM = nn.LSTM(64, 160, 1, batch_first=True)
    module.lstm_output = nn.Linear(160, 64)
    module.load_state_dict(
        {key: weights["pre_model." + key] for key in module.state_dict()}
    )
    valid = yaml.safe_load(
        Path("configs/data_configs/data_finetune_gc.yaml").read_text()
    )["valid"][0]
    d = RawData()
    d.load_trajectory_data(valid, 0.2)
    raw = torch.cat((d.position, d.velocity, d.acceleration), -1).transpose(0, 1)
    windows = raw.unfold(1, 8, 1).transpose(-1, -2)
    x = windows[torch.isfinite(windows).all(dim=(-1, -2))].contiguous()
    if x.size(0) < 2048:
        raise RuntimeError("Too few complete motion windows")
    with torch.inference_mode():
        module.cuda().eval()
        proxy = restore("records/gc_830.pt")
        x = x.cuda()
        fns = {
            "lstm": lambda z: codes(module, z),
            "proxy": lambda z: proxy(z.flatten(1)),
        }
        for fn in fns.values():
            for _ in range(4):
                fn(x[:2048])
        torch.cuda.synchronize()
        error = (
            (fns["proxy"](x[:2048]) - fns["lstm"](x[:2048]))
            .square()
            .mean()
            .sqrt()
            .item()
        )
        emit(
            "profile",
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            dtype="fp32",
            data=Path(valid).name,
            windows=len(x),
            warmup=4,
            raw_feature_rmse=error,
        )
        end = time.monotonic() + seconds
        index = 0
        while time.monotonic() < end:
            count = [min(len(x), 16384), 4096, 2048, 8192][(index // 2) % 4]
            count = min(count, len(x))
            name = ["lstm", "proxy"][index % 2]
            fn = fns[name]
            z = x[:count]
            for _ in range(3):
                fn(z)
            torch.cuda.synchronize()
            start = time.monotonic()
            samples = []
            while time.monotonic() < min(end, start + 2.0):
                t = time.perf_counter()
                for _ in range(32):
                    val = fn(z)
                torch.cuda.synchronize()
                samples.append((time.perf_counter() - t) / 32)
            if samples:
                if not torch.isfinite(val).all():
                    raise ArithmeticError("non-finite history encoding")
                emit(
                    "batch",
                    method=name,
                    batch=count,
                    blocks=len(samples),
                    per_block=32,
                    median_us=round(statistics.median(samples) * 1e6, 2),
                    windows_per_s=round(count / statistics.mean(samples)),
                )
            index += 1


def foreground():
    if Path("/tmp/stddn-profile.pause").exists():
        return True
    try:
        with open("/tmp/gpu_fg.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True


def query(field, kind="gpu"):
    result = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-" + kind + "=" + field,
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=3,
    )
    return [int(line.strip()) for line in result.splitlines() if line.strip()]


def pids():
    return set(query("pid", "compute-apps"))


def run_child(seconds):
    if foreground() or pids():
        return
    # The CUDA PID can belong to the host namespace. Track one PID only and yield on any change.
    child = subprocess.Popen(
        [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            "--seconds",
            str(seconds),
        ],
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"},
    )
    owned = set()
    busy = []
    deadline = time.monotonic() + seconds + 45
    reason = "finished"
    try:
        while child.poll() is None:
            if stop.is_set() or foreground():
                reason = "stop-or-foreground"
                break
            if time.monotonic() >= deadline:
                reason = "timeout"
                break
            active = pids()
            if len(active) > 1 or (owned and active - owned):
                reason = "other-gpu-job"
                break
            if active:
                owned = active
                busy.extend(query("utilization.gpu"))
            stop.wait(1)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        emit(
            "window",
            reason=reason,
            rc=child.returncode,
            utilization_pct=busy,
            median_pct=statistics.median(busy) if busy else None,
        )
    if child.returncode and reason == "finished":
        raise RuntimeError("worker failed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--idle", type=int, default=1200)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    a = parser.parse_args()
    if a.seconds < 1 or a.idle < 0:
        parser.error("invalid timing")
    if a.worker:
        profile(a.seconds)
        return
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGHUP, lambda *_: stop.set())
    with open("/tmp/stddn-profile.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        emit("start", idle=a.idle, seconds=a.seconds)
        since = None
        while not stop.is_set():
            try:
                if foreground() or pids() or query("utilization.gpu") != [0]:
                    since = None
                else:
                    now = time.monotonic()
                    if since is None:
                        since = now
                        emit("idle")
                    if now - since >= a.idle:
                        run_child(a.seconds)
                        if a.once:
                            return
                        since = None
            except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as e:
                since = None
                emit("unavailable", error=str(e))
                if a.once:
                    raise
            stop.wait(1 if a.once else 5)


if __name__ == "__main__":
    main()

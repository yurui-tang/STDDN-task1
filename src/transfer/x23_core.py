"""Frozen DL-Crowd-Sim adapters. Run in the upstream dataset/weights tree."""
import ast, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SPLIT = dict(ETH=950, Hotel=610, Zara1=470, Zara2=610)
ARCH = ["tf", "sl"]
SEEDS = (2301, 2302, 2303)
SOURCES = {
    "tf": (
        "transformer_leave_one_out.py",
        "913f578ca9e54ff0e509d61b534494d0200e5d3e17e5f3485341a4a61b162f2e",
    ),
    "sl": (
        "S-LSTM.py",
        "f8473a4f5cd0bf7240045cf9b14bb9527da49f98914eb5a797ff1786393ad1cc",
    ),
}
OUT = Path("run")
OUT.mkdir(exist_ok=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def save(file, obj):
    text = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=1)
    file.with_suffix(".partial").write_text(text)
    file.with_suffix(".partial").replace(file)


def init():
    torch.set_num_threads(1)
    torch.manual_seed(234)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.set_device(0)


def definitions(arch):
    # Only reviewed class/grid definitions from the pinned public commit. No training entry points.
    from torch.autograd import Variable
    import itertools

    name, digest = SOURCES[arch]
    path = Path("src/Model") / name
    text = path.read_text(encoding="utf-8")
    assert hashlib.sha256(text.encode()).hexdigest() == digest
    tree = ast.parse(text)
    tree.body = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.ClassDef))
        and n.name
        in ("getGridMask", "getSequenceGridMask", "TransformerModel", "SocialModel")
    ]
    ns = dict(
        torch=torch,
        nn=nn,
        np=np,
        device="cuda:0",
        Variable=Variable,
        itertools=itertools,
    )
    exec(compile(tree, str(path), "exec"), ns)
    return ns


def frames(scene, fit):
    path = Path("Datasets") / scene / "obsmat.txt"
    a = np.loadtxt(path)
    _, t = np.unique(a[:, 0], return_inverse=True)
    t = t.ravel()
    ident = a[:, 1].astype(int)
    assert len(set(zip(t, ident))) == len(t)
    end = np.zeros(ident.max() + 1, dtype=int)
    np.maximum.at(end, ident, t)
    goal = np.zeros((len(end), 2))
    last = t == end[ident]
    goal[ident[last]] = a[last][:, [2, 4]]
    cut = SPLIT[scene]
    use = (end[ident] < cut) if fit else (t >= cut)
    ts = range(cut) if fit else range(cut, int(t.max() + 1))
    fs = []
    for f in ts:
        ii = np.flatnonzero(use & (t == f))
        ii = ii[ident[ii].argsort()]
        ids = tuple(ident[ii].tolist())
        assert len(ids) <= 27
        v = np.column_stack([a[ii][:, [2, 4, 5, 7]], goal[ident[ii]]])
        fs.append((ids, torch.tensor(v, dtype=torch.float32, device="cuda")))
    return fs, dict(
        clip=sha(path),
        count=len(fs),
        num_ids=len(set(ident[use])),
        crossing_excluded=int(len(set(ident[t < cut]) & set(ident[t >= cut]))),
    )


class Teacher:
    def __init__(self, arch, scene):
        self.arch = arch
        self.ns = definitions(arch)
        base = Path("models") / scene
        if arch == "tf":
            net = self.ns["TransformerModel"](6, "trajectory", 2, 27, 8, 128, 4)
            path = (
                base
                / "transformer"
                / "finetuning"
                / f"finetuning_{scene.lower()}_leave_one_out.pth"
            )
        else:
            net = self.ns["SocialModel"]()
            path = base / "baseline" / f"baseline_{scene}_leave.pth"
        net.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True), strict=True
        )
        self.net = net.cuda().eval().requires_grad_(False)
        self.digest = sha(path)
        self.wid = 128 if arch == "tf" else 62
        if arch == "tf":
            from copy import deepcopy

            self.layers = deepcopy(net.transformer_encoder)
            for l in self.layers.layers:
                l.self_attn.batch_first = True
            self.a, self.b = net.out[2], net.out[4]
        else:
            self.a, self.b = net.final1, net.final2
            self.size = torch.tensor([32 / 720, 32 / 576], device="cuda")
        self.eye = torch.eye(27, dtype=torch.bool, device="cuda")
        self.grid = torch.arange(16, device="cuda")
        self.order = {}
        for n in range(1, 28):
            self.order[n] = torch.tensor(
                [[i] + [j for j in range(n) if j != i] for i in range(n)], device="cuda"
            )

    def encode(self, x):
        n = len(x)
        p = x[:, :2]
        v = x[:, 2:4]
        m = self.net
        if self.arch == "tf":
            raw = x[self.order[n]]
            tokens = torch.cat(
                (
                    raw[:, :, :2] - p[:, None],
                    raw[:, :, 2:4],
                    raw[:, :, 4:] - p[:, None],
                ),
                2,
            )
            tokens = F.pad(tokens, (0, 0, 0, 27 - n), value=999.0)
            y = self.layers(m.fc1(tokens))[:, 0]
            return m.out[0](y).relu()
        # Same two-step sequence as S-LSTM.py:get_data. Pool #1 is zero (h0=0).
        inds = ((p[None] - p[:, None]) / self.size * 2 + 2).floor()
        ok = ((inds >= 0) & (inds < 4)).all(-1) & ~self.eye[:n, :n]
        bins = (inds[..., 0] + 4 * inds[..., 1]).masked_fill(~ok, -1)
        mask = (bins[:, :, None] == self.grid).float()
        h = x.new_zeros((n, 128))
        c = torch.zeros_like(h)
        loc = m.input_embedding_layer(torch.stack((p - 0.4 * v, p))).relu()
        one = m.tensor_embedding_layer.bias.relu().expand(n, -1)
        h, c = m.cell(torch.cat((loc[0], one), 1), (h, c))
        second = m.tensor_embedding_layer(
            torch.bmm(mask.transpose(1, 2), h[None].expand(n, -1, -1)).flatten(1)
        ).relu()
        h, c = m.cell(torch.cat((loc[1], second), 1), (h, c))
        return m.output_layer(h)

    def pre(self, h, x):
        return self.a(h if self.arch == "tf" else torch.cat((h, x[:, 4:]), 1))

    def decode(self, h, x):
        return self.b(self.pre(h, x).relu())

    def features(self, x):
        if self.arch == "sl":
            return x[:, :4]
        p = x[:, :2]
        v = x[:, 2:4]
        d = x[:, 4:] - p
        # Permutation-invariant cheap context for the TF proxy. No padding in this summary.
        rel = p[None] - p[:, None]
        w = (1 + rel.square().sum(2)).reciprocal()
        z = torch.cat((p, v, d), 1)
        mom = w @ z
        mass = w.sum(1, keepdim=True)
        return torch.cat((v, d, mom - z * mass, mass, torch.full_like(mass, len(x))), 1)

    def oracle(self, x):
        out = []
        n = len(x)
        for i in range(n):
            r = x[[i] + [j for j in range(n) if j != i]]
            p = r[:, :2]
            v = r[:, 2:4]
            if self.arch == "tf":
                t = torch.full((1, 27, 6), 999.0, device="cuda")
                t[0, :n] = torch.cat((p - p[0], v, r[:, 4:] - p[0]), 1)
                out.append(self.net(t)[0, 0])
            else:
                inp = torch.stack((p - 0.4 * v, p))
                g = self.ns["getSequenceGridMask"](inp.cpu(), [720, 576], 32, 4, True)
                out.append(self.net(inp, g, r[0, 4:])[0])
        return torch.stack(out)


def transition(ids, nxt, device="cuda"):
    index = {p: i for i, p in enumerate(ids)}
    return torch.tensor(
        [index.get(p, len(ids)) for p in nxt], dtype=torch.long, device=device
    )


def advance(x, vel, ix, obs):
    pred = torch.cat((x[:, :2] + 0.4 * vel, vel, x[:, 4:]), 1)
    return torch.where(
        (ix < len(x))[:, None], F.pad(pred, (0, 0, 0, 1)).index_select(0, ix), obs
    )


def student(dim, wid):
    return nn.Sequential(
        nn.Linear(dim, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, wid)
    ).cuda()


@torch.inference_mode()
def pilot():
    res = []
    for arch in ARCH:
        for scene in SPLIT:
            fs, info = frames(scene, True)
            net = Teacher(arch, scene)
            sample = [x for _, x in fs if len(x)]
            mx = 0
            people = 0
            for x in sample[:: max(1, len(sample) // 12)]:
                a = net.oracle(x)
                b = net.decode(net.encode(x), x)
                mx = max(mx, (a - b).abs().max().item())
                people += len(x)
            assert mx < 2e-4, mx
            x = sorted(sample, key=len)[len(sample) // 2]
            h = net.encode(x)
            s = student(net.features(x).shape[1], net.wid)
            times = []
            for fun in (
                lambda: net.encode(x),
                lambda: net.decode(h, x),
                lambda: net.decode(h + s(net.features(x)), x),
            ):
                for _ in range(8):
                    fun()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    _graph_output = (
                        fun()
                    )  # Retain captured output storage through replay.
                for _ in range(15):
                    g.replay()
                start = sync()
                for _ in range(500):
                    g.replay()
                times.append((sync() - start) * 2000)
            row = dict(
                arch=arch,
                scene=scene,
                oracle_n=people,
                max_abs=mx,
                n=len(x),
                encode_us=times[0],
                decode_us=times[1],
                proxy_plus_decode_us=times[2],
                weight=net.digest,
                **info,
            )
            print(arch, scene, people, mx, len(x), times, flush=True)
            res.append(row)
    save(OUT / "pilot.json", res)


if __name__ == "__main__":
    init()
    pilot()

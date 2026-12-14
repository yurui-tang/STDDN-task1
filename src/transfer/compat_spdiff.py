"""Run once inside a dedicated pinned upstream SPDiff checkout with PyTorch 2.x."""
from pathlib import Path

p = Path("data/data.py")
source = p.read_bytes()
for k in "pva":
    mask = f"masked_fill(mask_{k}.unsqueeze(-1),0)".encode()
    new = mask.replace(b",0)", b".bool(),0)")
    assert source.count(mask) + source.count(new) == 2
    source = source.replace(mask, new)
p.write_bytes(source)

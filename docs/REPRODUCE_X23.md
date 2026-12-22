# X23 复核：公开仿真网络上的锚点增量迁移

[实验协议](X23_PROTOCOL.md)先于后段测试确定；研究对象是两个公开权重网络，不复刻第三方论文整套指标或所有推演规则。所有文件名中的 `tf` 代表 Transformer，`sl` 代表 Social-LSTM，`phase` 代表动作感知增量，`pool` 代表普通增量，`hold` 代表同一刷新时刻直接复用。`live` 按当前状态每帧都运行完整网络。

## 复核计时与表格

从仓库根目录执行（Python 3.9+，NumPy；绘图另需 pandas 和 Matplotlib）：

```bash
python scripts/check_x23.py docs/measured_results/x23/raw outputs/x23-check
python scripts/plot_x23.py outputs/x23-check outputs/x23-fig
```

若使用桌面研究包，在解压目录执行 `python scripts/check_x23.py run recheck --traces`。该操作额外检查 48 份学生权重的校验信息，从 8 份逐点轨迹重算全部偏移、尾部和录像误差。不会执行任何模型代码。`ref` 是逐帧参照，`truth` 的六列依次为位置、速度和目的地（各两维）。每帧按实际在场 ID 升序排列，`valid` 只标记上一帧也在场的行人。绝对位移为二维欧氏距离，`video_m` 与真实位置比较，`mm` 等只和教师比较。均值按种子、再按四个场景等权；p95/p99 是各次分位数的均值，`worst_mm` 为实际最大值。

## 重跑实验

在单张 RTX 3090 上使用 PyTorch 2.3.0a0+6ddf5cf85e.nv24.04、CUDA 12.4、Python 3.10。先从项目根目录进入全新工作区，不要在已有结果目录重复执行。上游仅需两个定义文件、四个 `obsmat.txt` 和八个 leave 权重；上游数据与教师权重不在本仓库中转发。

```bash
base=$PWD
work=$(mktemp -d)
git clone --filter=blob:none --no-checkout https://github.com/vmahzoon76/DL-Crowd-Sim.git "$work/upstream"
cd "$work/upstream"
git checkout d87cb2e7fa9a39fb1a19148fe3c4c05317450823 -- src/Model/S-LSTM.py src/Model/transformer_leave_one_out.py 'Datasets/*/obsmat.txt' 'models/*/baseline/*_leave.pth' 'models/*/transformer/finetuning/*_leave_one_out.pth'
cp "$base"/src/transfer/x23_*.py .
bash "$base/scripts/run_x23.sh" all
python "$base/scripts/check_x23.py" run check --traces
```

`x23_core.py` 仅载入核验过的原作者类与网格函数，权重按 `weights_only=True` 严格加载；不执行上游训练入口。实验中工作区通过 `git archive` 准备；保留工作区中实际执行的脚本版本，跨操作系统换行会影响文件指纹。`pilot.json` 中的单帧图回放计时仅用于初筛，不能和整段加速相乘。

`timing.csv` 记录预热与正式计时，`graph_setup_seconds.csv` 记录各组图的初始化、三次预执行与捕获开销，复用已生成的图后才开始稳态计时。历史库构建时间按教师计一次，`fit.csv` 中相同 `bank_s` 不可逐行求和。完整测试覆盖 8 个网络-场景组合；不把五个进程和三个训练种子视作新的独立场景。

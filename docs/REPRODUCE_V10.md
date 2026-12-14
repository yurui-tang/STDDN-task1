# 任务一复现与材料索引

## 离线复核

在含 Git 历史的仓库根目录执行以下命令。核验脚本使用 Python 标准库，绘图另需 Matplotlib、NumPy 和中文字体。

```bash
python scripts/verify_v10.py
python scripts/tables_v10.py
python scripts/plot_v10.py
```

核验包括源文件 SHA256 与 Git 历史的对应关系、各组训练权重和输入摘要配对、独立进程一致性、每一个实际刷新时刻、边聚合和节点更新等调用次数、分段加权误差还原、扩散推理随机状态和未来观测扰动检验。脚本对 SPDiff 核验本仓库接入文件，上游网络和数据保留原始哈希。原始资料分别在 [V8](measured_results/v8/)、[V9](measured_results/v9/) 和 [V10 及后续](measured_results/v10/) 中。`summary.json` 保留全精度汇总。重绘图可能受字体或绘图库版本影响。

## STDDN 运行环境

本次使用 RTX 3090，PyTorch 2.3.0a0+6ddf5cf85e.nv24.04，CUDA 12.4，FP32，单场景、批量 1。服务器实验目录为 `/root/STDDN_v8_dec14`、`/root/STDDN_v11_dec14` 和 `/root/STDDN_cold_dec14`。各自的 `env_task1.sh` 会切到原实验目录。复跑时使用新的副本和新的输出目录，避免覆盖首次测量。数据、预处理缓存和模型由恢复工程提供。`records/` 保存个人历史网络权重。原始四个检查点放在 `experiments/{gc,ucy,eth,hotel}_10/train/best_model.pth`。

在具有相同数据与依赖的独立工程中使用 `src/stddn` 的代码，保持 `data`、`data_origin`、`dataset_built` 与 `experiments` 可用。下方 `$REPO` 指向本仓库绝对路径。默认的原训练和仿真接口未改动。若只想复测一种方法，使用独立的 `benchmark_topology.py` 入口。

```bash
mkdir -p records diagnosis
for d in gc ucy eth hotel; do
  python transport_v8.py "$d" "records/${d}_830.pt" --seed 830 --steps 2400
done
python -m unittest test_response test_depth test_clock_v6 test_interval_v7 test_state_v7 test_training_reuse
bash "$REPO/scripts/reproduce_v10.sh" all
bash "$REPO/scripts/reproduce_response.sh"
for d in gc ucy eth hotel; do
  python diagnose_v11.py "$d" "diagnosis/$d.json"
done
bash "$REPO/scripts/fixed12.sh"
bash "$REPO/scripts/check_cold.sh"
```

训练与基准按顺序运行，计时阶段不要同时运行另一项 GPU 实验。每进程每方法各预热一遍完整场景，随后轮换顺序计时两次。计时边界是准备好独立的场景批次后到仿真输出同步结束，包含图捕获、缓存初始化、解码和积分，不含磁盘加载、训练、离线打分及构造输入副本。四个开发场景和十个扩展片段的主计时各用三进程，额外种子和入场空槽对照各用单进程。不同实验组的计时保留在各自组内。主比较使用同一份观测注入规则，`entry` 仅在行人首次出现或重新进入时注入，`window` 允许数据指定的整段观测窗。训练和推理数据路径由 `configs/data_configs` 指定。

## 代码版本和证据位置

| 实验 | 版本 | 记录目录 |
|---|---|---|
| 首轮逐帧一致性和消融 | `fba6a6f` | `pilot` |
| 三进程复测、额外十段、旧版入场协议、训练种子 | `d899aa9` | `confirm`、`extra`、`entry`、`seeds`、`fits` |
| 条件导数、消息置零和统一周期 | `2920d72` | `tangent`、`fixed12` |
| 两种观测协议的输入扰动 | `4470eb6` | `diagnosis` |
| 入场空槽回退 | `4707dbc` | `cold` |
| SPDiff 配对推理与额外对照 | `d899aa9`、`4470eb6` | `spdiff`、`spdiff11` |

服务器上运行的 `transport_v8.py` 对应 `e9a66a4`。为接入 SPDiff，仓库后续版本在缺少 `grid_size` 的配置上使用单参数加载器。STDDN 的四份配置均显式提供 0.2，两版在此使用相同的参数。部分恢复文件有 CRLF 和 LF 换行差异，校验时仅允许相应的换行变化。`pilot` 没有分支调用计数，使用 `confirm` 的分支记录。输出 JSON 中的 `full` 一列在未调用旧路径时是 `live` 的引用，计时须读取 `samples`，避免把引用算作另一次实验。

## SPDiff

项目沿用 [上游固定版本](https://github.com/tsinghua-fib-lab/SPDiff/tree/ee3c9f1418452024008bf0140a960e0c61f94057)。本轮在 RTX 3050 Laptop、PyTorch 2.11.0+cu128、CUDA 12.8 上使用现有 `gc_multi300.pt`、`ucy_multi300.pt` 及各自轻量编码器。先运行旧的训练流程可重新获得同配置检查点，跨设备重训结果不保证哈希相同。推理每方法先预热至多六个物理步，再计时一遍整场，共三个噪声种子。各方法的生成顺序及随机数消费量配对，计时保留去噪和物理闭环，不含评分。两组都使用批量计算扩散时间条件的优化版本作为逐步参考。

```bash
bash scripts/reproduce_spdiff.sh /tmp/spdiff_new_run
bash scripts/transfer_v10.sh /tmp/spdiff_new_run
```

本地 `outputs/v8_spdiff` 保存上游代码及两份试训权重，`outputs/v8_weights` 保存 12 份 STDDN 轻量历史权重和两份 SPDiff 轻量历史权重。原始数据和模型没有上传到 GitHub。没有这些外部资源时，仍能按第一节重算表格并核对记录，无法仅凭 Git 仓库重新进行完整 GPU 推理。

本机 `outputs/paper_models/` 另存四份 STDDN 主模型、两份 SPDiff 试训模型及十四份轻量历史网络。20 份权重逐份与实验元数据的 SHA256 一致。完整清单见同目录的 `sha256.json`。

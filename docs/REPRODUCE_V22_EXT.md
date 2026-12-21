# V22 补充实验：原始证据与复核方法

所有相对路径从压缩包的 `source` 目录起算。`../evidence` 是独立留存的原始记录，不是调参目录。只复核数字不需要显卡。若从 GitHub 获取代码，需另外使用私有证据包。不要把包含上游权重或轨迹的包公开发布。

## A. 只从原始输出复核

使用 Python 3.9+、NumPy、pandas、Matplotlib。从解压后的 source 目录执行以下一行可重算全部结果表；目标目录必须还不存在。脚本会比对正式表格、冻结教师、原始轨迹、种子、运行次数、刷新时刻、样本库与统计口径。复核不运行 CUDA，也不解包执行权重文件。

```sh
python -X utf8 scripts/ext_verify.py ../evidence ../check
```

如只想逐项复核，可改用下面这组命令（不需要同时运行两套）：

```sh
python scripts/ext_behavior.py ../evidence ../check external
python scripts/ext_events.py ../evidence ../check external
python scripts/ext_behavior.py ../evidence ../check original
python scripts/ext_events.py ../evidence ../check original
python scripts/ext_audit.py ../evidence ../check
python scripts/ext_control.py ../evidence ../check
python scripts/ext_route_audit.py ../evidence ../check
python scripts/ext_sensitivity.py ../evidence ../check
python -X utf8 scripts/ext_plots.py ../check ../check/figures
```

`external` 是已经锁定的 ETH 教师在外部 12 个留出时段、三个训练种子、两种观测协议下的原始轨迹。`original` 是这次补跑的四个教师各自的原始验证段。两组不可拼成新的独立测试集。两份 behavior 表的 `mm` 用预测区间内目的地补齐的轨迹，`common_mm` 是与逐帧参考共同在场时的偏移，`peak_mm` 是共同点最大值。`early_mm` 和 `late_mm` 是按录像时间分半的描述，不代表同一行人的误差增长率。

- `density1`：1 米正方格，按时刻累加各格人数绝对差，再除以参考有效人帧数，对原点和斜移半格的结果平均。0.5 和 2 米用于尺度敏感性检查。这一 L1 比值可大于 1，不是误分类率。
- `flow_abs_bins`：在两个坐标轴方向分别以预测区间内标签坐标中位数固定一条横截线，仅作为事后计分工具。前后帧都在场且在预测掩码内的同一个人发生跨线时计一次；按秒、轴及方向统计绝对计数差之和。`flow_ref` 是逐帧参考的过线次数。无跨线时相对量留空。不代表真实闸机或出入口客流。
- `events`：所有五个对照共同在场的预测点，0.5 米内记为近距离，`xor` 是两种判定不一致的人对帧数。busy 指当前文件中共同可见人数达到非空帧第 75 百分位及以上，并非由场地面积定义的高密度。三个种子重复使用同一录像。
- `live`：原逐帧计算路径。`features_8`：每八帧整块复用。`fused`：与新方法共用融合空间算子和折叠后的解码接口，但每帧重算历史。`hold`：只冻结历史，无补偿。`pool`：均匀重放。`birth`：短历史强化。`phase`：V22。`dd`：按 Habibian 等的相邻帧递推方式做的分支适配。未带周期的后三种对照默认周期为 8。`fused` 和 `live` 使用不同浮点计算顺序，不能假设逐位相同。
- `samples`：每一行是一次整段同步推理，正式计时与预热各 800 行，计时不包含离线建表和评分。`timing`：每个场景、协议、方法的五个进程中位数。`macro`：八个单元的中位数等权平均，再做时间比。`budget`：统一周期下的平均偏移约束和最差单元约束分别筛选，none 表示五个周期均不达标。不按场景事后挑选周期。`quality`、`versus`：区分固定 1901 的时钟扫描与三种子 K=8 的比较。
- `memory`：每个场景、观测方式和实现各起独立进程（64 个），只装当前实现，预热后清理缓存；base 在当前模型和公共仿真数据、预编译空间表已加载后测量。resident 为装入当前代理和离线折叠头后、模拟前分配量，peak 和 reserved 分别是 PyTorch 的分配与保留峰值（字节）。不涵盖驱动、其他进程或全部非框架分配。
- `offline`：原代理、原训练记录、交接样本库、拟合分别列出。旧 ETH 拟合日志与新计时边界不同，空值不是零；用 `replay_s` 单列复跑。原代理训练可能来自不同硬件。`component_sum_s` 是分项成本之和，不是从裸机开始的单次计时；不包含原教师训练、环境部署和全量搜索。`spdiff_fit` 与 `spdiff` 另列，不与 STDDN 加速比混算。

- `scratch`：双方随机初始化，比较配对轨迹，不将预热计时列入正式速度。`factor` 是后验 2×2 消融。plainiso、axis、phaseiso、phase 分别为同一优化器中的无改动、只改动作响应、只改交接采样、两项都改；正的 sampling 或 metric 表示偏移减少（mm）。interaction_gain 是在动作响应条件下增加交接样本的收益减去在各向同性条件下增加交接样本的收益，不是显著性检验。原 pool 另列，因为即使数学损失相同，浮点运算顺序和导出细节也可能略有不同。
- `after_injection`：用实际写回掩码，按距最近一次写回的物理帧数分档。只取 live、均匀、短历史、DD、V22 五者共同在场且需要预测的点。起点及之前的写回未记录，不填入最早一档。报告对非空实验单元等权。`leave_teacher_out` 为每次去除一套教师后的敏感性，不是独立数据或区间推断。
- `routing`：训练集第一段、window 条件，在一个进程内预热并测三轮，选较快路线。验证阶段复用既有配对计时，未另跑在线路由。`amortization`：种子 1901 各项秒数之和除以每段节省秒数后上取整。never 表示每段更慢，无法靠这一项收回离线时间。没有加入校准，因为固定 V22 无需选路。
- `training_screen`：原始 SPDiff 训练库 6 份均在 spout。UCY 第三段异常，见 sp.first.log。去掉训练历史或历史对中任何绝对值超过 1,000 的样本，同步剔除对应门控、断开不连续片段，保留原验证数据。折叠前后相邻输出差以 atol=3e-5、rtol=3e-4 验证。GC 首次运行即通过，未筛掉任何样本，沿用首次记录。`inputs/sp/transfer_v22.py` 是首版，`source/src/transfer/transfer_v22.py` 为含训练筛查与双精度离线折叠的复跑版。两版推理保持 FP32；不保证跨框架版本或重新导出后逐位相同。
- `memory_sequential_diagnostic` 是起点有漂移的顺序测试，禁止用于比较绝对峰值。`memory` 中每组峰值是独立进程单次测量；不是设备总显存。源代码中 4 份脚本在服务器结尾含有不同的换行字节，原始字节副本放在 `evidence/inputs/code`，执行和验证时优先采用这 4 份副本。

## B. 服务器上重新训练和测量

参考实测环境：Linux，RTX 3090，Python 3.10，PyTorch 2.3.0a0+6ddf5cf85e.nv24.04，CUDA 12.4，FP32，batch=1，需 nvcc。项目额外依赖包括 dill 0.3.8、easydict 1.13、setproctitle 1.3.3、tensorboardX 2.6.2.2。按各自机器配置 CUDA 库路径。缓存约 21 GB，由原始输入重建，不随包重复分发。只使用来自受信来源的模型与缓存。

```bash
cd source
bash scripts/rebuild_ext.sh /absolute/path/to/evidence /absolute/path/to/NEW_workspace
```

该入口从归档的冻结教师、初始代理和训练段历史库开始，不重训 STDDN 或 SPDiff 教师；会在新目录重建数据缓存。既有服务器本轮使用现成缓存，分阶段在独占的 GPU 队列执行；没有用全新容器做端到端环境重装测试。`docs/V22_EXTENSION_PROTOCOL.md` 给出实验设计。原始 V22 的选择流程和局限见 `docs/TASK1_V22.md`。使用后验分析时不可倒过来修改候选选择规则。

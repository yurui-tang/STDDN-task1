# V12 复核说明

本轮以 `9bfff7a` 为起点。[主报告](TASK1_V12.md) 给出单位、对照与适用范围。[方案时间线](V12_PROTOCOL.md) 区分试跑、主对照和看过结果后追加的检验。保留所有不利结果。

## 从已存档的数据复核

在仓库根目录运行以下命令，前两项仅使用 Python 标准库。重绘需 Matplotlib 和中文字体。

```bash
python scripts/verify_v12.py
python scripts/verify_v12_extra.py
python scripts/plot_v12.py
```

第一项复核主结果、扩展片段、Zara、方向干预与掩码统计，第二项复核强对照、精确历史、度数系数投影、残差诊断和 V13 决策。核对已记录的源码哈希、输入与权重标识、实际刷新帧、分段误差和计时重复。V13 依据已记录的误差重建每步选择，原始加速度向量未另存，无法从摘要独立重算均方根。`--save` 会重新生成各自的汇总文件。默认命令只读取文件并检查既有汇总。使用普通 Python，勿使用会关闭断言的 `-O`。对照记录按方法分别存储，`full` 若与 `live` 相同且无独立计时，来自评分代码为参考轨迹设置的别名。

## 环境与计时

GPU 为 NVIDIA GeForce RTX 3090，PyTorch 2.3.0a0+6ddf5cf85e.nv24.04，CUDA 12.4，Triton 3.0.0，FP32、batch 1。主场景的时间长度、行人槽数及起始帧依次为 GC (750,166,25)、ETH (5801,148,4350)、HOTEL (9031,63,7905)、UCY (676,107,25)。时间步 0.08 秒。[环境恢复说明](ENVIRONMENT_RECOVERY.md) 和[旧版依赖说明](REPRODUCE_V10.md)记载了数据、训练权重及 830 历史代理的依赖。Git 不存原始数据和模型文件，单独拉取仓库可复核归档结果。

计时范围从每次仿真输入副本和 CUDA 流准备完毕、设备同步之后开始，到仿真完成和同步结束。包括仿真内的缓冲区建立、图捕获、执行及返回轨迹。模型载入、初始批次复制、评分不计入。每次进程内的首轮含预热，后两轮轮换顺序。`main`、`extra`、`zara`、`controls`、`exact` 各三进程。`entry`、`factors`、V13 各一进程。`structure`、`residual`、`check` 只验证数值。初次试跑 `pilot` 不进入汇总。

14 段共 42 次建表记录，平均 10.43 ms，表大小 1792 至 7936 字节。相同权重可跨片段复用。若每次仿真都重新创建表，粗略加回后为 306.90 ms，超过 V11 的 301.40 ms。这只是建表增量估计，首次编译、加载和预热另计。原始 `samples` 含预热记录，不能直接当作冷启动对比。小幅时间差不作稳定提速承诺。

## 在 GPU 环境重新执行

在已有依赖的 Linux 仓库根目录，准备一个全新的输出目录。需要 `records/{gc,ucy,eth,hotel}_830.pt` 和对应的主干权重。数据和训练产物遵循旧版外部文件布局。每个结果文件使用排他创建，避免覆盖。

```bash
root=$PWD
out=$(mktemp -d)
echo "$out"
bash scripts/run_v12.sh "$out/confirmed"
bash scripts/test_v12.sh "$ZARA_INPUT" "$out/probes"
bash scripts/controls_v12.sh "$out/controls"
source "$root/src/stddn/env_task1.sh"
mkdir -p "$out"/{residual,exact,structure,feedback}
for d in gc ucy eth hotel; do
  python residual_v12.py "$d" "$out/residual"
  python feedback_v13.py "$d" "$out/feedback" 0
  for r in 0 1 2; do
    python exact_history_v12.py "$d" "$out/exact" "$r"
  done
  python structure_v12.py "$d" "$out/structure"
done
```

`ZARA_INPUT` 指向包含 `zara1.txt` 和 `zara2.txt` 的目录。原始文件来自 [Social-STGCNN 固定版本](https://github.com/abduallahmohamed/Social-STGCNN/tree/333d3a57b4d2705e129b21aefefa09c79b2b9ae1/datasets) 的 `zara1/test/crowds_zara01.txt` 和 `zara2/test/crowds_zara02.txt`。脚本校验原始文件 SHA256。原始轨迹、二进制缓存和外部权重未上传。

## 对应源码版本

- 主结果与附加录像由 `7d54a14` 运行。`verify_v12.py` 针对该批次固定了旧 `topology_v9.py` 的哈希。当前源码增加了可选的 `policy` 参数。无反馈时走原计算路径，补测的四个场景与存档主结果中 V11 和 V12 的偏移逐一相同。使用新源码的新测量会产生不同的源码摘要，需分别归档。
- V13 隔离运行目录对应 `685f42f`，只有配置文件保留 CRLF 换行。附加脚本从同一文件重建 CRLF 后验证该批次哈希。
- `controls` 对应 `7ddcf26`，`residual` 对应 `21049ff`，`exact` 对应 `829fb96`，`structure` 对应 `e31124c`。后续提交仅增加归档和复核代码。
- [21 项单测日志](measured_results/v12/tests.txt) 在 V12 主版本运行。四场景的 PyTorch 参考和 Triton 查表在随机样例中最大绝对差为 $4.77\times 10^{-7}$。周期 1 时完整输出与逐帧重算逐元素一致。在两种注入协议中扰动后半段五个状态张量，前半段输出保持不变。该检查不包括已知目的地和上游速度差分的来源，不能推出系统只依赖历史观测。

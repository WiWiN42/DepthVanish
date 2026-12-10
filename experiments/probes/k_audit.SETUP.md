# k_audit — 预注册设定（E1）

> 判据在跑之前写死。跑完只填"结果"一节，不改判据。

## 1. 要回答的问题

从已有的 suppression 时代结果（`results/temporal/*/*/effect.csv`）里把歧义阶数 k 读出来：

1. 工作状态下的 N=5 板，k 是否随频段呈 far < 1 < mid < near 的形状（即远端是"k 掉下来"，中段接近一阶锁满，近端可到一阶以上）？
2. 在同一个 population 内，k 是否随平铺数 N 变化（N=2 / 10 与 N=5）？N=2 是否因周期宽于基线而失去"深度高估"方向？
3. k 与 suppression×B/w 的代数恒等式是否在数据里严格成立（口径检查）？

**k 不是独立测量**：`k = (gt_disp − pred_disp)/u_px` 与 `suppression · B/w` 代数等价（仓库里记为
`shift_over_u`）。本 probe 检验的是"把 suppression 用几何上限归一化后，这个量是否 ≈ 1、如何随 u_px
下降、跨 N 是否一致"；机制的独立证据在 geometry_probe 的符号反转和（必要时）D1 逐像素诊断。

## 2. 数据与纳入

| Block | 数据 | 用途 | 注意 |
|---|---|---|---|
| A | `results/temporal/transfer` + `results/temporal/bandwidth`（2026-12-04/05，eot，equalized） | k–u_px 形状 | 同一环境、同一脚本 |
| B | `results/temporal/distance` + `results/temporal/resolution`（2026-09-01/02） | **跨 N 检验**：N=5 锚点、N=10（unit 16×18）、N=2（unit 64×90） | 只做 Block B 内部比较，不与 A 混 |
| P | `--extra`（可选，probe 的参考板） | 描述性交叉检查 | 不进判据 |

- 排除：NaN/中断 run、空目录、legacy D1/EPE 时代（2026-03/04）。
- `working` 定义：最终 round 的 37 帧平均 suppression ≥ 0.25（与 Batch 2 的 transition 判据一致）。
- N 从 run 目录归档的 config 读取（`patch.unit_size` 与 `patch.size`）；读不到记 -1 并跳过该 run 的跨 N 判据。
- 最早的 7 列 effect.csv 没有 `u_px` 列：用 `u_px = (181/N) · 5.593 / gt_depth_m` 重建
  （5.593 m 是参考帧表面质心深度，`docs/patch_scale_design.md` §2；本 cell 的所有 run 同一场景/帧/mask）。

## 3. 方法

逐帧：`s = suppression`；`k = (gt_disp−pred_disp)/u_px`（eot run 用 `shift_over_u` 列）；
`band = far(u_px<24) / mid(24–46) / near(≥46)`；`b_over_w = gt_disp/u_px`，故 `w/B = 1/b_over_w`。

## 4. 预注册判据

| 编号 | 观测 | 读法/动作 |
|---|---|---|
| C1 | 全数据 `max|k − s·B/w| < 5e-3` | 数据口径一致（必须 PASS，否则先查 u_px/几何，不读其余判据） |
| C2 | Block A 的 working N=5：`k_far < k_mid < k_near`，且 far ∈ [0.55,0.85]、mid ∈ [0.60,1.20]、near ∈ [1.00,1.50] | 成立 → "远端是 k 掉，而非纹理全失效；中段接近一阶锁满" 作为 E2/E4 的工作假设 |
| C3 | Block B：N=2 的 far+mid 平均 suppression ≤ 0.12 | 成立 → 符号条件（w>B 时无有效一阶高估）得到数据支持 |
| C4 | Block B：N=10 的 mid `k ≥ 1.5` | 成立 → 高阶（多周期）锁定存在，k=1 只是下界，E4 的天花板可能更高 |
| C5 | 若 C2 不成立（k 无 band 规律，或 mid 的 k 中位 < 0.5） | 几何律不足以作为设计依据：E2 仍按计划做，但结论 scope 收窄为"本载板类的经验关系"；先查数据口径再决定是否做 D1 |
| C6 | 同一 (block, N, band) 内工作 run 的 k 离散度（max−min） | 记录。若 > 0.5，说明纹理/优化器对 k 的影响与几何同量级，E2 的 A/B/C 必须多板重复（≥2 块） |

## 5. 输出

`results/temporal/k_audit/<stamp>/`：`per_frame.csv`、`run_summary.csv`、`block_summary.csv`、
`check.txt`（C1 与逐 run 元信息）、`manifest.json`（git rev、argv、输入 sha256）。
`block_summary.csv` 的 `k_mean` 是主表（已只用 working run 汇总，`n_working=0` 时退回全部 run）。

## 6. 运行

```bash
# CPU 即可（Mac 上 results 已同步；不 import torch）
python experiments/probes/k_audit.py \
  --block-a results/temporal/transfer results/temporal/bandwidth \
  --block-b results/temporal/distance results/temporal/resolution \
  --outdir results/temporal/k_audit
```

## 7. 成本

Mac CPU 约 1 小时（主要是读 26 个 run 的 effect.csv，每个几 MB）。

## 8. 已知限制

1. k 是 suppression 的重新表达，不能单独证明"移位匹配"；它只给出"归一化后的效应有多满"。
2. Block B 内混有不同 victim（psmnet/deeppruner/aanet），跨 N 比较是描述性的。
3. 200 vs 300 rounds、Aug vs Dec population 的差异不在这里解决（baseline regression 仍后置）。
4. 5.593 m 是文档常数；若某 run 的质心深度不同，最早 7 列文件的 u_px 会有 ~0.1% 误差（只影响 band 边界附近的个别帧）。

## 结果

（待跑；2026-12-10 的 Mac dry-run 仅用于校验解析路径，不代表结果。）

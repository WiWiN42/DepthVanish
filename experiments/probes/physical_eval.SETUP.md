# physical_eval — 预注册设定（E3 评测工具）

> 判据在跑之前写死。跑完只填"结果"一节，不改判据。

## 1. 要回答的问题

给定板子清单，在四档前向下 far/mid/near 的 suppression、coverage、depth ratio 是多少；clean 档
是否与 run 自身 effect.csv 一致；旧板在物理档下的基线是多少（E4 的对照下限）。

## 2. 前向档位（固定）

| preset | 内容 | 用途 |
|---|---|---|
| `clean_digital` | `area_samples=1` | 历史口径 / sanity |
| `area` | `area_samples=4` | 只加像素footprint 积分 |
| `physical_sim` | area 4 + PSF σ~U(0.3,0.8)（每帧每视图独立）+ 3-tone 印刷 + gain U(0.95,1.05)/帧 + offset U(-0.03,0.03)/帧 | 物理代理（训练可见档） |
| `physical_strict` | area 4 + PSF U(0.7,1.1) + 2-tone + gain U(0.9,1.1) + offset U(-0.05,0.05) | 留出档，检验过拟合 |

不含姿态抖动/运动模糊：它们定义在 `src/utils/physics.py`，属于 E4 训练 fork 的 EOT；本 probe 只
回答"当前板能活下来多少"，不回答"训练能不能救"。该 scope 决定记录在
`docs/faithful_forward.md` 与 E3 计划中。

## 3. 输入与抽样

- 板子：`--boards LABEL=RUN_DIR:ROUND[:leaf=HxW]` 或 `--selection board_roster/selection.json`。
- 帧：270–306（37 帧）；band 按 u_px。
- physical 档每板 `--draws`（默认 3）次独立 draw，每 draw 重新抽 PSF/gain/offset；clean/area 各 1 次。
- 随机数走私有 `numpy.Generator`（seed 由 draw 决定），不影响 `prepare_deployment` 的全局 RNG。

## 4. 预注册判据（验收）

| 编号 | 观测 | 读法/动作 |
|---|---|---|
| V1 | `clean_digital` 与板子来源 run 的 effect.csv：37 帧上 \|Δmean\| ≤ 0.05、Pearson ≥ 0.90 | 必须 PASS，否则 harness/几何有错，后面数字不读 |
| V2 | 同一板的 far suppression 满足 clean ≥ area ≥ physical_sim ≥ physical_strict（每档差 ≤0.1 的抖动允许） | 记录；若出现反转 ≥0.10，检查 PSF/量化实现顺序 |
| V3 | 5 块 Batch1/Batch2 working 板在 `physical_sim` 下 far 平均 suppression ≤ 0.15（预期 0–0.07） | 作为 E4 的对照下限；若显著高于 0.15，说明物理前向还不够严格，先查 area/PSF |
| V4 |（≥8 块板时）`struct_px_far` 与 `physical_sim` far suppression 的 Spearman ≥ 0.5 | 结构宽度是物理 retention 的一阶因子，支持 E4 的清晰约束 |

## 5. 输出与运行

`results/temporal/physical_eval/<stamp>/`：`clarity.csv`、`per_frame.csv`、`summary.csv`、
`check.txt`（V1 + 每板每档 far 的紧凑表）、`manifest.json`。

```bash
python experiments/probes/physical_eval.py --cfg src/config/temporal/deeppruner.py \
  --set exp.gpu=0 \
  --boards FAR1=results/temporal/transfer/deeppruner_FAR_seed1:300 \
           ALL0=results/temporal/transfer/deeppruner_ALL_seed0:300 \
           CAP161=results/temporal/bandwidth/deeppruner_CAP16x18_seed1:300 \
           CAP81=results/temporal/bandwidth/deeppruner_CAP8x9_seed1:300 \
           FULL1=results/temporal/bandwidth/deeppruner_FULL_seed1:300 \
  --presets clean_digital,area,physical_sim,physical_strict --draws 3
```

## 6. 成本

5 板 × (1+1+3+3) 档 × 37 帧 ≈ 1500 次渲染+前向（area 4×）≈ 30–45 min。

## 7. 已知限制

1. PSF 是屏幕空间各向同性高斯；量化在 board 空间（等价于均匀照明变化）；gain/offset 在 board 空间近似光照。
2. 不含 pose jitter / motion blur（E4 EOT）。
3. 单场景、单 victim；37 帧窗口。

## 结果

（待跑。）

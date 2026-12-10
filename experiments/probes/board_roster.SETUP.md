# board_roster — 预注册设定（E2.0）

> 判据在跑之前写死。跑完只填"结果"一节，不改判据。

## 1. 要回答的问题

E2.1 需要一块"强信号仪器"（far suppression 不能在地板上）才能测几何律；但用户目测认为训练后期
的板子已经失去论文版那种清晰可打印的结构。本 probe 把两件事同时量出来，再按固定规则选板：

1. 当前 population 的训练板，随优化进行"效果 vs 结构宽度"的 trade-off 有多大？
2. 8 月 era 的 DeepPruner equalization run（用户目测早期轮次接近论文纹理）里，是否存在
   "既有效（far suppression ≥0.15）又物理可分辨（struct_px_far ≥2）"的候选？
3. 把训练板限制到更粗的 leaf 网格（8×9/6×7/4×5）后，效果还剩多少、结构宽度到多少？
4. 在物理 preset 下（面积积分 + PSF + 3-tone 量化 + 光照），retention 是否随结构宽度单调？

## 2. 候选集（固定）

| 标签 | run | rounds | 说明 |
|---|---|---|---|
| `FAR1` | `results/temporal/transfer/deeppruner_FAR_seed1` | 70,150,300 | far-only 训练，当前 population，有 `_unit.npy` |
| `CAP81` | `results/temporal/bandwidth/deeppruner_CAP8x9_seed1` | 150,300 | 72 参数 leaf 板 |
| `EQDP` | `results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED` | 20,40,60,100,200 | 8 月 era（高 population），只有 `_unit.jpg`；用户目测早期轮次接近论文纹理 |

每个候选再乘 leaf ∈ {full, 8×9, 6×7, 4×5}（`leaf_restrict` = 块平均到 leaf 网格再最近邻上采样，
等价于把板子限制到该 leaf 的板空间）。

## 3. 方法

- 几何：一次 `prepare_deployment(patch_scale=1.0)`，37 帧窗口 270–306，帧缓存打开。
- clean 前向：点采样（历史口径），每板评分 37 帧；far/mid/near 按 u_px 分带。
- clarity（board 空间，来自 unit）：std、tone_share、bright_frac、flat_frac、edge、
  `struct_board_px`（亮区游程中位数）、`struct_px_far = struct_board_px · z_ref/14.5`
  （部署约定：1 board px = 参考帧 1 image px；14.5 m 处 1 board px = z_ref/14.5 image px）。
- physical preset（只对选中板，`--physical-draws` 次独立 draw）：
  `area_samples=4, psf=U(0.3,0.8), quant_levels=3, gain=U(0.95,1.05), offset=U(-0.03,0.03)`。

## 4. 预注册判据（观测，不是选择规则）

| 编号 | 观测 | 读法/动作 |
|---|---|---|
| R1 | `FAR1` 的 `struct_px_far` 随 round 下降（70 > 150 > 300）且 far suppression 上升 | 确认用户观察：数字最优解与物理清晰度是 trade-off；E4 必须加清晰约束（leaf 上限/early stop） |
| R2 | `EQDP` 的 round 20–60 中存在 `struct_px_far ≥ 2` 且 far suppression ≥ 0.15 的候选 | 存在"物理候选"；把它纳入选中集。若不存在 → 当前训练族没有物理候选，E2.1 的 instrument 只能是数字板，物理趋势留 E4 |
| R3 | 选中板的 physical far suppression 与 `struct_px_far` 的 Spearman ≥ 0.5（≥6 块时） | 结构宽度是物理 retention 的一阶因子（与 carrier ablation 的 lowpass 结果一致）；E4 的清晰约束有依据 |
| R4 | 选中集内同时存在 far≥0.30 的强板与 struct@far≥2 的清晰板 | E2.1 可以同时测几何律（强板）与物理趋势（清晰板）；否则 E2.1 只用强板，物理部分降级为描述性 |

## 5. 选择规则（决定 E2.1 的输入，先于 physical 读数固定）

1. 效果门槛：far band 平均 suppression ≥ 0.15；
2. 取 far suppression 最高的 2 块（强仪器）；
3. 在其余里取 `struct_px_far` 最大的 2 块（清晰仪器）；
4. 在其余里取 EQDP 中 far suppression 最高的一块（用户指定）；
5. 去重，最多 `--select-max`（默认 8）块；写 `selection.json`。

## 6. 输出与运行

`results/temporal/board_roster/<stamp>/`：`candidates.csv`（主表：效果 vs clarity）、
`clean_per_frame.csv`、`selection.json`、`physical_per_frame.csv`、`physical_summary.csv`、
`check.txt`（含与 run 自身 effect.csv 的 sanity）、`manifest.json`、`roster.png`。

```bash
python experiments/probes/board_roster.py --cfg src/config/temporal/deeppruner.py \
  --set exp.gpu=0
```

## 7. 成本

候选 40 块 × 37 帧 ≈ 1500 次渲染+前向（点采样）≈ 25–35 min；选中 8 块 × 37 帧 × 1 draw
（area 4×）≈ 10–15 min；合计 < 1 GPU-hour。

## 8. 已知限制

1. EQDP 是 8 月 era 的不同 population，只作候选/描述，不与 Dec population 做数字比较。
2. `_unit.jpg` 是 8-bit 有损；`leaf_restrict` 是后处理近似（不是重新训练）。
3. 单场景、单 victim（DeepPruner）。
4. physical preset 不含 pose jitter / motion blur（见 `docs/faithful_forward.md` 的 scope 决定）。

## 结果

（待跑。）

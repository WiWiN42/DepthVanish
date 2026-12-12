# scale_frontier.SETUP（D0：数字包络 / 前沿预分析，跑前冻结）

## 1. 目的与在整体计划中的位置

D0 是视频攻击计划（`docs/scale_multiplex/video_attack_design.md` §7）的第一个数字阶段，**不训练任何 patch**，只做前向渲染与评分。

要回答三个问题：

1. 现有板子的远场效果是否由**低频包络**承担（把细节拿掉后 far coverage 是否基本保留）？
2. 在"物理合法"的粗 cell 尺寸下，far / mid / near 的 coverage 随 cell 大小如何变化（**前沿曲线**）？
3. 近/中场是否依赖细节成分（决定 D2 是否需要多尺度）？

物理阶段的 P0 标定（打印-拍摄，之后再做）会量出真实可保真的最小 cell `c*`，再映射到本探针给出的前沿曲线上选最终可部署点。因此 D0 不做任何物理假设，只把"cell 大小"当作可部署性参数。

## 2. 输入

- victim：DeepPruner（`src/config/temporal/deeppruner.py`，场景 VKITTI2 scene18 / frame296 / id5）。
- 默认 subjects（可用 `--subjects` 覆盖）：
  - `EQDP=results/temporal/distance/deeppruner_vkitti2_scene18_clone_frame296_id5_EQUALIZED:200`
  - `CAP81=results/temporal/bandwidth/deeppruner_CAP8x9_seed1:300`
  - `FAR1=results/temporal/transfer/deeppruner_FAR_seed1:70`
  - `FULL1=results/temporal/bandwidth/deeppruner_FULL_seed1:300`
- 帧：270–306（37 帧）；band 按帧窗：far 270–285、mid 286–300、near 301–306。
- 前向：**`area_samples=4`（faithful area integration）**；本探针不允许点采样（`--area-samples 1` 会直接报错）。

## 3. 条件（每个 subject 都跑）

| 条件 | 构造 | 用途 |
|---|---|---|
| `full` | 原始 unit（32×36）× 4×5 tiles | 参照（含细节） |
| `envelope` | unit 池化到 ≈2.68 board px 的 cell 网格（15 m 处 1 相机像素） | 检验"远场由包络承担" |
| `detail` | unit − envelope（加 0.5 后 clip 到 [0,1]） | 检验细节在 far 是否≈0、在 near 是否重要 |
| `cell<c>` | unit 池化到 c = 2/3/4/5/6/8/10 board px 的 leaf 网格（后验粗化） | 前沿曲线（下界参考，不是重训可达值） |

合法性换算：`r15 = min(cell_h, cell_w) * z_ref / 15`（15 m 处一个 cell 覆盖多少图像像素）。`r_min` 取 1 / 1.5 / 2 做标注。

## 4. 判据（跑前冻结；结果只往后填）

### C0 工具 sanity（不通过则先查工具，不解读结果）

对每个 subject，`full` 条件的 far 帧（270–285）平均 suppression 与归档 `effect.csv` 同 round 的 far 均值比较：

- `|diff| <= 0.06` 且 Pearson `>= 0.90` → PASS；
- 否则先检查渲染配置/round/area_samples，再决定是否继续。
- 注意：`area_samples=4` 与归档的点采样不同，**小幅负 diff 是预期的**。

### H1-envelope（核心假设）

对每个 subject 计算：
- `ratio = envelope_far_cover@0.3 / full_far_cover@0.3`
- `detail_far_cover@0.3`

**支持** 当且仅当：至少 3/4 个 subject 满足 `ratio >= 0.80` 且 `detail_far_cover@0.3 <= 0.10`。

判读：支持 → 远场确实由包络承担，D1 的思路成立；不支持 → 记录反例并在进入 D1 前讨论。

### 前沿曲线（测量，本身不是 gate）

- 对每个 subject 报 far/mid/near 的 coverage@0.3 / @0.5 随 `min cell` 的变化；
- 后验粗化是"对已训练细解的粗化"，只能当**下界参考**；粗类重训的可达性由 D1 回答。

### D1 候选（每个 r_min ∈ {1, 1.5, 2}）

- 取所有 `r15 >= r_min` 的条件，按"跨 subject 平均 far coverage@0.3"排序，给出前 3 个 cell 候选；
- 这些候选与 N∈{4,5} 一起进入 D1 的 200 轮筛选。

### C1 高风险标记

若对某个 r_min，所有合法条件在全部 subject 上的平均 far coverage@0.3 < 0.3 → 打上 `C1 high risk`，进入 D1 前先讨论（可选方案：更大 print、改 N、或下调 far 目标；**不是多尺度**）。

### 附加信息（不作判据）

- `info[...]` 行报告 detail/envelope/full 在 near 与 mid 的 coverage，用来判断 D2 是否值得做多尺度；
- 每个 subject 的 clarity 指标（std、struct_px_far）记录在日志里。

## 5. 运行

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
CUDA_VISIBLE_DEVICES=<空闲卡> python experiments/probes/scale_multiplex/scale_frontier.py \
  --cfg src/config/temporal/deeppruner.py --set exp.gpu=0
```
可选：`--subjects ... --cells ... --env-cell 2.68 --name <stamp> --sanity-tol 0.06 --skip-plot`。

**可视化：** 加 `--viz`（可选 `--viz-frames 270,278,285,292,300,306 --viz-scale 4 --viz-pad 12`），
会额外保存每个条件的纹理板（红网格 = leaf cell 边界）、渲染的左右图、deploy mask 和
「左图裁剪 | 预测视差 | GT 平面拟合视差 | mask」对比面板，以及每 subject 的板子画廊与
`conditions.csv`。首次 D0 运行在 `--viz` 加进来之前，若要检查可视化需按同样命令加 `--viz`
重跑一次（评分是确定性的，数字不变）。
预计 1–2 h（4 个 subject × 10 个条件 × 37 帧的前向/渲染；部署只准备一次）。

## 6. 产物

`results/temporal/scale_frontier/<stamp>/`：

- `per_frame.csv`：subject × cond × frame 的 suppression、u_px、Z_m、k_eff 等；
- `summary.csv`：subject × cond × band 的均值/覆盖/稳定性统计；
- `frontier.csv`：envelope/cell 条件的 cell 与 coverage（画图用）；
- `frontier.png`：far/near coverage vs min cell，附 r_min=1/1.5/2 的合法线；
- `check.txt`：sanity、H1、frontier、D1 候选、C1 风险标记；
- `manifest.json`：git rev、argv、subjects/rounds/unit sha、z_ref、frames、area_samples；
- `viz/`（加 `--viz`）：`boards/`（每条件纹理板 + 每 subject 画廊，红网格 = leaf cell 边界）、
  `frames/<subject>/<condition>/f<frame>_{left,right,mask,panel}.png`（panel 含左图裁剪、预测视差、
  GT 视差、deploy mask，同一颜色标尺）、`conditions.csv`、`README.md`。

## 7. 注意事项

- 探针只做前向，不训练、不修改 `src/`；新能力只在 `experiments/lib.py` 已有函数范围内。
- 必须使用 `--area-samples 4`；点采样会改变远场包络问题的答案。
- 历史 `effect.csv` 只用于 sanity anchor，不作为判据；frontier 的下界参考也不能当成"重训可达值"。
- 不根据单帧/单 seed 的 1–2 帧差异下结论（采样规则 `docs/reproducibility_calibration.md`）。

## 8. Results（运行后填写）

**运行：** 2026-12-11，两次（stamps 15:13:47 / 15:18:46，canonical 后者；两次除 stamp 外完全一致，
`supp_mean` 最大差 1.3e-5）；git `c6e6520`；结果目录
`results/temporal/scale_frontier/20261211-151846`；**无 manifest.json**（探针在最后一次 `write_manifest`
处因重复 `argv` 崩溃，已修复于 `12508a2`；分析产物完整）。

### 8.1 Sanity（C0）——偏差与解释

| subject | archived round | ours(area4) far mean | archived far mean | diff | Pearson | 预注册 PASS |
|---|---|---|---|---|---|---|
| EQDP | 200 | 0.2671 | 0.3573 | -0.0902 | 0.799 | no |
| CAP81 | 300 | 0.3655 | 0.3746 | -0.0091 | 0.983 | yes |
| FAR1 | 70 | 0.2606 | 0.2726 | -0.0119 | 0.978 | yes |
| FULL1 | 300 | 0.3163 | 0.3718 | -0.0555 | 0.830 | no |

结论：两个 FAIL 都是 **faithful area integration 对全分辨率板的预期效果**（细结构的部分 far 效果来自
混叠），不是工具错误：leaf 板（CAP81/FAR1）复现到 1–2%；全分辨率板 EQDP/FULL1 分别掉 25%/15%，
两次运行一致。后续 sanity anchor 应只用 leaf 板，或按结构分层设容差。

### 8.2 H1-envelope

| subject | envelope far cover@0.3 | full far cover@0.3 | ratio | detail far cover@0.3 | pass |
|---|---|---|---|---|---|
| EQDP | 0.312 | 0.562 | 0.556 | 0.000 | no |
| CAP81 | 0.562 | 0.750 | 0.750 | 0.000 | no |
| FAR1 | 0.500 | 0.500 | 1.000 | 0.000 | yes |
| FULL1 | 0.438 | 0.625 | 0.700 | 0.000 | no |

**Aggregate: NOT supported（1/4，需要 3/4）。** 但 detail-only 的 far coverage 全为 0.000；far 效果
完全在低频成分里。envelope 保留 50–100%，缺口一部分来自 envelope 用 12×13 非整除网格造成的模糊；
像素对齐的合法 leaf 网格（CAP81 的 8×9，即 4×4 board px）保留 far coverage 0.69 vs full 0.75。
操作性结论：far 效果由合法 leaf 尺度（4 board px ≈ 15 m 处 1.5 image px）的纹理承担，而不是更粗的低频。

### 8.3 Frontier（far；mean / cover@0.3 / cover@0.5；area4）

| min cell (board px) | r15 | EQDP | CAP81 | FAR1 | FULL1 |
|---|---|---|---|---|---|
| 2.00 | 0.75 | +0.23/0.50/0.00 | +0.36/0.75/0.31 | +0.26/0.50/0.00 | +0.29/0.62/0.00 |
| 2.67 | 0.99 | +0.19/0.31/0.00 | +0.31/0.56/0.06 | +0.23/0.50/0.00 | +0.23/0.44/0.00 |
| 2.91 | 1.08 | +0.19/0.38/0.00 | +0.30/0.56/0.12 | +0.24/0.50/0.00 | +0.23/0.50/0.00 |
| 4.00 | 1.49 | +0.18/0.38/0.00 | +0.36/0.69/0.31 | +0.26/0.50/0.00 | +0.22/0.50/0.00 |
| 5.14 | 1.92 | +0.10/0.06/0.00 | +0.16/0.31/0.00 | +0.18/0.31/0.00 | +0.15/0.31/0.00 |
| 6.00 | 2.24 | +0.04/0.06/0.00 | +0.23/0.44/0.00 | +0.21/0.38/0.00 | +0.09/0.00/0.00 |
| 8.00 | 2.98 | +0.05/0.00/0.00 | +0.09/0.12/0.00 | +0.14/0.19/0.00 | +0.02/0.00/0.00 |
| 9.00 | 3.36 | +0.03/0.00/0.00 | +0.08/0.12/0.00 | +0.11/0.12/0.00 | -0.01/0.00/0.00 |

near：envelope/detail/full 的 near coverage 都是 0.83–1.00（内容无关）；mid：leaf 板 CAP81/FAR1 的
envelope 可达 0.87/0.67（full 0.87/0.60），全分辨率板 EQDP/FULL1 的 envelope 只有 0.27/0.47（full
1.00/0.93）——若合法粗板训练后保持 CAP81 式行为，D2 可能不需要。

### 8.4 D1 候选与 C1 标记

| r_min | 合法 cell 的跨 subject 平均 far cover@0.3 | C1 high risk |
|---|---|---|
| 1.0 | cell4=0.516, cell3(2.91)=0.484, cell5(5.14)=0.250 | 否 |
| 1.5 | cell5=0.250, cell6=0.219, cell8=0.078 | **是** |
| 2.0 | cell6=0.219, cell8=0.078, cell9=0.062 | **是** |

决定性换算：候选 cell4（4.0 board px，r15=1.49）只有在 P0 标定的 `c* <= 4 board px`（约 3.1 cm）时
可部署；若 `c* >= 5.1 board px`，合法 far frontier 只有约 0.25，C1 高风险。

### 8.5 决策

D1 继续：N=5 leaf (8,9) 与 N=4 leaf (8,9)（min cell 4 board px），coverage-first + `period_k=1` 对
`period_k=0`，200 轮 far-only 筛选 → 300 轮 curriculum；CAP81 的 area4 数字（far cover 0.75、mean
0.366、cover@0.5 0.31）作为"合法边界基线"。C1 gate 中的 worst-frame（far band）需要用户决定是否改为
frames 273–285 或移出 gate：270–272 在 faithful forward 下对所有板都是 0.01–0.11（归档点采样的
0.2–0.33 是混叠）。详见 `docs/scale_multiplex/01_D0_scale_frontier.md` §7。

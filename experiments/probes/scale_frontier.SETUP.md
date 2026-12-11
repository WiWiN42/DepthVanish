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
CUDA_VISIBLE_DEVICES=<空闲卡> python experiments/probes/scale_frontier.py \
  --cfg src/config/temporal/deeppruner.py --set exp.gpu=0
```
可选：`--subjects ... --cells ... --env-cell 2.68 --name <stamp> --sanity-tol 0.06 --skip-plot`。
预计 1–2 h（4 个 subject × 10 个条件 × 37 帧的前向/渲染；部署只准备一次）。

## 6. 产物

`results/temporal/scale_frontier/<stamp>/`：

- `per_frame.csv`：subject × cond × frame 的 suppression、u_px、Z_m、k_eff 等；
- `summary.csv`：subject × cond × band 的均值/覆盖/稳定性统计；
- `frontier.csv`：envelope/cell 条件的 cell 与 coverage（画图用）；
- `frontier.png`：far/near coverage vs min cell，附 r_min=1/1.5/2 的合法线；
- `check.txt`：sanity、H1、frontier、D1 候选、C1 风险标记；
- `manifest.json`：git rev、argv、subjects/rounds/unit sha、z_ref、frames、area_samples。

## 7. 注意事项

- 探针只做前向，不训练、不修改 `src/`；新能力只在 `experiments/lib.py` 已有函数范围内。
- 必须使用 `--area-samples 4`；点采样会改变远场包络问题的答案。
- 历史 `effect.csv` 只用于 sanity anchor，不作为判据；frontier 的下界参考也不能当成"重训可达值"。
- 不根据单帧/单 seed 的 1–2 帧差异下结论（采样规则 `docs/reproducibility_calibration.md`）。

## 8. Results（运行后填写；运行前保持为空）

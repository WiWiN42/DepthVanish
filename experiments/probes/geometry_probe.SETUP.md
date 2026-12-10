# geometry_probe — 预注册设定（E2.1）

> 判据在跑之前写死。跑完只填"结果"一节，不改判据。

## 1. 要回答的问题

周期贴片的错匹配后果是解析的：若网络锁到第 k 个相邻周期，`suppression = k·w/B`
（w = 一个 tile 的物理宽度，B = 立体基线；推导与符号见 `docs/faithful_forward.md`）。本 probe
只改几何、读这个后果，回答：

1. **A（放大 print）**：同一块板只改物理周期 w（w→s·w，footprint 同步 ×s），far/mid 的
   suppression 是否按 w/B 缩放？反推的 k 是否保持 O(1)？
2. **B（固定 print、改平铺数 N）**：`N=2` 时 w/B=1.31 > 1，一阶相邻周期落在负视差（即"深度高估"
   方向没有有效匹配），suppression 是否塌到 ≈0？这是模型最锋利的可证伪点。
3. **C（固定 w、只改 footprint）**：同时放大 print 并按 N=5s 重平铺使 w 不变，看 footprint 的独立贡献。
4. **物理前向**：`--area-samples 4` 重复 A 组，看几何杠杆是否在面积积分下仍存在。

## 2. 输入

- subjects：默认读 `board_roster` 的 `selection.json`；也可用
  `--subjects LABEL=RUN_DIR:ROUND[:leaf=HxW]` 显式给出。按 board_roster §5/§4 的 R4：
  预期 2 块强板 + 1–2 块清晰板；若 roster 只给出强板，本 probe 只跑强板（物理部分降级为描述性）。
- 几何：一次 `prepare_deployment` 每档 `patch_scale`（A/C 用到的所有 s 各一次；跟踪与 patch size
  无关，重跟踪只为换 patch 的 3D 角点，RNG 每次重播种保证同平面/同 mask）。
- 帧：270–306（37 帧）；band 按 u_px。
- 操纵参数（默认）：A `s ∈ {0.8,1.0,1.2,1.4,1.6}`；B `N ∈ {2,3,4,5,6}`；
  C `(s,N) ∈ {(0.6,3),(0.8,4),(1.0,5),(1.2,6),(1.4,7)}`（保证 w 不变）。

## 3. 方法

- A：board 用原始 unit（或 spec 指定的 leaf 组分）平铺 4×5；`unit_w_px_eff = unit_w_px·s`
  （参考帧一个周期宽度）；deployment 用 `patch_scale=s`。
- B：board 把 unit 水平最近邻重采样到 `180/N`，平铺 4×N；deployment scale=1；`unit_w_px_eff = 180/N`。
- C：同时 scale=s 且重平铺 N；`unit_w_px_eff = (180/N)·s`（按构造应为常数）。
- 指标：每帧 suppression、`k = (gt−pred)/u_px`、`depth_ratio = 1/(1−s)`、
  `w/B = 1/(gt/u_px)`；按 subject/manip/cond/band 汇总。
- law 读数：A 组对 `(w/B, far suppression)` 做过原点线性拟合，报斜率与 R²；B 组报 `w/B>1` 时的 suppression。

## 4. 预注册判据

| 编号 | 观测 | 读法/动作 |
|---|---|---|
| P1 | A 组（点采样）：每块 subject 的 far suppression 与 w/B 单调（Spearman ≥0.8），过原点斜率 ∈ [0.4,1.4]，且反推 `k = s/(w/B)` 落在 [0.3,1.5] 不崩 | 成立 → 几何兑换律成立，E4 按 N=3 设计 |
| P2 | B 组 N=2（w/B=1.31）的 far+mid 平均 suppression ≤ 0.12 | 成立 → 符号条件成立（模型可信）。若 ≥0.20 → 机制模型不完整，**先做 D1 逐像素诊断，E4 延后** |
| P3 | C 组（w 固定）的 far suppression 随 footprint 极差 ≤ 0.10 | 成立 → footprint 二阶，E4 只需选 w。若 ≥0.15 → footprint 进设计变量（E4 增加"大 W"臂） |
| P4 | `--area-samples 4` 下 A 组仍单调（Spearman ≥0.6，≥2/3 subject）且整体水平低于点采样 | 成立 → 几何杠杆在物理前向下仍有效；E4 的 forward 里必须开面积积分 |
| P5 | 若 P4 在物理下全 0 且 C1 sanity 通过 | 记录为"物理律需要 E4 训出的物理载板才能检验"，不作为 E2 的失败 |

## 5. 输出与运行

`results/temporal/geometry_probe/<stamp>/`：`per_frame.csv`、`summary.csv`、`check.txt`
（含 A_s1 与 run 自身 effect.csv 的 sanity + law 读数）、`manifest.json`（含每个 deployment 的
patch_scale、subjects、manips、area_samples）、`law.png`。

```bash
# 点采样（主读数）
python experiments/probes/geometry_probe.py --cfg src/config/temporal/deeppruner.py \
  --set exp.gpu=0 --selection results/temporal/board_roster/<stamp>/selection.json
# 物理前向（P4）
python experiments/probes/geometry_probe.py --cfg src/config/temporal/deeppruner.py \
  --set exp.gpu=0 --selection results/temporal/board_roster/<stamp>/selection.json \
  --area-samples 4 --name area4
```

## 6. 成本

每档 `patch_scale` 一次光学流跟踪（≈1–2 min）→ 默认 6 档 ≈ 6–12 min；评分
3 subjects × 15 条件 × 37 帧 ≈ 1700 次渲染+前向 ≈ 40–60 min（点采样）；`area_samples=4`
仅 A 组时约再 20–30 min。总计约 1.5–2 GPU-hour。

## 7. 已知限制

1. A 同时改变 w、图案物理尺度、footprint（三者共线）；footprint 由 C 分离，图案物理尺度无法独立于 w 改变。
2. B 的最近邻重采样改变了图案在板空间的采样（不是重新训练），只作诊断。
3. 单场景、单 victim（DeepPruner），37 帧窗口（3.1–14.5 m）。
4. 符号条件的预测"≤0"在真实网络里可被其他机制（遮挡/边界）抬到 0.1 左右，故阈值取 0.12。

## 结果

（待跑。）

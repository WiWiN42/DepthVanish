# forward_selfcheck — 预注册设定（E3 验收）

> 判据在跑之前写死。跑完只填"结果"一节，不改判据。

## 1. 要回答的问题

`src/utils/deploy.py` 新增的三个默认关闭参数（`patch_scale`、`area_samples`、`frames`）是否
(a) 默认路径保持历史渲染，(b) 面积积分在数学上正确，(c) 按需渲染比全量快且结果一致？这些是
E2/physical_eval 全部数字的前置条件。

## 2. 判据

| 编号 | 检验 | 通过标准 |
|---|---|---|
| S1 | 归档复现：`FAR_seed1` round300 的板用默认参数重渲染，与 run 自身 effect.csv 比较 | \|Δmean\| ≤ 0.05 且 Pearson ≥ 0.90（与 structural_probe / robustness_probe 的 sanity 一致） |
| S1b | 默认路径渲染指纹：12 帧左视图张量的 sha256 前缀写入 check.txt | 只记录，作为未来重构的回归基线（bit-identity 无法对"改动前"做比较） |
| S2a | 常量板面积积分恒等：常数板 0.3、minification 0.4、area_samples=4 | 内部像素均值与 0.3 差 ≤ 1e-5 |
| S2b | 阶跃边收敛：半黑半白板，area_samples = 4/16 与 k=64 参考比较 | err16 ≤ 0.6·err4 且 err16 ≤ 0.05 |
| S5 | 按需渲染：`render_patch_stereo(frames=12/339)` vs 全量 | 同 12 帧左右视图 max abs diff ≤ 1e-6；耗时 ≤ 全量的 50% |
| S6 | 面积积分成本：5 帧下 area4/area1 的渲染耗时比 | 只记录（这是 E4 forward 的代价，不是缺陷） |

S3（9 块 Batch1 板归档复现）与 S4（旧板物理基线）由 `physical_eval.py` 承担，本 probe 不重复。

## 3. 输出与运行

`results/temporal/forward_selfcheck/<stamp>/`：`check.txt`（每条 PASS=yes/no）、`manifest.json`。

```bash
python experiments/probes/forward_selfcheck.py --cfg src/config/temporal/deeppruner.py \
  --set exp.gpu=0
```

## 4. 成本

GPU 约 10–15 min，其中包含一次全 339 帧的 `render_patch_stereo`（约 1–2 min）。

## 5. 已知限制

1. S1 的比较对象是归档 effect.csv（同 harness 的 sanity 容差），不是逐 bit 对比旧代码。
2. S2 用合成的纯缩放 homography 检验积分器，不覆盖透视/遮挡耦合；后两者由 S1 的归档复现覆盖。
3. S5 的耗时比例依赖磁盘缓存状态，只作为量级检查（阈值 50% 已留足余量）。

## 结果

（待跑。）

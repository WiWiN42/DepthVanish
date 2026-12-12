# d1_robustness.SETUP（D1 脆弱性报告，跑前冻结）

## 1. 目的

D1 的四个臂是纯数字训练。D0 已经证明远场效果活在相机分辨率边缘，因此"clean area4 下的 coverage"
接近的两个臂，在真实相机的模糊/相位变化下可能差很多。本探针在 D1 最终 checkpoint 上做一次
**inference-only** 的固定小扰动扫描，报告相对 clean 的保留率。

**它不是 gate、不参与训练**，只用于：
1. 当两个臂的 clean far coverage 差 < 0.05 时做 tie-breaker；
2. 给 P0 物理标定一个"预期损失"的参考。

## 2. 条件（全部 area_samples=4）

| token | 含义 |
|---|---|
| `clean` | 无扰动（参考） |
| `psf0.3` / `psf0.6` | 传感器 PSF σ = 0.3 / 0.6 frame px |
| `shift_x±0.25` / `shift_x±0.5` | 固定子像素平移 (±0.25/±0.5, 0) frame px，左右视图相同 |
| `shift_y±0.25` / `shift_y±0.5` | 固定子像素平移 (0, ±0.25/±0.5) frame px |

默认条件：`clean,psf0.3,psf0.6,shift_x0.25,shift_x-0.25,shift_y0.25,shift_y-0.25`。

## 3. 指标与判据（报告，不设门）

- 每个 subject × condition × band（far 270–285 / mid 286–300 / near 301–306）的
  `supp_mean`、coverage@0.3、coverage@0.5；
- **retention = condition / clean**（coverage 比值与 mean 比值）；
- tie-breaker 规则：只有当两臂 clean far coverage 相差 < 0.05 时才参考 far retention，
  选 retention 更高的臂；不改变预注册的 C1 coverage gate。
- 不根据单帧/单 seed 差异下结论（采样规则）。

## 4. 运行

```bash
cd /data3/luqi/yxing/stereo_PhysicalAttack && git pull
CUDA_VISIBLE_DEVICES=<空闲卡> python experiments/probes/scale_multiplex/d1_robustness.py \
  --cfg-run results/temporal/scale_multiplex/D1/d1_N5_k1 \
  --frames 270 306
# 或显式指定手臂/round：
# --runs A1=results/temporal/scale_multiplex/D1/d1_N5_k1:300 \
#        A3=results/temporal/scale_multiplex/D1/d1_N4_k1:300
```

默认自动扫描 `results/temporal/scale_multiplex/D1/d1_*` 下所有已完成 run 的最后一个 round。
`--conditions` 可覆盖；`--skip-plot` 在无 matplotlib 时使用。

## 5. 产物

`results/temporal/scale_multiplex/D1_robustness/<stamp>/`：
`per_frame.csv`、`summary.csv`、`retention.csv`、`retention.png`、`check.txt`、`manifest.json`。

## 6. Results（运行后填写）

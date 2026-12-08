# 实验一：冻结样本的成像配对审计

范围：Scene 18 / clone、目标 5、参考帧 296、DeepPruner。original 阶段只对不加贴片的原始双目图生成 O 对照；其余阶段读取历史记录、离线浮点观测或合成标定图。不调用贴片部署或训练，不生成 B、U/T 预测。标定图不是 VKITTI 观测。

## 在看正式结果前固定

- 固定 round 300 的 Batch 1 九张、Batch 2 五张；前者的既定有效子组为 FULL_seed1、CAP16x18_seed0/1、CAP8x9_seed1。全量为 14 × 37 个板–帧配对，远段 270–285、最远四帧 270–273 是前者的子集。试跑固定为 FULL_seed1 的 270、290、306 帧。
- 历史对账要求 37 帧一一对应；沿用[原探针](robustness_probe.py)的均值差绝对值 ≤ 0.05、Pearson ≥ 0.90。没有独立记录记为未复核；同一文件不能自证复现。本步骤不是重新跑模型。
- 面积读数在常量、斜边、周期标定图上对照解析值；比较 16×16 与 64×64 中点积分。常量容差 1e-6；边缘在两种密度的解析误差分别不得超过 1/16、1/64，二者差不得超过二者容差之和。
- V 在原分辨率灰度图上比较相邻单元的预定对应点与非对应点。三个索引都须落在内部；至少 16 个不同起点。分数为非对应点的平均绝对亮度差减去对应点的平均绝对差。要求内部灰度标准差 ≥ 2/255；这是本审计的对比度下限，不是人眼阈值。用校准组阳性最低分与阴性最高分的中点定分界；独立相位和噪声的标定组必须通过。阈值不从模型输出选。该判定只说明与给定对应关系一致，不能证明人眼可辨。
- R = mean(d_U − d_T)，在 A/B 和所有重复的共同有限内部上计算。边界另报，内部空绝不回退。保留反向差值、原图对照和两种成像各自的历史 suppression。分类用独立空白对照确定的波动界与预定实际意义界（单位都是视差像素），不把历史 suppression ≥ 0.3 当噪声门槛。每个重复为一次完整成对观测，不是一个像素。分类区间为跨重复的 [最小值−波动界, 最大值+波动界]，是描述性范围，不是统计置信区间。少于三次重复只报数值不作确定分类。

## 运行

在仓库根目录，使用带 NumPy 的 Python 3.8+：

```bash
python experiments/probes/sampling_audit.py calibrate
python experiments/probes/sampling_audit.py archive
```

在有 VKITTI 2 数据和 DeepPruner 环境的服务器上采集原图对照：

```bash
CUDA_VISIBLE_DEVICES=0 python experiments/probes/sampling_audit.py original
```

数据根目录沿用[现有配置](../../src/config/temporal/deeppruner.py)，权重取本仓库的 DeepPruner-best-kitti。每帧对同一对 RGB 连续推理三次，不按板复制，不保存 RGB 副本。输出 270、290、306 三份压缩 npz：O 为三次原生分辨率的浮点视差，gt 为由左图原始深度换算的视差（未拟合贴片平面）；original.csv 给出全图有效真值上的平均绝对误差、偏差及逐像素三次预测极差的 95 分位，单位均为像素。这是输入/模型基准，不是贴片区域的响应，不足以确定正式噪声界。original 输出不能单独作为 smoke 的 --pairs 输入。

有独立保存的成对输入时，先 smoke 后 full。以下路径是输入格式示例，不是仓库预装数据：

```bash
python experiments/probes/sampling_audit.py smoke --pairs /path/to/frozen-pairs
python experiments/probes/sampling_audit.py full --pairs /path/to/frozen-pairs
```

每次运行创建独立结果目录，写入 manifest.json（参数、输入 SHA-256、代码版本与标定结果）。archive 输出 archive.csv 和按帧清单；smoke/full 输出每个预期配对一行的 paired.csv 和汇总 summary.csv。缺失或无效输入不丢行，整次命令返回非零。full 不把 518 对当成独立统计重复。

## 离线输入契约

输入目录根下必须有 protocol.json：scene 为字符串 "18"，variation="clone"，model="DeepPruner"，reference_frame=296，target_id=5，round=300，area_method、geometry_id、noise_source 为非空说明，checkpoint_sha256 为归档权重摘要；response_margin_px 为预先指定的正数，noise_bound_px 为非负数（来自同输入重复推理及固定几何重采样的独立噪声校准，记录依据）。均匀面对照需匹配该板平均亮度、形状和遮挡；O 为原图、U 为均匀面、T 为冻结纹理。A/B 必须共享背景、亮度编码、纹理和几何；B 是面积平均，不是已有模糊条件。

每个文件为 `板名/帧号.npz`（例如 `FULL_seed1/270.npz`），字段如下；不需要 pickle。不能用深度可视化 JPEG 反推视差。

| 字段 | 含义 |
|---|---|
| board, frame, unit_sha256 | 标量；与预注册板名、帧号、原始浮点纹理文件摘要核对 |
| A_left, A_right, B_left, B_right | 固定 T 的左右原分辨率亮度图，二维浮点数，范围 [0,1]；不做放大 |
| interior_left, interior_right, boundary_left | 二维 bool，共同可见内部及左图边界；内部、边界不重叠 |
| triples_left, triples_right | N×3 整数，每行是本眼图像按行展开后的索引：(起点、相邻单元对应点、非对应点)。由独立已知几何预先确定，不看图像或视差选点 |
| gt | H×W 左视图真值视差，像素 |
| O, A_U, A_T, B_U, B_T | K×H×W 左视图浮点预测视差，像素；相同编号是配对重复，O 只存一次 |

## 结果

校验结果以每次运行的产物为准；仓库中未提供完整 B、均匀面和原图浮点预测，不能用 archive 或 calibrate 的成功声称实验一已经完成。

# 实验目录约定（experiments/）

这个目录放**实验性、诊断性、一次性的代码**，不属于方法本身。

## 为什么单独放

`src/` 是方法的可发布面：
- 它是所有训练脚本的 import 根（`from utils.assemble import ...`），
- 它会被 `shutil.copy` 进每个 run 目录作为复现快照，
- 它对"新参数必须默认历史行为"有硬约束。

探针（probe）不需要也不应该动这些。历史上 `src/ab_prefilter.py`、`src/diag_determinism.py`
混在方法代码里，结果要靠 `CLAUDE.md` 额外解释——这就是这个目录存在的原因。

## 目录结构

```
experiments/
  README.md                        # 本文件
  probes/
    <name>.py                      # 一个探针 = 一个自包含脚本
    <name>.SETUP.md                # 该探针的预注册设定（判据先写死，再跑）
```

**结果不写在这里。** 所有实验输出统一落在仓库已有的 `results/` 下：

```
results/temporal/structural_probe/<YYYYmmdd-HHMMSS>/
```

这与 `results/temporal/{distance,resolution,sweep,multiscale,phase0,phase1,probing}/`
的既有约定一致：一个问句一个目录。`results/` 是 git-ignored 的，所以结果不进版本库，
**代码进版本库**。

## 运行

必须**在仓库根目录**、用路径调用（因为 config 里是 GPU 盒子上的绝对路径）：

```bash
python experiments/probes/structural_probe.py \
    --cfg src/config/temporal/deeppruner.py \
    --set exp.gpu=0
```

一个 import 上的坑：`src/` 下的脚本能直接写 `from utils.x import y`，是因为 Python 把
**脚本自身所在目录**放进了 `sys.path[0]`。探针在 `experiments/probes/` 下就享受不到这一点，
所以每个探针都要在 import 之前显式插入：

```python
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
```

## 约定

1. 一个探针只回答**一个**问题，判据写在 `*.SETUP.md` 里，先写死再跑。
2. 只做前向、不训练；不改 `src/`、不改 `utils/`。
3. 输出必须带 `manifest.json`（git rev、argv、解析后的 config 关键项、输入文件的 sha256），
   否则三个月后没人知道那张图是哪四块板子跑出来的。
4. 两个探针开始共用代码时，再提取 `experiments/lib.py`；在此之前不要预建。

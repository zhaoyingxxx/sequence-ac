# Offline RL Sequence Modeling Benchmark

基于 TensorFlow 的离线强化学习算法对比实验框架，包含 Decision Transformer、Trajectory Transformer 等序列建模方法，以及 CQL、IQL、TD3+BC 等经典 Offline RL 算法。

---

## 目录结构

```
sequence-ac/
├── algorithms/
│   ├── base/                   # 基类：BaseModel, BaseTrainer
│   ├── offline_rl/             # 经典 Offline RL 算法
│   │   ├── bc.py               # Behavior Cloning
│   │   ├── cql.py              # Conservative Q-Learning
│   │   ├── iql.py              # Implicit Q-Learning
│   │   └── td3bc.py            # TD3 + Behavior Cloning
│   └── sequence_models/        # 序列建模算法
│       ├── decision_transformer.py   # Decision Transformer
│       └── trajectory_transformer.py # Trajectory Transformer
├── configs/
│   ├── quick_test.yaml          # 快速测试配置（500步）
│   └── hopper_medium_comparison.yaml  # 完整对比实验配置
├── data/
│   ├── dataset.py              # D4RLDataset, SequenceDataset
│   └── downloader.py           # 自动下载 D4RL 数据集
├── evaluation/
│   ├── evaluator.py            # OfflineEvaluator, MockEnv
│   └── analysis_reporter.py    # 可视化与报告生成
├── experiments/
│   ├── experiment_runner.py    # 单算法实验运行器
│   └── comparison.py           # 多算法对比框架
├── results/                    # 实验结果（自动生成）
│   ├── logs/                   # JSON 训练记录
│   ├── plots/                  # 可视化图表
│   └── checkpoints/            # 模型权重
├── tests/
│   └── test_pipeline.py        # 端到端测试（合成数据）
├── utils/
│   ├── logger.py               # MetricLogger
│   └── seed.py                 # 随机种子
└── run_experiment.py           # 主入口
```

---

## 快速开始

### 1. 环境配置（Apple Silicon Mac）

```bash
# 需要 Python 3.11（tensorflow-metal 不支持 3.12/3.13）
brew install python@3.11

cd sequence-ac
python3.11 -m venv .venv
source .venv/bin/activate

# 安装 TF + Metal GPU 加速（从 pypi.org 下载 metal wheel）
pip install "tensorflow==2.18.0"
pip download "tensorflow-metal==1.2.0" -d /tmp/metal_wheel --no-deps -i https://pypi.org/simple/
pip install /tmp/metal_wheel/tensorflow_metal-1.2.0-*.whl --no-deps
pip install numpy h5py matplotlib pandas scipy tqdm seaborn pyyaml gymnasium "gymnasium[mujoco]"
```

> **注意**：`tensorflow-metal` 必须从 pypi.org 下载，公司镜像源缺少对应 wheel。

### 2. 端到端测试（不需要下载数据集）

```bash
cd sequence-ac
source .venv/bin/activate
PYTHONPATH=$(pwd) python3 tests/test_pipeline.py

# 验证 GPU 可用
PYTHONPATH=$(pwd) python3 tests/check_gpu.py
# 应输出: GPU:0 (Apple M-series Metal GPU)

# CPU vs GPU 速度对比
PYTHONPATH=$(pwd) python3 tests/benchmark_gpu.py
```

### 3. 下载数据集

```bash
PYTHONPATH=$(pwd) python3 run_experiment.py --download hopper-medium-v2
```

支持的数据集：
- `hopper-medium-v2`
- `hopper-medium-expert-v2`
- `hopper-expert-v2`
- `halfcheetah-medium-v2`
- `halfcheetah-medium-expert-v2`
- `walker2d-medium-v2`
- `walker2d-medium-expert-v2`

### 4. 运行快速对比实验（需下载数据集）

```bash
PYTHONPATH=$(pwd) python3 run_experiment.py --config configs/quick_test.yaml --experiment quick_test
```

### 5. 运行完整对比实验

```bash
PYTHONPATH=$(pwd) python3 run_experiment.py --config configs/hopper_medium_comparison.yaml --experiment hopper_medium_comparison
```

### 6. 运行单个算法

```bash
# Decision Transformer
PYTHONPATH=$(pwd) python3 run_experiment.py --algorithm dt --dataset hopper-medium-v2 --steps 20000

# IQL
PYTHONPATH=$(pwd) python3 run_experiment.py --algorithm iql --dataset hopper-medium-v2 --steps 20000

# 支持: bc, dt, tt, cql, iql, td3bc
```

### 7. 生成分析报告

```bash
PYTHONPATH=$(pwd) python3 run_experiment.py --report quick_test
```

---

## 算法说明

| 算法 | 类别 | 关键思想 |
|------|------|---------|
| **BC** | 模仿学习 | 监督学习直接克隆行为策略 |
| **DT** | 序列建模 | 基于 GPT 的因果 Transformer，条件化于 Return-to-Go |
| **TT** | 序列建模 | 联合建模状态/动作/奖励序列，支持规划 |
| **CQL** | 保守 Q 学习 | 对 OOD 动作施加惩罚防止 Q 值高估 |
| **IQL** | 隐式 Q 学习 | 通过期望回归避免查询 OOD 动作 |
| **TD3+BC** | 正则化 | TD3 + BC 正则项约束策略偏离数据集 |

---

## 添加自定义算法

继承 `BaseTrainer`，实现三个方法：

```python
# algorithms/offline_rl/my_algo.py
from algorithms.base import BaseTrainer

class MyAlgoTrainer(BaseTrainer):
    def _build_model(self):
        # 构建网络和优化器
        pass

    def train_step(self, batch) -> dict:
        # 执行一步梯度更新，返回 loss 字典
        return {"my_loss": 0.0}

    def predict_action(self, observation, **kwargs):
        # 返回动作 numpy array
        return action
```

然后在 `configs/*.yaml` 中添加：

```yaml
- name: my_algo
  config:
    obs_dim: 11
    act_dim: 3
    lr: 3.0e-4
```

并在 `experiments/experiment_runner.py` 的 `_get_trainer_class` 函数中注册：

```python
elif name == "my_algo":
    from algorithms.offline_rl.my_algo import MyAlgoTrainer
    return MyAlgoTrainer
```

---

## 实验配置说明

```yaml
experiment_name:
  dataset_name: hopper-medium-v2       # D4RL 数据集名称
  train_config:
    n_steps: 20000                     # 训练步数
    batch_size: 256                    # 批大小
    eval_every: 5000                   # 每隔多少步评估
    save_every: 10000                  # 模型保存频率
    n_eval_episodes: 10                # 评估 episode 数
    target_return: 3600.0              # DT 目标回报（归一化前）
  algorithms:
    - name: dt
      config:
        obs_dim: 11
        act_dim: 3
        embed_dim: 128
        num_heads: 4
        num_layers: 3
        seq_len: 20
        lr: 1.0e-4
```

---

## 结果文件

实验完成后，`results/` 目录包含：
- `logs/{experiment}_comparison_summary.json` — 所有算法的最终评分汇总
- `logs/{algorithm}_train_history.json` — 每步训练指标
- `logs/{algorithm}_eval_history.json` — 评估阶段指标
- `plots/{experiment}_scores.png` — 归一化评分柱状图
- `plots/training_curves.png` — 训练 loss 曲线
- `plots/{experiment}_eval_progress.png` — 评估进度折线图
- `{experiment}_report.md` — Markdown 分析报告

---

## 参考论文

- [Decision Transformer (Chen et al., 2021)](https://arxiv.org/abs/2106.01345)
- [Trajectory Transformer (Janner et al., 2021)](https://arxiv.org/abs/2106.02039)
- [Conservative Q-Learning (Kumar et al., 2020)](https://arxiv.org/abs/2006.04779)
- [IQL (Kostrikov et al., 2021)](https://arxiv.org/abs/2110.06169)
- [TD3+BC (Fujimoto & Gu, 2021)](https://arxiv.org/abs/2106.06860)
- [D4RL (Fu et al., 2020)](https://arxiv.org/abs/2004.07219)

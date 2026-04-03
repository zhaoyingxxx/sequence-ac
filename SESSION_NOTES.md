# Session Notes — Offline RL Sequence Modeling Benchmark

**日期**: 2026-04-01  
**项目路径**: `/Users/zhaoying/Desktop/codeflicker/sequence-ac`

---

## 本次会话完成的工作

### 项目构建
从零搭建了完整的离线强化学习对比实验框架，基于 TensorFlow + 系统级 Python 3.13（Homebrew，非虚拟环境）。

### 目录结构
```
sequence-ac/
├── algorithms/
│   ├── base/                        # BaseModel, BaseTrainer（抽象基类）
│   ├── offline_rl/                  # BC, CQL, IQL, TD3+BC
│   └── sequence_models/             # Decision Transformer, Trajectory Transformer
├── configs/
│   ├── quick_test.yaml              # 500步快速对比
│   └── hopper_medium_comparison.yaml # 20000步完整实验
├── data/
│   ├── dataset.py                   # D4RLDataset, SequenceDataset
│   └── downloader.py                # 自动下载 D4RL HDF5
├── evaluation/
│   ├── evaluator.py                 # MockEnv + OfflineEvaluator
│   └── analysis_reporter.py        # 图表 + Markdown 报告生成
├── experiments/
│   ├── experiment_runner.py         # 单算法运行器
│   └── comparison.py                # 多算法对比框架
├── tests/test_pipeline.py           # 端到端测试（合成数据）
├── run_experiment.py                # 主入口
├── requirements.txt
└── README.md
```

---

## 已实现的算法

| 算法 | 文件 | 类别 | 关键超参 |
|------|------|------|---------|
| BC | `algorithms/offline_rl/bc.py` | 模仿学习 | lr, hidden_dims |
| Decision Transformer | `algorithms/sequence_models/decision_transformer.py` | 序列建模 | embed_dim, num_heads, num_layers, seq_len, target_return |
| Trajectory Transformer | `algorithms/sequence_models/trajectory_transformer.py` | 序列建模 | embed_dim, num_heads, num_layers, seq_len |
| CQL | `algorithms/offline_rl/cql.py` | 保守Q学习 | cql_alpha, cql_n_actions |
| IQL | `algorithms/offline_rl/iql.py` | 隐式Q学习 | iql_tau, beta |
| TD3+BC | `algorithms/offline_rl/td3bc.py` | 正则化策略 | alpha, policy_noise, policy_freq |

---

## 运行命令

```bash
# 环境说明：非虚拟环境，Homebrew Python 3.13，需手动设 PYTHONPATH
cd /Users/zhaoying/Desktop/codeflicker/sequence-ac

# 端到端测试（不需要数据集，用合成数据）
PYTHONPATH=$(pwd) python3 tests/test_pipeline.py

# 下载数据集
PYTHONPATH=$(pwd) python3 run_experiment.py --download hopper-medium-v2

# 快速对比（500步，已下载 hopper-medium-v2.hdf5）
PYTHONPATH=$(pwd) python3 run_experiment.py --config configs/quick_test.yaml --experiment quick_test

# 完整对比（20000步）
PYTHONPATH=$(pwd) python3 run_experiment.py --config configs/hopper_medium_comparison.yaml --experiment hopper_comparison

# 单算法
PYTHONPATH=$(pwd) python3 run_experiment.py --algorithm dt --dataset hopper-medium-v2 --steps 20000

# 生成报告
PYTHONPATH=$(pwd) python3 run_experiment.py --report quick_test
```

---

## 已下载的数据集

| 文件 | 大小 | 路径 |
|------|------|------|
| hopper-medium-v2.hdf5 | 146MB | `data/raw/hopper-medium-v2.hdf5` |

---

## 本次会话中修复的 Bug

### Bug 1: CQL 形状不匹配
- **位置**: `algorithms/offline_rl/cql.py` line ~103
- **原因**: `q1_rand` shape 是 `(B*N,)`，而 `q1_pred` 是 `(B,)`，直接相减报错
- **修复**: 将 `q1_rand` reshape 为 `(B, N)` 后 concat，再做 logsumexp

### Bug 2: Decision Transformer predict_action 切片越界
- **位置**: `algorithms/sequence_models/decision_transformer.py` predict_action
- **原因**: `act_seq[0, -(T-1):-(1)]` 当 T=2 时变成 `[0:-1]` 切出 T-1=1 个位置，但 `context_acts[-(T-1):]` 取出 2 个，shape 不匹配
- **修复**: 改为显式计算 `n_hist = T - 1`，分别对 obs/act/rtg/ts 做正确切片

---

## 关键概念记录

### Normalized Score
$$\text{Normalized Score} = \frac{R_{\text{algo}} - R_{\text{random}}}{R_{\text{expert}} - R_{\text{random}}} \times 100$$

- 0 = 随机策略，100 = 专家策略，>100 = 超越专家
- D4RL 基准值固定（论文提供），保证跨论文可比
- DT 可超过 100 的原因：通过 target_return 条件化，能拼接数据集中不同轨迹的最优片段

### MockEnv 局限性
当前评估使用 `MockEnv`，直接从数据集取 reward，**不受模型输出 action 影响**。
这导致快速测试中 BC/IQL/TD3+BC 得分完全一样（49.07）——reward 来自固定轨迹重播。

**真实评估需要安装 MuJoCo**：
```python
env = gym.make("Hopper-v2")
obs, _ = env.reset()
while not done:
    action = trainer.predict_action(obs)
    obs, reward, done, _, _ = env.step(action)  # 真实物理计算
```

### 数据集类型
- `D4RLDataset`：用于 BC/CQL/IQL/TD3+BC，每次采样单条 transition `(s, a, r, s', done)`
- `SequenceDataset`：用于 DT/TT，采样长度为 `seq_len` 的轨迹片段，包含 `returns_to_go`

---

## 待办 / 下一步

- [ ] 安装 MuJoCo 实现真实环境评估（替换 MockEnv）
- [ ] 添加用户自定义算法（继承 BaseTrainer）
- [ ] 下载更多数据集（halfcheetah, walker2d）
- [ ] 运行完整 20000 步实验获取真实对比数据
- [ ] 考虑使用虚拟环境（`python3 -m venv .venv`）隔离依赖

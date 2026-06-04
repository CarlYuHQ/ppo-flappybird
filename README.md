# PPO Flappy Bird (PyTorch)

使用 **CNN + PPO（Proximal Policy Optimization）** 在 Flappy Bird 环境上训练智能体。项目包含改进版训练脚本、仅推理试玩、以及可选的 TensorBoard 多段日志合并工具。基于 [luozhiyun993/FlappyBird-PPO-pytorch](https://github.com/luozhiyun993/FlappyBird-PPO-pytorch) 扩展。

## 功能概览

| 脚本 | 说明 |
|------|------|
| `train_ppo_good.py` | **推荐** PPO 训练：GAE + done-mask、梯度裁剪、TensorBoard 指标、断点恢复、每 10 episode 存盘 |
| `train_ppo_bad.py` | PPO 对照；权重在 `trained_models/ppo_bad/`，日志 `tensorboard_ppo_bad` |
| `train_dqn.py` | DQN 基线；权重在 `trained_models/dqn/`，日志 `tensorboard_dqn` |
| `play_ppo_good.py` | **仅测试**：加载 Actor，左侧积分面板 + 右侧游戏，不训练 |
| `scripts/merge_tensorboard_laptop_runs.py` | 将多次 resume 的 TensorBoard 日志按全局 episode 合并（本地使用） |

## 环境要求

- Python 3.8+
- Windows / Linux / macOS 均可

| 场景 | 设备建议 |
|------|----------|
| **训练**（`train_ppo_good.py` 等） | 强烈建议 **GPU（CUDA）**；CPU 可跑但极慢（大量 CNN 前向与 PPO 更新） |
| **试玩**（`play_ppo_good.py`） | **CPU / GPU 均可**；每步仅一次 Actor 前向，CPU 通常足够流畅 |

代码会在有 CUDA 时自动用 GPU，否则回退到 CPU（训练与试玩一致）。

## 快速开始

### 1. 克隆与依赖

```bash
git clone git@github.com:CarlYuHQ/ppo-flappybird.git
cd ppo-flappybird
pip install -r requirements.txt
```

### 2. 训练（PPO）

游戏精灵图已包含在 `assets/sprites/`（见 [assets/README.md](assets/README.md)），克隆后可直接运行。

### 3. 训练命令示例

```bash
python train_ppo_good.py --lr 3e-5 --gamma 0.99 --lmbda 0.95 --eps 0.2 --epochs 4 \
  --batch_size 2048 --mini_batch_size 256 --entropy_coef 0.01 --value_coef 0.5 \
  --max_grad_norm 0.5 --metrics_window 100 --convergence_threshold 4.0
```

默认将 checkpoint 写入 `trained_models/`（与 bad / dqn **分目录**，互不覆盖）：

- PPO good：`flappy_bird_actor_good`、`flappy_bird_critic_good`
- PPO bad：`trained_models/ppo_bad/flappy_bird_actor`、`flappy_bird_critic`
- DQN：`trained_models/dqn/flappy_bird_dqn`

三者均 **每 10 局自动保存**，且 **启动时自动断点恢复**（目录里已有文件即加载）。

**PPO good 断点续训**：`train_ppo_good.py` 中加载代码需保持启用（约 178–189 行）；episode 计数会重置，策略会继续学习。

#### PPO bad（对照）

```bash
python train_ppo_bad.py --lr 3e-5 --gamma 0.99 --lmbda 0.95 --eps 0.2 --epochs 4 \
  --batch_size 2048 --mini_batch_size 256 --num_iters 20000
```

#### DQN

```bash
python train_dqn.py --lr 1e-5 --gamma 0.99 --batch_size 32 --num_episodes 20000 \
  --initial_epsilon 0.1 --final_epsilon 1e-4 --replay_memory_size 50000
```

TensorBoard：`tensorboard --logdir tensorboard_ppo_bad` 或 `tensorboard --logdir tensorboard_dqn`。

三种训练的 **TensorBoard 标签已对齐**（便于同屏对比）：

| 标签 | 横轴 | good / bad / dqn |
|------|------|------------------|
| `metrics/score` | 局 | 单局回报 |
| `metrics/avg_score` | 局 | 最近 100 局均分 |
| `metrics/best_score` | 局 | 历史最高单局 |
| `metrics/score_std` | 局 | 滚动标准差 |
| `metrics/convergence_speed_episode` | 局 | 均分首次 ≥ 阈值（默认 4.0） |
| `step_rewards` | 局 | 与 `metrics/score` 相同 |
| `train/actor_loss` | 更新次数 | PPO：策略损失；DQN：最大 Q（参考） |
| `train/critic_loss` | 更新次数 | PPO：价值损失；DQN：TD 损失 |
| `train/entropy` | 更新次数 | PPO：策略熵；DQN：ε（探索率） |
| `train/ratio_mean` | 更新次数 | PPO：clip 比率；DQN：恒为 1 |

**说明**：需用**新代码重新训练**后日志才有完整指标；旧 `events` 文件不会自动补全。

### 4. 试玩已训练模型（需先训练或自备 checkpoint）

```bash
python play_ppo_good.py
python play_ppo_good.py --saved_path trained_models --max_episodes 10
```

- 默认**贪心**动作（`actor.eval()`，关闭 Dropout）
- 左侧：计分规则与累计统计；右侧：游戏画面
- `ESC` 或关闭窗口退出
- 无独显或笔记本省电模式可直接 CPU 试玩；有 GPU 时会自动用于推理

### 5. TensorBoard（本地）

```bash
tensorboard --logdir tensorboard_ppo
```

多次中断训练会产生多个 `events.out.tfevents.*` 文件。可在本地合并后再查看完整曲线：

```bash
python scripts/merge_tensorboard_laptop_runs.py
tensorboard --logdir tensorboard_ppo/merged_global
```

合并日志含 `*_smooth` 平滑曲线，便于观察趋势。

按类别导出 PNG（`metrics/`、`train/`、`other/`）：

```bash
python scripts/export_tensorboard_plots.py
# 仅导出平滑曲线: python scripts/export_tensorboard_plots.py --smooth-only
```

默认输出到 `tensorboard_export/`，并生成 `tensorboard_export/README.md` 索引。

## 项目结构

```
ppo-flappybird/
├── src/
│   ├── flappy_bird.py    # Gym 风格环境：物理、奖励、4 帧状态
│   └── utils.py          # 84×84 灰度二值预处理
├── train_ppo_good.py     # PPO 主训练
├── train_ppo_bad.py
├── train_dqn.py
├── play_ppo_good.py      # 仅推理
├── scripts/
│   └── merge_tensorboard_laptop_runs.py
├── assets/sprites/       # 游戏精灵图（已纳入仓库）
│   └── README.md
├── requirements.txt
└── README.md
```

## 状态、动作与奖励

- **状态**：4 帧堆叠的 `84×84` 预处理图像，形状 `(1, 4, 84, 84)`
- **动作**：`0` 不扇翅，`1` 扇翅
- **奖励（每步）**：
  - 存活：`+0.1`
  - 过一根管道：`+3`（覆盖当步 `0.1`）
  - 死亡：`-1`
  - 贴天花板：`-1`

训练日志中的 `metrics/score` 为**单局回报累加**（非管道个数）；管道数见环境内 `score` 计数。

## 主要超参数（`train_ppo_good.py`）

| 参数 | 默认 | 含义 |
|------|------|------|
| `--lr` | `3e-5` | Adam 学习率 |
| `--gamma` | `0.99` | 折扣因子 |
| `--lmbda` | `0.95` | GAE λ |
| `--eps` | `0.2` | PPO clip ε |
| `--batch_size` | `2048` | 触发一次更新的步数 |
| `--epochs` | `4` | 每批数据 PPO 迭代轮数 |
| `--entropy_coef` | `0.01` | 熵正则 |
| `--num_iters` | `20000` | 最大 episode 数 |

## 不上传 Git 的内容

以下目录/文件仅保留在本地（见 `.gitignore`）：

- `trained_models/` 下所有权重（含 `ppo_bad/`、`dqn/` 与 good 的 `*_good` 文件）  
- `tensorboard_ppo/`、`tensorboard_ppo_bad/`、`tensorboard_dqn/`、`backup_*/` 日志与备份  
- `image/`、`flappy_bird/` 示意图与 GIF  

## 参考

- PPO：[Spinning Up — PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- 原始 PyTorch Flappy Bird PPO/DQN 实现：[luozhiyun993/FlappyBird-PPO-pytorch](https://github.com/luozhiyun993/FlappyBird-PPO-pytorch)

## License

沿用上游仓库许可；课程/作业使用请遵守所在单位要求。

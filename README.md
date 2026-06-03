# PPO Flappy Bird (PyTorch)

使用 **CNN + PPO（Proximal Policy Optimization）** 在 Flappy Bird 环境上训练智能体。项目包含改进版训练脚本、仅推理试玩、以及可选的 TensorBoard 多段日志合并工具。基于 [luozhiyun993/FlappyBird-PPO-pytorch](https://github.com/luozhiyun993/FlappyBird-PPO-pytorch) 扩展。

## 功能概览

| 脚本 | 说明 |
|------|------|
| `train_ppo_good.py` | **推荐** PPO 训练：GAE + done-mask、梯度裁剪、TensorBoard 指标、断点恢复、每 10 episode 存盘 |
| `train_ppo_bad.py` | PPO 对照实现（更新时机不同） |
| `train_dqn.py` | DQN 基线（同一环境） |
| `play_ppo_good.py` | **仅测试**：加载 Actor，左侧积分面板 + 右侧游戏，不训练 |
| `scripts/merge_tensorboard_laptop_runs.py` | 将多次 resume 的 TensorBoard 日志按全局 episode 合并（本地使用） |

## 环境要求

- Python 3.8+
- 建议使用 GPU（CUDA）；CPU 可运行但较慢
- Windows / Linux / macOS 均可

## 快速开始

### 1. 克隆与依赖

```bash
git clone git@github.com:CarlYuHQ/ppo-flappybird.git
cd ppo-flappybird
pip install -r requirements.txt
```

### 2. 准备游戏资源（必做）

仓库**不包含** `assets/sprites/` 下的图片。请按 [assets/README.md](assets/README.md) 放置 6 个 PNG 精灵文件后再运行训练或试玩。

### 3. 训练（PPO）

```bash
python train_ppo_good.py --lr 3e-5 --gamma 0.99 --lmbda 0.95 --eps 0.2 --epochs 4 \
  --batch_size 2048 --mini_batch_size 256 --entropy_coef 0.01 --value_coef 0.5 \
  --max_grad_norm 0.5 --metrics_window 100 --convergence_threshold 4.0
```

默认将 checkpoint 写入 `trained_models/`（已在 `.gitignore` 中，不会提交到 Git）：

- `flappy_bird_actor_good`
- `flappy_bird_critic_good`

**断点续训**：取消 `train_ppo_good.py` 中加载 checkpoint 的注释（约 178–189 行），用相同超参重新运行即可加载权重与优化器状态；episode 计数会重置，但策略会继续学习。

### 4. 试玩已训练模型

```bash
python play_ppo_good.py
python play_ppo_good.py --saved_path trained_models --max_episodes 10
```

- 默认**贪心**动作（`actor.eval()`，关闭 Dropout）
- 左侧：计分规则与累计统计；右侧：游戏画面
- `ESC` 或关闭窗口退出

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
├── assets/
│   └── README.md         # 精灵图放置说明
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

- `trained_models/` 模型权重  
- `tensorboard_ppo/`、`backup_*/` 日志与备份  
- `image/`、`flappy_bird/` 示意图与 GIF  
- `assets/sprites/*.png` 精灵图（需自行准备）  

## 参考

- PPO：[Spinning Up — PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- 原始 PyTorch Flappy Bird PPO/DQN 实现：[luozhiyun993/FlappyBird-PPO-pytorch](https://github.com/luozhiyun993/FlappyBird-PPO-pytorch)

## License

沿用上游仓库许可；课程/作业使用请遵守所在单位要求。

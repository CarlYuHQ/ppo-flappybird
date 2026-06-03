"""
PPO 训练脚本（Flappy Bird）

本文件职责：
1) 定义 Actor/Critic 网络；
2) 与环境交互收集轨迹；
3) 使用 PPO-Clip + GAE 训练策略；
4) 写入 TensorBoard 指标并周期保存模型。

说明：
- 状态输入为 4 帧堆叠后的图像张量，形状约为 (B, 4, 84, 84)。
- 动作空间为离散 2 维：通常 0=不扇翅膀，1=扇翅膀。
"""

import argparse
import os
import time
from torch.utils.data import   BatchSampler, SubsetRandomSampler
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.flappy_bird import FlappyBird


def get_args():
    """命令行参数定义。

    这里的默认值是一组相对稳健的 PPO 配置，适合先跑通训练并观察曲线。
    """
    parser = argparse.ArgumentParser(
        """Implementation of PPO to play Flappy Bird""")
    # Adam 学习率。过大容易震荡，过小学习慢。
    parser.add_argument("--lr", type=float, default=3e-5)
    # 折扣因子 gamma，越接近 1 越重视长期回报。
    parser.add_argument("--gamma", type=float, default=0.99)
    # 训练总 episode 数（上限）。
    parser.add_argument("--num_iters", type=int, default=20000)
    # TensorBoard 日志目录。
    parser.add_argument("--log_path", type=str, default="tensorboard_ppo")
    # 模型权重保存目录。
    parser.add_argument("--saved_path", type=str, default="trained_models")

    # GAE 中的 lambda，控制偏差-方差折中。
    parser.add_argument("--lmbda", type=float, default=0.95)
    # 每次收集到一批样本后，重复训练多少轮。
    parser.add_argument("--epochs", type=int, default=4)
    # PPO clip 范围 epsilon，限制策略每次更新幅度。
    parser.add_argument("--eps", type=float, default=0.2)
    # 触发一次 PPO 更新所需的样本数。
    parser.add_argument("--batch_size",type=int, default=2048 )
    # PPO 更新时的小批量大小。
    parser.add_argument("--mini_batch_size",type=int, default=256 )
    # 熵奖励系数，鼓励探索、避免策略过早塌缩。
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    # Critic 损失在总损失中的权重。
    parser.add_argument("--value_coef", type=float, default=0.5)
    
    # 梯度裁剪阈值，增强训练稳定性。
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    # 统计平均分/标准差时使用的滚动窗口大小。
    parser.add_argument("--metrics_window", type=int, default=100)
    # 收敛阈值：滚动平均分首次达到该值时，记录收敛速度 episode。
    parser.add_argument("--convergence_threshold", type=float, default=4.0)

    args = parser.parse_args()
    return args


class PolicyNet(nn.Module):
    """策略网络（Actor）。

    输入：状态 s（4 帧堆叠图像）
    输出：动作概率 pi(a|s)，shape=(B, 2)
    """
    def __init__(self):
        super(PolicyNet, self).__init__()
        # 卷积特征提取层：结构与 DQN 常见视觉骨干类似。
        self.conv1 = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU())
        self.conv3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU())
        self.flat = nn.Flatten()
        # 全连接层映射到高维表征。
        self.fc1 = nn.Sequential(nn.Linear(7 * 7 * 64, 512), nn.Tanh())
        # Dropout 可抑制过拟合，但也可能增加训练方差。
        self.drop = nn.Dropout(0.5)
        # 动作 logits（2 维离散动作）。
        self.fc3 = nn.Sequential(nn.Linear(512, 2))

    def forward(self, input):
        output = self.conv1(input)
        output = self.conv2(output)
        output = self.conv3(output)
        output = self.flat(output)
        output = self.drop(output)
        output = self.fc1(output)
        # softmax 得到合法概率分布，后续用于 Categorical 采样动作。
        return nn.functional.softmax(self.fc3(output), dim=1)


class ValueNet(nn.Module):
    """价值网络（Critic）。

    输入：状态 s
    输出：状态价值 V(s)，shape=(B, 1)
    """
    def __init__(self):
        super(ValueNet, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(7 * 7 * 64, 512), nn.Tanh(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
        )

    def forward(self, input):
        return self.net(input)


def compute_advantage(gamma, lmbda, td_delta):
    """旧版 GAE（不使用 done-mask）。

    该函数保留用于对照。当前训练主流程使用 compute_advantage_done_mask。
    """
    td_delta = td_delta.detach().cpu().numpy()
    advantage_list = []
    advantage = 0.0
    for delta in td_delta[::-1]:
        advantage = gamma * lmbda * advantage + delta
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(advantage_list, dtype=torch.float).view(-1, 1)


def compute_advantage_done_mask(gamma, lmbda, td_delta, dones, device):
    """计算带 done-mask 的 GAE（推荐实现）。

    公式：
        delta_t = r_t + gamma * V(s_{t+1}) * (1-done_t) - V(s_t)
        A_t = delta_t + gamma * lambda * (1-done_t) * A_{t+1}

    核心意义：
    - 当 done=1 时，优势递推会在该时间步断开，
      防止不同 episode 的价值信息相互污染。
    """
    td_delta = td_delta.detach().cpu().numpy().reshape(-1)
    dones = dones.detach().cpu().numpy().reshape(-1)
    advantage_list = []
    advantage = 0.0
    for delta, done in zip(td_delta[::-1], dones[::-1]):
        advantage = delta + gamma * lmbda * advantage * (1.0 - done)
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(advantage_list, dtype=torch.float, device=device).view(-1, 1)


def train(opt):
    """PPO 主训练循环。"""
    # 设定设备与随机种子。
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1993)
        device = torch.device("cuda")
    else:
        torch.manual_seed(123)
        device = torch.device("cpu")

    # 构建 Actor 与 Critic。
    actor = PolicyNet().to(device)
    critic = ValueNet().to(device)

    # 两个网络分别维护优化器，便于独立更新与调参。
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=opt.lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=opt.lr)

    # 断点恢复（默认注释）：如需 resume，取消注释即可。s
    if os.path.exists("{}/flappy_bird_actor_good".format(opt.saved_path)):
        checkpoint = torch.load("{}/flappy_bird_actor_good".format(opt.saved_path))
        actor.load_state_dict(checkpoint['net'])
        actor_optimizer.load_state_dict(checkpoint['optimizer'])
        print("load actor succ")
    
    if os.path.exists("{}/flappy_bird_critic_good".format(opt.saved_path)):
        checkpoint = torch.load("{}/flappy_bird_critic_good".format(opt.saved_path))
        critic.load_state_dict(checkpoint['net'])
        critic_optimizer.load_state_dict(checkpoint['optimizer'])
        print("load critic succ")

    # TensorBoard 日志写入器。
    writer = SummaryWriter(opt.log_path)
    # 初始化环境。
    game_state = FlappyBird("ppo")
    # 先执行一步拿到初始 state。
    state, reward, terminal = game_state.step(0)

    # 训练过程跟踪变量。
    max_reward = float("-inf")
    iter = 0  # episode 计数
    replay_memory = []  # 收集到的 on-policy 轨迹片段
    episode_returns = []  # 每个 episode 的总回报
    convergence_episode = None  # 首次达到收敛阈值的 episode
    train_start_time = time.time()
    update_count = 0  # 真实发生了多少次参数更新（按 batch 触发）

    # 外层循环：按 episode 训练直到达到 num_iters。
    while iter < opt.num_iters:
        # 每个 episode 开始时，重置终止标志与回报累计。
        terminal = False
        episode_return = 0.0

        # 内层循环：单个 episode 的时间步采样。
        while not terminal:
            # 用当前策略计算动作分布。
            prediction = actor(state)
            action_dist = torch.distributions.Categorical(prediction)
            # 从分布中采样动作（探索由策略分布自然完成）。
            action_sample = action_dist.sample()
            action = action_sample.item()

            # 与环境交互，得到下一状态、奖励、终止信号。
            next_state, reward, terminal = game_state.step(action)
            # 保存一条 transition：用于后续 PPO 更新。
            replay_memory.append([state, action, reward, next_state, terminal])
            state = next_state
            episode_return += reward

            # 当轨迹长度达到 batch_size，触发一次 PPO 更新。
            if len(replay_memory) >= opt.batch_size:
                # replay_memory 中每条元素形如 [s, a, r, s', done]。
                # zip(*replay_memory) 按列解包：把 N 条 transition 拆成 5 个长度为 N 的元组。
                # 例如 state_batch=(s0,s1,...), action_batch=(a0,a1,...), ...
                state_batch, action_batch, reward_batch, next_state_batch, terminal_batch = zip(*replay_memory)
                # 每个 state 原本是 (1,4,84,84)，沿 dim=0 拼接后得到 (N,4,84,84)，N=batch_size。
                # .to(device) 把批量状态移到 GPU/CPU，供 Actor/Critic 前向计算。
                states = torch.cat(state_batch, dim=0).to(device)
                # 将 Python 动作列表转为整型张量，形状 (N,) -> view(-1,1) 变为 (N,1)，
                # 便于后续 gather/log_prob 按列索引动作。
                actions = torch.tensor(action_batch, device=device).view(-1, 1)
                # 奖励转为 float32 张量 (N,1)，用于 td_target = r + gamma*V(s')*(1-done)。
                rewards = torch.tensor(reward_batch, dtype=torch.float32, device=device).view(-1, 1)
                # done 标志转为 float32 (N,1)：0=未结束，1=本步后 episode 终止。
                # 用 float 是为了后续可直接参与 (1-dones) 的广播运算。
                dones = torch.tensor(terminal_batch, dtype=torch.float32, device=device).view(-1, 1)
                # 与 states 同理，拼接所有 next_state 得到 (N,4,84,84)，供 Critic 估计 V(s')。
                next_states = torch.cat(next_state_batch, dim=0).to(device)

                # 计算 td_target、优势与 old_log_probs。
                # 这些是 PPO 目标构建所需的关键量。
                with torch.no_grad():
                    # td_target = r + gamma * V(s') * (1-done)
                    td_target = rewards + opt.gamma * critic(next_states) * (1 - dones)
                    # td_delta = td_target - V(s)
                    td_delta = td_target - critic(states)
                    # 使用 done-mask GAE 估计优势。
                    advantage = compute_advantage_done_mask(opt.gamma, opt.lmbda, td_delta, dones, device)
                    # old_log_probs 由“旧策略”计算并冻结（detach），
                    # 用于后续 ratio = exp(logp_new - logp_old)。
                    old_dist = torch.distributions.Categorical(actor(states))
                    old_log_probs = old_dist.log_prob(actions.squeeze(1)).unsqueeze(1).detach()
                    # 优势标准化：减小方差，常见稳定技巧。
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

                # 记录最后一个 mini-batch 的训练统计，写入 TensorBoard。
                last_actor_loss = 0.0
                last_critic_loss = 0.0
                last_entropy = 0.0
                last_ratio_mean = 1.0

                # 对同一批数据做多个 epoch 的 PPO 更新。
                for _ in range(opt.epochs):
                    # mini-batch 随机采样索引。
                    for index in BatchSampler(SubsetRandomSampler(range(len(replay_memory))), opt.mini_batch_size, False):
                        # 当前策略在 mini-batch 上的动作分布。
                        batch_probs = actor(states[index])
                        action_dist = torch.distributions.Categorical(batch_probs)
                        log_probs = action_dist.log_prob(actions[index].squeeze(1)).unsqueeze(1)
                        # PPO 核心比率项 r_t(theta)。
                        ratio = torch.exp(log_probs - old_log_probs[index])
                        # Clip 前后 surrogate。
                        surr1 = ratio * advantage[index]
                        surr2 = torch.clamp(ratio, 1 - opt.eps, 1 + opt.eps) * advantage[index]

                        # 熵项：鼓励策略保持随机性，避免过早确定化。
                        entropy = action_dist.entropy().mean()
                        # Actor 目标：最大化 min(surr1, surr2) + 熵。
                        # 由于优化器是最小化，这里取负号。
                        actor_loss = -torch.min(surr1, surr2).mean() - opt.entropy_coef * entropy
                        # Critic 目标：拟合 td_target。
                        critic_loss = nn.functional.mse_loss(critic(states[index]), td_target[index].detach())
                        # 总损失：actor + value_coef * critic。
                        total_loss = actor_loss + opt.value_coef * critic_loss

                        # 标准反向传播步骤。
                        actor_optimizer.zero_grad()
                        critic_optimizer.zero_grad()
                        total_loss.backward()
                        # 梯度裁剪防止梯度过大导致更新发散。
                        nn.utils.clip_grad_norm_(actor.parameters(), opt.max_grad_norm)
                        nn.utils.clip_grad_norm_(critic.parameters(), opt.max_grad_norm)
                        actor_optimizer.step()
                        critic_optimizer.step()

                        # 保存最后一次 mini-batch 统计值用于日志。
                        last_actor_loss = actor_loss.item()
                        last_critic_loss = critic_loss.item()
                        last_entropy = entropy.item()
                        last_ratio_mean = ratio.mean().item()

                # 记录“更新维度”指标。
                update_count += 1
                writer.add_scalar("train/actor_loss", last_actor_loss, update_count)
                writer.add_scalar("train/critic_loss", last_critic_loss, update_count)
                writer.add_scalar("train/entropy", last_entropy, update_count)
                writer.add_scalar("train/ratio_mean", last_ratio_mean, update_count)
                # PPO 是 on-policy 算法：这批数据更新完后清空缓存。
                replay_memory = []

        # 维护历史最高分。
        if episode_return > max_reward:
            max_reward = episode_return
            print(" max_reward Iteration: {}/{}, Reward: {}".format(iter + 1, opt.num_iters, episode_return))

        # 统计窗口指标（平均分、标准差、收敛速度等）。
        episode_returns.append(episode_return)
        window_size = min(len(episode_returns), opt.metrics_window)
        recent_scores = episode_returns[-window_size:]
        avg_score = sum(recent_scores) / window_size
        score_std = torch.tensor(recent_scores).std(unbiased=False).item() if window_size > 1 else 0.0
        elapsed_sec = time.time() - train_start_time

        # 收敛速度定义：平均分首次达到阈值时对应的 episode。
        if convergence_episode is None and avg_score >= opt.convergence_threshold:
            convergence_episode = iter + 1

        iter += 1

        # 每 10 个 episode 打印一次简要进度。
        if (iter + 1) % 10 == 0:
            print(
                "episode:{} \t score:{:.3f} \t avg_score({}ep):{:.3f} \t std:{:.3f} \t elapsed:{:.1f}s".format(
                    iter + 1, episode_return, window_size, avg_score, score_std, elapsed_sec
                )
            )

        # 写入 episode 维度指标。
        writer.add_scalar("metrics/score", episode_return, iter)
        writer.add_scalar("metrics/avg_score", avg_score, iter)
        writer.add_scalar("metrics/best_score", max_reward, iter)
        writer.add_scalar("metrics/score_std", score_std, iter)
        writer.add_scalar("metrics/training_time_sec", elapsed_sec, iter)
        # 与旧版可视化兼容。
        writer.add_scalar("step_rewards", episode_return, iter)
        if convergence_episode is not None:
            writer.add_scalar("metrics/convergence_speed_episode", convergence_episode, iter)

        # 周期保存 checkpoint（模型 + 优化器状态）。
        if (iter + 1) % 10 == 0:
            actor_dict = {"net": actor.state_dict(), "optimizer": actor_optimizer.state_dict()}
            critic_dict = {"net": critic.state_dict(), "optimizer": critic_optimizer.state_dict()}
            torch.save(actor_dict, "{}/flappy_bird_actor_good".format(opt.saved_path))
            torch.save(critic_dict, "{}/flappy_bird_critic_good".format(opt.saved_path))


if __name__ == "__main__":
    # 训练入口。
    opt = get_args()
    train(opt)

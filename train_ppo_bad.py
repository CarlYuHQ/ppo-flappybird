
import argparse
import os
import time
from torch.utils.data import BatchSampler, SubsetRandomSampler
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.flappy_bird import FlappyBird


def get_args():
    parser = argparse.ArgumentParser(
        """Implementation of PPO (bad variant) to play Flappy Bird""")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--num_iters", type=int, default=20000)
    parser.add_argument("--log_path", type=str, default="tensorboard_ppo_bad")
    parser.add_argument("--saved_path", type=str, default="trained_models/ppo_bad")
    parser.add_argument("--save_interval", type=int, default=10,
                        help="Save checkpoint every N episodes.")
    parser.add_argument("--lmbda", type=float, default=0.95)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--eps", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--mini_batch_size", type=int, default=64)
    parser.add_argument("--metrics_window", type=int, default=100)
    parser.add_argument("--convergence_threshold", type=float, default=4.0)

    args = parser.parse_args()
    return args


class PolicyNet(nn.Module):
    def __init__(self):
        super(PolicyNet, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU())
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU())
        self.conv3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU())
        self.flat = nn.Flatten()
        self.fc1 = nn.Sequential(nn.Linear(7 * 7 * 64, 512), nn.Tanh())
        self.drop = nn.Dropout(0.5)
        self.fc3 = nn.Sequential(nn.Linear(512, 2))

    def forward(self, input):
        output = self.conv1(input)
        output = self.conv2(output)
        output = self.conv3(output)
        output = self.flat(output)
        output = self.drop(output)
        output = self.fc1(output)
        return nn.functional.softmax(self.fc3(output), dim=1)


class ValueNet(nn.Module):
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
    td_delta = td_delta.detach().cpu().numpy()
    advantage_list = []
    advantage = 0.0
    for delta in td_delta[::-1]:
        advantage = gamma * lmbda * advantage + delta
        advantage_list.append(advantage)
    advantage_list.reverse()
    return torch.tensor(advantage_list, dtype=torch.float)


def train(opt):
    if torch.cuda.is_available():
        torch.cuda.manual_seed(1993)
        device = torch.device("cuda")
    else:
        torch.manual_seed(123)
        device = torch.device("cpu")

    os.makedirs(opt.saved_path, exist_ok=True)

    actor = PolicyNet().to(device)
    critic = ValueNet().to(device)
    actor_optimizer = torch.optim.Adam(actor.parameters(), lr=opt.lr)
    critic_optimizer = torch.optim.Adam(critic.parameters(), lr=opt.lr)

    actor_ckpt = os.path.join(opt.saved_path, "flappy_bird_actor")
    critic_ckpt = os.path.join(opt.saved_path, "flappy_bird_critic")
    if os.path.exists(actor_ckpt):
        checkpoint = torch.load(actor_ckpt, map_location=device)
        actor.load_state_dict(checkpoint["net"])
        actor_optimizer.load_state_dict(checkpoint["optimizer"])
        print("load actor succ")
    if os.path.exists(critic_ckpt):
        checkpoint = torch.load(critic_ckpt, map_location=device)
        critic.load_state_dict(checkpoint["net"])
        critic_optimizer.load_state_dict(checkpoint["optimizer"])
        print("load critic succ")

    writer = SummaryWriter(opt.log_path)
    game_state = FlappyBird("ppo_bad")
    state, reward, terminal = game_state.step(0)

    max_reward = float("-inf")
    iter = 0
    replay_memory = []
    episode_returns = []
    convergence_episode = None
    update_count = 0
    train_start_time = time.time()

    while iter < opt.num_iters:
        terminal = False
        episode_return = 0.0

        while not terminal:
            prediction = actor(state)
            action_dist = torch.distributions.Categorical(prediction)
            action = action_dist.sample().item()
            next_state, reward, terminal = game_state.step(action)
            replay_memory.append([state, action, reward, next_state, terminal])
            state = next_state
            episode_return += reward

        if episode_return > max_reward:
            max_reward = episode_return
            print(" max_reward Iteration: {}/{}, Reward: {}".format(
                iter + 1, opt.num_iters, episode_return))

        if len(replay_memory) > opt.batch_size:
            state_batch, action_batch, reward_batch, next_state_batch, terminal_batch = zip(*replay_memory)
            n = len(replay_memory)
            states = torch.cat(state_batch, dim=0).to(device)
            actions = torch.tensor(action_batch, device=device).view(-1, 1)
            rewards = torch.tensor(reward_batch, dtype=torch.float32, device=device).view(-1, 1)
            dones = torch.tensor(terminal_batch, dtype=torch.float32, device=device).view(-1, 1)
            next_states = torch.cat(next_state_batch, dim=0).to(device)

            with torch.no_grad():
                td_target = rewards + opt.gamma * critic(next_states) * (1 - dones)
                td_delta = td_target - critic(states)
                advantage = compute_advantage(opt.gamma, opt.lmbda, td_delta).to(device)
                old_log_probs = torch.log(actor(states).gather(1, actions)).detach()

            last_actor_loss = 0.0
            last_critic_loss = 0.0
            last_entropy = 0.0
            last_ratio_mean = 1.0

            for _ in range(opt.epochs):
                for index in BatchSampler(SubsetRandomSampler(range(n)), opt.mini_batch_size, False):
                    batch_probs = actor(states[index])
                    action_dist = torch.distributions.Categorical(batch_probs)
                    log_probs = action_dist.log_prob(actions[index].squeeze(1)).unsqueeze(1)
                    ratio = torch.exp(log_probs - old_log_probs[index])
                    surr1 = ratio * advantage[index]
                    surr2 = torch.clamp(ratio, 1 - opt.eps, 1 + opt.eps) * advantage[index]
                    actor_loss = torch.mean(-torch.min(surr1, surr2))
                    critic_loss = torch.mean(
                        nn.functional.mse_loss(critic(states[index]), td_target[index].detach()))
                    actor_optimizer.zero_grad()
                    critic_optimizer.zero_grad()
                    actor_loss.backward()
                    critic_loss.backward()
                    actor_optimizer.step()
                    critic_optimizer.step()

                    last_actor_loss = actor_loss.item()
                    last_critic_loss = critic_loss.item()
                    last_entropy = action_dist.entropy().mean().item()
                    last_ratio_mean = ratio.mean().item()

            update_count += 1
            writer.add_scalar("train/actor_loss", last_actor_loss, update_count)
            writer.add_scalar("train/critic_loss", last_critic_loss, update_count)
            writer.add_scalar("train/entropy", last_entropy, update_count)
            writer.add_scalar("train/ratio_mean", last_ratio_mean, update_count)
            replay_memory = []

        episode_returns.append(episode_return)
        window_size = min(len(episode_returns), opt.metrics_window)
        recent_scores = episode_returns[-window_size:]
        avg_score = sum(recent_scores) / window_size
        score_std = torch.tensor(recent_scores).std(unbiased=False).item() if window_size > 1 else 0.0
        elapsed_sec = time.time() - train_start_time

        if convergence_episode is None and avg_score >= opt.convergence_threshold:
            convergence_episode = iter + 1

        iter += 1

        if (iter + 1) % 10 == 0:
            print(
                "episode:{} \t score:{:.3f} \t avg_score({}ep):{:.3f} \t std:{:.3f} \t elapsed:{:.1f}s".format(
                    iter + 1, episode_return, window_size, avg_score, score_std, elapsed_sec
                )
            )

        writer.add_scalar("metrics/score", episode_return, iter)
        writer.add_scalar("metrics/avg_score", avg_score, iter)
        writer.add_scalar("metrics/best_score", max_reward, iter)
        writer.add_scalar("metrics/score_std", score_std, iter)
        writer.add_scalar("metrics/training_time_sec", elapsed_sec, iter)
        writer.add_scalar("step_rewards", episode_return, iter)
        if convergence_episode is not None:
            writer.add_scalar("metrics/convergence_speed_episode", convergence_episode, iter)

        if (iter + 1) % opt.save_interval == 0:
            torch.save(
                {"net": actor.state_dict(), "optimizer": actor_optimizer.state_dict()},
                actor_ckpt,
            )
            torch.save(
                {"net": critic.state_dict(), "optimizer": critic_optimizer.state_dict()},
                critic_ckpt,
            )
            print("checkpoint saved -> {}".format(opt.saved_path))


if __name__ == "__main__":
    opt = get_args()
    train(opt)

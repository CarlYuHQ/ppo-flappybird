
import argparse
import os
import time
from random import random, randint, sample

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from src.flappy_bird import FlappyBird


class DeepQNetwork(nn.Module):
    def __init__(self):
        super(DeepQNetwork, self).__init__()
        self.conv1 = nn.Sequential(nn.Conv2d(4, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True))
        self.conv2 = nn.Sequential(nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True))
        self.conv3 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True))
        self.fc1 = nn.Sequential(nn.Linear(7 * 7 * 64, 512), nn.ReLU(inplace=True))
        self.fc2 = nn.Sequential(nn.Linear(512, 2))

    def forward(self, input):
        output = self.conv1(input)
        output = self.conv2(output)
        output = self.conv3(output)
        output = output.view(output.size(0), -1)
        output = self.fc1(output)
        return self.fc2(output)


def get_args():
    parser = argparse.ArgumentParser(
        """Implementation of Deep Q Network to play Flappy Bird""")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--initial_epsilon", type=float, default=0.1)
    parser.add_argument("--final_epsilon", type=float, default=1e-4)
    parser.add_argument("--num_episodes", type=int, default=20000,
                        help="Stop after this many completed games.")
    parser.add_argument("--max_env_steps", type=int, default=20_000_000,
                        help="Safety cap on total environment steps.")
    parser.add_argument("--replay_memory_size", type=int, default=50000)
    parser.add_argument("--target_update_freq", type=int, default=1000,
                        help="Sync target network every N env steps.")
    parser.add_argument("--log_path", type=str, default="tensorboard_dqn")
    parser.add_argument("--saved_path", type=str, default="trained_models/dqn")
    parser.add_argument("--save_interval", type=int, default=10,
                        help="Save checkpoint every N episodes.")
    parser.add_argument("--metrics_window", type=int, default=100)
    parser.add_argument("--convergence_threshold", type=float, default=4.0)
    args = parser.parse_args()
    return args


def train(opt):
    if torch.cuda.is_available():
        torch.cuda.manual_seed(123)
        device = torch.device("cuda")
    else:
        torch.manual_seed(123)
        device = torch.device("cpu")

    os.makedirs(opt.saved_path, exist_ok=True)
    os.makedirs(opt.log_path, exist_ok=True)

    model = DeepQNetwork().to(device)
    target_q_net = DeepQNetwork().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=opt.lr)
    criterion = nn.MSELoss()

    ckpt_path = os.path.join(opt.saved_path, "flappy_bird_dqn")
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["net"])
        target_q_net.load_state_dict(checkpoint["target_net"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        print("load dqn checkpoint succ")

    writer = SummaryWriter(opt.log_path)
    game_state = FlappyBird("dqn")
    state, reward, terminal = game_state.step(0)

    replay_memory = []
    env_step = 0
    episode = 0
    episode_return = 0.0
    max_episode_return = float("-inf")
    episode_returns = []
    convergence_episode = None
    update_count = 0
    train_start_time = time.time()
    loss = 0.0

    while episode < opt.num_episodes and env_step < opt.max_env_steps:
        prediction = model(state)
        progress = min(1.0, env_step / max(opt.max_env_steps, 1))
        epsilon = opt.final_epsilon + (opt.initial_epsilon - opt.final_epsilon) * (1.0 - progress)

        if random() <= epsilon:
            action = randint(0, 1)
        else:
            action = prediction.argmax().item()

        next_state, reward, terminal = game_state.step(action)
        replay_memory.append([state, action, reward, next_state, terminal])
        state = next_state
        episode_return += reward
        env_step += 1

        if len(replay_memory) > opt.replay_memory_size:
            del replay_memory[0]

        if len(replay_memory) > 32:
            batch = sample(replay_memory, min(len(replay_memory), opt.batch_size))
            state_batch, action_batch, reward_batch, next_state_batch, terminal_batch = zip(*batch)
            states = torch.cat(state_batch, dim=0).to(device)
            actions = torch.tensor(action_batch, device=device).view(-1, 1)
            rewards = torch.tensor(reward_batch, dtype=torch.float32, device=device).view(-1, 1)
            dones = torch.tensor(terminal_batch, dtype=torch.float32, device=device).view(-1, 1)
            next_states = torch.cat(next_state_batch, dim=0).to(device)

            q_values = model(states).gather(1, actions)
            max_next_q_values = target_q_net(next_states).max(1)[0].view(-1, 1)
            q_targets = rewards + opt.gamma * max_next_q_values * (1 - dones)
            optimizer.zero_grad()
            loss = torch.mean(criterion(q_values, q_targets))
            loss.backward()
            optimizer.step()
            update_count += 1
            writer.add_scalar("train/critic_loss", loss.item(), update_count)
            writer.add_scalar("train/actor_loss", prediction.max().item(), update_count)
            writer.add_scalar("train/entropy", epsilon, update_count)
            writer.add_scalar("train/ratio_mean", 1.0, update_count)

        if env_step % opt.target_update_freq == 0:
            target_q_net.load_state_dict(model.state_dict())

        if terminal:
            episode += 1
            if episode_return > max_episode_return:
                max_episode_return = episode_return
                print(
                    " max_reward episode: {}/{}, env_step: {}, Reward: {:.3f}".format(
                        episode, opt.num_episodes, env_step, episode_return
                    )
                )

            episode_returns.append(episode_return)
            window_size = min(len(episode_returns), opt.metrics_window)
            recent_scores = episode_returns[-window_size:]
            avg_score = sum(recent_scores) / window_size
            score_std = torch.tensor(recent_scores).std(unbiased=False).item() if window_size > 1 else 0.0
            elapsed_sec = time.time() - train_start_time

            if convergence_episode is None and avg_score >= opt.convergence_threshold:
                convergence_episode = episode

            writer.add_scalar("metrics/score", episode_return, episode)
            writer.add_scalar("metrics/avg_score", avg_score, episode)
            writer.add_scalar("metrics/best_score", max_episode_return, episode)
            writer.add_scalar("metrics/score_std", score_std, episode)
            writer.add_scalar("metrics/training_time_sec", elapsed_sec, episode)
            writer.add_scalar("step_rewards", episode_return, episode)
            if convergence_episode is not None:
                writer.add_scalar("metrics/convergence_speed_episode", convergence_episode, episode)

            if episode % 10 == 0:
                print(
                    "episode:{} \t score:{:.3f} \t avg_score({}ep):{:.3f} \t std:{:.3f} \t env_step:{} \t elapsed:{:.1f}s".format(
                        episode, episode_return, window_size, avg_score, score_std, env_step, elapsed_sec
                    )
                )

            if episode % opt.save_interval == 0:
                torch.save(
                    {
                        "net": model.state_dict(),
                        "target_net": target_q_net.state_dict(),
                        "optimizer": optimizer.state_dict(),
                    },
                    ckpt_path,
                )
                print("checkpoint saved -> {}".format(opt.saved_path))

            episode_return = 0.0

    torch.save(
        {
            "net": model.state_dict(),
            "target_net": target_q_net.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        ckpt_path,
    )
    print("training done, final checkpoint -> {}".format(ckpt_path))


if __name__ == "__main__":
    opt = get_args()
    train(opt)

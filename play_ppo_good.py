"""
仅测试已训练的 PPO Actor（不更新参数、不写 TensorBoard）。

加载 trained_models/flappy_bird_actor_good，左侧为积分/规则面板，右侧为游戏画面。

用法:
    python play_ppo_good.py
    python play_ppo_good.py --max_episodes 20

操作: 关闭窗口或按 ESC 退出。
"""

import argparse
import os
import sys

import pygame
import torch

from src.flappy_bird import FlappyBird
from train_ppo_good import PolicyNet

PANEL_WIDTH = 300
PANEL_BG = (28, 32, 42)
PANEL_BORDER = (80, 90, 110)
TEXT_DIM = (200, 205, 215)
TEXT_BRIGHT = (255, 230, 80)

RULES_LINES = [
    "【计分规则】",
    "  每步存活  +0.1",
    "  过一根管  +3",
    "  撞障碍/着地  -1",
    "  贴天花板  -1",
    "",
    "过管数 = 游戏内计数",
    "本局回报 = 上列之和",
]


def get_args():
    parser = argparse.ArgumentParser("Play Flappy Bird with trained PPO policy")
    parser.add_argument("--saved_path", type=str, default="trained_models")
    parser.add_argument("--actor_file", type=str, default="flappy_bird_actor_good")
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max_episodes", type=int, default=0)
    return parser.parse_args()


def load_actor(path: str, device: torch.device) -> PolicyNet:
    if not os.path.exists(path):
        print(f"Checkpoint not found: {path}")
        sys.exit(1)
    actor = PolicyNet().to(device)
    checkpoint = torch.load(path, map_location=device)
    actor.load_state_dict(checkpoint["net"])
    actor.eval()
    print(f"Loaded actor: {path}")
    return actor


def choose_action(actor: PolicyNet, state: torch.Tensor, deterministic: bool) -> int:
    with torch.no_grad():
        probs = actor(state)
    if deterministic:
        return int(torch.argmax(probs, dim=1).item())
    return int(torch.distributions.Categorical(probs).sample().item())


def setup_play_display(env: FlappyBird) -> tuple[pygame.Surface, pygame.Surface, int, int, int]:
    """左侧独立面板 + 右侧游戏区。"""
    gw = env.screen_width
    gh = env.screen_height
    game_surface = pygame.Surface((gw, gh))
    FlappyBird.screen = game_surface
    env.defer_display_update = True

    composite = pygame.display.set_mode((PANEL_WIDTH + gw, gh))
    pygame.display.set_caption("PPO Play — 左：积分  右：游戏")
    return composite, game_surface, gw, gh


def draw_side_panel(
    composite: pygame.Surface,
    font: pygame.font.Font,
    small_font: pygame.font.Font,
    height: int,
    *,
    pipes: int,
    episode_return: float,
    step_reward: float,
    games_done: int,
    total_return: float,
    best_return: float,
    best_pipes: int,
    deterministic: bool,
) -> None:
    composite.fill(PANEL_BG, (0, 0, PANEL_WIDTH, height))
    pygame.draw.line(
        composite, PANEL_BORDER, (PANEL_WIDTH - 1, 0), (PANEL_WIDTH - 1, height), 2
    )

    x = 14
    y = 12
    title = font.render("积分面板", True, TEXT_BRIGHT)
    composite.blit(title, (x, y))
    y += 28

    for line in RULES_LINES:
        composite.blit(small_font.render(line, True, TEXT_DIM), (x, y))
        y += 17

    y += 8
    pygame.draw.line(composite, PANEL_BORDER, (x, y), (PANEL_WIDTH - 16, y), 1)
    y += 12

    stats = [
        ("本局过管", f"{pipes}"),
        ("本步奖励", f"{step_reward:+.1f}"),
        ("本局回报", f"{episode_return:.1f}"),
        ("已完成局数", f"{games_done}"),
        ("累计回报", f"{total_return:.1f}"),
        ("最高单局回报", f"{best_return:.1f}"),
        ("单局最多过管", f"{best_pipes}"),
        ("策略", "贪心" if deterministic else "随机采样"),
    ]
    for label, value in stats:
        composite.blit(small_font.render(label, True, TEXT_DIM), (x, y))
        composite.blit(font.render(value, True, TEXT_BRIGHT), (x + 118, y - 1))
        y += 26

    y += 6
    composite.blit(small_font.render("ESC 退出", True, (140, 150, 165)), (x, y))


def compose_frame(
    composite: pygame.Surface,
    game_surface: pygame.Surface,
    panel_w: int,
) -> None:
    composite.blit(game_surface, (panel_w, 0))
    pygame.display.update()


def play(opt) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = os.path.join(opt.saved_path, opt.actor_file)
    actor = load_actor(ckpt_path, device)
    deterministic = not opt.stochastic

    env = FlappyBird("PPO Play")
    env.fps = opt.fps
    composite, game_surface, gw, gh = setup_play_display(env)
    state, _, _ = env.step(0)

    pygame.font.init()
    font = pygame.font.SysFont("microsoftyahei,simhei,arial", 18)
    small_font = pygame.font.SysFont("microsoftyahei,simhei,arial", 14)

    episode_return = 0.0
    games_done = 0
    total_return = 0.0
    best_return = 0.0
    best_pipes = 0
    max_pipes_this_game = 0

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                running = False

        if not running:
            break

        action = choose_action(actor, state, deterministic)
        state, reward, terminal = env.step(action)
        episode_return += reward
        max_pipes_this_game = max(max_pipes_this_game, env.score)

        draw_side_panel(
            composite,
            font,
            small_font,
            gh,
            pipes=env.score,
            episode_return=episode_return,
            step_reward=reward,
            games_done=games_done,
            total_return=total_return,
            best_return=best_return,
            best_pipes=best_pipes,
            deterministic=deterministic,
        )
        compose_frame(composite, game_surface, PANEL_WIDTH)

        if terminal:
            games_done += 1
            total_return += episode_return
            best_return = max(best_return, episode_return)
            best_pipes = max(best_pipes, max_pipes_this_game)
            print(
                f"[局 {games_done}] 回报={episode_return:.1f} 过管={max_pipes_this_game} "
                f"| 累计回报={total_return:.1f} 最高局={best_return:.1f}"
            )
            episode_return = 0.0
            max_pipes_this_game = 0
            if opt.max_episodes > 0 and games_done >= opt.max_episodes:
                running = False

    pygame.quit()
    print("Done.")


if __name__ == "__main__":
    play(get_args())

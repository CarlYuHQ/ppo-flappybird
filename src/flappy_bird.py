"""
Flappy Bird 强化学习环境。

本文件实现了一个可被 PPO/DQN 调用的游戏环境，职责包括：
1) 游戏物理与碰撞逻辑；
2) 奖励与终止条件；
3) 画面渲染；
4) 状态构建（预处理 + 4 帧滑动窗口）。

环境接口（与训练脚本约定）：
    state, reward, terminal = env.step(action)

其中：
    - action: 0=不扇翅膀，1=扇翅膀
    - state:  torch.Tensor，形状 (1, 4, 84, 84)
    - reward: float，当前步奖励
    - terminal: bool，是否结束（死亡）
"""

from itertools import cycle
from numpy.random import randint
from pygame import Rect, init, time, display
from pygame.event import pump
from pygame.image import load
from pygame.surfarray import array3d, pixels_alpha
from pygame.transform import rotate
import numpy as np
import matplotlib.pyplot as plt
import os
print(os.getcwd())

from src.utils import pre_processing
import torch


class FlappyBird(object):
    """Flappy Bird 环境类。

    说明：
    - 类变量在首次加载时初始化 pygame 窗口与静态资源（所有实例共享）。
    - 实例变量在 __init__ 中重置每一局的状态（位置、速度、管道等）。
      死亡后会调用 self.__init__(self.name) 自动开新局。
    """

    # ---------- pygame 与窗口初始化（类级别，只执行一次） ----------
    init()
    fps_clock = time.Clock()
    screen_width = 288
    screen_height = 512
    screen = display.set_mode((screen_width, screen_height))
    display.set_caption('Deep Q-Network Flappy Bird')

    # ---------- 静态贴图资源 ----------
    base_image = load('assets/sprites/base.png').convert_alpha()
    background_image = load('assets/sprites/background-black.png').convert()

    # pipe_images[0]=上管道（旋转180°），pipe_images[1]=下管道
    pipe_images = [rotate(load('assets/sprites/pipe-green.png').convert_alpha(), 180),
                   load('assets/sprites/pipe-green.png').convert_alpha()]
    # 小鸟三帧动画：上拍翅、中间、下拍翅
    bird_images = [load('assets/sprites/redbird-upflap.png').convert_alpha(),
                   load('assets/sprites/redbird-midflap.png').convert_alpha(),
                   load('assets/sprites/redbird-downflap.png').convert_alpha()]
    # number_images = [load('assets/sprites/{}.png'.format(i)).convert_alpha() for i in range(10)]

    # 像素级碰撞掩码：True 表示该像素属于实体（非透明）
    bird_hitmask = [pixels_alpha(image).astype(bool) for image in bird_images]
    pipe_hitmask = [pixels_alpha(image).astype(bool) for image in pipe_images]

    # ---------- 游戏物理参数 ----------
    fps = 30                      # 帧率，影响仿真速度
    pipe_gap_size = 100           # 上下管道间隙高度（像素）
    pipe_velocity_x = -4          # 管道水平速度（负值表示向左移动）

    # 小鸟竖直运动参数
    min_velocity_y = -8           # 最小上升速度（未直接使用，保留自原版）
    max_velocity_y = 10           # 最大下落速度上限
    downward_speed = 1            # 每帧重力加速度（未扇翅时）
    upward_speed = -9             # 扇翅瞬间赋予的上升速度（负值向上）

    # 小鸟动画帧循环：0 -> 1 -> 2 -> 1 -> 0 ...
    bird_index_generator = cycle([0, 1, 2, 1])

    # ---------- 强化学习状态相关参数 ----------
    image_size = 84               # 预处理后的单帧边长
    frame_stack_size = 4          # 帧堆叠数量（提供时序信息，如速度趋势）

    def __init__(self, name="FlappyBird"):
        """初始化或重置一局游戏。

        Args:
            name: 窗口标题，也用于死亡后重启时保持一致。
        """
        self.name = name
        display.set_caption(self.name)

        # 帧计数、当前小鸟贴图索引、累计得分
        self.iter = self.bird_index = self.score = 0
        # 4 帧滑动窗口缓存，在 build_state 中维护
        self.frame_buffer = []

        # 碰撞盒尺寸（由贴图大小决定）
        self.bird_width = self.bird_images[0].get_width()
        self.bird_height = self.bird_images[0].get_height()
        self.pipe_width = self.pipe_images[0].get_width()
        self.pipe_height = self.pipe_images[0].get_height()

        # 小鸟初始位置：水平约 1/5 屏宽，垂直居中
        self.bird_x = int(self.screen_width / 5)
        self.bird_y = int((self.screen_height - self.bird_height) / 2)

        # 地面（base）位置与滚动参数
        self.base_x = 0
        self.base_y = self.screen_height * 0.79
        self.base_shift = self.base_image.get_width() - self.background_image.get_width()

        # 初始生成两根管道：第一根在屏幕右边缘，第二根在其右侧 1.5 屏宽处
        pipes = [self.generate_pipe(), self.generate_pipe()]
        pipes[0]["x_upper"] = pipes[0]["x_lower"] = self.screen_width
        pipes[1]["x_upper"] = pipes[1]["x_lower"] = self.screen_width * 1.5
        self.pipes = pipes

        # 竖直速度与扇翅标记
        self.current_velocity_y = 0
        self.is_flapped = False

    def generate_pipe(self):
        """随机生成一组新管道（上管道 + 下管道）。

        Returns:
            dict: 包含上下管道 x/y 坐标的字典。
        """
        x = self.screen_width + 10
        # gap_y 为管道间隙下沿的 y 坐标，随机化以增加环境多样性
        gap_y = randint(2, 10) * 10 + int(self.base_y / 5)
        return {
            "x_upper": x,
            "y_upper": gap_y - self.pipe_height,       # 上管道顶部 y
            "x_lower": x,
            "y_lower": gap_y + self.pipe_gap_size,     # 下管道顶部 y（间隙起点）
        }

    def is_collided(self):
        """检测小鸟是否发生碰撞（地面或管道）。

        检测分两层：
        1) 地面碰撞：小鸟底部触及 base_y；
        2) 管道碰撞：先用矩形包围盒粗筛，再用像素掩码精确判定。

        Returns:
            bool: True 表示发生碰撞。
        """
        # 1) 碰地检测
        if self.bird_height + self.bird_y + 1 >= self.base_y:
            return True

        bird_bbox = Rect(self.bird_x, self.bird_y, self.bird_width, self.bird_height)
        pipe_boxes = []
        for pipe in self.pipes:
            pipe_boxes.append(Rect(pipe["x_upper"], pipe["y_upper"], self.pipe_width, self.pipe_height))
            pipe_boxes.append(Rect(pipe["x_lower"], pipe["y_lower"], self.pipe_width, self.pipe_height))

            # 2) 粗筛：若小鸟矩形与当前管道两个部件都无重叠，则该管道安全
            if bird_bbox.collidelist(pipe_boxes) == -1:
                return False

            # 3) 精筛：对重叠区域做像素级 hitmask 与运算
            for i in range(2):
                cropped_bbox = bird_bbox.clip(pipe_boxes[i])
                min_x1 = cropped_bbox.x - bird_bbox.x
                min_y1 = cropped_bbox.y - bird_bbox.y
                min_x2 = cropped_bbox.x - pipe_boxes[i].x
                min_y2 = cropped_bbox.y - pipe_boxes[i].y
                if np.any(self.bird_hitmask[self.bird_index][min_x1:min_x1 + cropped_bbox.width,
                       min_y1:min_y1 + cropped_bbox.height] * self.pipe_hitmask[i][min_x2:min_x2 + cropped_bbox.width,
                                                              min_y2:min_y2 + cropped_bbox.height]):
                    return True
        return False

    def step(self, action):
        """环境标准接口：执行动作并返回下一状态。

        Args:
            action: 0=不动作，1=扇翅膀。

        Returns:
            tuple: (state, reward, terminal)
                - state: (1, 4, 84, 84) 的 GPU 张量
                - reward: 当前步奖励
                - terminal: 是否死亡结束
        """
        image, reward, terminal = self.next_frame(action)
        state = self.build_state(image)
        return state, reward, terminal

    def build_state(self, image):
        """将当前帧图像构建为神经网络输入状态（4 帧堆叠）。

        流程：
        1) 裁剪掉地面以下区域，减少无关信息；
        2) 调用 pre_processing 得到 (1,84,84)；
        3) 维护滑动窗口 frame_buffer；
        4) 拼接为 (1,4,84,84)。

        Args:
            image: pygame 渲染得到的 RGB 画面数组。

        Returns:
            torch.Tensor: 形状 (1, 4, 84, 84)，在 CUDA 上。
        """
        processed = pre_processing(
            # 只保留游戏主画面，去掉底部地面区域
            image[:self.screen_width, :int(self.base_y)],
            self.image_size,
            self.image_size,
        )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        frame = torch.tensor(processed, device=device)

        if not self.frame_buffer:
            # 首帧时用同一帧填满队列（冷启动）
            self.frame_buffer = [frame.clone() for _ in range(self.frame_stack_size)]
        else:
            # 滑动窗口：丢弃最旧帧，加入最新帧
            self.frame_buffer.pop(0)
            self.frame_buffer.append(frame)

        # dim=0 拼接 4 帧 -> (4,84,84)，再 unsqueeze 为 batch 维 -> (1,4,84,84)
        return torch.cat(self.frame_buffer, dim=0).unsqueeze(0)

    def next_frame(self, action):
        """推进游戏一帧，更新物理状态并返回奖励。

        奖励设计（当前版本）：
            - 每步存活：+0.1
            - 通过管道：+3（覆盖当步的 0.1）
            - 死亡：-1
            - 触顶（y==0）：-1（可与死亡奖励叠加逻辑需注意）

        Args:
            action: 0 或 1。

        Returns:
            tuple: (image, reward, terminal)
        """
        pump()  # 处理 pygame 事件队列，防止窗口无响应
        reward = 0.1
        terminal = False

        # 动作 1：扇翅膀，赋予向上速度
        if action == 1:
            self.current_velocity_y = self.upward_speed
            self.is_flapped = True

        # 计分：当小鸟中心 x 越过管道中心 x 的窄窗口时，判定通过一根管
        bird_center_x = self.bird_x + self.bird_width / 2
        for pipe in self.pipes:
            pipe_center_x = pipe["x_upper"] + self.pipe_width / 2
            if pipe_center_x < bird_center_x < pipe_center_x + 5:
                self.score += 1
                reward = 3
                break

        # 小鸟动画帧切换（每 3 个仿真步切一帧）
        if (self.iter + 1) % 3 == 0:
            self.bird_index = next(self.bird_index_generator)
            self.iter = 0
        # 地面贴图滚动（制造移动视觉效果）
        self.base_x = -((-self.base_x + 100) % self.base_shift)

        # 竖直运动更新：未扇翅时持续受重力加速
        if self.current_velocity_y < self.max_velocity_y and not self.is_flapped:
            self.current_velocity_y += self.downward_speed
        if self.is_flapped:
            self.is_flapped = False
        # 更新 y 坐标，并限制不超出上下边界（上边界在后续单独惩罚）
        self.bird_y += min(self.current_velocity_y, self.bird_y - self.current_velocity_y - self.bird_height)
        if self.bird_y < 0:
            self.bird_y = 0

        # 管道整体左移
        for pipe in self.pipes:
            pipe["x_upper"] += self.pipe_velocity_x
            pipe["x_lower"] += self.pipe_velocity_x

        # 管道管理：即将进入屏幕时生成新管；完全离开屏幕后删除最旧管
        if 0 < self.pipes[0]["x_lower"] < 5:
            self.pipes.append(self.generate_pipe())
        if self.pipes[0]["x_lower"] < -self.pipe_width:
            del self.pipes[0]

        # 死亡判定：碰撞后本局结束，并自动重置环境开新局
        if self.is_collided():
            terminal = True
            reward = -1
            self.__init__(self.name)

        # 触顶惩罚：鼓励策略不要一直贴在天花板
        if self.bird_y == 0:
            reward = -1

        # ---------- 渲染当前帧 ----------
        self.screen.blit(self.background_image, (0, 0))
        self.screen.blit(self.base_image, (self.base_x, self.base_y))
        self.screen.blit(self.bird_images[self.bird_index], (self.bird_x, self.bird_y))
        for pipe in self.pipes:
            self.screen.blit(self.pipe_images[0], (pipe["x_upper"], pipe["y_upper"]))
            self.screen.blit(self.pipe_images[1], (pipe["x_lower"], pipe["y_lower"]))

        # 将屏幕内容转为 numpy RGB 数组，供 pre_processing 使用
        image = array3d(self.screen)
        if not getattr(self, "defer_display_update", False):
            display.update()
        self.fps_clock.tick(self.fps)
        return image, reward, terminal

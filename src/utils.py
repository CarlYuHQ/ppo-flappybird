"""
图像预处理工具模块。

本模块为强化学习环境提供统一的视觉输入格式，将 pygame 渲染出的
RGB 游戏画面转换为神经网络可接受的张量形状。

典型输出形状：(1, H, W)，例如 (1, 84, 84)。
"""

import cv2
import numpy as np


def pre_processing(image, width, height):
    """将原始游戏画面预处理为灰度二值图。

    预处理流程（与经典 Atari/DQN 论文做法一致）：
    1) resize 到指定尺寸，降低计算与显存开销；
    2) 转灰度，去除颜色噪声；
    3) 二值化，突出前景（鸟、管道）与背景对比；
    4) 增加通道维并转为 float32，便于后续堆叠与送入网络。

    Args:
        image: 原始 RGB 图像，通常来自 pygame 的 array3d，形状约为 (H, W, 3)。
        width: 目标宽度（本项目通常为 84）。
        height: 目标高度（本项目通常为 84）。

    Returns:
        np.ndarray: 形状为 (1, height, width) 的 float32 数组。
    """
    # 先缩放再转灰度：减少无关细节，保留结构轮廓。
    image = cv2.cvtColor(cv2.resize(image, (width, height)), cv2.COLOR_BGR2GRAY)
    # 阈值二值化：像素 > 1 置 255，否则 0，形成黑白图。
    _, image = cv2.threshold(image, 1, 255, cv2.THRESH_BINARY)
    # 增加 batch/通道维 (1, H, W)，并转为 float32 供 torch 使用。
    return image[None, :, :].astype(np.float32)

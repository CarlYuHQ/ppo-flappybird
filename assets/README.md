# 游戏资源（需自行放置）

本仓库**不包含**精灵图二进制文件。请在本目录下创建 `sprites/`，并放入以下文件（与常见 Flappy Bird RL 项目一致）：

```
assets/sprites/
  background-black.png
  base.png
  pipe-green.png
  redbird-upflap.png
  redbird-midflap.png
  redbird-downflap.png
```

可从上游 Flappy Bird DQN/PPO 仓库复制 `assets/sprites/`，或从课程/作业提供的资源包解压到此处。缺少任一文件会导致 `pygame` 加载失败。

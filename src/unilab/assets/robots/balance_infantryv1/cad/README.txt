RoboMaster 平衡步兵 · 渲染用 MuJoCo 模型
==========================================

内容
    model.xml         模型入口
    *_link_*.stl      15 个合并后的网格（每个 link 一个）
    view.py           最小查看器
    README.txt        本文件

规模
    body        15
    joint       14 个铰链 + 1 个浮动基座
    闭合环       8 条 equality connect
    三角面       197,506
    顶点        80,879
    总质量       18.60 kg

怎么用
    1. pip install mujoco
    2. python view.py

限制（重要，请先读）
    - 纯视觉模型：所有 geom 的 contype / conaffinity 都是 0，没有任何碰撞。
      不要用它做仿真或强化学习训练 —— 直接 mj_step 会自由落体穿过地面。
    - 没有 actuator（电机）、没有地面、没有关节限位。
    - 网格经过 QEM 简化，保留约 8.5% 的面数，近距离观察会有棱面。
    - 它适合：出图、录视频、演示机构联动、作为动画的姿态参考。

注意
    整个目录必须放在纯英文路径下。
    MuJoCo 在 Windows 上无法打开含中文的路径，会报：
        ValueError: ParseXML: Error opening file
    例如 C:\work\rm_render\ 可以，C:\Users\张三\桌面\ 不行。

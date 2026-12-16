# balance_infantryv1

参考 `balance_infantry` 建的新机型资产。结构、关节语义、执行器顺序、传感器命名都对齐
`balance_infantry`，因此 `balance_infantryv1` 的 env owner 可以直接复用它的观测/奖励契约。

## 布局

| 路径 | 作用 |
|------|------|
| `balance_infantryv1.xml` | 纯机器人描述：body / joint / actuator / sensor / contact exclude，**不含 keyframe** |
| `scene_flat.xml` | 平地场景（地板 + 光照 + 材质）+ `home` keyframe，`fragment_files` 留空 |
| `assets/*.stl` | 15 个视觉网格，`compiler meshdir="assets"` |
| `cad/` | CAD 溯源文件（`model.xml` 导出原件、`1.txt`、渲染包 README/view.py），**不参与仿真** |

`home` keyframe 放在 `scene_flat.xml` 里（和 `balance_infantry` 的 `scene_rmuc.xml` 一致），
所以 task YAML 的 `fragment_files` 是 `[]`。**不要**再额外挂一个带 `home` 的 fragment，
否则 MuJoCo 会报 `repeated name 'home' in key`。

`cad/README.txt` 是渲染包原作者写的说明：那套 STL 只做渲染，没有碰撞、没有执行器、
没有关节限位，不能直接拿去训练。真正的碰撞体、执行器、传感器、闭合环全部在上面的
`balance_infantryv1.xml` 里重新建过。

## 坐标系

CAD (`cad/model.xml`) 的装配系是 **x = 横向、y = 前后、z = 上**，车轮轴也沿 `axis="1 0 0"`。
仓库契约是 **x = 前、y = 左、z = 上**，所以导出时整体绕 z 轴转了 +90°：

* 位置：`(x, y, z) → (-y, x, z)`
* 惯量：`(ixx, iyy, izz, ixy, ixz, iyz) → (iyy, ixx, izz, -ixy, -iyz, ixz)`
* 网格：15 个 visual geom 统一带 `quat="0.7071067811865476 0 0 0.7071067811865476"`
  （网格顶点与 body 系共用装配原点，所以整体转一次即可）

左/右的判定直接沿用 CAD 自己的 `left_*` / `right_*` 命名 → `+y` 是左。**前向 +x 是由
左手系推出来的，不是从 CAD 硬读的**：如果实机上车头朝向与 +x 相反，需要整体绕 z 转
180°（同时左右命名互换、`joystick.py` 的关节映射也要跟着换）。

## 机构

15 个 body = `base_link` + 左右各 7 个。每侧的树形结构：

```
base_link
├── {side}_front_link ── {side}_front_child1_link
└── {side}_rear_link ─┬─ {side}_rear_child1_link ── {side}_wheel_link
                     ├─ {side}_front_child2_link
                     └─ ({side}_rear_child1_link) ── {side}_front_child3_link
```

闭合靠 2 个 loop、每个 loop 2 对 `equality/connect`（`_minus` / `_plus` 两个 site 沿横向
偏移 ±5 mm，冗余但一致）：

* `loop1`：`{side}_front_child1_link` ↔ `{side}_front_child2_link`
* `loop2`：`{side}_front_child2_link` ↔ `{side}_front_child3_link`

home 位姿下 8 条约束残差全部 0.000 mm。

6 个执行器顺序同 `balance_infantry`：`[LF, RF, LR, RR, LW, RW]`。

左右轮：铰点保持 CAD 原始位置，间距 **0.3534 m** —— 轮子本体没有移动。

**只把碰撞圆柱沿轴向外移 30 mm**，让它落在渲染网格的胎面平面上：CAD 里胎面中心比轮子
铰点外偏约 33 mm，碰撞体若按铰点放，画面上的轮胎就会比实际接触线偏外。外移后碰撞中心
与胎面中心只差 3.0 / 4.7 mm，接触线间距 **0.4134 m**。

轮子的铰点、质心、视觉网格全部未动，x-z 腿平面几何完全不变，所以 VMC 杆长、
`default_L0`、`home` keyframe 都不用动；`base.py` 的 `WHEELBASE`（接触线间距）= 0.4134。

## VMC 五连杆参数

取自 `cad/model.xml` 的铰点距离，与 `cad/1.txt` 的「大腿上 179.4 / 大腿下 230」一致：

| 参数 | 值 | 来源 |
|------|-----|------|
| `L1 = L4` | 0.1794 m | hip → knee |
| `L2 = L3` | 0.2301 m | knee → wheel |
| `L5` | 0.0 | 两腿电机同轴 |
| `default_L0` | 0.28 m | 与 balance_infantry 保持一致（joint 动作空间不读取该值；FK 推出的 home 腿长是 0.2594 m） |

参考校准：同一 FK 约定下 `balance_infantry` 的 `default_L0` 算出 0.2803，与它配置里的
`0.28` 吻合，说明角度偏置（后 150°/前 30°）可以跨机型沿用。

## 落地行为（重要，别误判成模型坏了）

从 `home`（底盘 z=0.18，轮底离地 2.5 cm）释放、用 env 同量级关节 PD（kp=120 / kd=6）
压 3 s：

| 指标 | balance_infantryv1 | balance_infantry（对照） |
|------|--------------------|--------------------------|
| 终态底盘 z | 0.1089 m | 0.1303 m |
| 后仰角 | 43.7° | 31.4° |
| 最大接触穿透 | 6.9 mm | 15.8 mm |
| 终态最大速度 | 0.001 | 0.001 |

**轮腿平衡机器人本质是倒立摆，没有平衡控制器时它一定会倒**，v1 会向后仰 ~44° 靠底盘
+ 双轮停住。这是该机型的正常特性（参考机型同样后仰），不是碰撞体或质量参数错了；
v1 的接触穿透还比参考机型小一半。`test_landing_settles_without_explosion` 锁的是
"落地过程物理自洽"（不爆炸、不穿地、能停住、轮子参与支撑），不是"能站住"。

因此 `DEFAULT_ANGLES = 0` 不是静平衡位姿，策略必须在训练中学会主动平衡。

## 已知缺口（训练前必须补实测）

1. **关节限位（已照抄原型，但仍未上机实测）**：CAD 导出没有限位数据，现在
   `<joint range>` 与 `base.py` 的 `JOINT_LIMITS` 都沿用 `balance_infantry` 的实测值
   —— 前腿 `[-2.27, 2.40]`、后腿 `[-2.62, 1.57]`，两处由
   `test_joint_limits_match_env_table` 锁住一致性。v1 自己的机械行程仍需实测后同步两处。
2. **电机力矩包络**：现在是占位对称 `±40 N·m`（腿）/ `±4 N·m`（轮）。
   `balance_infantry` 因为气弹簧是 `-32.7 / +47.3` 的非对称区间，v1 需要按实机重新标。
3. **前向朝向**：见上，需在 viewer 里目视确认一次。
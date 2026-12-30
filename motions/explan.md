# HumanoidSoccer soccer npz 到 mjlab joint 顺序的转换说明

## 背景

`soccer-standard` 和 `soccer-stylized` 目录里的原始 npz 来自 HumanoidSoccer/IsaacLab 的 Unitree G1 数据。里面的 `joint_pos` 和 `joint_vel` 虽然都是 29 维，但列顺序不是 mjlab 里 Unitree G1 的 MJCF/depth-first joint 顺序。

HumanoidSoccer 生成这些 npz 时，最终保存的是 IsaacLab articulation 运行时的 `robot.data.joint_pos` / `robot.data.joint_vel` 顺序。mjlab 写入 MuJoCo 模型时则按自己的 G1 joint name 顺序查找 joint index。因此如果直接把原始 npz 的第 N 列写到 mjlab 的第 N 个 joint，上下肢、腰部和手臂的一部分值会被写到错误的 joint 上，导致仿真姿态明显错误。

## 新增转换工具

转换脚本位于：

```bash
/home/kosimo/mjlab/src/mjlab/scripts/convert_humanoid_soccer_npz_to_mjlab_order.py
```

默认运行命令：

```bash
/home/kosimo/mjlab/.venv/bin/python /home/kosimo/mjlab/src/mjlab/scripts/convert_humanoid_soccer_npz_to_mjlab_order.py
```

脚本默认读取：

- `/home/kosimo/mjlab/motions/soccer-standard`
- `/home/kosimo/mjlab/motions/soccer-stylized`

并输出到：

- `/home/kosimo/mjlab/motions/mjlab_soccer-standard`
- `/home/kosimo/mjlab/motions/mjlab_soccer-stylized`

## 转换内容

脚本会重排以下 joint 数组的列顺序：

- `joint_pos`
- `joint_vel`

同时会重排以下 body 数组的 body 维度顺序：

- `body_pos_w`
- `body_quat_w`
- `body_lin_vel_w`
- `body_ang_vel_w`

其余字段会原样保留，包括：

- `fps`
- `kick_leg`

转换后的 npz 会额外写入这些元数据，方便后续确认文件含义：

- `joint_names`: 转换后的 mjlab joint 顺序
- `source_joint_names`: 原始 HumanoidSoccer/IsaacLab joint 顺序
- `joint_order`: `mjlab_unitree_g1_depth_first`
- `source_joint_order`: `humanoid_soccer_isaaclab_articulation`
- `joint_order_source_indexes`: mjlab 每一列对应原始 npz 的哪一列
- `body_names`: 转换后的 mjlab body 顺序
- `source_body_names`: 原始 HumanoidSoccer/IsaacLab body 顺序
- `body_order`: `mjlab_unitree_g1_depth_first`
- `source_body_order`: `humanoid_soccer_isaaclab_articulation`
- `body_order_source_indexes`: mjlab 每个 body 对应原始 npz 的哪一列
- `body_order_note`: body 数组已转换到 mjlab body 顺序的说明

## joint 顺序映射

原始 HumanoidSoccer/IsaacLab joint 顺序：

```python
[
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "waist_yaw_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "waist_roll_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "waist_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
]
```

mjlab Unitree G1 joint 顺序：

```python
[
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
```

转换使用的索引是：

```python
joint_order_source_indexes = [
    0,
    3,
    6,
    9,
    13,
    17,
    1,
    4,
    7,
    10,
    14,
    18,
    2,
    5,
    8,
    11,
    15,
    19,
    21,
    23,
    25,
    27,
    12,
    16,
    20,
    22,
    24,
    26,
    28,
]
```

也就是说，转换后的：

```python
converted["joint_pos"][:, i] = original["joint_pos"][:, joint_order_source_indexes[i]]
converted["joint_vel"][:, i] = original["joint_vel"][:, joint_order_source_indexes[i]]
```

## body 顺序映射

body 顺序由同一套 articulation 顺序推导：`pelvis` 作为 root body 放在第 0 个，后续每个 actuated joint 对应其 child link；其中 `waist_pitch_joint` 对应 `torso_link`。

转换使用的索引是：

```python
body_order_source_indexes = [
    0,
    1,
    4,
    7,
    10,
    14,
    18,
    2,
    5,
    8,
    11,
    15,
    19,
    3,
    6,
    9,
    12,
    16,
    20,
    22,
    24,
    26,
    28,
    13,
    17,
    21,
    23,
    25,
    27,
    29,
]
```

也就是说，转换后的：

```python
converted["body_pos_w"][:, i] = original["body_pos_w"][:, body_order_source_indexes[i]]
converted["body_quat_w"][:, i] = original["body_quat_w"][
    :, body_order_source_indexes[i]
]
converted["body_lin_vel_w"][:, i] = original["body_lin_vel_w"][
    :, body_order_source_indexes[i]
]
converted["body_ang_vel_w"][:, i] = original["body_ang_vel_w"][
    :, body_order_source_indexes[i]
]
```

## 注意事项

本次转换的目标是让 `joint_*` 和 `body_*` 都可以直接按 mjlab 的 Unitree G1 顺序使用。转换后的 `body_names[15]` 应为 `torso_link`，因此 tracking 中按 mjlab body index 读取 `body_pos_w[:, 15]` 时会拿到 torso 的参考位姿。

`/home/kosimo/mjlab/src/mjlab/scripts/npz_to_mp4.py` 已经按 npz 中的 `joint_order` / `joint_names` 元数据做兼容：原始 HumanoidSoccer npz 会在渲染时重排，转换后的 `mjlab_*` npz 会直接按 mjlab 顺序写入，不会被二次重排。

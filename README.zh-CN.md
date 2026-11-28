# Franka OpenPI Runtime

[English](README.md) | [简体中文](README.zh-CN.md)

面向 Franka 机械臂与三路 Intel RealSense RGB 相机的 OpenPI 机器人端安全运行时（Fail-Closed Runtime）。支持固定末端锚点（`ee_anchor`）和七轴关节空间（`joint`）两种动作格式，并提供分级联调命令行工具，在允许真机运动前逐层校验模型元数据、相机画面、机械臂状态与安全边界。

## 核心特性

- **双动作格式支持**：同时支持 `ee_anchor`（笛卡尔空间固定末端锚点控制，内置 `panda_link8` ↔ `franky_ee` 坐标系转换与 WXYZ/XYZW 四元数处理）和 `joint`（七轴关节空间控制）。
- **默认拒绝的安全闸门（Fail-Closed SafetyGate）**：每次执行前对授权动作块进行原子化校验，覆盖关节限位与单步增量、笛卡尔 TCP 工作空间、最大单步平移/旋转、四元数归一化容差以及观测/指令/锚点超时检查。任何越界或硬件控制异常都会立即停机，绝不自动重试恢复。
- **分级联调 CLI（`franka-openpi`）**：提供 `inspect-metadata` → `check-cameras` → `capture-state` → `infer-recorded` → `shadow` → `execute-one` → `rollout` 完整验收流程，在真机通电运动前先完成离线与无运动验证。
- **多轮真机运行入口（`main.py`）**：支持内置任务提示词与预设起始关节角（`utils.py`）、手动摆位跳过复位（`--start-wo-reset`）、基座坐标系下的 OOD 起始位姿偏移（`configs/start_poses.yaml`），以及每轮显式人工确认。
- **结构化运行日志**：自动将生效配置、策略契约（contract）、解码后的动作块以及运行时/安全事件保存到 `outputs/` 目录。

## 环境要求

- **Python**：`3.10`（`>=3.10,<3.11`）
- **系统级硬件依赖**（需预先安装在系统 Python 中，并通过 `--system-site-packages` 继承到虚拟环境）：
  - `franky`（Franka 机械臂与夹爪控制）
  - `pyrealsense2`（Intel RealSense RGB 相机采集）
  - `opencv-python`（`cv2`，用于 `check-cameras` 保存检查图片）
- **Python 依赖**（通过 `pyproject.toml` 自动安装）：
  - `numpy`、`scipy`、`PyYAML`、`openpi-client==0.1.2`
- **硬件环境**：局域网可达的 Franka 机械臂、三台 Intel RealSense 相机（`cam_high`、`cam_left_wrist`、`cam_right_wrist`），以及运行 OpenPI 策略服务的 GPU 主机。

## 安装

创建可继承系统硬件包的 Python 3.10 虚拟环境，并以可编辑模式安装本项目：

```bash
python3.10 -m venv --system-site-packages .venv
.venv/bin/pip install -e .
```

## 配置说明

所有运行时配置均位于 `configs/` 目录，部署到新设备前请逐项核对：

| 配置文件 | 说明与关键字段 |
| --- | --- |
| `configs/robot.yaml` | 将 `robot_ip` 替换为你的 Franka 控制器 IP；配置速度/加速度缩放（`relative_velocity`、`relative_acceleration`）、`motion_enabled` 以及夹爪参数（`open_width_m`、`grasp_width_m`、`speed_m_s`、`force_n`、`epsilon_outer`）。 |
| `configs/cameras.yaml` | 将三个 `REPLACE_WITH_SERIAL_*` 占位符替换为 `cam_high`、`cam_left_wrist`、`cam_right_wrist` 对应的真实相机序列号，并确认分辨率与帧率。 |
| `configs/safety.yaml` | 实测并核对关节限位（`joint.*`）、笛卡尔工作空间与单步阈值（`cartesian.*`）以及时间戳新鲜度上限（`time.*`）。确认无误后再将 `confirmed` 设为 `true`。 |
| `configs/rollout.yaml` | 配置每次执行的步长（`execution_horizon`）、单轮最大步数（`max_episode_steps`）、日志目录（`output_dir`）及人工确认开关。 |
| `configs/start_poses.yaml` | 可选的基座坐标系（`robot_base`）/ `panda_link8` OOD 起始位姿偏移（如 `left_rotated`、`right_rotated`、`forward_elevated`），非 `nominal` 配置需确认后设置 `confirmed: true`。 |

## 分级验收流程（强烈建议）

首次在新机械臂上部署时，建议使用 `franka-openpi` 按顺序逐级完成验收（在第 1–5 步通过前，建议保持 `motion_enabled: false` 与 `confirmed: false`）：

```bash
# 1. 校验模型服务端元数据契约（无需硬件）
.venv/bin/franka-openpi inspect-metadata --policy-type ee_anchor --host 127.0.0.1 --port 8000

# 2. 核对三路相机序列号、逻辑命名与 RGB 通道（无运动）
.venv/bin/franka-openpi check-cameras --policy-type ee_anchor

# 3. 采集并检查当前机械臂与相机状态快照（无运动）
.venv/bin/franka-openpi capture-state --policy-type ee_anchor

# 4. 使用录制快照做离线推理测试（也可直接运行 scripts/run_offline_check.sh）
.venv/bin/franka-openpi infer-recorded --policy-type ee_anchor --capture outputs/<run_dir>/snapshot.npz --prompt "任务描述"

# 5. Shadow 模式：实时采集 + 推理 + 安全校验，仅干跑不驱动真机（无运动）
.venv/bin/franka-openpi shadow --policy-type ee_anchor --steps 20 --prompt "任务描述"

# 6. 单步真机验证（需传入 --enable-motion 并输入 "EXECUTE ONE SAFE TARGET"）
.venv/bin/franka-openpi execute-one --policy-type ee_anchor --prompt "任务描述" --enable-motion
```

更多子命令与参数可通过 `.venv/bin/franka-openpi --help` 查看。

## 运行真机任务（`main.py`）

### 1. 建立 OpenPI 策略服务端口转发

先在 GPU 主机上启动 OpenPI 模型服务并监听 `8000` 端口。然后在机器人控制电脑上通过 SSH 将本地 `127.0.0.1:8000` 转发到 GPU 主机的 `8000` 端口：

```bash
ssh -N -L 8000:127.0.0.1:8000 YOUR_GPU_HOST
```

### 2. 启动真机运行

在机器人电脑上另开一个终端，将机械臂手动摆放到任务起点后运行：

```bash
.venv/bin/python main.py \
  --task-name my_task \
  --prompt "Pick up the object and place it in the bowl." \
  --start-wo-reset \
  --num-episodes 1 \
  --enable-motion
```

- 加上 `--start-wo-reset` 时，机械臂会直接从当前位姿开始，不执行 `utils.py` 中的预设关节复位，此时 `--task-name` 仅作为运行日志中的任务标识。
- 不加 `--start-wo-reset` 时，程序会自动复位到 `utils.py` 中对应任务的预设起始关节角（并可配合 `--start-variant <name>` 叠加 `configs/start_poses.yaml` 中的偏移）。
- 每轮开始前，终端会要求输入 `RESET AND RUN EPISODE <轮数>` 进行人工确认。
- 所有运行日志、生效配置、契约和解码动作块均保存在 `outputs/` 目录中。

### `main.py` 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--task-name` | `default` | 任务名称；若未传 `--prompt`，则必须在 `utils.py` 的 `TASK_DICT` 中已定义。 |
| `--prompt` | `None` | 发送给策略服务的自然语言指令（会覆盖 `TASK_DICT` 中的默认描述）。 |
| `--policy-type` | `ee_anchor` | 动作格式，可选 `ee_anchor` 或 `joint`。 |
| `--host` / `--port` | `127.0.0.1` / `8000` | OpenPI 策略服务地址与端口。 |
| `--num-episodes` | `1` | 连续运行的轮数。 |
| `--start-wo-reset` | `False` | 已手动摆放到起始位姿时跳过自动关节复位。 |
| `--start-variant` | `nominal` | 指定 `--start-config` 中的起始位姿偏移方案（不可与 `--start-wo-reset` 同时使用）。 |
| `--start-config` | `configs/start_poses.yaml` | 起始位姿偏移配置文件路径。 |
| `--robot-config` / `--cameras-config` / `--safety-config` / `--rollout-config` | `configs/*.yaml` | 自定义覆盖各 YAML 配置文件路径。 |
| `--enable-motion` | `False` | 显式允许真机运动（`main.py` 必填）。 |

## 目录结构

```text
franka-openpi-runtime/
├── main.py                        # 多轮真机运行入口
├── env.py                         # 机械臂复位封装与 OOD 起始位姿插值
├── utils.py                       # 任务提示词、预设起始关节角与位姿偏移工具
├── pyproject.toml                 # 包元数据与 franka-openpi 命令行入口定义
├── configs/
│   ├── robot.yaml                 # 机械臂 IP、动力学缩放、运动开关与夹爪参数
│   ├── cameras.yaml               # RealSense 相机序列号与分辨率帧率
│   ├── safety.yaml                # 关节/笛卡尔安全边界与时间戳超时阈值
│   ├── rollout.yaml               # 执行步长、最大步数与输出目录
│   └── start_poses.yaml           # 可选的 OOD 起始位姿偏移配置
├── scripts/
│   └── run_offline_check.sh       # 离线快照推理辅助脚本
└── src/franka_openpi_runtime/
    ├── cli.py                     # 分级联调命令行 franka-openpi
    ├── runtime.py                 # 采集 → 推理 → 解码 → 安全校验 → 执行主循环
    ├── bootstrap.py               # 硬件、通信、安全闸门与执行器装配
    ├── config.py                  # 配置加载与真机就绪校验
    ├── metadata.py                # 策略服务端元数据契约校验
    ├── policy_client.py           # OpenPI WebSocket 客户端封装
    ├── scheduler.py               # 解码动作块调度器
    ├── run_logging.py             # 结构化运行日志记录器
    ├── adapters/                  # ee_anchor、joint 适配器与坐标系转换
    ├── executors/                 # 真机 Franky 执行器与 Dry-Run 执行器
    ├── hardware/                  # Franky 机械臂/夹爪、RealSense 相机与模拟后端
    └── safety/                    # SafetyGate、关节限位与笛卡尔限位校验
```

## 安全提示

本软件直接控制实体机械臂。运行前请务必确保实体急停按钮（E-Stop）触手可及，在核实工作空间与相机序列号映射之前不要开启 `motion_enabled: true` 和 `confirmed: true`，并建议从保守的速度/加速度缩放及 `execution_horizon: 1` 开始测试。

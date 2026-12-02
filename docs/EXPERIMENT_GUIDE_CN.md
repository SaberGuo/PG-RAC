# PG-RAC 实机部署与分步飞行试验操作手册（对应论文 Section VII-C & Fig. 9）

本手册配套 `pgrac_realworld_deploy_kit_20261130` 部署包，用于完成 IEEE T-RO 论文 **Section VII-C (`Real-World Flight Experiments`)** 与 **Fig. 9 (`fig_real_flight.pdf`)** 所需的全部室内真机对比飞行与数据采集。

> **核心设计优势（零混杂单权重三模式对比）**：
> 部署包内嵌的 `checkpoints/pgrac_v33_seed281801.pt` 为论文最新 `v33` 三维全谱系 `PG-RAC` 主力权重（含三维因果局部高程体素缓存 `VoxelEgoCache` 与垂向越障头 `overflight_head`）。由于采用了正交解耦训练，**同一份权重文件**在 `--mode pgrac`（开启在线因果记忆）、`--mode nomem`（关闭在线记忆，退化为 $\mathcal{L}_4^{\mathrm{no\text{-}mem}}$）与 `--mode dob`（解析扰动观测器 `Analytical-DOB`）下共享**逐比特完全一致**的空间避障与三维越障主干，彻底消除了真机对比试验中不同训练随机种子带来的干扰！

---

## 一、 硬件清单与软件环境准备

### 1.1 推荐真机硬件配置
| 模块 | 推荐型号 / 规格 | 作用与接口要求 |
| :--- | :--- | :--- |
| **机架与动力** | `380–500 mm` 轴距 X 型四旋翼（带全包围桨保） | 建议起飞总重 `1.1–1.6 kg`，推重比 $\ge 2.8:1$（单桨失效悬停要求推重比充足） |
| **飞控与电调** | `Pixhawk 6C / 6X / Holybro Kakute H7` + **支持双向 DShot 的四合一电调** | 运行 `PX4 v1.14` 或 `v1.15`，开启 `DSHOT_BIDIR_ENABLE = 1` 以输出 `/fmu/out/esc_status` 实时转速 |
| **机载激光雷达** | **Livox Mid-360**（前倾安装 `+15°` 俯仰角） | 10 Hz 发布 `sensor_msgs/msg/PointCloud2`（话题 `/livox/lidar_pointcloud2`） |
| **机载算力板** | `NVIDIA Jetson Orin NX 16GB` 或 `Intel NUC` | Ubuntu 20.04/22.04 + ROS2 Foxy/Humble + PyTorch 2.x（推理仅需 ~2–4 ms，无在线 ODE 积分开销） |
| **里程计源** | `FAST-LIO2`（Mid-360 内置 IMU）或室内动捕（MoCap / Vicon / OptiTrack） | 通过 `uXRCE-DDS` 融合至 PX4 EKF2（`EV` 外部视觉融合）或直接加 `--use-external-odom` |
| **场地安全防护** | 顶部安全绳（初期调试）+ 地面缓冲海绵垫（$\ge 10\,\text{cm}$ 厚）+ 工业横风风扇 | $\mathcal{F}$ / $\mathcal{FW}$ 单桨失效试验**必须**在海绵垫上方进行！ |

### 1.2 机载端一键编译与环境依赖
将整个 `pgrac_realworld_deploy_kit_20261130` 文件夹拷贝至机载电脑后，依次执行：

```bash
cd ~/pgrac_realworld_deploy_kit_20261130

# 1. 安装基础编译与 Python 依赖（Ubuntu）
sudo apt-get update && sudo apt-get install -y build-essential libeigen3-dev python3-yaml

# 2. 编译单旋翼失效非线性 C0 SQP 分配器动态库（生成 libnative_api.so）
bash pgrac_deploy/native_c0/build_native_c0.sh

# 3. 运行离线全链路自检（不上桨！验证 strict=True 权重、坐标变换、质量缩放与推理耗时）
python3 scripts/verify_onboard_kit.py
```
当终端输出 `ALL ONBOARD SELF-TESTS PASSED` 且 `p95 < 10 ms` 时，软件链路即验证完毕。

---

## 二、 上机前必做的两项关键标定（严禁跳过！）

### 2.1 飞机质量、推力系数与雷达外参配置（`config/airframe_params.yaml`）
打开 `config/airframe_params.yaml`，实测并填写以下 4 个核心物理量：
1. **`mass_kg`**：带电池与雷达的实际起飞总重（电子秤实测，精确到 `0.01 kg`）。
2. **`motor_constant_N_per_radps2` ($k_f$)**：单旋翼推力系数。若无拉力计，可先在手动悬停 10 秒后读取 `/fmu/out/esc_status` 的平均悬停转速 $\bar{\omega}_{\mathrm{hov}}\,(\text{rad/s})$，由公式直接算出：
   $$k_f = \frac{m_{\mathrm{real}} \cdot 9.81}{4 \cdot \bar{\omega}_{\mathrm{hov}}^2}$$
   > **原理说明**：`proprio_buffer.py` 内置了动态相似性缩放（Dynamic Similarity Scaling），会自动将真机转速与推力映射到参考机型（`1.10 kg`）的无量纲工作点，确保平静悬停时残差补偿精确保持中性（$\|\Delta \mathbf{a}_{\mathrm{ff}}\|_2 \approx 0$），无需针对新机架重新训练网络！
3. **`extrinsic_t_body_sensor_flu_m` 与 `extrinsic_pitch_deg`**：测量 Livox Mid-360 光学中心相对于飞控/机体几何中心在 **FLU 坐标系（前 X、左 Y、上 Z）** 下的位置偏移 `[dx, dy, dz]`（米）及安装前倾角（默认前倾朝下 `+15.0` 度）。
4. **`safety` 电子围栏**：根据实验室场地长宽高修改 `geofence_x/y/z_min/max_m`。一旦越界、倾角超限或里程计断流超过 `0.10 s`，节点会自动触发 `AUTO.LAND` 降落保护。

### 2.2 电机序号映射核对（仅针对 Stage 3/4 单桨失效试验）
在执行 `direct_so3_motors` 或 $\mathcal{F}/\mathcal{FW}$ 单桨停机前，**必须卸下螺旋桨**在 PX4 Actuator Testing 界面核对电机编号与转向是否与标准 PX4 `Quadrotor X`（及训练规范）一致：

| 策略/分配器数组下标 (`u_norm[0..3]`) | 机体 FLU 象限位置 | 旋转方向（俯视） | 对应 PX4 `ActuatorMotors` 通道 | 单桨失效工况 ($\mathcal{F}, \mathcal{FW}$) 动作 |
| :---: | :---: | :---: | :---: | :--- |
| **`Motor 0`** | **右前 (Front-Right)**, `(+x, -y)` | **逆时针 (CCW)** | `control[0]` (Motor 1) | **主动切断为 `0.0`** ($\hat{\nu}_0 = 0$) |
| **`Motor 1`** | **左后 (Rear-Left)**, `(-x, +y)` | **逆时针 (CCW)** | `control[1]` (Motor 2) | $\mathrm{C}_0$ SQP 主升力与姿态维持 |
| **`Motor 2`** | **左前 (Front-Left)**, `(+x, +y)` | **顺时针 (CW)** | `control[2]` (Motor 3) | $\mathrm{C}_0$ SQP 差动滚转/俯仰维持 |
| **`Motor 3`** | **右后 (Rear-Right)**, `(-x, -y)` | **顺时针 (CW)** | `control[3]` (Motor 4) | $\mathrm{C}_0$ SQP 偏航自旋平衡 |

---

## 三、 渐进式四阶段实机飞行试验流程

每次试验前，遥控器必须配置三个档位开关：
- **Position 模式**（随时接管悬停救机）
- **Offboard 模式**（切入 `PG-RAC` 控制）
- **Kill Switch 急停开关**（紧急断电锁桨）

### 阶段 0：桌面卸桨联调（`--dry-run`）
1. **卸下全部四支螺旋桨**，启动 `MicroXRCEAgent`、Livox ROS2 驱动及里程计节点（如 `FAST-LIO2`）。
2. 启动干跑模式：
   ```bash
   bash ros2_px4_node/launch_real_flight.sh --regime N --mode pgrac --dry-run
   ```
3. 手持飞机在场地内沿 $+X$ 方向走动并轻微倾斜机身：
   - 检查终端无 `odometry_timeout` 或 `lidar_timeout` 报错；
   - 结束并检查 `logs/` 下生成的 `.jsonl` 中 `observed_bins` 正常（通常 `400–1200` 个有效射线格），`latency_ms < 10 ms`。

### 阶段 1：标称无风障碍物穿越对比（Regime $\mathcal{N}$，目标速度 `1.0 m/s`）
1. **场地布置**：在起点前方 `x = 2.0 m` 至 `6.5 m` 区域交错摆放 3–4 根泡沫圆柱（直径 `30–40 cm`）及 1 个三维窄门框（净宽 `0.85–1.0 m`），终点设在 `--goal-x 7.5 --goal-y 0.0`。
2. **推荐安全执行策略**：保持 `healthy_exec_mode: "px4_accel_setpoint"`（外环输出 ENU 净加速度指令交由 PX4 成熟姿态内环跟踪，安全性最高）。
3. **成对 A/B 飞行（建议各飞 5 架次）**：
   - 先用遥控器在 `Position` 模式下起飞并悬停在 `(0, 0, 1.2 m)`；
   - 机载端启动 `PG-RAC`：
     ```bash
     bash ros2_px4_node/launch_real_flight.sh --regime N --mode pgrac --goal-x 7.5
     ```
   - 切入 `Offboard` 模式：飞机自动悬停稳定 3 秒后进入 `POLICY_TRACK` 自主避障穿门，到达终点 `0.45 m` 内自动进入 `GOAL_HOLD` 悬停，随后切回 `Position` 降落。
   - 保持场地与电量一致，切换为无记忆基线重复 5 架次：
     ```bash
     bash ros2_px4_node/launch_real_flight.sh --regime N --mode nomem --goal-x 7.5
     ```
   - **预期现象（验证论文标称中性定理）**：两者的飞行轨迹平滑度、通关速度与最小避障净空几乎完全一致，且 `PG-RAC` 日志中的 $\|\Delta \mathbf{a}_{\mathrm{ff}}\|_2$ 保持极小（`< 0.12 m/s²`），证明在线残差分支在无扰动标称工况下绝不干扰名义避障性能。

### 阶段 2：工业风扇横风阵风穿越对比（Regime $\mathcal{W}$，目标速度 `1.0 m/s`）
1. **场地布置**：保持阶段 1 的圆柱与窄门框不变，在门框前侧方（如 `x = 3.5–5.0 m, y = -1.8 m`）架设 1–2 台大功率工业风扇向 $+Y$ 方向吹风（用风速计实测航道中心横风风速约 `3.5–5.0 m/s`，记录实测风速数值以便填入论文！）。
2. **成对 A/B 飞行（各飞 5 架次）**：
   ```bash
   # 组 A：完整 PG-RAC
   bash ros2_px4_node/launch_real_flight.sh --regime W --mode pgrac --goal-x 7.5

   # 组 B：无记忆基线 PG-RAC-NoMem（同一权重文件）
   bash ros2_px4_node/launch_real_flight.sh --regime W --mode nomem --goal-x 7.5
   ```
3. **预期现象（核心看点）**：进入风扇横风区后，`PG-RAC` 的 16 帧因果本体编码器在 `0.1–0.2 s` 内感知比力残差，主动输出迎风前馈加速度 $\Delta \mathbf{a}_{\mathrm{ff}}$，紧贴门框中心无碰撞穿过；而 `PG-RAC-NoMem` 会出现明显的下风向横向漂移（擦碰门框立柱或被迫大幅减速偏航）。

### 阶段 3 & 4：单旋翼完全停机容错飞行与复合横风试验（Regimes $\mathcal{F}$ & $\mathcal{FW}$，目标速度 `0.5 m/s`）
> **安全警告**：本阶段飞机将进入高速偏航自旋（约 `12–18 rad/s`）的三桨受控飞行状态！务必清场、铺满厚海绵垫，并先完成空旷场地悬停切三桨测试，再放入泡沫轻质障碍物！
> **关键里程计提示**：三桨自旋角速度极高，普通视觉 VIO 会因运动模糊失效；本阶段**必须使用室内动捕（MoCap）或高频激光雷达里程计（`FAST-LIO2` 配合高量程 IMU）**。

1. **先做空旷海绵垫上方悬停切三桨验证**：
   - 将 `--goal-x` 设为 `2.0`，飞机在 `x >= 1.5 m`（或手动发送 `ros2 topic pub --once /pgrac/trigger_fault std_msgs/msg/Bool "{data: true}"`）时切断 `Motor 0`，自动无缝切入 C++ $\mathrm{C}_0$ SQP 自旋中心分配器。确认三桨自旋高度与位置收敛稳定。
2. **正式障碍物容错飞行（Regime $\mathcal{F}$ 无风 / Regime $\mathcal{FW}$ 开风扇，建议各 3–5 架次）**：
   ```bash
   # Regime F（单旋翼停机 + 障碍物穿越）
   bash ros2_px4_node/launch_real_flight.sh --regime F --mode pgrac --goal-x 6.0
   bash ros2_px4_node/launch_real_flight.sh --regime F --mode nomem --goal-x 6.0

   # Regime FW（单旋翼停机 + 工业风扇横风 + 障碍物穿越）
   bash ros2_px4_node/launch_real_flight.sh --regime FW --mode pgrac --goal-x 6.0
   bash ros2_px4_node/launch_real_flight.sh --regime FW --mode nomem --goal-x 6.0
   ```

---

## 四、 试验后一键生成论文数据与 Fig. 9 矢量图

全部架次飞完后，所有高频黑匣子日志均保存在 `logs/flight_*.jsonl`。直接运行：

```bash
# 若记录了场地内圆柱/门框立柱的局部坐标，可整理为 arena_obstacles.json 一并传入以精确统计最小净空：
# [{"x": 2.5, "y": 0.35, "r": 0.18}, {"x": 4.2, "y": -0.45, "r": 0.15}, ...]
python3 scripts/evaluate_and_plot_fig9.py \
  --log-dir logs/ \
  --out-pdf fig_real_flight.pdf
```

### 回填至 IEEE T-RO 论文（Section VII-C）的数据核对清单
完成飞行后，只需将以下 4 项材料发回（或直接替换至论文目录 `paper_pgrac_tro_20261124/latex/`），即可在 10 分钟内定稿终版论文：
1. **`logs/` 文件夹压缩包**（含全部 `flight_*.jsonl` 与自动汇总生成的 `real_world_summary.csv`）；
2. **真机与试验场地高清照片 2 张**：
   - 照片 1：挂载 Livox Mid-360 的四旋翼真机特写（可同步用于加强 Fig. 1 或 Fig. 9(a) 插图）；
   - 照片 2：飞机在工业风扇横风或三桨自旋状态下穿越窄门框的延时合成图（Time-lapse composite photo）；
3. **场地与机架实测参数**：真机起飞总重 $m_{\mathrm{real}}\,(\text{kg})$、轴距 $(\text{mm})$、机载计算板型号、实测风扇风速 $(\text{m/s})$、障碍物与门框净宽尺寸 $(\text{m})$；
4. 自动生成的 **`fig_real_flight.pdf`** 即可直接替换 `latex/sections/07_closedloop_results.tex` 中的 Fig. 9 线框占位框！

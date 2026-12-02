# PG-RAC: Physics-Grounded Residual-Amortized Control for Resilient Quadrotor Navigation

Official open-source repository for our paper:

> **How Much Physical Information Do We Need? Theory and Residual-Amortized Control for Resilient Quadrotor Navigation**  
> *Xiao Guo* (IEEE Transactions on Robotics submission)

<p align="center">
  <img src="docs/fig1_overview.png" width="94%" alt="PG-RAC Overview"/>
</p>

---

## Overview

**PG-RAC ($\mathcal{L}_4$)** studies *how much physical structure differentiable flight control actually requires* when an autonomous quadrotor must simultaneously traverse dense 3-D clutter, reject unmeasured wind, and survive abrupt complete single-rotor failure:

- **Five-Level Physics–Neural Predictor Spectrum ($\mathcal{L}_0$–$\mathcal{L}_4$)**: Characterizes closed-loop collinearity non-identifiability and minimum-norm Jacobian shrinkage ($\mathcal{L}_0, \mathcal{L}_2$), projection-masked adjoint blowup versus Lipschitz-conditioned $\mathrm{SO}(3)$ Lie-midpoint residual cosine preservation ($\mathcal{L}_0, \mathcal{L}_1, \mathcal{L}_4$), and drag-coupled wind-drift bias ($\mathcal{L}_3$).
- **Four-Layer PG-RAC Architecture**:
  1. **Layer 1 ($\mathcal{L}_3$ Skeleton)**: Exact $\mathrm{SO}(3)$ Lie-midpoint rigid-body kinematics, linear rotor drag, asymmetric motor lag, and nonlinear $\mathrm{C}_0$ SQP single-rotor-loss allocation (`5` projected Gauss–Newton box-QP iterations).
  2. **Layer 2 ($\mathcal{L}_4$ Hybrid Residual Dynamics)**: Offline history-conditioned aerodynamic residual Neural ODE $\Phi_\phi$ retaining unit multi-horizon thrust-Jacobian cosine ($c_{v,20\mathrm{ms}} = 1.000$; $400\,\mathrm{ms}$ FD cosines $0.998$–$1.000$) while cutting held-out wind 3-D rollout RMSE by **72.4%**.
  3. **Layer 3 (Conflict-Mitigated Safety Amortization & Causal 3-D Overflight)**: Near-obstacle rollout curriculum, smooth barrier-inspired swept clearance loss, corridor-gated imitation prior, and a causal 0.22 m local elevation cache (`VoxelEgoCache`) feeding a structural-neutrality-gated 3-D overflight head (`overflight_head`, 709 parameters).
  4. **Layer 4 (Drag-Consistent Causal Proprioceptive Memory)**: Zero-ODE 16-frame causal 1-D CNN with analytical rotor-drag de-aliasing, FiLM spatial modulation, and yaw-consistent antisymmetric SiLU bilinear polarization—exact zero-innovation neutrality ($\|\Delta\tilde{\mathbf{a}}\|_\infty < 10^{-7}\,\mathrm{m/s^2}$ at $\mathbf{z}_k=\mathbf{0}$) with `< 0.5 ms` overhead.

---

## Repository Structure

```text
PG-RAC/
├── configs/
│   ├── hyperparameters.yaml           # Complete platform, dynamics, policy & network hyperparameters
│   ├── airframe_params.yaml           # Real-world PX4 + Livox Mid-360 hardware configuration
│   ├── LIDAR_SPEC.json                # 16x100 spherical ray-grid specification
│   ├── CONTROL_SPEC.json              # Nonlinear C0 SQP spin-center control parameters
│   └── PHYSICS_SPEC.json              # Reference plant constants & inertia/allocation matrices
├── checkpoints/
│   └── pgrac_v33_seed281801.pt        # Trained L4 (PG-RAC) 3-D policy checkpoint (supports exact pgrac / nomem / dob modes)
├── training/
│   ├── hybrid_node_l4.py              # Differentiable Lie-midpoint L3 skeleton & L4 residual Hybrid Neural ODE
│   └── policy_losses.py               # Barrier-inspired swept clearance loss, corridor-gated progress/prior & drag-consistent tap
├── pgrac_deploy/
│   ├── model_loader.py                # Zero-dependency PyTorch policy, 3-D overflight & inference engine (no online ODE!)
│   ├── lidar_organizer.py             # Livox Mid-360 PointCloud2 parser, 16x100 projection & causal VoxelEgoCache
│   ├── proprio_buffer.py              # Causal 16x25 proprioceptive buffer + NED/FRD <-> ENU/FLU + mass scaling
│   ├── c0_allocator.py                # Healthy SO(3) mixer & C0 SQP single-rotor-loss allocator wrapper
│   └── native_c0/                     # C++ nonlinear C0 SQP solver source & `build_native_c0.sh`
├── ros2_px4_node/
│   ├── pgrac_px4_offboard_node.py     # Production ROS2 Humble/Foxy PX4 Offboard node & JSONL blackbox logger
│   └── launch_real_flight.sh          # One-command launcher for Regimes {N, W, F, FW} and Modes {pgrac, nomem, dob}
├── scripts/
│   ├── verify_onboard_kit.py          # Standalone self-test & 100-iteration latency benchmark
│   └── evaluate_and_plot_fig9.py      # Post-flight JSONL evaluator & publication vector figure generator
└── docs/
    ├── fig1_overview.png
    └── EXPERIMENT_GUIDE_CN.md         # Step-by-step hardware calibration & indoor flight protocol (Chinese)
```

---

## Quickstart

### 1. Install Dependencies & Build Native $\mathrm{C}_0$ Fault Allocator
```bash
pip install -r requirements.txt

# Compile C++ nonlinear C0 SQP single-rotor-loss allocator (requires Eigen3: sudo apt install libeigen3-dev)
bash pgrac_deploy/native_c0/build_native_c0.sh
```

### 2. Run Standalone Verification & Latency Benchmark
Verifies `strict=True` loading of `checkpoints/pgrac_v33_seed281801.pt`, PX4 `NED/FRD <-> ENU/FLU` frame conversions, airframe dynamic-similarity scaling, calm-hover nominal neutrality ($\|\Delta\mathbf{a}\|_2 < 0.02\,\mathrm{m/s^2}$), directional crosswind response (`pgrac` & `dob`), causal 3-D `VoxelEgoCache + sky_gate + overflight_head` low-roof vaulting vs. doorway-lintel suppression, and 100-step inference latency (`~2–6 ms` on GPU):
```bash
python3 scripts/verify_onboard_kit.py
```

### 3. Real-World PX4 + ROS2 + Livox Mid-360 Deployment
Because `PG-RAC` ($\mathcal{L}_4$) is trained with orthogonal spatial–proprioceptive decoupling, **the exact same checkpoint file** supports matched single-checkpoint hardware comparison across $\mathcal{L}_4$ (`--mode pgrac`), $\mathcal{L}_4^{\mathrm{no\text{-}mem}}$ (`--mode nomem`), and `Analytical-DOB` (`--mode dob`):
```bash
# Benchtop prop-off dry-run (verifies live ROS2 topics & latency with zero motor output)
bash ros2_px4_node/launch_real_flight.sh --regime N --mode pgrac --dry-run

# Matched closed-loop indoor flights across Regimes {N, W, F, FW}
bash ros2_px4_node/launch_real_flight.sh --regime W --mode pgrac --goal-x 7.5
bash ros2_px4_node/launch_real_flight.sh --regime W --mode nomem --goal-x 7.5
bash ros2_px4_node/launch_real_flight.sh --regime W --mode dob --goal-x 7.5
```
See [`docs/EXPERIMENT_GUIDE_CN.md`](docs/EXPERIMENT_GUIDE_CN.md) for complete airframe calibration, motor-index verification, and progressive indoor testbed procedures.

---

## Complete Hyperparameters Reference

All experimental, dynamics-identification, policy-optimization, and network hyperparameters (machine-readable in [`configs/hyperparameters.yaml`](configs/hyperparameters.yaml)) are summarized below. Shared parameters are held identical across all spectrum levels ($\mathcal{L}_0$–$\mathcal{L}_4$).

### 1. Platform, Sensing, and Operating Regimes
| Parameter | Symbol | Value |
| :--- | :---: | :--- |
| Reference vehicle mass | $m$ | `1.10 kg` |
| Rigid-body contact monitoring | — | `5 × 1 kHz` Gazebo link contact sensors (airframe + 4 rotors) |
| 3-D LiDAR update rate / organized spherical grid | — | `10 Hz` / `16 × 100` (`1,600` rays, `40 m` max range) |
| Policy / inner-loop control / ODE integration periods | $\Delta t_\pi$ / $\Delta t_u$ / $\Delta t$ | `0.10 s` / `20 ms` / `4 ms` |
| Causal proprioceptive window length | $L$ | `16` frames (`25` raw / `30` R9-expanded channels) |
| Causal tachometer fault-detection delay | — | `20 ms` |
| Hover rotor speed / linear rotor-drag rate | $\Omega_{\mathrm{hov}}$ / $\bar{\kappa}$ | `561.8 rad/s` / `0.165 s⁻¹` |
| Target cruise speed ($\mathcal{N}, \mathcal{W}$ / $\mathcal{F}, \mathcal{FW}$) | $v_{\mathrm{des}}$ | `1.0 m/s` / `0.5 m/s` |
| Exogenous wind acceleration ($\mathcal{W}, \mathcal{FW}$) | $\|\mathbf{d}_w\|_2$ | `0.45–0.75 m/s²` |
| Abrupt single-rotor failure onset (Motor 0) | $t_{\mathrm{fault}}$ | `+3.0 s` |

### 2. Dynamics Identification & Differentiable Policy Optimization
| Parameter | Symbol | Value |
| :--- | :---: | :--- |
| Dynamics training / held-out validation episodes | — | `48` / `16` (`4` per regime; `3` seeds per level) |
| $\mathcal{L}_4$ translational residual saturation bound | $\|\Delta\dot{\mathbf{v}}\|_\infty$ | `2.5 m/s²` (`latent_dim = 8`, `MLP = 128 × 2`) |
| Policy optimization updates / microbatch / seeds | $T_{\mathrm{upd}}$ / $B$ | `150` / `16` / `3` (`281801, 281802, 281803`) |
| Cosine learning-rate schedule (backbone $\theta$ / memory $\psi$) | — | `1.2e-4 → 1.8e-5` / `1.4e-2 → 1.8e-3` |
| Differentiable rollout horizon | $T$ | `0.6–0.8 s` |
| Regime sampling weights ($\mathcal{N} / \mathcal{W} / \mathcal{F} / \mathcal{FW}$) | — | `0.28 / 0.26 / 0.23 / 0.23` |
| Scene curriculum mix (free / near-obstacle / standard) | — | `0.16 / 0.56 / 0.28` (`min clearance = 0.30 m`) |
| Obstacle topology mix (cylinder / block / doorway) | — | `0.30 / 0.38 / 0.32` |

### 3. Layer-3 Safety Amortization & Layer-4 Causal Memory
| Parameter | Symbol | Value |
| :--- | :---: | :--- |
| Barrier-inspired decay rate / safety offset / influence | $\gamma$ / $d_{\mathrm{safe}}$ / $d_{\mathrm{infl}}$ | `0.88` / `0.42 m` / `2.15 m` |
| Influence smoothing / barrier normalization / LOS threshold | $\varsigma_{\mathrm{infl}}$ / $d_n$ / $c_{\mathrm{los}}$ | `0.35 m` / `0.10 m` / `0.74 m` |
| Progress proximity gate parameters | $c_{\mathrm{far}}$ / $\varsigma_{\mathrm{far}}$ / $\beta_0$ | `0.85 m` / `0.25 m` / `0.25` |
| Corridor imitation gate parameters | $c_{\mathrm{bc}}$ / $\varsigma_{\mathrm{bc}}$ / $c_{\mathrm{open}}$ / $\varsigma_{\mathrm{open}}$ | `1.20 m` / `0.18 m` / `0.70 m` / `0.12 m` |
| Barrier / progress loss weights | $w_{\mathrm{bar}}$ / $w_{\mathrm{prog}}$ | `14.0` / `3.4` |
| Spatial / memory / 3-D overflight parameter counts | $|\theta|$ / $|\psi|$ / $|\theta_z|$ | `1,534,485` / `171,807` (`d_z = 16`) / `709` (`16 → 32 → 5`) |
| Bilinear feedforward head / acceleration bounds | $a_{\max}^{\mathrm{ff}}$ / $a_{\max}$ | `25 → 64 → 15` / `1.2 m/s²` / `3.0 m/s²` |
| Specific-force innovation gain / SiLU slope | — / $\alpha$ | `14.0` / `1.05` |

---

## Citation

```bibtex
@article{guo2026pgrac,
  author  = {Guo, Xiao},
  title   = {How Much Physical Information Do We Need? Theory and Residual-Amortized Control for Resilient Quadrotor Navigation},
  journal = {IEEE Transactions on Robotics},
  year    = {2026},
  note    = {Code available at \url{https://github.com/SaberGuo/PG-RAC}}
}
```

## License

Released under the [MIT License](LICENSE).

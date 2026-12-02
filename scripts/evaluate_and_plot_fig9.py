#!/usr/bin/env python3
"""Post-flight JSONL log evaluator and IEEE T-RO Fig. 9 (`fig_real_flight.pdf`) generator.

After completing indoor real-world flights across Regimes {N, W, F, FW} for both
`--mode pgrac` and `--mode nomem`, run:

    python3 scripts/evaluate_and_plot_fig9.py --log-dir logs/ --out-pdf fig_real_flight.pdf

Outputs:
1. `logs/real_world_summary.csv` & terminal LaTeX snippet ready to paste into Section VII-C
   (`07_closedloop_results.tex`) of the IEEE T-RO manuscript.
2. Publication-ready double-column IEEE T-RO vector figure `fig_real_flight.pdf` (3 panels matching
   the current Fig. 9 placeholder in `07_closedloop_results.tex`):
   - Panel (a): Top-down 2-D trajectories (PG-RAC vs PG-RAC-NoMem) across indoor obstacles & wind zone.
   - Panel (b): Representative online causal residual norm ||Delta a_ff||_2 & body yaw rate / tilt trace.
   - Panel (c): Per-regime completion rate (%) and minimum obstacle clearance across {N, W, F, FW}.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np


def load_flight_log(jsonl_path: Path) -> dict:
    meta = {}
    steps = []
    goal_reached = False
    safety_abort = None
    fault_time = None
    track_start = None
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            tp = row.get("type")
            if tp == "session_start":
                meta = row
            elif tp == "policy_track_started":
                track_start = row.get("t_wall")
            elif tp == "fault_triggered" and fault_time is None:
                fault_time = row.get("t_mono")
            elif tp == "goal_reached":
                goal_reached = True
            elif tp == "safety_abort":
                safety_abort = row.get("reason")
            elif tp == "policy_step" and row.get("phase") in ("POLICY_TRACK", "GOAL_HOLD"):
                steps.append(row)

    if not steps:
        return {"valid": False, "path": str(jsonl_path)}

    t0 = steps[0]["t_mono"]
    t = np.array([s["t_mono"] - t0 for s in steps], dtype=np.float64)
    pos = np.array([s["pos_local"] for s in steps], dtype=np.float64)
    vel = np.array([s["vel_enu"] for s in steps], dtype=np.float64)
    omega = np.array([s["omega_flu"] for s in steps], dtype=np.float64)
    da_norm = np.array([s.get("delta_a_norm_mps2", 0.0) for s in steps], dtype=np.float64)
    lat_ms = np.array([s.get("latency_ms", 0.0) for s in steps], dtype=np.float64)

    return {
        "valid": True,
        "path": str(jsonl_path),
        "mode": meta.get("mode", "pgrac"),
        "regime": meta.get("regime", "N"),
        "dry_run": bool(meta.get("dry_run", False)),
        "goal_reached": bool(goal_reached and safety_abort is None),
        "safety_abort": safety_abort,
        "fault_time_rel": (fault_time - t0) if fault_time is not None else None,
        "t": t,
        "pos": pos,
        "vel": vel,
        "omega": omega,
        "da_norm": da_norm,
        "max_lateral_abs_m": float(np.max(np.abs(pos[:, 1]))),
        "mean_da_mps2": float(np.mean(da_norm)),
        "p95_da_mps2": float(np.percentile(da_norm, 95)),
        "median_latency_ms": float(np.median(lat_ms)),
        "track_start": track_start,
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate real-world flight JSONLs and plot IEEE T-RO Fig. 9")
    ap.add_argument("--log-dir", type=Path, default=Path("logs"), help="Directory containing flight_*.jsonl")
    ap.add_argument(
        "--obstacles-json",
        type=Path,
        default=None,
        help="Optional JSON list of [{'x': float, 'y': float, 'r': float}] obstacle cylinders in local ENU",
    )
    ap.add_argument("--out-pdf", type=Path, default=Path("fig_real_flight.pdf"), help="Output vector PDF path")
    args = ap.parse_args()

    logs = [load_flight_log(p) for p in sorted(args.log_dir.glob("flight_*.jsonl"))]
    logs = [x for x in logs if x["valid"] and not x["dry_run"]]
    if not logs:
        print(f"[WARN] No non-dry-run flight_*.jsonl logs found in {args.log_dir} yet.")
        print("       Complete Stage 1-4 indoor flights first, then re-run this script.")
        return

    obstacles = []
    if args.obstacles_json and args.obstacles_json.exists():
        obstacles = json.loads(args.obstacles_json.read_text())

    def min_clearance_of(pos_xy: np.ndarray) -> float:
        if not obstacles:
            return float("nan")
        d_min = float("inf")
        for ob in obstacles:
            d = np.linalg.norm(pos_xy - np.array([ob["x"], ob["y"]]), axis=1) - float(ob["r"])
            d_min = min(d_min, float(np.min(d)))
        return d_min

    # Write CSV summary
    csv_path = args.log_dir / "real_world_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        wr = csv.writer(cf)
        wr.writerow(
            [
                "file",
                "regime",
                "mode",
                "success",
                "abort_reason",
                "min_clearance_m",
                "max_abs_y_m",
                "mean_delta_a_mps2",
                "p95_delta_a_mps2",
                "median_latency_ms",
            ]
        )
        for rec in logs:
            mc = min_clearance_of(rec["pos"][:, :2])
            rec["min_clearance_m"] = mc
            wr.writerow(
                [
                    Path(rec["path"]).name,
                    rec["regime"],
                    rec["mode"],
                    int(rec["goal_reached"]),
                    rec["safety_abort"] or "",
                    f"{mc:.3f}" if np.isfinite(mc) else "",
                    f"{rec['max_lateral_abs_m']:.3f}",
                    f"{rec['mean_da_mps2']:.3f}",
                    f"{rec['p95_da_mps2']:.3f}",
                    f"{rec['median_latency_ms']:.2f}",
                ]
            )
    print(f"[OK] Wrote summary table -> {csv_path}")

    # Plot IEEE T-RO Fig. 9
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.5,
            "legend.fontsize": 7.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), constrained_layout=True)
    c_pgrac = "#0F766E"
    c_dob = "#1D5FA8"
    c_nomem = "#D96B43"

    # Panel (a): Top-down X-Y trajectories
    ax = axes[0]
    for ob in obstacles:
        circ = plt.Circle((ob["x"], ob["y"]), ob["r"], color="#666666", alpha=0.35)
        ax.add_patch(circ)
    plotted_labels = set()
    mode_meta = {
        "pgrac": (r"$\mathcal{L}_4$ (PG-RAC)", c_pgrac),
        "dob": ("Analytical-DOB", c_dob),
        "nomem": (r"$\mathcal{L}_4^{\mathrm{no\text{-}mem}}$", c_nomem),
    }
    for rec in logs:
        lbl, col = mode_meta.get(rec["mode"], (rec["mode"], c_nomem))
        ls = "-" if rec["goal_reached"] else "--"
        ax.plot(
            rec["pos"][:, 0],
            rec["pos"][:, 1],
            color=col,
            linestyle=ls,
            linewidth=1.35,
            alpha=0.88,
            label=(lbl if lbl not in plotted_labels else None),
        )
        plotted_labels.add(lbl)
    ax.set_xlabel("Arena $x$ (m)")
    ax.set_ylabel("Arena $y$ (m)")
    ax.set_title("(a) Top-Down Real-World Trajectories")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(loc="best", frameon=True)

    # Panel (b): Representative disturbance / fault trace
    ax = axes[1]
    rep = next((r for r in logs if r["mode"] == "pgrac" and r["regime"] in ("FW", "W", "F")), logs[0])
    ax.plot(rep["t"], rep["da_norm"], color=c_pgrac, linewidth=1.4, label=r"$\|\Delta \mathbf{a}_{\mathrm{ff}}\|_2$ (m/s$^2$)")
    ax2 = ax.twinx()
    ax2.plot(rep["t"], np.abs(rep["omega"][:, 2]), color="#009E73", linestyle="--", linewidth=1.1, label=r"$|\omega_z|$ (rad/s)")
    if rep["fault_time_rel"] is not None:
        ax.axvline(rep["fault_time_rel"], color="#CC0000", linestyle=":", linewidth=1.0, label="Rotor cutoff")
    ax.set_xlabel("Time $t$ (s)")
    ax.set_ylabel(r"Residual $\|\Delta \mathbf{a}_{\mathrm{ff}}\|_2$ (m/s$^2$)", color=c_pgrac)
    ax2.set_ylabel(r"Body Spin $|\omega_z|$ (rad/s)", color="#009E73")
    ax.set_title(f"(b) Online Adaptation (Regime {rep['regime']})")
    ax.grid(True, linestyle=":", alpha=0.45)

    # Panel (c): Per-regime completion rate (%)
    ax = axes[2]
    regimes = ["N", "W", "F", "FW"]
    x_idx = np.arange(len(regimes))
    present_modes = [m for m in ("nomem", "dob", "pgrac") if any(r["mode"] == m for r in logs)] or ["nomem", "pgrac"]
    width = 0.72 / len(present_modes)
    for m_i, mode in enumerate(present_modes):
        offset = (m_i - 0.5 * (len(present_modes) - 1)) * width
        label, col = mode_meta[mode]
        rates = []
        for rg in regimes:
            sub = [r for r in logs if r["regime"] == rg and r["mode"] == mode]
            rates.append(100.0 * np.mean([r["goal_reached"] for r in sub]) if sub else 0.0)
        ax.bar(x_idx + offset, rates, width=width, color=col, alpha=0.88, label=label)
    ax.set_xticks(x_idx)
    ax.set_xticklabels([r"$\mathcal{N}$", r"$\mathcal{W}$", r"$\mathcal{F}$", r"$\mathcal{FW}$"])
    ax.set_ylim(0.0, 108.0)
    ax.set_ylabel("Completion Rate (%)")
    ax.set_title("(c) Matched Hardware A/B Summary")
    ax.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax.legend(loc="lower left", frameon=True)

    args.out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_pdf, bbox_inches="tight")
    print(f"[OK] Saved publication vector figure -> {args.out_pdf}")


if __name__ == "__main__":
    main()

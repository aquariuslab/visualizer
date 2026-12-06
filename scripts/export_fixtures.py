#!/usr/bin/env python3
"""Export float64 parity fixtures from the read-only Python reference implementation.

Reads `$AQUARIUS_VISUAL_REF_DIR/generate_exact_data.py` (from `aquariuslab/aquarius`)
and writes `tests/fixtures/python_reference.json` for float64 (1e-9) and float32 (5e-6) parity tests.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np

import os
REF_DIR = Path(os.environ.get("AQUARIUS_VISUAL_REF_DIR", "../aquarius/visual/ue"))
sys.path.insert(0, str(REF_DIR))
import generate_exact_data as ged  # type: ignore


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "python_reference.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Elliptic K & Period samples
    m_samples = [0.0, 0.05, 0.25, 0.5, 0.75, 0.9, 0.99]
    k_samples = [{"m": m, "K": ged.elliptic_k_agm(m)} for m in m_samples]

    a_samples = [0.05, 0.15, 0.25, 0.35, 0.45, 0.49]
    p_samples = [{"a": a, "P": ged.exact_period_a3(a)} for a in a_samples]

    # 2. Five rational shells
    shells = []
    solvers = []
    psi_probes = [0.0, 0.37, 1.15, math.pi * 0.5, 2.41, math.pi, 4.19, 5.83, math.tau - 1e-4]
    for idx, n_k in enumerate(ged.SHELL_N_TURNS):
        target_p = ged.T_TAU / float(n_k)
        a_k, err_k = ged.solve_shell_a_for_period(target_p)
        solver = ged.RectifiedShellSolver(a_k)
        solvers.append(solver)
        psi_arr = np.array(psi_probes, dtype=np.float64)
        theta_arr, inv_err = solver.invert_psi(psi_arr)
        u_arr = 0.5 - a_k * np.cos(theta_arr)
        w_arr = a_k * np.sin(theta_arr) / np.sqrt(u_arr)
        shells.append({
            "index": idx,
            "n_turns": n_k,
            "target_period": target_p,
            "a": a_k,
            "c": 0.25 - a_k * a_k,
            "period_err": err_k,
            "inv_err": inv_err,
            "probes": [
                {
                    "psi": float(psi_arr[i]),
                    "theta": float(theta_arr[i]),
                    "u": float(u_arr[i]),
                    "w": float(w_arr[i]),
                }
                for i in range(len(psi_probes))
            ],
        })

    # 3. Reciprocal twins on n=15
    twin_a = shells[ged.TWIN_SHELL_IDX]["a"]
    twin_solver = ged.ReciprocalTurnSolver(twin_a, ged.R_VESSEL, ged.H_VESSEL)
    sig_probes = [0.0, 0.42, 1.33, math.pi * 0.5, 2.77, math.pi, 4.55, 5.91]
    sig_arr = np.array(sig_probes, dtype=np.float64)
    vth_arr, twin_inv_err = twin_solver.invert_sigma(sig_arr)
    u_tw, w_tw = twin_solver.paired_uw(vth_arr)
    vth_partner, _ = twin_solver.invert_sigma(sig_arr + math.pi)
    u_tw2, w_tw2 = twin_solver.paired_uw(vth_partner)
    twin_data = {
        "a": twin_a,
        "c": twin_solver.c,
        "S_total": twin_solver.S_total,
        "inv_err": twin_inv_err,
        "probes": [
            {
                "sigma": float(sig_arr[i]),
                "vartheta": float(vth_arr[i]),
                "u": float(u_tw[i]),
                "w": float(w_tw[i]),
                "partner_u": float(u_tw2[i]),
                "partner_w": float(w_tw2[i]),
                "arc_speed": float(twin_solver.arc_speed(np.array([vth_arr[i]]))[0]),
            }
            for i in range(len(sig_probes))
        ],
    }

    # 4. Color law samples
    color_inputs = [
        {"u": 0.12, "w": 0.05, "speed": 2.8, "is_hero": True, "shimmer": 1.0},
        {"u": 0.85, "w": 0.10, "speed": 2.4, "is_hero": True, "shimmer": 1.15},
        {"u": 0.50, "w": 0.00, "speed": 1.5, "is_hero": True, "shimmer": 0.9},
        {"u": 0.35, "w": 0.55, "speed": 1.9, "is_hero": False, "shimmer": 1.0},
        {"u": 0.65, "w": -0.40, "speed": 3.1, "is_hero": False, "shimmer": 0.82},
    ]
    color_samples = []
    for ci in color_inputs:
        rgb = ged.exact_vz_color_v3(
            np.array([ci["u"]]),
            np.array([ci["w"]]),
            np.array([ci["speed"]]),
            np.array([ci["is_hero"]]),
            np.array([ci["shimmer"]]),
        )[0]
        color_samples.append({**ci, "rgb": [float(rgb[0]), float(rgb[1]), float(rgb[2])]})

    # 5. Vessels & Mordell split
    vessels = []
    for n in range(ged.N_VESSELS):
        phi = ged.vessel_angle(n)
        r3, r4 = ged.mordell_mode_element(n)
        vessels.append({
            "index": n,
            "is_aquarius": n == ged.AQUARIUS_INDEX,
            "phi_rad": phi,
            "center": [ged.R_RING * math.cos(phi), ged.R_RING * math.sin(phi), 0.0],
            "r3": r3,
            "r4": r4,
        })

    # 6. Exact trajectory samples (including full loop t=0 vs t=30s)
    traj_specs = [
        {"vessel": 10, "shell_idx": 0, "psi0": 0.73, "lam0": 1.21, "t_sec": 0.0},
        {"vessel": 10, "shell_idx": 0, "psi0": 0.73, "lam0": 1.21, "t_sec": 30.0},
        {"vessel": 10, "shell_idx": 1, "psi0": 2.15, "lam0": 0.44, "t_sec": 17.5},
        {"vessel": 10, "shell_idx": 2, "psi0": 4.02, "lam0": 3.88, "t_sec": 11.25},
        {"vessel": 3, "shell_idx": 3, "psi0": 5.11, "lam0": 2.09, "t_sec": 22.0},
        {"vessel": 7, "shell_idx": 4, "psi0": 1.05, "lam0": 5.50, "t_sec": 6.4},
    ]
    traj_samples = []
    for sp in traj_specs:
        solver = solvers[sp["shell_idx"]]
        tau = ged.TAU_PER_SEC * sp["t_sec"]
        psi_t = sp["psi0"] + (math.tau / solver.period) * tau
        th_arr, _ = solver.invert_psi(np.array([psi_t]))
        th = float(th_arr[0])
        u = 0.5 - solver.a * math.cos(th)
        su = math.sqrt(u)
        w = (solver.a * math.sin(th)) / su
        lam = sp["lam0"] + ged.OMEGA_SWIRL * tau
        xn, yn = su * math.sin(lam), su * math.cos(lam)
        xl, yl, zl = ged.R_VESSEL * xn, ged.R_VESSEL * yn, ged.H_VESSEL * w
        vxl = (ged.R_VESSEL * ged.TAU_PER_SEC) * (xn * w + ged.OMEGA_SWIRL * yn)
        vyl = (ged.R_VESSEL * ged.TAU_PER_SEC) * (yn * w - ged.OMEGA_SWIRL * xn)
        vzl = (ged.H_VESSEL * ged.TAU_PER_SEC) * (1.0 - 2.0 * u - w * w)
        phi_v = ged.vessel_angle(sp["vessel"])
        cn, sn = math.cos(phi_v), math.sin(phi_v)
        xw = ged.R_RING * cn + xl * cn - yl * sn
        yw = ged.R_RING * sn + xl * sn + yl * cn
        vxw = vxl * cn - vyl * sn
        vyw = vxl * sn + vyl * cn
        speed = math.sqrt(vxl * vxl + vyl * vyl + vzl * vzl)
        rgb = ged.exact_vz_color_v3(
            np.array([u]), np.array([w]), np.array([speed]),
            np.array([sp["vessel"] == ged.AQUARIUS_INDEX]), np.array([1.0]),
        )[0]
        traj_samples.append({
            **sp,
            "theta": th,
            "u": u,
            "w": w,
            "pos_local": [xl, yl, zl],
            "pos_world": [xw, yw, zl],
            "vel_world": [vxw, vyw, vzl],
            "speed": speed,
            "rgb": [float(rgb[0]), float(rgb[1]), float(rgb[2])],
        })

    # 7. Periodic camera curve samples
    cam_records, cam_audit = ged.build_periodic_camera_curve()
    cam_indices = [0, 45, 150, 300, 525, 660, 750, 900]
    cam_samples = [cam_records[i] for i in cam_indices]

    fixture = {
        "constants": {
            "N_VESSELS": ged.N_VESSELS,
            "AQUARIUS_INDEX": ged.AQUARIUS_INDEX,
            "R_RING": ged.R_RING,
            "R_VESSEL": ged.R_VESSEL,
            "ETA_ASPECT": ged.ETA_ASPECT,
            "H_VESSEL": ged.H_VESSEL,
            "R_CORE": ged.R_CORE,
            "GLASS_WALL_THICKNESS": ged.GLASS_WALL_THICKNESS,
            "Z_GROUND": ged.Z_GROUND,
            "T_LOOP": ged.T_LOOP,
            "T_TAU": ged.T_TAU,
            "TAU_PER_SEC": ged.TAU_PER_SEC,
            "OMEGA_SWIRL": ged.OMEGA_SWIRL,
            "TRAIL_DURATION_S": ged.TRAIL_DURATION_S,
            "TRAIL_POINTS": ged.TRAIL_POINTS,
        },
        "elliptic_k": k_samples,
        "periods": p_samples,
        "shells": shells,
        "twins": twin_data,
        "colors": color_samples,
        "vessels": vessels,
        "trajectories": traj_samples,
        "camera_samples": cam_samples,
        "camera_audit": cam_audit,
    }
    out_path.write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()

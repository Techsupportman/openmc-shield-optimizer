"""
Experiment 09 (Part 1): AI-Guided 5-Layer Shield Discovery, Active Learning & Stress Validation.
Stages 1-3 & Stage 5:
  - Gate 0 physics calibration anchors (Exp 07/08 exact reproducibility check)
  - Stage 1 (Round 0): 500 stratified LHS runs across 3- to 5-layer 8-material stacks (2e6 histories)
  - Stage 2 (Rounds 1-10): 4-surrogate 5-fold CV benchmark, Split Conformal Calibration,
    200k+ NSGA-II multi-objective search across all 3 U.S. NRC limits, and 150-run EHVI+UCB infill/round
  - Stage 3: 12 AI Pareto optima validated at 1e7 histories + 60-run perturbation/multi-source stress matrix
  - Stage 5: SHAP feature attribution + 500 m^2 compact fusion reactor bioshield economics
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import openmc
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import qmc, spearmanr

from converged_magic_ww import make_magic_generators
from deep_penetration_ww import extract_dose_metrics
from hybrid_nrc_scaling import (
    NRC_OCC_LIMIT_USV_HR,
    NRC_PUB_2000_LIMIT_USV_HR,
    NRC_PUB_8760_LIMIT_USV_HR,
    make_family_layers,
)
from hybrid_sensitivity_study import (
    DET_THICKNESS_CM,
    DET_VOLUME_CM3,
    EXP08_COST_USD_KG,
    SLAB_AREA_CM2,
    SLAB_HALF_WIDTH_CM,
    build_exp08_materials,
    make_source,
)

# 8-material free-form design space (verified ENDF/B-VIII.0 properties at 294 K)
MATERIALS_8 = ["ss316l", "tungsten", "lead", "bpe_0", "bpe_1", "bpe_5", "bpe_15", "b4c"]
MAT_TO_IDX = {m: i for i, m in enumerate(MATERIALS_8)}
HIGH_Z_SET = {"ss316l", "tungsten", "lead"}
MOD_SET = {"bpe_0", "bpe_1", "bpe_5", "bpe_15", "b4c"}

MAX_LAYERS = 5
MIN_LAYERS = 3
MIN_LAYER_CM = 2.0
MIN_TOTAL_CM = 75.0
MAX_TOTAL_CM = 175.0

RHO_G_CM3 = {
    "ss316l": 8.00,
    "tungsten": 19.30,
    "lead": 11.34,
    "bpe": 0.95,
    "bpe_0": 0.95,
    "bpe_1": 0.96,
    "bpe_5": 1.00,
    "bpe_15": 1.08,
    "b4c": 2.52,
}
COST_USD_KG = {
    **EXP08_COST_USD_KG,
    "bpe": 6.00,
}
SIGMA_R_CM1 = {
    "ss316l": 0.13931,
    "tungsten": 0.17387,
    "lead": 0.09960,
    "bpe": 0.04676,
    "bpe_0": 0.04676,
    "bpe_1": 0.04723,
    "bpe_5": 0.04913,
    "bpe_15": 0.05287,
    "b4c": 0.11563,
}
N_H_1E24_CM3 = {
    "ss316l": 0.0,
    "tungsten": 0.0,
    "lead": 0.0,
    "bpe": 0.0815603,
    "bpe_0": 0.0815603,
    "bpe_1": 0.0815946,
    "bpe_5": 0.0815603,
    "bpe_15": 0.0788130,
    "b4c": 0.0,
}
N_B10_1E24_CM3 = {
    "ss316l": 0.0,
    "tungsten": 0.0,
    "lead": 0.0,
    "bpe": 0.0005244,
    "bpe_0": 0.0,
    "bpe_1": 0.000105981,
    "bpe_5": 0.000551983,
    "bpe_15": 0.00178842,
    "b4c": 0.0217729,
}
MU_GAMMA_2P22MEV_CM1 = {
    "ss316l": 0.32619,
    "tungsten": 0.88567,
    "lead": 0.55269,
    "bpe": 0.04725,
    "bpe_0": 0.04532,
    "bpe_1": 0.04571,
    "bpe_5": 0.04725,
    "bpe_15": 0.05006,
    "b4c": 0.09923,
}

GATE0_ANCHORS = [
    {
        "run_key": "gate0_exp08_baseline",
        "label": "SS316L 63.25 -> 5% BPE 36.75 -> Lead 5.0",
        "layers": [("ss316l", 63.25), ("bpe_5", 36.75), ("lead", 5.0)],
        "ref_dose": 17.93,
        "ref_err": 0.58,
    },
    {
        "run_key": "gate0_exp07_lead70_bpe30",
        "label": "Lead 70 -> BPE(0.95) 30",
        "layers": [("lead", 70.0), ("bpe", 30.0)],
        "ref_dose": 488.73,
        "ref_err": 8.53,
    },
]

NRC_TARGETS = [
    ("NRC_Occupational", NRC_OCC_LIMIT_USV_HR),
    ("NRC_Public_2000", NRC_PUB_2000_LIMIT_USV_HR),
    ("NRC_Public_8760", NRC_PUB_8760_LIMIT_USV_HR),
]

DATASET_COLUMNS = [
    "run_key",
    "stage",
    "round_idx",
    "n_layers",
    "layers_json",
    "config_label",
    "source_key",
    "seed",
    "density_scale",
    "total_thickness_cm",
    "areal_mass_kg_m2",
    "areal_cost_usd_m2",
    "front_high_z_kg_m2",
    "hydrogen_col_1e24_cm2",
    "boron10_col_1e24_cm2",
    "fast_removal_tau",
    "rear_photon_tau",
    "oom_bounded_magic",
    "gen_histories",
    "prod_histories",
    "neutron_uSv_hr",
    "neutron_err",
    "photon_uSv_hr",
    "photon_err",
    "total_uSv_hr",
    "total_err",
    "rel_err_pct",
    "gamma_frac_pct",
    "ww_gen_time_s",
    "runtime_s",
    "total_time_s",
    "fom",
    "fom_e2e",
    "status",
    "warning_count",
]

DOSE_FLOOR = 1e-6


# ---------------------------------------------------------------------------
# GCS Sync, Subprocess OpenMC Execution & Shared HealthWatchdog
# ---------------------------------------------------------------------------


def sync_to_gcs(gcs_bucket: str, out_data: Path, out_fig: Path) -> None:
    """Sync exp09_* CSVs, health report, and PNGs to GCS using gcloud storage rsync."""
    bucket = (gcs_bucket or "").strip().rstrip("/")
    if not bucket:
        return
    with tempfile.TemporaryDirectory(prefix="exp09_gcs_") as tmp:
        stage_data = Path(tmp) / "data"
        stage_fig = Path(tmp) / "figures"
        stage_data.mkdir(parents=True, exist_ok=True)
        stage_fig.mkdir(parents=True, exist_ok=True)

        data_files = list(out_data.glob("exp09_*.csv")) + list(out_data.glob("exp09_*health_report.json"))
        fig_files = list(out_fig.glob("exp09_*.png"))
        for f in data_files:
            shutil.copy2(f, stage_data / f.name)
        for f in fig_files:
            shutil.copy2(f, stage_fig / f.name)

        for src_dir, sub in [(stage_data, "data"), (stage_fig, "figures")]:
            if not any(src_dir.iterdir()):
                continue
            cmd = ["gcloud", "storage", "rsync", str(src_dir), f"{bucket}/{sub}"]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                if proc.returncode != 0:
                    print(f"[GCS WARN] rsync {sub} failed (rc={proc.returncode}): {proc.stderr.strip()}", flush=True)
            except Exception as exc:
                print(f"[GCS WARN] rsync {sub} skipped: {exc}", flush=True)


def run_openmc_subprocess(
    model: openmc.Model,
    run_dir: Path,
    threads: int,
    max_run_seconds: int,
) -> tuple[float, list[str]]:
    """Export model.xml and execute OpenMC in a hard-timeout subprocess."""
    run_dir.mkdir(parents=True, exist_ok=True)
    model.export_to_model_xml(path=run_dir)
    env = {**os.environ, "OMP_NUM_THREADS": str(max(1, int(threads)))}
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["openmc", "-s", str(max(1, int(threads)))],
        cwd=run_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=max(10, int(max_run_seconds)),
    )
    elapsed_s = time.perf_counter() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    warnings = []
    for line in combined.splitlines():
        low = line.lower()
        # Filter known ENDF/B-VIII.0 Ar36 thermal/unresolved probability-table notice in Air.
        if "probability table for nuclide ar36" in low:
            continue
        if "warning" in low or "lost particle" in low or "maximum number of lost" in low:
            warnings.append(line.strip())
    if proc.returncode != 0:
        raise RuntimeError(f"OpenMC rc={proc.returncode}: {combined[-500:]}")
    return elapsed_s, warnings


class HealthWatchdog:
    """Fail-safe runtime, physics, convergence, disk, and budget guard (Gates 0-3)."""

    def __init__(
        self,
        out_data: Path,
        out_fig: Path,
        gcs_bucket: str = "",
        max_budget_usd: float = 85.0,
        hourly_rate_usd: float = 0.44,
        check_every: int = 25,
        smoke: bool = False,
        total_planned_runs: int = 2072,
    ) -> None:
        self.out_data = Path(out_data)
        self.out_fig = Path(out_fig)
        self.gcs_bucket = gcs_bucket
        self.max_budget_usd = float(max_budget_usd)
        self.hourly_rate_usd = float(hourly_rate_usd)
        self.check_every = max(1, int(check_every))
        self.smoke = bool(smoke)
        self.total_planned_runs = max(1, int(total_planned_runs))
        self.start_wall = time.monotonic()
        self.hv_stagnant_streak = 0
        self.report_path = self.out_data / "exp09_health_report.json"

    def elapsed_hours(self) -> float:
        return (time.monotonic() - self.start_wall) / 3600.0

    def elapsed_usd(self) -> float:
        return self.elapsed_hours() * self.hourly_rate_usd

    def write_report(
        self,
        runs_done: int,
        failure_rate: float,
        median_err_pct: float,
        projected_usd: float,
        free_disk_gb: float,
        status: str,
        notes: str = "",
    ) -> dict[str, Any]:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "runs_done": int(runs_done),
            "failure_rate": round(float(failure_rate), 6),
            "median_err_pct": round(float(median_err_pct), 4) if np.isfinite(median_err_pct) else None,
            "elapsed_usd": round(float(self.elapsed_usd()), 4),
            "projected_usd": round(float(projected_usd), 4) if np.isfinite(projected_usd) else None,
            "max_budget_usd": self.max_budget_usd,
            "free_disk_gb": round(float(free_disk_gb), 3),
            "status": status,
            "notes": notes,
        }
        self.out_data.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return payload

    def abort(
        self,
        reason: str,
        runs_done: int = 0,
        failure_rate: float = 0.0,
        median_err_pct: float = 0.0,
        projected_usd: float = 0.0,
        code: int = 42,
    ) -> None:
        free_gb = shutil.disk_usage(self.out_data if self.out_data.exists() else Path(".")).free / (1024.0 ** 3)
        self.write_report(
            runs_done=runs_done,
            failure_rate=failure_rate,
            median_err_pct=median_err_pct,
            projected_usd=projected_usd,
            free_disk_gb=free_gb,
            status="ABORTED",
            notes=reason,
        )
        sync_to_gcs(self.gcs_bucket, self.out_data, self.out_fig)
        print(f"[WATCHDOG ABORT code={code}] {reason}", file=sys.stderr, flush=True)
        sys.exit(code)

    def check_gate0_anchors(self, anchor_rows: list[dict], enforce: bool | None = None) -> None:
        """Gate 0: verify fixed Exp 07/08 anchors match reference within 15% AND 4 sigma."""
        do_enforce = (not self.smoke) if enforce is None else enforce
        anchor_map = {a["run_key"]: a for a in GATE0_ANCHORS}
        for row in anchor_rows:
            ref = anchor_map[row["run_key"]]
            d = float(row.get("total_uSv_hr", np.nan))
            err = float(row.get("total_err", np.nan))
            if row.get("status") != "ok" or not np.isfinite(d) or d <= 0.0:
                if do_enforce:
                    self.abort(f"Gate 0 anchor {row['run_key']} failed or non-positive dose ({d})", runs_done=len(anchor_rows))
                continue
            rel_diff = abs(d - ref["ref_dose"]) / ref["ref_dose"]
            denom = float(np.hypot(max(err, 0.0), ref["ref_err"]))
            z = abs(d - ref["ref_dose"]) / denom if denom > 0.0 else np.inf
            print(
                f"[Gate 0] {ref['label']}: MC={d:.2f}+/-{err:.2f} vs Ref={ref['ref_dose']:.2f}+/-{ref['ref_err']:.2f} "
                f"(diff={rel_diff*100:.2f}%, Z={z:.2f})",
                flush=True,
            )
            if do_enforce and rel_diff > 0.15 and z > 4.0:
                self.abort(
                    f"Gate 0 physics calibration mismatch on {row['run_key']}: "
                    f"MC={d:.3f} vs Ref={ref['ref_dose']:.3f} (diff={rel_diff*100:.1f}%, Z={z:.2f})",
                    runs_done=len(anchor_rows),
                )

    def check_gate1_pilot(
        self,
        pilot_rows: list[dict],
        enforce: bool | None = None,
        elapsed_hours_override: float | None = None,
    ) -> None:
        """Gate 1: check failure rate, median relative error, and projected budget after 20 runs."""
        do_enforce = (not self.smoke) if enforce is None else enforce
        if not pilot_rows:
            return
        n = len(pilot_rows)
        ok_rows = [r for r in pilot_rows if r.get("status") == "ok" and np.isfinite(r.get("rel_err_pct", np.nan))]
        failure_rate = 1.0 - (len(ok_rows) / n)
        med_err = float(np.median([r["rel_err_pct"] for r in ok_rows])) if ok_rows else 100.0
        hrs = self.elapsed_hours() if elapsed_hours_override is None else float(elapsed_hours_override)
        projected_usd = (hrs / max(n, 1)) * self.total_planned_runs * self.hourly_rate_usd
        free_gb = shutil.disk_usage(self.out_data).free / (1024.0 ** 3)

        self.write_report(n, failure_rate, med_err, projected_usd, free_gb, "PILOT_CHECK")
        sync_to_gcs(self.gcs_bucket, self.out_data, self.out_fig)
        print(
            f"[Gate 1 Pilot @ {n} runs] fail={failure_rate*100:.1f}%, med_err={med_err:.2f}%, "
            f"projected=${projected_usd:.2f} (cap=${self.max_budget_usd:.2f})",
            flush=True,
        )
        if not do_enforce:
            return
        if failure_rate > 0.10:
            self.abort(f"Gate 1 failure rate {failure_rate*100:.1f}% > 10%", n, failure_rate, med_err, projected_usd)
        if med_err > 10.0:
            self.abort(f"Gate 1 median rel_err_pct {med_err:.2f}% > 10%", n, failure_rate, med_err, projected_usd)
        if projected_usd > self.max_budget_usd:
            self.abort(
                f"Gate 1 projected cost ${projected_usd:.2f} > cap ${self.max_budget_usd:.2f}",
                n,
                failure_rate,
                med_err,
                projected_usd,
            )

    def _cleanup_completed_run_dirs(self, flushed_keys: set[str], runs_root: Path = Path("runs")) -> int:
        """Delete completed exp09_* scratch run dirs whose CSV rows are flushed."""
        if not runs_root.is_dir():
            return 0
        removed = 0
        for d in sorted(runs_root.iterdir()):
            if not d.is_dir():
                continue
            name = d.name
            if not name.startswith("exp09_") or name == "smoke_out" or "val10m" in name:
                continue
            # Match either <run_key>_ww_gen / <run_key>_ww_prod or exact key prefix
            key = name.removesuffix("_ww_gen").removesuffix("_ww_prod")
            if key in flushed_keys or name in flushed_keys:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        return removed

    def check_gate2_rolling(
        self,
        all_rows: list[dict],
        recent_rows: list[dict],
        flushed_keys: set[str],
        enforce: bool | None = None,
        runs_root: Path = Path("runs"),
        free_gb_override: float | None = None,
        elapsed_usd_override: float | None = None,
    ) -> dict[str, Any]:
        """Gate 2: rolling physics invariants, convergence, disk cleanup, and budget cap."""
        do_enforce = (not self.smoke) if enforce is None else enforce
        window = recent_rows if recent_rows else all_rows
        n_win = max(len(window), 1)
        n_all = len(all_rows)

        bad_count = 0
        errs = []
        for r in window:
            if r.get("status") != "ok":
                bad_count += 1
                continue
            n_d = float(r.get("neutron_uSv_hr", np.nan))
            p_d = float(r.get("photon_uSv_hr", np.nan))
            tot_d = float(r.get("total_uSv_hr", np.nan))
            g_pct = float(r.get("gamma_frac_pct", np.nan))
            rel_pct = float(r.get("rel_err_pct", np.nan))
            if not (np.isfinite(n_d) and np.isfinite(p_d) and np.isfinite(tot_d) and tot_d > 0.0):
                bad_count += 1
                continue
            if abs(tot_d - (n_d + p_d)) / tot_d >= 1e-3:
                self.abort(f"Gate 2 physics invariant failed on {r.get('run_key')}: total != n + p", n_all)
            if not (-1e-6 <= g_pct <= 100.0 + 1e-6):
                self.abort(f"Gate 2 gamma_frac_pct out of [0, 100]: {g_pct} on {r.get('run_key')}", n_all)
            errs.append(rel_pct)
            if not np.isfinite(rel_pct) or rel_pct > 25.0:
                bad_count += 1

        fail_rate = bad_count / n_win
        med_err = float(np.median(errs)) if errs else 100.0

        # Spearman mass-vs-dose check when window has multi-geometry variation
        corr_rows = [
            r for r in window
            if r.get("status") == "ok" and np.isfinite(r.get("total_uSv_hr", np.nan)) and r["total_uSv_hr"] > 0.0
        ]
        if len(corr_rows) >= 10:
            masses = np.array([float(r["areal_mass_kg_m2"]) for r in corr_rows])
            if np.max(masses) / max(np.min(masses), 1e-6) > 1.25:
                doses = np.log10(np.array([float(r["total_uSv_hr"]) for r in corr_rows]))
                rho_sp = float(spearmanr(masses, doses).statistic)
                if do_enforce and np.isfinite(rho_sp) and rho_sp >= -0.3:
                    self.abort(
                        f"Gate 2 mass-vs-log10(dose) Spearman rho={rho_sp:.3f} >= -0.3",
                        n_all,
                        fail_rate,
                        med_err,
                    )

        free_gb = (
            shutil.disk_usage(self.out_data).free / (1024.0 ** 3)
            if free_gb_override is None
            else float(free_gb_override)
        )
        if free_gb < 15.0:
            cleaned = self._cleanup_completed_run_dirs(flushed_keys, runs_root=runs_root)
            if free_gb_override is None:
                free_gb = shutil.disk_usage(self.out_data).free / (1024.0 ** 3)
            print(f"[Gate 2 Disk] Freed {cleaned} completed run dirs; free={free_gb:.2f} GB", flush=True)

        spend_usd = self.elapsed_usd() if elapsed_usd_override is None else float(elapsed_usd_override)
        hrs = self.elapsed_hours()
        projected_usd = (hrs / max(n_all, 1)) * self.total_planned_runs * self.hourly_rate_usd

        if free_gb < 10.0:
            self.abort(f"Gate 2 disk critical: {free_gb:.2f} GB < 10.0 GB", n_all, fail_rate, med_err, projected_usd)
        if do_enforce and fail_rate > 0.10:
            self.abort(
                f"Gate 2 rolling non-converged/failure rate {fail_rate*100:.1f}% > 10%",
                n_all,
                fail_rate,
                med_err,
                projected_usd,
            )
        if do_enforce and spend_usd >= self.max_budget_usd:
            self.abort(
                f"Gate 2 budget cap reached: ${spend_usd:.2f} >= ${self.max_budget_usd:.2f}",
                n_all,
                fail_rate,
                med_err,
                projected_usd,
            )

        rep = self.write_report(n_all, fail_rate, med_err, projected_usd, free_gb, "OK")
        sync_to_gcs(self.gcs_bucket, self.out_data, self.out_fig)
        return rep

    def check_gate3_round(
        self,
        round_idx: int,
        best_cv_r2: float,
        proposed_layers: list[list[tuple[str, float]]],
        seen_keys: set[str],
        hv: float,
        prev_hv: float | None,
        enforce: bool | None = None,
    ) -> bool:
        """Gate 3: surrogate R^2 gate, invalid/duplicate proposal check, and HV early-stop."""
        do_enforce = (not self.smoke) if enforce is None else enforce
        for layers in proposed_layers:
            if not is_valid_architecture(layers):
                self.abort(f"Gate 3 invalid NSGA-II proposal: {layers}")
            rk = make_run_key(layers)
            if rk in seen_keys:
                self.abort(f"Gate 3 duplicate NSGA-II proposal: {rk}")

        if do_enforce and (not np.isfinite(best_cv_r2) or best_cv_r2 < 0.85):
            self.abort(f"Gate 3 surrogate CV R^2={best_cv_r2:.4f} < 0.85 at round {round_idx}")

        if prev_hv is not None and prev_hv > 0.0 and round_idx >= 1:
            rel_growth = (hv - prev_hv) / prev_hv
            if rel_growth < 0.0025:
                self.hv_stagnant_streak += 1
            else:
                self.hv_stagnant_streak = 0
            print(
                f"[Gate 3 Round {round_idx}] CV R^2={best_cv_r2:.4f} | HV={hv:.6f} "
                f"(growth={rel_growth*100:.3f}%, stagnant_streak={self.hv_stagnant_streak}/2)",
                flush=True,
            )
            if self.hv_stagnant_streak >= 2:
                print("[Gate 3] Pareto hypervolume growth < 0.25% for 2 consecutive rounds -> early stop!", flush=True)
                return True
        else:
            print(f"[Gate 3 Round {round_idx}] CV R^2={best_cv_r2:.4f} | HV={hv:.6f}", flush=True)
        return False


def run_watchdog_unit_checks() -> None:
    """Verify all 4 HealthWatchdog gates abort cleanly (exit code 42) or early-stop."""
    with tempfile.TemporaryDirectory(prefix="exp09_wd_test_") as tmp:
        td = Path(tmp)
        wd = HealthWatchdog(td, td, max_budget_usd=10.0, hourly_rate_usd=0.44, smoke=False, total_planned_runs=200)

        # Gate 0 trigger
        bad_anchor = [{"run_key": "gate0_exp08_baseline", "status": "ok", "total_uSv_hr": 50.0, "total_err": 0.5}]
        try:
            wd.check_gate0_anchors(bad_anchor, enforce=True)
            raise AssertionError("Gate 0 should have aborted")
        except SystemExit as exc:
            assert exc.code == 42

        # Gate 1 trigger (budget projection)
        pilot = [{"run_key": f"p_{i}", "status": "ok", "rel_err_pct": 2.0} for i in range(20)]
        try:
            wd.check_gate1_pilot(pilot, enforce=True, elapsed_hours_override=5.0)
            raise AssertionError("Gate 1 should have aborted on projected budget")
        except SystemExit as exc:
            assert exc.code == 42

        # Gate 2 triggers (disk < 10 GB and physics invariant)
        good_row = {
            "run_key": "g2_ok",
            "status": "ok",
            "neutron_uSv_hr": 10.0,
            "photon_uSv_hr": 5.0,
            "total_uSv_hr": 15.0,
            "gamma_frac_pct": 33.33,
            "rel_err_pct": 2.0,
            "areal_mass_kg_m2": 5000.0,
        }
        try:
            wd.check_gate2_rolling([good_row], [good_row], set(), enforce=True, free_gb_override=8.0)
            raise AssertionError("Gate 2 should have aborted on low disk")
        except SystemExit as exc:
            assert exc.code == 42

        bad_inv = {**good_row, "total_uSv_hr": 25.0}
        try:
            wd.check_gate2_rolling([bad_inv], [bad_inv], set(), enforce=True, free_gb_override=50.0)
            raise AssertionError("Gate 2 should have aborted on dose sum invariant")
        except SystemExit as exc:
            assert exc.code == 42

        # Gate 3 triggers (R^2 < 0.85, duplicate proposal, and 2-round HV early-stop)
        valid_l = [("ss316l", 50.0), ("bpe_5", 40.0), ("lead", 10.0)]
        try:
            wd.check_gate3_round(1, 0.70, [valid_l], set(), 0.5, 0.4, enforce=True)
            raise AssertionError("Gate 3 should have aborted on R^2 < 0.85")
        except SystemExit as exc:
            assert exc.code == 42

        try:
            wd.check_gate3_round(1, 0.92, [valid_l], {make_run_key(valid_l)}, 0.5, 0.4, enforce=True)
            raise AssertionError("Gate 3 should have aborted on duplicate proposal")
        except SystemExit as exc:
            assert exc.code == 42

        assert not wd.check_gate3_round(1, 0.92, [valid_l], set(), 0.5005, 0.5000, enforce=True)
        assert wd.check_gate3_round(2, 0.92, [valid_l], set(), 0.5010, 0.5005, enforce=True)
    print("[Watchdog Self-Test] All 4 gate triggers & early-stop verified cleanly.", flush=True)


# ---------------------------------------------------------------------------
# Design Space, Canonicalization & Physics-Informed Feature Engineering
# ---------------------------------------------------------------------------


def canonicalize_layers(layers: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Merge adjacent identical materials, drop tiny slices, and round to 0.1 cm."""
    merged: list[list[Any]] = []
    for mat, t in layers:
        t_val = round(float(t), 1)
        if t_val <= 0.0:
            continue
        if merged and merged[-1][0] == mat:
            merged[-1][1] = round(merged[-1][1] + t_val, 1)
        else:
            merged.append([mat, t_val])
    return [(m, float(t)) for m, t in merged]


def is_valid_architecture(layers: list[tuple[str, float]]) -> bool:
    """Check 3-5 adjacent-distinct layers, valid materials, and total_cm in [75, 175]."""
    if not (MIN_LAYERS <= len(layers) <= MAX_LAYERS):
        return False
    for idx, (m, t) in enumerate(layers):
        if m not in MAT_TO_IDX or not np.isfinite(t) or t < MIN_LAYER_CM - 1e-6:
            return False
        if idx > 0 and layers[idx - 1][0] == m:
            return False
    tot = sum(t for _, t in layers)
    return (MIN_TOTAL_CM - 1e-6) <= tot <= (MAX_TOTAL_CM + 1e-6)


def make_run_key(layers: list[tuple[str, float]]) -> str:
    """Create deterministic unique identifier for an architecture."""
    return f"L{len(layers)}_" + "_".join(f"{m}-{t:.1f}" for m, t in layers)


def format_layers_label(layers: list[tuple[str, float]]) -> str:
    names = {
        "ss316l": "SS316L",
        "tungsten": "W",
        "lead": "Pb",
        "bpe": "BPE",
        "bpe_0": "BPE0",
        "bpe_1": "BPE1",
        "bpe_5": "BPE5",
        "bpe_15": "BPE15",
        "b4c": "B4C",
    }
    return " -> ".join(f"{names.get(m, m)} {t:g}" for m, t in layers)


def compute_physics_summary(layers: list[tuple[str, float]]) -> dict[str, float]:
    """Compute thickness, mass, cost, and physics-informed column densities / optical depths."""
    tot_cm = 0.0
    mass_kg_m2 = 0.0
    cost_usd_m2 = 0.0
    h_col = 0.0
    b10_col = 0.0
    tau_r = 0.0

    first_mod = next((i for i, (m, _) in enumerate(layers) if m in MOD_SET or m == "bpe"), len(layers))
    last_mod = max((i for i, (m, _) in enumerate(layers) if m in MOD_SET or m == "bpe"), default=-1)
    front_hz = 0.0
    rear_gamma_tau = 0.0

    for i, (m, t) in enumerate(layers):
        tot_cm += t
        lm = RHO_G_CM3[m] * t * 10.0
        mass_kg_m2 += lm
        cost_usd_m2 += lm * COST_USD_KG[m]
        h_col += N_H_1E24_CM3[m] * t
        b10_col += N_B10_1E24_CM3[m] * t
        tau_r += SIGMA_R_CM1[m] * t
        if i < first_mod and m in HIGH_Z_SET:
            front_hz += lm
        if i > last_mod and m in HIGH_Z_SET:
            rear_gamma_tau += MU_GAMMA_2P22MEV_CM1[m] * t

    return {
        "total_thickness_cm": round(tot_cm, 4),
        "areal_mass_kg_m2": round(mass_kg_m2, 3),
        "areal_cost_usd_m2": round(cost_usd_m2, 3),
        "front_high_z_kg_m2": round(front_hz, 3),
        "hydrogen_col_1e24_cm2": round(h_col, 6),
        "boron10_col_1e24_cm2": round(b10_col, 6),
        "fast_removal_tau": round(tau_r, 5),
        "rear_photon_tau": round(rear_gamma_tau, 5),
    }


def get_feature_names() -> list[str]:
    names = [f"slot{s + 1}_{m}_cm" for s in range(MAX_LAYERS) for m in MATERIALS_8]
    names.extend([
        "n_layers",
        "total_thickness_cm",
        "areal_mass_kg_m2",
        "areal_cost_usd_m2",
        "front_high_z_kg_m2",
        "hydrogen_col_1e24_cm2",
        "boron10_col_1e24_cm2",
        "fast_removal_tau",
        "rear_photon_tau",
    ])
    return names


FEATURE_NAMES = get_feature_names()


def extract_features_batch(layers_list: list[list[tuple[str, float]]]) -> np.ndarray:
    """Vectorized 49-D feature extraction (raw slot thicknesses + 8 physics features)."""
    n = len(layers_list)
    X = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float64)
    for row_idx, layers in enumerate(layers_list):
        for s_idx, (m, t) in enumerate(layers[:MAX_LAYERS]):
            X[row_idx, s_idx * len(MATERIALS_8) + MAT_TO_IDX[m]] = t
        phys = compute_physics_summary(layers)
        X[row_idx, 40] = float(len(layers))
        X[row_idx, 41] = phys["total_thickness_cm"]
        X[row_idx, 42] = phys["areal_mass_kg_m2"]
        X[row_idx, 43] = phys["areal_cost_usd_m2"]
        X[row_idx, 44] = phys["front_high_z_kg_m2"]
        X[row_idx, 45] = phys["hydrogen_col_1e24_cm2"]
        X[row_idx, 46] = phys["boron10_col_1e24_cm2"]
        X[row_idx, 47] = phys["fast_removal_tau"]
        X[row_idx, 48] = phys["rear_photon_tau"]
    return X


def _allocate_thicknesses(weights: np.ndarray, total_cm: float, min_cm: float = MIN_LAYER_CM) -> np.ndarray:
    """Allocate continuous positive weights onto [min_cm, ...] summing to total_cm."""
    k = len(weights)
    rem = total_cm - k * min_cm
    w = np.maximum(weights, 1e-6)
    raw = min_cm + rem * (w / np.sum(w))
    rounded = np.round(raw, 1)
    diff = round(total_cm - float(np.sum(rounded)), 1)
    idx_max = int(np.argmax(rounded))
    rounded[idx_max] = round(rounded[idx_max] + diff, 1)
    return rounded


def generate_stratified_lhs(n_total: int, seed: int = 42) -> list[list[tuple[str, float]]]:
    """Generate stratified LHS candidates across 3-, 4-, and 5-layer mixed-material stacks."""
    rng = np.random.default_rng(seed)
    counts = [n_total // 3, n_total // 3, n_total - 2 * (n_total // 3)]
    proposals: list[list[tuple[str, float]]] = []
    seen: set[str] = set()

    for n_layers, count in zip([3, 4, 5], counts):
        sampler = qmc.LatinHypercube(d=1 + 2 * n_layers, seed=int(rng.integers(1, 1_000_000)))
        u = sampler.random(n=count * 4)
        added = 0
        for row in u:
            if added >= count:
                break
            total_cm = round(MIN_TOTAL_CM + float(row[0]) * (MAX_TOTAL_CM - MIN_TOTAL_CM), 1)
            mats: list[str] = []
            for j in range(n_layers):
                # Bias front slot toward high-Z/mixed and internal slots toward moderators/high-Z diversity.
                pool = MATERIALS_8 if j > 0 else ["ss316l", "tungsten", "lead", "bpe_5", "b4c"]
                choices = [m for m in pool if not mats or m != mats[-1]]
                m_idx = min(int(row[1 + j] * len(choices)), len(choices) - 1)
                mats.append(choices[m_idx])
            # Ensure at least one moderator and one high-Z material when possible for physical richness.
            if not any(m in MOD_SET for m in mats):
                rep = "bpe_5" if mats[0] != "bpe_5" else "b4c"
                mats[1] = rep
            weights = -np.log(np.clip(row[1 + n_layers :], 1e-6, 1.0))
            thicks = _allocate_thicknesses(weights, total_cm)
            layers = canonicalize_layers(list(zip(mats, thicks)))
            if not is_valid_architecture(layers):
                continue
            rk = make_run_key(layers)
            if rk in seen:
                continue
            seen.add(rk)
            proposals.append(layers)
            added += 1
        while added < count:
            total_cm = round(float(rng.uniform(MIN_TOTAL_CM, MAX_TOTAL_CM)), 1)
            mats = []
            for _ in range(n_layers):
                choices = [m for m in MATERIALS_8 if not mats or m != mats[-1]]
                mats.append(str(rng.choice(choices)))
            thicks = _allocate_thicknesses(rng.dirichlet(np.ones(n_layers)), total_cm)
            layers = canonicalize_layers(list(zip(mats, thicks)))
            if is_valid_architecture(layers):
                rk = make_run_key(layers)
                if rk not in seen:
                    seen.add(rk)
                    proposals.append(layers)
                    added += 1
    return proposals


# ---------------------------------------------------------------------------
# OOM-Safe OpenMC 1D Coupled Transport Worker
# ---------------------------------------------------------------------------


def build_1d_model_for_run(
    layers: list[tuple[str, float]],
    source_key: str,
    particles: int,
    batches: int,
    seed: int,
    density_scale: float = 1.0,
    max_history_splits: int = 1_000,
    ww_generators: list[openmc.WeightWindowGenerator] | None = None,
    weight_windows: list[openmc.WeightWindows] | None = None,
) -> tuple[openmc.Model, dict[str, float]]:
    """Build 1D reflective infinite-slab OpenMC model for arbitrary 3-5 layer stack."""
    mats = build_exp08_materials()
    if abs(density_scale - 1.0) > 1e-9:
        for k, mat in mats.items():
            if k != "air":
                mat.set_density("g/cm3", mat.density * density_scale)

    ymin = openmc.YPlane(-SLAB_HALF_WIDTH_CM, boundary_type="reflective")
    ymax = openmc.YPlane(SLAB_HALF_WIDTH_CM, boundary_type="reflective")
    zmin = openmc.ZPlane(-SLAB_HALF_WIDTH_CM, boundary_type="reflective")
    zmax = openmc.ZPlane(SLAB_HALF_WIDTH_CM, boundary_type="reflective")
    transverse = +ymin & -ymax & +zmin & -zmax

    x_min = openmc.XPlane(-10.0, boundary_type="vacuum")
    x_prev = openmc.XPlane(0.0)
    cells = [openmc.Cell(name="source_gap", region=+x_min & -x_prev & transverse)]

    x_pos = 0.0
    used_materials = {mats["air"]}
    for i, (mat_key, thickness_cm) in enumerate(layers):
        mat = mats[mat_key]
        used_materials.add(mat)
        x_pos += float(thickness_cm)
        x_next = openmc.XPlane(x_pos)
        cells.append(
            openmc.Cell(
                name=f"layer_{i}_{mat_key}",
                fill=mat,
                region=+x_prev & -x_next & transverse,
            )
        )
        x_prev = x_next

    x_det_end = openmc.XPlane(x_pos + DET_THICKNESS_CM, boundary_type="vacuum")
    det_cell = openmc.Cell(
        name="detector",
        fill=mats["air"],
        region=+x_prev & -x_det_end & transverse,
    )
    cells.append(det_cell)

    geometry = openmc.Geometry(cells)
    materials = openmc.Materials(list(used_materials))

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.photon_transport = True
    settings.source = make_source(source_key)
    settings.particles = int(particles)
    settings.batches = int(batches)
    settings.seed = int(seed)
    settings.max_history_splits = int(max_history_splits)

    if ww_generators is not None:
        settings.weight_window_generators = ww_generators
    if weight_windows is not None:
        settings.weight_windows = weight_windows
        settings.weight_windows_on = True

    n_e, n_c = openmc.data.dose_coefficients(particle="neutron", geometry="AP", data_source="icrp116")
    p_e, p_c = openmc.data.dose_coefficients(particle="photon", geometry="AP", data_source="icrp116")
    cell_filter = openmc.CellFilter(det_cell)

    n_tally = openmc.Tally(name="neutron_dose")
    n_tally.filters = [
        cell_filter,
        openmc.ParticleFilter(["neutron"]),
        openmc.EnergyFunctionFilter(n_e, n_c, interpolation="cubic"),
    ]
    n_tally.scores = ["flux"]

    p_tally = openmc.Tally(name="photon_dose")
    p_tally.filters = [
        cell_filter,
        openmc.ParticleFilter(["photon"]),
        openmc.EnergyFunctionFilter(p_e, p_c, interpolation="cubic"),
    ]
    p_tally.scores = ["flux"]

    phys = compute_physics_summary(layers)
    phys["areal_mass_kg_m2"] = round(phys["areal_mass_kg_m2"] * density_scale, 3)
    model = openmc.Model(geometry, materials, settings, openmc.Tallies([n_tally, p_tally]))
    return model, phys


def run_1d_shield_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level ProcessPool worker: OOM-safe Multi-Group MAGIC + subprocess OpenMC."""
    run_key = task["run_key"]
    layers: list[tuple[str, float]] = task["layers"]
    source_key: str = task.get("source_key", "dt_normal")
    seed: int = int(task.get("seed", 101))
    density_scale: float = float(task.get("density_scale", 1.0))
    threads: int = int(task.get("threads", 4))
    max_run_seconds: int = int(task.get("max_run_seconds", 1800))
    gen_particles: int = int(task["gen_particles"])
    gen_batches: int = int(task["gen_batches"])
    prod_particles: int = int(task["prod_particles"])
    prod_batches: int = int(task["prod_batches"])
    smoke: bool = bool(task.get("smoke", False))

    total_cm = sum(t for _, t in layers)
    tungsten_cm = sum(t for m, t in layers if m == "tungsten")
    oom_bounded = (tungsten_cm > 50.0) or (total_cm > 135.0)

    if smoke:
        mr = 1
        mesh_dx = 10.0 if oom_bounded else 5.0
        max_hist_splits = 500 if oom_bounded else 1_000
    elif oom_bounded:
        gen_batches = min(gen_batches, 12)
        mr = min(12, gen_batches)
        mesh_dx = 10.0
        max_hist_splits = 500
    else:
        mr = min(14, gen_batches)
        mesh_dx = 5.0
        max_hist_splits = 1_000

    run_dir_prefix = task.get("run_dir_prefix", run_key)
    gen_dir = Path("runs") / f"{run_dir_prefix}_ww_gen"
    prod_dir = Path("runs") / f"{run_dir_prefix}_ww_prod"

    phys = compute_physics_summary(layers)
    phys["areal_mass_kg_m2"] = round(phys["areal_mass_kg_m2"] * density_scale, 3)

    base_row = {
        "run_key": run_key,
        "stage": task["stage"],
        "round_idx": int(task["round_idx"]),
        "n_layers": len(layers),
        "layers_json": json.dumps(layers),
        "config_label": format_layers_label(layers),
        "source_key": source_key,
        "seed": seed,
        "density_scale": density_scale,
        **phys,
        "oom_bounded_magic": bool(oom_bounded),
        "gen_histories": gen_particles * gen_batches,
        "prod_histories": prod_particles * prod_batches,
    }

    try:
        openmc.reset_auto_ids()
        ww_gens = make_magic_generators(total_cm, max_realizations=mr, half_width=SLAB_HALF_WIDTH_CM)
        n_bins = max(10, int(round((total_cm + DET_THICKNESS_CM) / mesh_dx)))
        for g in ww_gens:
            g.mesh.dimension = [n_bins, 1, 1]

        gen_model, _ = build_1d_model_for_run(
            layers=layers,
            source_key=source_key,
            particles=gen_particles,
            batches=gen_batches,
            seed=seed,
            density_scale=density_scale,
            max_history_splits=max_hist_splits,
            ww_generators=ww_gens,
        )
        gen_time_s, warn_gen = run_openmc_subprocess(gen_model, gen_dir, threads, max_run_seconds)

        ww_file = gen_dir / "weight_windows.h5"
        if not ww_file.is_file():
            raise FileNotFoundError(f"Missing weight_windows.h5 in {gen_dir}")

        openmc.reset_auto_ids()
        wws = openmc.WeightWindowsList.from_hdf5(ww_file)
        if oom_bounded:
            for ww in wws:
                ww.max_split = 5

        prod_model, _ = build_1d_model_for_run(
            layers=layers,
            source_key=source_key,
            particles=prod_particles,
            batches=prod_batches,
            seed=seed + 10_000,
            density_scale=density_scale,
            max_history_splits=max_hist_splits,
            weight_windows=wws,
        )
        prod_time_s, warn_prod = run_openmc_subprocess(prod_model, prod_dir, threads, max_run_seconds)

        sp_path = prod_dir / f"statepoint.{prod_batches}.h5"
        metrics = extract_dose_metrics(sp_path, SLAB_AREA_CM2, DET_VOLUME_CM3, prod_time_s)
        tot_time_s = gen_time_s + prod_time_s
        rel_err = metrics["rel_err_pct"] / 100.0
        fom_e2e = 1.0 / ((rel_err ** 2) * tot_time_s) if (np.isfinite(rel_err) and rel_err > 0.0 and tot_time_s > 0.0) else 0.0

        all_warnings = warn_gen + warn_prod
        if all_warnings:
            print(f"[OpenMC WARN {run_key}] {all_warnings[0]}", flush=True)

        return {
            **base_row,
            **metrics,
            "ww_gen_time_s": round(gen_time_s, 3),
            "runtime_s": round(prod_time_s, 3),
            "total_time_s": round(tot_time_s, 3),
            "fom_e2e": fom_e2e,
            "status": "ok",
            "warning_count": len(all_warnings),
        }
    except Exception as exc:
        print(f"[Worker FAIL {run_key}] {exc}", file=sys.stderr, flush=True)
        return {
            **base_row,
            "neutron_uSv_hr": np.nan,
            "neutron_err": np.nan,
            "photon_uSv_hr": np.nan,
            "photon_err": np.nan,
            "total_uSv_hr": np.nan,
            "total_err": np.nan,
            "rel_err_pct": np.nan,
            "gamma_frac_pct": np.nan,
            "ww_gen_time_s": 0.0,
            "runtime_s": 0.0,
            "total_time_s": 0.0,
            "fom": 0.0,
            "fom_e2e": 0.0,
            "status": f"error: {type(exc).__name__}",
            "warning_count": 1,
        }


def execute_parallel_tasks(
    tasks: list[dict[str, Any]],
    csv_path: Path,
    columns: list[str],
    existing_df: pd.DataFrame,
    workers: int,
    watchdog: HealthWatchdog | None = None,
    pilot_gate_at_20: bool = False,
) -> pd.DataFrame:
    """Execute pending tasks with ProcessPoolExecutor, immediate CSV flush, and Gate 1/2 checks."""
    completed_keys = set(existing_df["run_key"].astype(str)) if not existing_df.empty else set()
    pending = [t for t in tasks if t["run_key"] not in completed_keys]
    rows = existing_df.to_dict("records") if not existing_df.empty else []

    if not pending:
        return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)

    recent_batch: list[dict] = []
    pilot_checked = len(rows) >= 20

    with ProcessPoolExecutor(max_workers=max(1, int(workers))) as pool:
        futures = {pool.submit(run_1d_shield_worker, t): t for t in pending}
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            recent_batch.append(row)
            completed_keys.add(row["run_key"])

            df_out = pd.DataFrame(rows, columns=columns)
            df_out.to_csv(csv_path, index=False)

            print(
                f"[{len(rows):4d}] {row['stage']:14s} | {row['config_label'][:40]:40s} | "
                f"Dose={row['total_uSv_hr']:9.3g}+/-{row['total_err']:7.2g} "
                f"(Err={row['rel_err_pct']:5.2f}%, {row['status']})",
                flush=True,
            )

            if watchdog is not None:
                if pilot_gate_at_20 and not pilot_checked and len(rows) >= 20:
                    watchdog.check_gate1_pilot(rows[:20])
                    pilot_checked = True
                if len(recent_batch) >= watchdog.check_every:
                    watchdog.check_gate2_rolling(rows, recent_batch, completed_keys)
                    recent_batch.clear()

    if watchdog is not None and recent_batch:
        watchdog.check_gate2_rolling(rows, recent_batch, completed_keys)

    return pd.DataFrame(rows, columns=columns)


# ---------------------------------------------------------------------------
# 4 AI Surrogates (with Clean 3-Tier Cloud -> Local NumPy/SciPy Backends)
# ---------------------------------------------------------------------------


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu, sd


def _fit_regression_tree_fast(
    X: np.ndarray,
    y: np.ndarray,
    max_depth: int,
    min_leaf: int,
    extra_trees: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Fast vectorized NumPy CART / ExtraTree fallback builder."""
    n, d = X.shape

    def _build(idx: np.ndarray, depth: int) -> dict[str, Any]:
        yv = y[idx]
        if depth >= max_depth or len(idx) < 2 * min_leaf or float(np.var(yv)) < 1e-10:
            return {"leaf": True, "val": float(np.mean(yv))}
        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0
        parent_sse = float(np.sum((yv - np.mean(yv)) ** 2))
        feat_pool = rng.choice(d, size=min(d, max(8, int(np.sqrt(d)) * 2)), replace=False)

        for f in feat_pool:
            col = X[idx, f]
            cmin, cmax = float(np.min(col)), float(np.max(col))
            if cmax - cmin < 1e-10:
                continue
            if extra_trees:
                thresholds = rng.uniform(cmin, cmax, size=6)
            else:
                thresholds = np.quantile(col, [0.15, 0.3, 0.5, 0.7, 0.85])
            for thr in thresholds:
                left = col <= thr
                nl = int(np.sum(left))
                nr = len(idx) - nl
                if nl < min_leaf or nr < min_leaf:
                    continue
                yl = yv[left]
                yr = yv[~left]
                sse = float(np.sum((yl - np.mean(yl)) ** 2) + np.sum((yr - np.mean(yr)) ** 2))
                gain = parent_sse - sse
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thresh = float(thr)

        if best_feat < 0:
            return {"leaf": True, "val": float(np.mean(yv))}
        mask = X[idx, best_feat] <= best_thresh
        return {
            "leaf": False,
            "feat": best_feat,
            "thresh": best_thresh,
            "left": _build(idx[mask], depth + 1),
            "right": _build(idx[~mask], depth + 1),
        }

    return _build(np.arange(n), 0)


def _predict_tree_batch(tree: dict[str, Any], X: np.ndarray) -> np.ndarray:
    out = np.empty(X.shape[0], dtype=np.float64)

    def _fill(node: dict[str, Any], idx: np.ndarray) -> None:
        if len(idx) == 0:
            return
        if node["leaf"]:
            out[idx] = node["val"]
            return
        mask = X[idx, node["feat"]] <= node["thresh"]
        _fill(node["left"], idx[mask])
        _fill(node["right"], idx[~mask])

    _fill(tree, np.arange(X.shape[0]))
    return out


class PhysicsMLPDeepEnsemble:
    """Surrogate 1: 5-member Physics-Informed MLP with LayerNorm + SiLU."""

    name = "PhysicsMLP_Ensemble"

    def __init__(self, n_members: int = 5, seed: int = 11) -> None:
        self.n_members = n_members
        self.seed = seed
        self.backend = "numpy"
        self.models: list[Any] = []
        self.mu = np.zeros(1)
        self.sd = np.ones(1)
        self.y_mu = 0.0
        self.y_sd = 1.0

    def fit(self, X: np.ndarray, y: np.ndarray, var_y: np.ndarray | None = None) -> "PhysicsMLPDeepEnsemble":
        self.mu, self.sd = _standardize_fit(X)
        Xs = (X - self.mu) / self.sd
        self.y_mu = float(np.mean(y))
        self.y_sd = max(float(np.std(y)), 1e-6)
        ys = (y - self.y_mu) / self.y_sd
        weights = 1.0 / np.clip(var_y if var_y is not None else np.ones_like(y), 1e-3, 1.0)
        weights = weights / np.mean(weights)

        try:
            import torch
            import torch.nn as nn

            self.backend = "pytorch"
            torch.manual_seed(self.seed)
            d_in = Xs.shape[1]
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            Xt = torch.tensor(Xs, dtype=torch.float32, device=device)
            yt = torch.tensor(ys, dtype=torch.float32, device=device)
            wt = torch.tensor(weights, dtype=torch.float32, device=device)
            rng = np.random.default_rng(self.seed)
            self.models = []

            for m in range(self.n_members):
                torch.manual_seed(self.seed + m * 17)
                net = nn.Sequential(
                    nn.Linear(d_in, 96),
                    nn.LayerNorm(96),
                    nn.SiLU(),
                    nn.Linear(96, 64),
                    nn.LayerNorm(64),
                    nn.SiLU(),
                    nn.Linear(64, 1),
                ).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
                idx = rng.integers(0, len(Xs), size=len(Xs))
                Xb, yb, wb = Xt[idx], yt[idx], wt[idx]
                net.train()
                for _ in range(180):
                    opt.zero_grad()
                    pred = net(Xb).squeeze(-1)
                    loss = torch.mean(wb * (pred - yb) ** 2)
                    loss.backward()
                    opt.step()
                net.eval()
                self.models.append(net)
            return self
        except ImportError:
            pass

        try:
            from sklearn.neural_network import MLPRegressor

            self.backend = "sklearn_mlp"
            self.models = []
            rng = np.random.default_rng(self.seed)
            for m in range(self.n_members):
                idx = rng.integers(0, len(Xs), size=len(Xs))
                mlp = MLPRegressor(hidden_layer_sizes=(64, 32), activation="tanh", max_iter=350, random_state=self.seed + m)
                mlp.fit(Xs[idx], ys[idx])
                self.models.append(mlp)
            return self
        except ImportError:
            pass

        # Pure NumPy/SciPy 5-member LayerNorm + SiLU MLP ensemble trained via L-BFGS-B
        self.backend = "numpy_layernorm_silu"
        d_in = Xs.shape[1]
        h1, h2 = 24, 12
        rng = np.random.default_rng(self.seed)
        self.models = []

        def _unpack(theta: np.ndarray):
            p = 0
            W1 = theta[p : p + d_in * h1].reshape(d_in, h1); p += d_in * h1
            b1 = theta[p : p + h1]; p += h1
            W2 = theta[p : p + h1 * h2].reshape(h1, h2); p += h1 * h2
            b2 = theta[p : p + h2]; p += h2
            W3 = theta[p : p + h2]; p += h2
            b3 = theta[p]
            return W1, b1, W2, b2, W3, b3

        def _forward_np(theta: np.ndarray, Xb: np.ndarray) -> np.ndarray:
            W1, b1, W2, b2, W3, b3 = _unpack(theta)
            z1 = Xb @ W1 + b1
            z1n = (z1 - np.mean(z1, axis=1, keepdims=True)) / (np.std(z1, axis=1, keepdims=True) + 1e-5)
            a1 = z1n / (1.0 + np.exp(-np.clip(z1n, -20.0, 20.0)))
            z2 = a1 @ W2 + b2
            z2n = (z2 - np.mean(z2, axis=1, keepdims=True)) / (np.std(z2, axis=1, keepdims=True) + 1e-5)
            a2 = z2n / (1.0 + np.exp(-np.clip(z2n, -20.0, 20.0)))
            return a2 @ W3 + b3

        n_params = d_in * h1 + h1 + h1 * h2 + h2 + h2 + 1
        for m in range(self.n_members):
            idx = rng.integers(0, len(Xs), size=len(Xs))
            Xb, yb, wb = Xs[idx], ys[idx], weights[idx]
            theta0 = rng.normal(0.0, 0.15, size=n_params)

            def _loss(th: np.ndarray) -> float:
                pred = _forward_np(th, Xb)
                return float(np.mean(wb * (pred - yb) ** 2) + 1e-3 * np.mean(th ** 2))

            res = minimize(_loss, theta0, method="L-BFGS-B", options={"maxiter": 60})
            self.models.append((res.x.copy(), _forward_np))
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = (X - self.mu) / self.sd
        preds = []
        if self.backend == "pytorch":
            import torch

            device = next(self.models[0].parameters()).device
            with torch.no_grad():
                Xt = torch.tensor(Xs, dtype=torch.float32, device=device)
                for net in self.models:
                    preds.append(net(Xt).squeeze(-1).cpu().numpy())
        elif self.backend == "sklearn_mlp":
            for mlp in self.models:
                preds.append(mlp.predict(Xs))
        else:
            for th, fn in self.models:
                preds.append(fn(th, Xs))

        arr = np.vstack(preds) * self.y_sd + self.y_mu
        return np.mean(arr, axis=0), np.maximum(np.std(arr, axis=0), 1e-3)


class XGBoostSurrogate:
    """Surrogate 2: XGBoost 5-bag ensemble (fallback: HistGradientBoosting / NumPy GBRT)."""

    name = "XGBoost"

    def __init__(self, n_bags: int = 5, seed: int = 23) -> None:
        self.n_bags = n_bags
        self.seed = seed
        self.backend = "numpy_gbrt"
        self.models: list[Any] = []

    def fit(self, X: np.ndarray, y: np.ndarray, var_y: np.ndarray | None = None) -> "XGBoostSurrogate":
        rng = np.random.default_rng(self.seed)
        self.models = []
        try:
            from xgboost import XGBRegressor

            self.backend = "xgboost"
            for b in range(self.n_bags):
                idx = rng.integers(0, len(X), size=len(X))
                mdl = XGBRegressor(
                    n_estimators=240,
                    max_depth=5,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=self.seed + b,
                    n_jobs=2,
                )
                mdl.fit(X[idx], y[idx])
                self.models.append(mdl)
            return self
        except ImportError:
            pass

        try:
            from sklearn.ensemble import HistGradientBoostingRegressor

            self.backend = "sklearn_hgb"
            for b in range(self.n_bags):
                idx = rng.integers(0, len(X), size=len(X))
                mdl = HistGradientBoostingRegressor(max_depth=5, max_iter=150, random_state=self.seed + b)
                mdl.fit(X[idx], y[idx])
                self.models.append(mdl)
            return self
        except ImportError:
            pass

        self.backend = "numpy_gbrt"
        n_trees = 35
        lr = 0.12
        for b in range(self.n_bags):
            idx = rng.integers(0, len(X), size=len(X))
            Xb, yb = X[idx], y[idx]
            base = float(np.mean(yb))
            pred = np.full(len(yb), base, dtype=np.float64)
            trees = []
            for _ in range(n_trees):
                resid = yb - pred
                tr = _fit_regression_tree_fast(Xb, resid, max_depth=3, min_leaf=2, extra_trees=False, rng=rng)
                pred += lr * _predict_tree_batch(tr, Xb)
                trees.append(tr)
            self.models.append((base, lr, trees))
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = []
        if self.backend in ("xgboost", "sklearn_hgb"):
            for mdl in self.models:
                preds.append(mdl.predict(X))
        else:
            for base, lr, trees in self.models:
                p = np.full(X.shape[0], base, dtype=np.float64)
                for tr in trees:
                    p += lr * _predict_tree_batch(tr, X)
                preds.append(p)
        arr = np.vstack(preds)
        return np.mean(arr, axis=0), np.maximum(np.std(arr, axis=0), 1e-3)


class LightGBMSurrogate:
    """Surrogate 3: LightGBM 5-bag ensemble (fallback: ExtraTreesRegressor / NumPy ExtraTrees)."""

    name = "LightGBM"

    def __init__(self, n_trees: int = 35, seed: int = 37) -> None:
        self.n_trees = n_trees
        self.seed = seed
        self.backend = "numpy_extratrees"
        self.models: list[Any] = []

    def fit(self, X: np.ndarray, y: np.ndarray, var_y: np.ndarray | None = None) -> "LightGBMSurrogate":
        rng = np.random.default_rng(self.seed)
        self.models = []
        try:
            from lightgbm import LGBMRegressor

            self.backend = "lightgbm"
            for b in range(5):
                idx = rng.integers(0, len(X), size=len(X))
                mdl = LGBMRegressor(
                    n_estimators=240,
                    num_leaves=31,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=self.seed + b,
                    verbose=-1,
                    n_jobs=2,
                )
                mdl.fit(X[idx], y[idx])
                self.models.append(mdl)
            return self
        except ImportError:
            pass

        try:
            from sklearn.ensemble import ExtraTreesRegressor

            self.backend = "sklearn_et"
            mdl = ExtraTreesRegressor(n_estimators=120, random_state=self.seed, n_jobs=2)
            mdl.fit(X, y)
            self.models = list(mdl.estimators_)
            return self
        except ImportError:
            pass

        self.backend = "numpy_extratrees"
        for _ in range(self.n_trees):
            idx = rng.integers(0, len(X), size=len(X))
            self.models.append(_fit_regression_tree_fast(X[idx], y[idx], max_depth=6, min_leaf=2, extra_trees=True, rng=rng))
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        preds = []
        if self.backend in ("lightgbm", "sklearn_et"):
            for mdl in self.models:
                preds.append(mdl.predict(X))
        else:
            for tr in self.models:
                preds.append(_predict_tree_batch(tr, X))
        arr = np.vstack(preds)
        return np.mean(arr, axis=0), np.maximum(np.std(arr, axis=0), 1e-3)


class HeteroscedasticGPSurrogate:
    """Surrogate 4: Exact Matern-5/2 Gaussian Process with propagated OpenMC variance."""

    name = "Heteroscedastic_GP"

    def __init__(self, seed: int = 53) -> None:
        self.seed = seed
        self.mu = np.zeros(1)
        self.sd = np.ones(1)
        self.y_mean = 0.0
        self.Xs_train = np.zeros((1, 1))
        self.alpha_vec = np.zeros(1)
        self.cho_L = None
        self.ell = 1.0
        self.sf2 = 1.0
        self.noise_floor = 1e-2

    @staticmethod
    def _matern52(d_mat: np.ndarray, ell: float, sf2: float) -> np.ndarray:
        r = np.sqrt(5.0) * d_mat / max(ell, 1e-4)
        return sf2 * (1.0 + r + (r ** 2) / 3.0) * np.exp(-r)

    def fit(self, X: np.ndarray, y: np.ndarray, var_y: np.ndarray | None = None) -> "HeteroscedasticGPSurrogate":
        self.mu, self.sd = _standardize_fit(X)
        Xs = (X - self.mu) / self.sd
        self.y_mean = float(np.mean(y))
        yc = y - self.y_mean
        obs_var = np.clip(var_y if var_y is not None else np.full_like(y, 1e-3), 1e-5, 2.0)

        # Tune hyperparameters on up to 600 stratified points for fast O(N^3) MLL optimization.
        if len(Xs) > 600:
            rng = np.random.default_rng(self.seed)
            sub = rng.choice(len(Xs), size=600, replace=False)
            Xt, yt, vt = Xs[sub], yc[sub], obs_var[sub]
        else:
            Xt, yt, vt = Xs, yc, obs_var

        d_sub = cdist(Xt, Xt, metric="euclidean")

        def _nll(log_p: np.ndarray) -> float:
            ell = float(np.exp(log_p[0]))
            sf2 = float(np.exp(log_p[1]))
            nf = float(np.exp(log_p[2]))
            K = self._matern52(d_sub, ell, sf2)
            K[np.diag_indices_from(K)] += vt + nf
            try:
                L, lower = cho_factor(K, lower=True)
                a = cho_solve((L, lower), yt)
                return float(0.5 * np.dot(yt, a) + np.sum(np.log(np.diag(L))))
            except np.linalg.LinAlgError:
                return 1e12

        res = minimize(
            _nll,
            x0=np.log([max(np.sqrt(Xs.shape[1]), 2.0), max(float(np.var(yc)), 0.1), 0.02]),
            bounds=[(-1.5, 4.5), (-4.0, 4.0), (-8.0, 0.5)],
            method="L-BFGS-B",
            options={"maxiter": 35},
        )
        self.ell = float(np.exp(res.x[0]))
        self.sf2 = float(np.exp(res.x[1]))
        self.noise_floor = float(np.exp(res.x[2]))

        d_full = cdist(Xs, Xs, metric="euclidean")
        K_full = self._matern52(d_full, self.ell, self.sf2)
        K_full[np.diag_indices_from(K_full)] += obs_var + self.noise_floor
        self.Xs_train = Xs
        self.cho_L = cho_factor(K_full, lower=True)
        self.alpha_vec = cho_solve(self.cho_L, yc)
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        Xs = (X - self.mu) / self.sd
        n = Xs.shape[0]
        mean_out = np.empty(n, dtype=np.float64)
        std_out = np.empty(n, dtype=np.float64)
        L, lower = self.cho_L
        chunk = 4000
        for i in range(0, n, chunk):
            Xc = Xs[i : i + chunk]
            d_c = cdist(self.Xs_train, Xc, metric="euclidean")
            K_s = self._matern52(d_c, self.ell, self.sf2)
            mean_out[i : i + chunk] = self.y_mean + K_s.T @ self.alpha_vec
            v = cho_solve((L, lower), K_s)
            var_c = np.maximum(self.sf2 - np.sum(K_s * v, axis=0) + self.noise_floor, 1e-6)
            std_out[i : i + chunk] = np.sqrt(var_c)
        return mean_out, std_out


def make_surrogate_pair(cls: type, seed: int) -> tuple[Any, Any]:
    return cls(seed=seed), cls(seed=seed + 101)


def predict_coupled_dose(
    n_model: Any,
    p_model: Any,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Combine log10(neutron) and log10(photon) surrogate predictions via linear-space Gaussian propagation."""
    mn, sn = n_model.predict(X)
    mp, sp = p_model.predict(X)
    dn = np.power(10.0, np.clip(mn, -8.0, 9.0))
    dp = np.power(10.0, np.clip(mp, -8.0, 9.0))
    dtot = dn + dp
    ln10 = math.log(10.0)
    var_n = (dn * ln10 * sn) ** 2
    var_p = (dp * ln10 * sp) ** 2
    std_lin = np.sqrt(var_n + var_p)
    mu_log10 = np.log10(np.maximum(dtot, DOSE_FLOOR))
    std_log10 = np.maximum(std_lin / (np.maximum(dtot, DOSE_FLOOR) * ln10), 1e-3)
    return mu_log10, std_log10, mn, mp


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def benchmark_surrogates_cv(
    df_train: pd.DataFrame,
    round_idx: int,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """5-fold CV benchmark across all 4 surrogates + Split Conformal empirical 95% coverage."""
    layers_list = [json.loads(s) for s in df_train["layers_json"]]
    X = extract_features_batch(layers_list)
    dn = np.maximum(df_train["neutron_uSv_hr"].to_numpy(dtype=float), DOSE_FLOOR)
    dp = np.maximum(df_train["photon_uSv_hr"].to_numpy(dtype=float), DOSE_FLOOR)
    dt = np.maximum(df_train["total_uSv_hr"].to_numpy(dtype=float), DOSE_FLOOR)
    yn = np.log10(dn)
    yp = np.log10(dp)
    yt = np.log10(dt)

    ln10 = math.log(10.0)
    en = np.nan_to_num(df_train["neutron_err"].to_numpy(dtype=float), nan=0.0)
    ep = np.nan_to_num(df_train["photon_err"].to_numpy(dtype=float), nan=0.0)
    var_yn = np.clip((en / (dn * ln10)) ** 2, 1e-4, 1.0)
    var_yp = np.clip((ep / (dp * ln10)) ** 2, 1e-4, 1.0)

    n = len(df_train)
    n_folds = min(5, max(2, n // 2))
    rng = np.random.default_rng(seed + round_idx)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)

    surrogate_classes = [
        PhysicsMLPDeepEnsemble,
        XGBoostSurrogate,
        LightGBMSurrogate,
        HeteroscedasticGPSurrogate,
    ]
    bench_rows = []
    best_r2 = -np.inf
    best_cls = HeteroscedasticGPSurrogate

    for cls in surrogate_classes:
        oof_mn = np.zeros(n)
        oof_mp = np.zeros(n)
        oof_mt = np.zeros(n)
        oof_st = np.zeros(n)
        cov_hits = []
        backend_used = ""

        for f_idx in range(n_folds):
            test_idx = folds[f_idx]
            rem_idx = np.concatenate([folds[j] for j in range(n_folds) if j != f_idx])
            n_cal = max(1, int(round(0.20 * len(rem_idx))))
            tr_idx = rem_idx[:-n_cal] if len(rem_idx) > n_cal + 2 else rem_idx
            cal_idx = rem_idx[-n_cal:] if len(rem_idx) > n_cal + 2 else rem_idx

            nm, pm = make_surrogate_pair(cls, seed=seed + f_idx * 13)
            nm.fit(X[tr_idx], yn[tr_idx], var_yn[tr_idx])
            pm.fit(X[tr_idx], yp[tr_idx], var_yp[tr_idx])
            backend_used = getattr(nm, "backend", cls.name)

            cal_mt, cal_st, _, _ = predict_coupled_dose(nm, pm, X[cal_idx])
            scores = np.abs(yt[cal_idx] - cal_mt) / np.maximum(cal_st, 1e-3)
            q_level = min(1.0, math.ceil(0.95 * (len(scores) + 1)) / max(len(scores), 1))
            q_hat = float(np.quantile(scores, q_level))

            te_mt, te_st, te_mn, te_mp = predict_coupled_dose(nm, pm, X[test_idx])
            oof_mn[test_idx] = te_mn
            oof_mp[test_idx] = te_mp
            oof_mt[test_idx] = te_mt
            oof_st[test_idx] = te_st
            ucb = te_mt + q_hat * te_st
            cov_hits.append(yt[test_idx] <= ucb)

        r2_n = _r2_score(yn, oof_mn)
        r2_p = _r2_score(yp, oof_mp)
        r2_tot = _r2_score(yt, oof_mt)
        pred_tot = np.power(10.0, oof_mt)
        dose_mape_pct = float(np.mean(np.abs(pred_tot - dt) / dt) * 100.0)
        log_rmse = float(np.sqrt(np.mean((yt - oof_mt) ** 2)))
        emp_cov = float(np.mean(np.concatenate(cov_hits)) * 100.0)

        bench_rows.append({
            "round_idx": round_idx,
            "model_name": cls.name,
            "backend": backend_used,
            "n_samples": n,
            "cv_r2_neutron": round(r2_n, 5),
            "cv_r2_photon": round(r2_p, 5),
            "cv_r2_total": round(r2_tot, 5),
            "log10_rmse": round(log_rmse, 5),
            "dose_mape_pct": round(dose_mape_pct, 2),
            "conformal_95_coverage_pct": round(emp_cov, 2),
        })
        if r2_tot > best_r2:
            best_r2 = r2_tot
            best_cls = cls

    # Fit final winning surrogate with 80/20 split conformal calibration
    perm_full = rng.permutation(n)
    n_cal_full = max(2, int(round(0.20 * n)))
    tr_full = perm_full[:-n_cal_full] if n > n_cal_full + 4 else perm_full
    cal_full = perm_full[-n_cal_full:] if n > n_cal_full + 4 else perm_full

    win_n, win_p = make_surrogate_pair(best_cls, seed=seed + 777)
    win_n.fit(X[tr_full], yn[tr_full], var_yn[tr_full])
    win_p.fit(X[tr_full], yp[tr_full], var_yp[tr_full])
    cal_mt, cal_st, _, _ = predict_coupled_dose(win_n, win_p, X[cal_full])
    cal_scores = np.abs(yt[cal_full] - cal_mt) / np.maximum(cal_st, 1e-3)
    q_lvl = min(1.0, math.ceil(0.95 * (len(cal_scores) + 1)) / max(len(cal_scores), 1))
    q_hat_full = float(np.quantile(cal_scores, q_lvl))

    # Refit on 100% of data for sharpest mean/std predictions while retaining split-conformal q_hat_full
    win_n.fit(X, yn, var_yn)
    win_p.fit(X, yp, var_yp)

    bench_df = pd.DataFrame(bench_rows)
    winner_row = bench_df.sort_values("cv_r2_total", ascending=False).iloc[0].to_dict()
    winner_bundle = {
        "n_model": win_n,
        "p_model": win_p,
        "q_hat_95": q_hat_full,
        "best_model_name": winner_row["model_name"],
        "best_cv_r2": float(winner_row["cv_r2_total"]),
        "best_coverage_pct": float(winner_row["conformal_95_coverage_pct"]),
    }
    return bench_df, winner_bundle


# ---------------------------------------------------------------------------
# NSGA-II Multi-Objective Search & Exact 4D Hypervolume + Diverse Infill
# ---------------------------------------------------------------------------


def fast_nondominated_sort(objs: np.ndarray) -> list[np.ndarray]:
    """Vectorized fast non-dominated sorting minimizing all columns of objs."""
    n = objs.shape[0]
    dom_matrix = np.all(objs[:, None, :] <= objs[None, :, :], axis=2) & np.any(
        objs[:, None, :] < objs[None, :, :], axis=2
    )
    dom_count = np.sum(dom_matrix, axis=0)
    fronts: list[np.ndarray] = []
    remaining = np.ones(n, dtype=bool)
    while np.any(remaining):
        front = np.where(remaining & (dom_count == 0))[0]
        if len(front) == 0:
            front = np.where(remaining)[0]
            fronts.append(front)
            break
        fronts.append(front)
        remaining[front] = False
        if np.any(remaining):
            dom_count -= np.sum(dom_matrix[front, :], axis=0)
    return fronts


def crowding_distance(objs_front: np.ndarray) -> np.ndarray:
    """Compute NSGA-II crowding distance for a single Pareto front."""
    m = objs_front.shape[0]
    if m <= 2:
        return np.full(m, np.inf)
    dist = np.zeros(m, dtype=np.float64)
    for k in range(objs_front.shape[1]):
        order = np.argsort(objs_front[:, k])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = float(objs_front[order[-1], k] - objs_front[order[0], k])
        if span <= 1e-12:
            continue
        dist[order[1:-1]] += (objs_front[order[2:], k] - objs_front[order[:-2], k]) / span
    return dist


def compute_pareto_hypervolume_4d(df_obs: pd.DataFrame) -> float:
    """Exact 4D hypervolume on normalized (log10_dose, mass, cost, thickness) observed Pareto front."""
    ok = df_obs[(df_obs["status"] == "ok") & (df_obs["total_uSv_hr"] > 0.0)]
    if ok.empty:
        return 0.0
    raw = np.column_stack([
        np.log10(np.maximum(ok["total_uSv_hr"].to_numpy(dtype=float), DOSE_FLOOR)),
        ok["areal_mass_kg_m2"].to_numpy(dtype=float),
        ok["areal_cost_usd_m2"].to_numpy(dtype=float),
        ok["total_thickness_cm"].to_numpy(dtype=float),
    ])
    # Fixed physical reference bounds covering the entire 75-175 cm design space
    lo = np.array([-4.0, 700.0, 2_500.0, 75.0])
    hi = np.array([6.0, 32_000.0, 1_800_000.0, 175.0])
    norm = np.clip((raw - lo) / (hi - lo), 0.0, 1.0)
    front_idx = fast_nondominated_sort(norm)[0]
    pts = norm[front_idx]
    pts = pts[np.all(pts < 1.0, axis=1)]
    if len(pts) == 0:
        return 0.0

    # Exact 4D HV via sweep along 4th objective + exact 2D*1D slab decomposition
    order = np.argsort(pts[:, 3])
    pts_sorted = pts[order]
    hv = 0.0
    for idx_t, p in enumerate(pts_sorted):
        next_t = 1.0 if idx_t + 1 == len(pts_sorted) else pts_sorted[idx_t + 1, 3]
        dt = next_t - p[3]
        if dt <= 1e-12:
            continue
        active_3d = pts_sorted[: idx_t + 1, :3]
        # Exact 3D hypervolume via sweep along z (col 2) + exact 2D skyline
        ord3 = np.argsort(active_3d[:, 2])
        a3 = active_3d[ord3]
        hv3 = 0.0
        for j, q in enumerate(a3):
            next_z = 1.0 if j + 1 == len(a3) else a3[j + 1, 2]
            dz = next_z - q[2]
            if dz <= 1e-12:
                continue
            xy = a3[: j + 1, :2]
            xy = xy[np.argsort(xy[:, 0])]
            area2 = 0.0
            best_y = 1.0
            for xi, yi in xy:
                if yi < best_y:
                    area2 += (1.0 - xi) * (best_y - yi)
                    best_y = yi
            hv3 += area2 * dz
        hv += hv3 * dt
    return float(hv)


def _mutate_architecture(layers: list[tuple[str, float]], rng: np.random.Generator) -> list[tuple[str, float]]:
    """Mutate thicknesses, swap a material, or add/drop a layer while staying valid."""
    mats = [m for m, _ in layers]
    thicks = np.array([t for _, t in layers], dtype=float)
    tot = float(np.sum(thicks))
    op = int(rng.integers(0, 4))

    if op == 0:
        tot = float(np.clip(tot + rng.normal(0.0, 12.0), MIN_TOTAL_CM, MAX_TOTAL_CM))
        thicks = thicks * np.exp(rng.normal(0.0, 0.25, size=len(thicks)))
    elif op == 1:
        pos = int(rng.integers(0, len(mats)))
        choices = [m for m in MATERIALS_8 if (pos == 0 or m != mats[pos - 1]) and (pos + 1 == len(mats) or m != mats[pos + 1])]
        if choices:
            mats[pos] = str(rng.choice(choices))
    elif op == 2 and len(mats) < MAX_LAYERS:
        pos = int(rng.integers(0, len(mats) + 1))
        choices = [m for m in MATERIALS_8 if (pos == 0 or m != mats[pos - 1]) and (pos == len(mats) or m != mats[pos])]
        if choices:
            mats.insert(pos, str(rng.choice(choices)))
            thicks = np.insert(thicks, pos, float(rng.uniform(4.0, 20.0)))
    elif len(mats) > MIN_LAYERS:
        pos = int(rng.integers(0, len(mats)))
        mats.pop(pos)
        thicks = np.delete(thicks, pos)

    thicks = _allocate_thicknesses(thicks, round(tot, 1))
    cand = canonicalize_layers(list(zip(mats, thicks)))
    return cand if is_valid_architecture(cand) else layers


def _crossover_architectures(
    a: list[tuple[str, float]],
    b: list[tuple[str, float]],
    rng: np.random.Generator,
) -> list[tuple[str, float]]:
    cut_a = int(rng.integers(1, len(a)))
    cut_b = int(rng.integers(0, len(b)))
    raw = a[:cut_a] + b[cut_b:]
    if len(raw) > MAX_LAYERS:
        raw = raw[:MAX_LAYERS]
    tot = round(float(np.clip(0.5 * (sum(t for _, t in a) + sum(t for _, t in b)), MIN_TOTAL_CM, MAX_TOTAL_CM)), 1)
    mats = [m for m, _ in raw]
    thicks = _allocate_thicknesses(np.array([t for _, t in raw]), tot)
    cand = canonicalize_layers(list(zip(mats, thicks)))
    return cand if is_valid_architecture(cand) else _mutate_architecture(a, rng)


def run_nsga2_search(
    winner_bundle: dict[str, Any],
    seed_layers: list[list[tuple[str, float]]],
    seen_keys: set[str],
    pop_size: int,
    n_generations: int,
    n_infill: int,
    seed: int = 123,
) -> tuple[list[list[tuple[str, float]]], pd.DataFrame]:
    """Run 4-objective NSGA-II (>200k candidates in prod) and select diverse EHVI+UCB infill."""
    rng = np.random.default_rng(seed)
    n_model = winner_bundle["n_model"]
    p_model = winner_bundle["p_model"]
    q_hat = float(winner_bundle["q_hat_95"])

    pop: list[list[tuple[str, float]]] = [l for l in seed_layers if is_valid_architecture(l)][:pop_size]
    if len(pop) < pop_size:
        pop.extend(generate_stratified_lhs(pop_size - len(pop), seed=seed + 19))
    pop = pop[:pop_size]

    all_evaluated: dict[str, tuple[list[tuple[str, float]], np.ndarray, float, float]] = {}

    def _eval_batch(arch_list: list[list[tuple[str, float]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = extract_features_batch(arch_list)
        mu_log, std_log, _, _ = predict_coupled_dose(n_model, p_model, X)
        objs = np.column_stack([mu_log, X[:, 42], X[:, 43], X[:, 41]])
        for arch, obj, mu_l, sd_l in zip(arch_list, objs, mu_log, std_log):
            rk = make_run_key(arch)
            if rk not in all_evaluated:
                all_evaluated[rk] = (arch, obj, float(mu_l), float(sd_l))
        return objs, mu_log, std_log

    pop_objs, _, _ = _eval_batch(pop)

    for _gen in range(n_generations):
        fronts = fast_nondominated_sort(pop_objs)
        ranks = np.empty(len(pop), dtype=int)
        crowd = np.zeros(len(pop), dtype=float)
        for r_i, f in enumerate(fronts):
            ranks[f] = r_i
            crowd[f] = crowding_distance(pop_objs[f])

        offspring: list[list[tuple[str, float]]] = []
        for _ in range(pop_size):
            i1, i2, j1, j2 = rng.integers(0, len(pop), size=4)
            p1 = i1 if (ranks[i1] < ranks[i2] or (ranks[i1] == ranks[i2] and crowd[i1] > crowd[i2])) else i2
            p2 = j1 if (ranks[j1] < ranks[j2] or (ranks[j1] == ranks[j2] and crowd[j1] > crowd[j2])) else j2
            child = _crossover_architectures(pop[p1], pop[p2], rng) if rng.random() < 0.7 else _mutate_architecture(pop[p1], rng)
            if rng.random() < 0.45:
                child = _mutate_architecture(child, rng)
            offspring.append(child)

        off_objs, _, _ = _eval_batch(offspring)
        combined = pop + offspring
        comb_objs = np.vstack([pop_objs, off_objs])
        comb_fronts = fast_nondominated_sort(comb_objs)

        next_idx: list[int] = []
        for f in comb_fronts:
            if len(next_idx) + len(f) <= pop_size:
                next_idx.extend(f.tolist())
            else:
                cd = crowding_distance(comb_objs[f])
                take = f[np.argsort(-cd)[: pop_size - len(next_idx)]]
                next_idx.extend(take.tolist())
                break
        pop = [combined[i] for i in next_idx]
        pop_objs = comb_objs[next_idx]

    # Select n_infill diverse unseen candidates targeting all 3 NRC limits + EHVI/UCB
    cand_rows = []
    for rk, (arch, obj, mu_l, sd_l) in all_evaluated.items():
        if rk in seen_keys or not is_valid_architecture(arch):
            continue
        ucb_log = mu_l + q_hat * sd_l
        # Approximate Expected Hypervolume / Boundary UCB score
        ehvi_proxy = float(max(0.0, 2.0 - obj[0]) + 0.5 * sd_l - 0.15 * (obj[1] / 10000.0) - 0.10 * (obj[2] / 250000.0))
        min_lim_dist = min(abs(mu_l - math.log10(lim)) for _, lim in NRC_TARGETS)
        boundary_score = float(sd_l / (0.25 + min_lim_dist))
        cand_rows.append({
            "run_key": rk,
            "layers": arch,
            "mu_log10": mu_l,
            "std_log10": sd_l,
            "ucb_95_uSv_hr": float(10.0 ** ucb_log),
            "pred_uSv_hr": float(10.0 ** mu_l),
            "mass": float(obj[1]),
            "cost": float(obj[2]),
            "thick": float(obj[3]),
            "ehvi_score": ehvi_proxy,
            "boundary_score": boundary_score,
        })

    cand_df = pd.DataFrame(cand_rows)
    if cand_df.empty:
        raise RuntimeError("NSGA-II produced zero unseen valid candidates")

    selected: list[list[tuple[str, float]]] = []
    chosen_keys: set[str] = set()
    chosen_feats: list[np.ndarray] = []

    def _pick_from_bucket(sub: pd.DataFrame, quota: int, score_col: str) -> None:
        if sub.empty or quota <= 0:
            return
        ranked = sub.sort_values(score_col, ascending=False)
        for _, r in ranked.iterrows():
            if len(selected) >= n_infill or quota <= 0:
                break
            rk = r["run_key"]
            if rk in chosen_keys:
                continue
            fv = np.array([r["mu_log10"], r["mass"] / 5000.0, r["cost"] / 100000.0, r["thick"] / 50.0])
            if chosen_feats and min(float(np.linalg.norm(fv - cf)) for cf in chosen_feats) < 0.06:
                continue
            chosen_keys.add(rk)
            chosen_feats.append(fv)
            selected.append(r["layers"])
            quota -= 1

    q_each = max(1, n_infill // 4)
    _pick_from_bucket(cand_df, q_each, "ehvi_score")
    for _, lim in NRC_TARGETS:
        log_lim = math.log10(lim)
        near = cand_df[(cand_df["mu_log10"] >= log_lim - 0.8) & (cand_df["mu_log10"] <= log_lim + 0.6)]
        _pick_from_bucket(near if not near.empty else cand_df, q_each, "boundary_score")

    # Fill any remainder without distance threshold
    for _, r in cand_df.sort_values("ehvi_score", ascending=False).iterrows():
        if len(selected) >= n_infill:
            break
        if r["run_key"] not in chosen_keys:
            chosen_keys.add(r["run_key"])
            selected.append(r["layers"])

    summary_df = cand_df.sort_values("ehvi_score", ascending=False).head(500).drop(columns=["layers"])
    return selected[:n_infill], summary_df


# ---------------------------------------------------------------------------
# Stage 3 (12 Optima 1e7 Validation + 60 Stress Tests) & Stage 5 (SHAP + 500 m2)
# ---------------------------------------------------------------------------


def select_12_pareto_optima(df_obs: pd.DataFrame, winner_bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Select 12 distinct AI optima (4 per NRC limit: min_mass, min_cost, min_thickness, conformal_95_robust)."""
    ok = df_obs[(df_obs["status"] == "ok") & (df_obs["stage"] != "gate0_anchor")].copy()
    layers_list = [json.loads(s) for s in ok["layers_json"]]
    X = extract_features_batch(layers_list)
    mu_l, sd_l, _, _ = predict_coupled_dose(winner_bundle["n_model"], winner_bundle["p_model"], X)
    ok["conformal_95_ucb_uSv_hr"] = np.power(10.0, mu_l + winner_bundle["q_hat_95"] * sd_l)

    selected: list[dict[str, Any]] = []
    used_base_keys: set[str] = set()

    for lim_name, lim_val in NRC_TARGETS:
        specs = [
            ("min_mass", "total_uSv_hr", "areal_mass_kg_m2"),
            ("min_cost", "total_uSv_hr", "areal_cost_usd_m2"),
            ("min_thickness", "total_uSv_hr", "total_thickness_cm"),
            ("conformal_95_robust", "conformal_95_ucb_uSv_hr", "areal_cost_usd_m2"),
        ]
        for role, dose_col, sort_col in specs:
            elig = ok[(ok[dose_col] <= lim_val) & (~ok["run_key"].isin(used_base_keys))].sort_values(sort_col)
            if elig.empty:
                elig = ok[~ok["run_key"].isin(used_base_keys)].sort_values(dose_col)
            if elig.empty:
                elig = ok.sort_values(dose_col)
            row = elig.iloc[0]
            used_base_keys.add(str(row["run_key"]))
            selected.append({
                "nrc_target": lim_name,
                "nrc_limit_uSv_hr": lim_val,
                "selection_role": role,
                "base_run_key": str(row["run_key"]),
                "layers": json.loads(str(row["layers_json"])),
                "conformal_95_ucb_uSv_hr": float(row["conformal_95_ucb_uSv_hr"]),
            })
    return selected


def build_stress_matrix_tasks(
    occ_layers: list[tuple[str, float]],
    pub_layers: list[tuple[str, float]],
    gen_p: int,
    gen_b: int,
    prod_p: int,
    prod_b: int,
    threads: int,
    max_run_seconds: int,
    smoke: bool,
) -> list[dict[str, Any]]:
    """Build 60-run stress matrix (or 4 representative runs in --smoke)."""
    specs = []
    targets = [("occ_top", occ_layers), ("pub_top", pub_layers)]
    for t_name, base_layers in targets:
        # 3 independent RNG seeds
        for s_idx, seed in enumerate([9001, 9002, 9003], start=1):
            specs.append((f"{t_name}_seed{s_idx}", t_name, f"seed_{seed}", base_layers, "dt_normal", seed, 1.0))
        # 3 alternate sources
        for src in ["dt_iso_2pi", "dd_normal", "watt_u235_normal"]:
            specs.append((f"{t_name}_src_{src}", t_name, f"source_{src}", base_layers, src, 9100, 1.0))
        # 4 global thickness & density perturbations (+/-2%)
        specs.append((f"{t_name}_thick_m2", t_name, "thick_-2pct", [(m, round(t * 0.98, 2)) for m, t in base_layers], "dt_normal", 9201, 1.0))
        specs.append((f"{t_name}_thick_p2", t_name, "thick_+2pct", [(m, round(t * 1.02, 2)) for m, t in base_layers], "dt_normal", 9202, 1.0))
        specs.append((f"{t_name}_dens_m2", t_name, "density_-2pct", base_layers, "dt_normal", 9203, 0.98))
        specs.append((f"{t_name}_dens_p2", t_name, "density_+2pct", base_layers, "dt_normal", 9204, 1.02))
        # 20 single-layer & combined +/-2% manufacturing tolerance perturbations
        for k in range(20):
            li = k % len(base_layers)
            sign = -1 if (k // len(base_layers)) % 2 == 0 else 1
            d_scale = 0.98 if (k % 4 == 0) else (1.02 if k % 4 == 2 else 1.0)
            pert = [(m, round(t * (1.0 + sign * 0.02), 2) if idx == li else t) for idx, (m, t) in enumerate(base_layers)]
            specs.append((f"{t_name}_mfg_{k+1:02d}", t_name, f"mfg_L{li}_s{sign:+d}_d{d_scale:.2f}", pert, "dt_normal", 9300 + k, d_scale))

    if smoke:
        specs = [specs[0], specs[3], specs[6], specs[30]]

    tasks = []
    for rk_suffix, target_name, pert_label, layers, src, seed, d_scale in specs:
        rk = f"stress_{rk_suffix}"
        tasks.append({
            "run_key": rk,
            "run_dir_prefix": f"exp09_{rk}",
            "stage": f"stress_{target_name}",
            "round_idx": 99,
            "layers": layers,
            "source_key": src,
            "seed": seed,
            "density_scale": d_scale,
            "pert_label": pert_label,
            "gen_particles": gen_p,
            "gen_batches": gen_b,
            "prod_particles": prod_p,
            "prod_batches": prod_b,
            "threads": threads,
            "max_run_seconds": max_run_seconds,
            "smoke": smoke,
        })
    return tasks


def compute_shap_importance(df_train: pd.DataFrame, winner_bundle: dict[str, Any], seed: int = 77) -> pd.DataFrame:
    """Compute SHAP mean(|phi|) importance for neutron and photon dose on the winning surrogate."""
    layers_list = [json.loads(s) for s in df_train["layers_json"]]
    X = extract_features_batch(layers_list)
    rng = np.random.default_rng(seed)
    bg_n = min(64, len(X))
    ev_n = min(40, len(X))
    X_bg = X[rng.choice(len(X), size=bg_n, replace=False)]
    X_ev = X[rng.choice(len(X), size=ev_n, replace=False)]

    def _model_shap(mdl: Any) -> np.ndarray:
        try:
            import shap

            expl = shap.Explainer(lambda z: mdl.predict(z)[0], X_bg)
            sv = expl(X_ev).values
            return np.mean(np.abs(sv), axis=0)
        except Exception:
            # Exact Monte Carlo Permutation Shapley values over M=48 permutations
            d = X.shape[1]
            shap_vals = np.zeros((ev_n, d), dtype=np.float64)
            m_perms = 48
            for _ in range(m_perms):
                perm = rng.permutation(d)
                bg_pick = X_bg[rng.integers(0, bg_n, size=ev_n)]
                cur = bg_pick.copy()
                prev_pred = mdl.predict(cur)[0]
                for f in perm:
                    cur[:, f] = X_ev[:, f]
                    new_pred = mdl.predict(cur)[0]
                    shap_vals[:, f] += new_pred - prev_pred
                    prev_pred = new_pred
            return np.mean(np.abs(shap_vals / m_perms), axis=0)

    n_imp = _model_shap(winner_bundle["n_model"])
    p_imp = _model_shap(winner_bundle["p_model"])
    df_shap = pd.DataFrame({
        "feature": FEATURE_NAMES,
        "shap_neutron_mean_abs": n_imp,
        "shap_photon_mean_abs": p_imp,
        "shap_combined_mean_abs": 0.5 * (n_imp + p_imp),
    }).sort_values("shap_combined_mean_abs", ascending=False).reset_index(drop=True)
    return df_shap


def compute_500m2_reactor_economics(val_df: pd.DataFrame) -> pd.DataFrame:
    """Compare 500 m^2 reactor bioshield mass [metric tons] and cost [$M USD] vs Exp 07."""
    # Exp 07 verified interpolations from README.md (and lower bound for SS316L at Public limits)
    exp07_ref = [
        ("NRC_Occupational", "Exp 07 SS316L->BPE->Pb 5", 104.15, 5929.0, 26065.7),
        ("NRC_Occupational", "Exp 07 Tungsten->BPE", 82.62, 11397.3, 615312.7),
        ("NRC_Public_2000", "Exp 07 Tungsten->BPE", 111.86, 15430.8, 833070.6),
        ("NRC_Public_8760", "Exp 07 Tungsten->BPE", 123.29, 17007.9, 918215.3),
    ]
    rows = []
    for lim_name, lim_val in NRC_TARGETS:
        for t_lim, fam, thick, mass_m2, cost_m2 in exp07_ref:
            if t_lim == lim_name:
                rows.append({
                    "nrc_target": lim_name,
                    "nrc_limit_uSv_hr": lim_val,
                    "design": fam,
                    "thickness_cm": thick,
                    "mass_tons_500m2": mass_m2 * 500.0 / 1000.0,
                    "cost_musd_500m2": cost_m2 * 500.0 / 1e6,
                })
        sub = val_df[val_df["nrc_target"] == lim_name]
        if not sub.empty:
            passing = sub[sub["total_uSv_hr"] <= lim_val]
            pick_pool = passing if not passing.empty else sub
            for role, label in [("min_cost", "AI Min-Cost"), ("min_mass", "AI Min-Mass")]:
                r_sub = pick_pool[pick_pool["selection_role"] == role]
                r = r_sub.iloc[0] if not r_sub.empty else pick_pool.sort_values("areal_cost_usd_m2").iloc[0]
                rows.append({
                    "nrc_target": lim_name,
                    "nrc_limit_uSv_hr": lim_val,
                    "design": f"{label} ({r['config_label'][:26]})",
                    "thickness_cm": float(r["total_thickness_cm"]),
                    "mass_tons_500m2": float(r["areal_mass_kg_m2"]) * 500.0 / 1000.0,
                    "cost_musd_500m2": float(r["areal_cost_usd_m2"]) * 500.0 / 1e6,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Publication Figures (220 DPI)
# ---------------------------------------------------------------------------


def plot_discovery_dashboard(
    df_obs: pd.DataFrame,
    bench_df: pd.DataFrame,
    al_df: pd.DataFrame,
    shap_df: pd.DataFrame,
    out_file: Path,
) -> None:
    """Create 220-DPI 2x2 AI Shield Discovery dashboard figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    ok = df_obs[(df_obs["status"] == "ok") & (df_obs["stage"] != "gate0_anchor") & (df_obs["total_uSv_hr"] > 0.0)]
    if not ok.empty:
        sc = ax1.scatter(
            ok["areal_cost_usd_m2"] / 1e3,
            ok["total_uSv_hr"],
            c=ok["areal_mass_kg_m2"] / 1e3,
            cmap="viridis",
            s=28,
            alpha=0.82,
            edgecolors="#1e293b",
            linewidths=0.35,
        )
        cbar = plt.colorbar(sc, ax=ax1)
        cbar.set_label("Areal Mass [t/m²]", fontsize=9.5)
    for lim_name, lim_val, col in [
        ("NRC Occ. (25 µSv/hr)", NRC_OCC_LIMIT_USV_HR, "#dc2626"),
        ("NRC Pub. (0.50 µSv/hr)", NRC_PUB_2000_LIMIT_USV_HR, "#0284c7"),
        ("NRC Cont. (0.114 µSv/hr)", NRC_PUB_8760_LIMIT_USV_HR, "#7c3aed"),
    ]:
        ax1.axhline(lim_val, color=col, linestyle="--", linewidth=1.3, label=lim_name)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Material Cost [k USD/m²]", fontsize=10.5)
    ax1.set_ylabel("Total Effective Dose Rate [µSv/hr]", fontsize=10.5)
    ax1.set_title("A. 5-Layer Free-Form Design Space vs. NRC Limits", fontsize=11)
    ax1.grid(True, which="both", linestyle="--", alpha=0.30)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel B: Surrogate 5-fold CV R^2 & Conformal Coverage
    if not bench_df.empty:
        latest_r = int(bench_df["round_idx"].max())
        sub_b = bench_df[bench_df["round_idx"] == latest_r].reset_index(drop=True)
        xb = np.arange(len(sub_b))
        w = 0.26
        ax2.bar(xb - w, np.clip(sub_b["cv_r2_total"], 0.0, 1.05), width=w, label="Combined CV R²", color="#2563eb", edgecolor="#1e293b")
        ax2.bar(xb, np.clip(sub_b["cv_r2_neutron"], 0.0, 1.05), width=w, label="Neutron CV R²", color="#0d9488", edgecolor="#1e293b")
        ax2.bar(xb + w, sub_b["conformal_95_coverage_pct"] / 100.0, width=w, label="95% Conformal Cov.", color="#f59e0b", edgecolor="#1e293b")
        ax2.axhline(0.95, color="#b91c1c", linestyle="--", linewidth=1.2, label="Target 95% Coverage")
        for xi, r2v in zip(xb - w, sub_b["cv_r2_total"]):
            if r2v < 0.0:
                ax2.text(xi, 0.03, f"{r2v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#1d4ed8", fontweight="bold")
        ax2.set_xticks(xb)
        ax2.set_xticklabels([m.replace("_", "\n") for m in sub_b["model_name"]], fontsize=8.5)
    ax2.set_ylim(0.0, 1.12)
    ax2.set_ylabel("Score / Coverage Fraction", fontsize=10.5)
    ax2.set_title("B. 5-Fold CV Surrogate Benchmark & Split Conformal", fontsize=11)
    ax2.grid(axis="y", linestyle="--", alpha=0.30)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    # Panel C: Active Learning Hypervolume Trajectory
    if not al_df.empty:
        ax3.plot(al_df["round_idx"], al_df["pareto_hypervolume_4d"], marker="o", linewidth=2.2, color="#16a34a", label="4D Pareto Hypervolume")
        ax3_r = ax3.twinx()
        ax3_r.plot(al_df["round_idx"], al_df["best_cv_r2"], marker="s", linestyle="--", linewidth=1.8, color="#2563eb", label="Best Surrogate CV R²")
        ax3_r.set_ylabel("Best 5-Fold CV R²", fontsize=10.5, color="#1d4ed8")
        ax3_r.set_ylim(0.0, 1.05)
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3_r.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2, frameon=True)
    ax3.set_xlabel("Active-Learning Round", fontsize=10.5)
    ax3.set_ylabel("Normalized 4D Hypervolume", fontsize=10.5, color="#15803d")
    ax3.set_title("C. NSGA-II Active Learning Convergence", fontsize=11)
    ax3.grid(True, linestyle="--", alpha=0.30)

    # Panel D: Top 10 SHAP Physics Features
    if not shap_df.empty:
        top10 = shap_df.head(10).iloc[::-1]
        yh = np.arange(len(top10))
        ax4.barh(yh - 0.18, top10["shap_neutron_mean_abs"], height=0.35, color="#2563eb", label="Neutron log10(Dose)")
        ax4.barh(yh + 0.18, top10["shap_photon_mean_abs"], height=0.35, color="#f59e0b", label="Photon log10(Dose)")
        ax4.set_yticks(yh)
        ax4.set_yticklabels(top10["feature"], fontsize=8.2)
        ax4.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax4.set_xlabel("Mean |SHAP Value| [log10(µSv/hr)]", fontsize=10.5)
    ax4.set_title("D. Top-10 Physics & Layer SHAP Attributions", fontsize=11)
    ax4.grid(axis="x", linestyle="--", alpha=0.30)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    plt.close(fig)


def plot_500m2_comparison(econ_df: pd.DataFrame, out_file: Path) -> None:
    """Create 220-DPI 1x2 figure comparing 500 m^2 reactor bioshield mass and cost."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6))
    if econ_df.empty:
        plt.savefig(out_file, dpi=220)
        plt.close(fig)
        return

    labels = [
        f"{r['nrc_target'].replace('NRC_', '').replace('Public_', 'Pub ')}\n{r['design'].split('(')[0].strip()[:18]}"
        for _, r in econ_df.iterrows()
    ]
    x = np.arange(len(econ_df))
    colors = ["#94a3b8" if "Exp 07" in d else "#16a34a" for d in econ_df["design"]]

    b1 = ax1.bar(x, econ_df["mass_tons_500m2"], color=colors, edgecolor="#1e293b", width=0.58)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2, rotation=28, ha="right")
    ax1.set_ylabel("500 m² Bioshield Mass [metric tons]", fontsize=10.5)
    ax1.set_title("A. 500 m² Tokamak Bioshield Total Mass Across NRC Limits", fontsize=10.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.30)
    for bar, val in zip(b1, econ_df["mass_tons_500m2"]):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val * 1.02, f"{val:,.0f} t", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_ylim(0.0, max(float(econ_df["mass_tons_500m2"].max()), 1.0) * 1.18)

    b2 = ax2.bar(x, econ_df["cost_musd_500m2"], color=colors, edgecolor="#1e293b", width=0.58)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.2, rotation=28, ha="right")
    ax2.set_ylabel("500 m² Shield Material Cost [$M USD]", fontsize=10.5)
    ax2.set_title("B. 500 m² Tokamak Shield Cost: Exp 07 vs. AI-Discovered Optima", fontsize=10.8)
    ax2.grid(True, which="both", linestyle="--", alpha=0.30)
    for bar, val in zip(b2, econ_df["cost_musd_500m2"]):
        ax2.text(bar.get_x() + bar.get_width() / 2.0, val * 1.12, f"${val:,.1f}M", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_ylim(max(float(econ_df["cost_musd_500m2"].min()) * 0.5, 0.1), float(econ_df["cost_musd_500m2"].max()) * 2.5)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def parse_common_args(description: str, default_max_run_s: int) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test & watchdog self-test")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from existing CSVs")
    parser.add_argument("--workers", type=int, default=2, help="Parallel worker processes")
    parser.add_argument("--threads-per-worker", type=int, default=4, help="OMP threads per OpenMC process")
    parser.add_argument("--gcs-bucket", type=str, default="", help="Optional gs:// bucket for round/run sync")
    parser.add_argument("--max-budget-usd", type=float, default=85.0, help="Hard USD budget cap")
    parser.add_argument("--hourly-rate-usd", type=float, default=0.44, help="VM hourly rate USD/hr")
    parser.add_argument("--check-every", type=int, default=25, help="Watchdog rolling check cadence")
    parser.add_argument("--max-run-seconds", type=int, default=default_max_run_s, help="Per-run subprocess timeout")
    return parser.parse_args()


def main() -> None:
    args = parse_common_args("Experiment 09 AI-Guided 5-Layer Shield Discovery", default_max_run_s=1800)
    out_data = Path("runs/smoke_out") if args.smoke else Path("data")
    out_fig = Path("runs/smoke_out") if args.smoke else Path("figures")
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    dataset_csv = out_data / "exp09_ai_dataset.csv"
    bench_csv = out_data / "exp09_model_benchmark.csv"
    al_csv = out_data / "exp09_active_learning_rounds.csv"
    val_csv = out_data / "exp09_optima_validation_10M.csv"
    stress_csv = out_data / "exp09_stress_tests.csv"
    shap_csv = out_data / "exp09_shap_importance.csv"
    fig_dash = out_fig / "exp09_ai_discovery_dashboard.png"
    fig_econ = out_fig / "exp09_500m2_reactor_comparison.png"

    if args.plot_only:
        df_obs = pd.read_csv(dataset_csv)
        bench_df = pd.read_csv(bench_csv)
        al_df = pd.read_csv(al_csv)
        shap_df = pd.read_csv(shap_csv)
        val_df = pd.read_csv(val_csv)
        plot_discovery_dashboard(df_obs, bench_df, al_df, shap_df, fig_dash)
        plot_500m2_comparison(compute_500m2_reactor_economics(val_df), fig_econ)
        print(f"Plots regenerated: {fig_dash}, {fig_econ}", flush=True)
        return

    if args.smoke:
        run_watchdog_unit_checks()

    n_lhs = 6 if args.smoke else 500
    n_rounds = 1 if args.smoke else 10
    n_infill = 4 if args.smoke else 150
    nsga_pop = 400 if args.smoke else 2500
    nsga_gen = 10 if args.smoke else 84

    gen_p, gen_b = (1_000, 2) if args.smoke else (25_000, 14)
    prod_p, prod_b = (2_000, 2) if args.smoke else (100_000, 20)
    val_p, val_b = (2_000, 2) if args.smoke else (100_000, 100)

    total_planned = 2 + n_lhs + n_rounds * n_infill + 12 + (4 if args.smoke else 60)
    watchdog = HealthWatchdog(
        out_data=out_data,
        out_fig=out_fig,
        gcs_bucket=args.gcs_bucket,
        max_budget_usd=args.max_budget_usd,
        hourly_rate_usd=args.hourly_rate_usd,
        check_every=args.check_every,
        smoke=args.smoke,
        total_planned_runs=total_planned,
    )

    df_obs = pd.read_csv(dataset_csv) if dataset_csv.is_file() else pd.DataFrame(columns=DATASET_COLUMNS)

    # --- Gate 0: Calibration Anchors ---
    anchor_tasks = [
        {
            "run_key": a["run_key"],
            "run_dir_prefix": f"exp09_{'smoke_' if args.smoke else ''}{a['run_key']}",
            "stage": "gate0_anchor",
            "round_idx": -1,
            "layers": a["layers"],
            "source_key": "dt_normal",
            "seed": 50 + idx,
            "density_scale": 1.0,
            "gen_particles": gen_p,
            "gen_batches": gen_b,
            "prod_particles": prod_p,
            "prod_batches": prod_b,
            "threads": args.threads_per_worker,
            "max_run_seconds": args.max_run_seconds,
            "smoke": args.smoke,
        }
        for idx, a in enumerate(GATE0_ANCHORS)
    ]
    df_obs = execute_parallel_tasks(anchor_tasks, dataset_csv, DATASET_COLUMNS, df_obs, args.workers, watchdog=None)
    anchor_rows = df_obs[df_obs["stage"] == "gate0_anchor"].to_dict("records")
    watchdog.check_gate0_anchors(anchor_rows)

    # --- Stage 1 (Round 0): Stratified LHS ---
    lhs_archs = generate_stratified_lhs(n_lhs, seed=2026)
    lhs_tasks = [
        {
            "run_key": make_run_key(layers),
            "run_dir_prefix": f"exp09_{'smoke_' if args.smoke else ''}r0_{i:04d}",
            "stage": "round0_lhs",
            "round_idx": 0,
            "layers": layers,
            "source_key": "dt_normal",
            "seed": 1000 + i,
            "density_scale": 1.0,
            "gen_particles": gen_p,
            "gen_batches": gen_b,
            "prod_particles": prod_p,
            "prod_batches": prod_b,
            "threads": args.threads_per_worker,
            "max_run_seconds": args.max_run_seconds,
            "smoke": args.smoke,
        }
        for i, layers in enumerate(lhs_archs)
    ]
    df_obs = execute_parallel_tasks(
        lhs_tasks, dataset_csv, DATASET_COLUMNS, df_obs, args.workers, watchdog=watchdog, pilot_gate_at_20=True
    )

    # --- Stage 2 (Rounds 1..10): 4-Surrogate CV, Conformal, NSGA-II Active Learning ---
    bench_all = pd.read_csv(bench_csv).to_dict("records") if bench_csv.is_file() else []
    al_all = pd.read_csv(al_csv).to_dict("records") if al_csv.is_file() else []
    prev_hv: float | None = float(al_all[-1]["pareto_hypervolume_4d"]) if al_all else None
    winner_bundle: dict[str, Any] = {}

    for r_idx in range(1, n_rounds + 1):
        round_stage = f"round{r_idx}_al"
        existing_round_rows = df_obs[df_obs["stage"] == round_stage]
        recorded_al = [a for a in al_all if int(a["round_idx"]) == r_idx]
        if len(existing_round_rows) >= n_infill and recorded_al:
            prev_hv = float(recorded_al[-1]["pareto_hypervolume_4d"])
            continue

        df_train = df_obs[(df_obs["status"] == "ok") & (df_obs["stage"] != "gate0_anchor") & (df_obs["total_uSv_hr"] > 0.0)].copy()
        bench_df, winner_bundle = benchmark_surrogates_cv(df_train, round_idx=r_idx, seed=42)
        bench_all = [b for b in bench_all if int(b["round_idx"]) != r_idx] + bench_df.to_dict("records")
        pd.DataFrame(bench_all).to_csv(bench_csv, index=False)

        hv = compute_pareto_hypervolume_4d(df_train)
        seen_keys = set(df_obs["run_key"].astype(str))
        seed_layers = [json.loads(s) for s in df_train["layers_json"]]

        infill_layers, _ = run_nsga2_search(
            winner_bundle=winner_bundle,
            seed_layers=seed_layers,
            seen_keys=seen_keys,
            pop_size=nsga_pop,
            n_generations=nsga_gen,
            n_infill=n_infill,
            seed=3000 + r_idx,
        )
        should_stop = watchdog.check_gate3_round(
            round_idx=r_idx,
            best_cv_r2=winner_bundle["best_cv_r2"],
            proposed_layers=infill_layers,
            seen_keys=seen_keys,
            hv=hv,
            prev_hv=prev_hv,
        )

        al_row = {
            "round_idx": r_idx,
            "n_observed": len(df_train),
            "best_model": winner_bundle["best_model_name"],
            "best_cv_r2": round(winner_bundle["best_cv_r2"], 5),
            "conformal_95_coverage_pct": round(winner_bundle["best_coverage_pct"], 2),
            "pareto_hypervolume_4d": round(hv, 6),
            "hv_growth_pct": round(100.0 * (hv - prev_hv) / prev_hv, 4) if (prev_hv and prev_hv > 0.0) else np.nan,
            "early_stopped": bool(should_stop),
        }
        al_all = [a for a in al_all if int(a["round_idx"]) != r_idx] + [al_row]
        pd.DataFrame(al_all).to_csv(al_csv, index=False)
        prev_hv = hv
        sync_to_gcs(args.gcs_bucket, out_data, out_fig)

        if should_stop:
            break

        infill_tasks = [
            {
                "run_key": make_run_key(layers),
                "run_dir_prefix": f"exp09_{'smoke_' if args.smoke else ''}r{r_idx}_{i:03d}",
                "stage": f"round{r_idx}_al",
                "round_idx": r_idx,
                "layers": layers,
                "source_key": "dt_normal",
                "seed": 5000 + r_idx * 1000 + i,
                "density_scale": 1.0,
                "gen_particles": gen_p,
                "gen_batches": gen_b,
                "prod_particles": prod_p,
                "prod_batches": prod_b,
                "threads": args.threads_per_worker,
                "max_run_seconds": args.max_run_seconds,
                "smoke": args.smoke,
            }
            for i, layers in enumerate(infill_layers)
        ]
        df_obs = execute_parallel_tasks(infill_tasks, dataset_csv, DATASET_COLUMNS, df_obs, args.workers, watchdog=watchdog)

    # Final surrogate fit on full observed dataset
    df_train_final = df_obs[(df_obs["status"] == "ok") & (df_obs["stage"] != "gate0_anchor") & (df_obs["total_uSv_hr"] > 0.0)].copy()
    bench_final_df, winner_bundle = benchmark_surrogates_cv(df_train_final, round_idx=n_rounds + 1, seed=99)
    bench_all = [b for b in bench_all if int(b["round_idx"]) != (n_rounds + 1)] + bench_final_df.to_dict("records")
    pd.DataFrame(bench_all).to_csv(bench_csv, index=False)

    # --- Stage 3A: 12 Optima Validation at 1e7 Histories ---
    opt_specs = select_12_pareto_optima(df_train_final, winner_bundle)
    val_tasks = []
    val_meta: dict[str, dict[str, Any]] = {}
    for idx, sp in enumerate(opt_specs, start=1):
        rk = f"val10m_{idx:02d}_{sp['nrc_target']}_{sp['selection_role']}"
        val_meta[rk] = sp
        val_tasks.append({
            "run_key": rk,
            "run_dir_prefix": f"exp09_{'smoke_' if args.smoke else ''}{rk}",
            "stage": "val_10M",
            "round_idx": 50,
            "layers": sp["layers"],
            "source_key": "dt_normal",
            "seed": 8000 + idx,
            "density_scale": 1.0,
            "gen_particles": gen_p,
            "gen_batches": gen_b,
            "prod_particles": val_p,
            "prod_batches": val_b,
            "threads": args.threads_per_worker,
            "max_run_seconds": max(args.max_run_seconds, 3600),
            "smoke": args.smoke,
        })
    val_cols = ["nrc_target", "nrc_limit_uSv_hr", "selection_role", "base_run_key", "conformal_95_ucb_uSv_hr"] + DATASET_COLUMNS
    existing_val = pd.read_csv(val_csv) if val_csv.is_file() else pd.DataFrame(columns=val_cols)
    val_df = execute_parallel_tasks(val_tasks, val_csv, val_cols, existing_val, args.workers, watchdog=watchdog)
    for col in ["nrc_target", "nrc_limit_uSv_hr", "selection_role", "base_run_key", "conformal_95_ucb_uSv_hr"]:
        val_df[col] = val_df["run_key"].map(lambda k, c=col: val_meta[str(k)][c] if str(k) in val_meta else np.nan)
    val_df.to_csv(val_csv, index=False)

    # --- Stage 3B: 60-Run Perturbation & Multi-Source Stress Matrix ---
    occ_sub = val_df[val_df["nrc_target"] == "NRC_Occupational"]
    pub_sub = val_df[val_df["nrc_target"] == "NRC_Public_2000"]
    occ_layers = json.loads(str(occ_sub.iloc[0]["layers_json"])) if not occ_sub.empty else opt_specs[0]["layers"]
    pub_layers = json.loads(str(pub_sub.iloc[0]["layers_json"])) if not pub_sub.empty else opt_specs[4]["layers"]

    stress_tasks = build_stress_matrix_tasks(
        occ_layers, pub_layers, gen_p, gen_b, prod_p, prod_b, args.threads_per_worker, args.max_run_seconds, args.smoke
    )
    stress_cols = ["pert_label"] + DATASET_COLUMNS
    existing_stress = pd.read_csv(stress_csv) if stress_csv.is_file() else pd.DataFrame(columns=stress_cols)
    stress_meta = {t["run_key"]: t["pert_label"] for t in stress_tasks}
    stress_df = execute_parallel_tasks(stress_tasks, stress_csv, stress_cols, existing_stress, args.workers, watchdog=watchdog)
    stress_df["pert_label"] = stress_df["run_key"].map(lambda k: stress_meta.get(str(k), ""))
    stress_df.to_csv(stress_csv, index=False)

    # --- Stage 5: SHAP Explainability & 500 m^2 Economics + Plots ---
    shap_df = compute_shap_importance(df_train_final, winner_bundle)
    shap_df.to_csv(shap_csv, index=False)

    econ_df = compute_500m2_reactor_economics(val_df)
    plot_discovery_dashboard(df_obs, pd.DataFrame(bench_all), pd.DataFrame(al_all), shap_df, fig_dash)
    plot_500m2_comparison(econ_df, fig_econ)
    sync_to_gcs(args.gcs_bucket, out_data, out_fig)

    print(
        f"Exp 09 Part 1 complete. Winner={winner_bundle['best_model_name']} "
        f"(CV R^2={winner_bundle['best_cv_r2']:.4f}, 95% Cov={winner_bundle['best_coverage_pct']:.1f}%). "
        f"Saved CSVs + {fig_dash}, {fig_econ}.",
        flush=True,
    )


if __name__ == "__main__":
    main()

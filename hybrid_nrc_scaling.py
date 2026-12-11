"""
Experiment 07: Hybrid SS316L -> BPE -> Lead 5 Shield Scaling vs. U.S. NRC Limits.
Compares Lead -> BPE (70/30), Tungsten -> BPE (70/30), and SS316L -> BPE -> Lead 5
across 80, 100, 120, and 140 cm using Multi-Group MAGIC weight windows.
"""

import argparse
from pathlib import Path
import time
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import openmc
import pandas as pd

from converged_magic_ww import build_model, make_magic_generators
from deep_penetration_ww import extract_dose_metrics
from material_tradeoff import MATERIAL_COST_USD_KG, build_all_materials

NRC_OCC_LIMIT_USV_HR = 25.0       # 50 mSv/yr at 2,000 hr/yr
NRC_PUB_2000_LIMIT_USV_HR = 0.50  # 1 mSv/yr at 2,000 hr/yr
NRC_PUB_8760_LIMIT_USV_HR = 0.114 # 1 mSv/yr continuous 8,760 hr/yr

THICKNESSES_CM = [80.0, 100.0, 120.0, 140.0]
FAMILIES = [
    "Lead -> BPE",
    "Tungsten -> BPE",
    "SS316L -> BPE -> Lead 5",
]
LIMITS = [
    ("NRC Occupational (2,000 hr/yr)", NRC_OCC_LIMIT_USV_HR),
    ("NRC Public (2,000 hr/yr)", NRC_PUB_2000_LIMIT_USV_HR),
    ("NRC Public Continuous (8,760 hr/yr)", NRC_PUB_8760_LIMIT_USV_HR),
]

CSV_COLUMNS = [
    "run",
    "family",
    "config_label",
    "total_thickness_cm",
    "front_mat",
    "front_cm",
    "mid_bpe_cm",
    "rear_lead_cm",
    "areal_mass_kg_m2",
    "areal_cost_usd_m2",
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
    "passes_occ_25",
    "passes_pub_0p50",
    "passes_pub_0p114",
]


def make_family_layers(family: str, total_cm: float) -> list[tuple[str, float]]:
    """Build exact layer thickness list for a shield family at a given total thickness."""
    if family == "Lead -> BPE":
        layers = [("lead", round(0.70 * total_cm, 6)), ("bpe", round(0.30 * total_cm, 6))]
    elif family == "Tungsten -> BPE":
        layers = [("tungsten", round(0.70 * total_cm, 6)), ("bpe", round(0.30 * total_cm, 6))]
    elif family == "SS316L -> BPE -> Lead 5":
        t_rear = 5.0
        t_bpe = round(0.35 * total_cm, 6)
        t_ss = round(total_cm - t_bpe - t_rear, 6)
        layers = [("ss316l", t_ss), ("bpe", t_bpe), ("lead", t_rear)]
    else:
        raise ValueError(f"Unknown shield family: {family}")

    if any(t <= 0.0 for _, t in layers):
        raise ValueError(f"Non-positive layer thickness in {family} at {total_cm} cm: {layers}")
    if abs(sum(t for _, t in layers) - total_cm) >= 1e-6:
        raise ValueError(f"Layer sum mismatch for {family} at {total_cm} cm: {layers}")
    return layers


def format_config_label(layers: list[tuple[str, float]]) -> str:
    """Format human-readable shield layer string."""
    names = {"lead": "Lead", "tungsten": "Tungsten", "ss316l": "SS316L", "bpe": "BPE"}
    return " -> ".join(f"{names[m]} {t:g}" for m, t in layers)


def compute_mass_and_cost(
    layers: list[tuple[str, float]],
    mats: dict[str, openmc.Material],
) -> tuple[float, float]:
    """Compute areal mass [kg/m^2] and material cost [USD/m^2] matching build_model."""
    mass_kg_m2 = 0.0
    cost_usd_m2 = 0.0
    for mat_key, thickness_cm in layers:
        layer_mass = mats[mat_key].density * thickness_cm * 10.0
        mass_kg_m2 += layer_mass
        cost_usd_m2 += layer_mass * MATERIAL_COST_USD_KG[mat_key]
    return mass_kg_m2, cost_usd_m2


def run_scaled_magic(
    run_id: int,
    family: str,
    total_cm: float,
    run_name: str,
    gen_particles: int,
    gen_batches: int,
    max_realizations: int,
    prod_particles: int,
    prod_batches: int,
    max_history_splits: int = 1_000,
    reuse_existing: bool = False,
) -> dict:
    """Generate multi-group MAGIC weight windows and run fixed-WW production pass."""
    layers = make_family_layers(family, total_cm)
    label = format_config_label(layers)

    gen_dir = Path("runs") / f"{run_name}_ww_gen"
    prod_dir = Path("runs") / f"{run_name}_ww_prod"
    gen_sp_path = gen_dir / f"statepoint.{gen_batches}.h5"
    prod_sp_path = prod_dir / f"statepoint.{prod_batches}.h5"

    reused = False
    if reuse_existing and gen_sp_path.is_file() and prod_sp_path.is_file():
        with openmc.StatePoint(gen_sp_path) as gsp, openmc.StatePoint(prod_sp_path) as psp:
            if (
                gsp.n_batches == gen_batches
                and gsp.n_particles == gen_particles
                and psp.n_batches == prod_batches
                and psp.n_particles == prod_particles
            ):
                gen_time_s = float(gsp.runtime["total"])
                prod_time_s = float(psp.runtime["total"])
                reused = True

    if reused:
        mass, cost = compute_mass_and_cost(layers, build_all_materials())
        area = 10_000.0
        vol = 100_000.0
        sp_path = prod_sp_path
    else:
        openmc.reset_auto_ids()
        gen_dir.mkdir(parents=True, exist_ok=True)
        ww_gens = make_magic_generators(total_cm, max_realizations=max_realizations)
        deep_w = (family == "Tungsten -> BPE" and total_cm >= 140.0)
        if deep_w:
            for g in ww_gens:
                g.mesh.dimension = [15, 1, 1]
        gen_model, _, _, _, _ = build_model(
            layers, particles=gen_particles, batches=gen_batches, ww_generators=ww_gens
        )
        gen_model.settings.max_history_splits = 200 if deep_w else max_history_splits
        t_gen0 = time.perf_counter()
        gen_model.run(cwd=gen_dir, output=False)
        gen_time_s = time.perf_counter() - t_gen0

        ww_file = gen_dir / "weight_windows.h5"
        if not ww_file.is_file():
            raise FileNotFoundError(f"Expected weight windows file not found: {ww_file}")

        openmc.reset_auto_ids()
        wws = openmc.WeightWindowsList.from_hdf5(ww_file)
        if deep_w:
            for ww in wws:
                ww.max_split = 5

        prod_dir.mkdir(parents=True, exist_ok=True)
        prod_model, mass, cost, area, vol = build_model(
            layers, particles=prod_particles, batches=prod_batches, weight_windows=wws
        )
        prod_model.settings.max_history_splits = 200 if deep_w else max_history_splits
        t_prod0 = time.perf_counter()
        sp_path = prod_model.run(cwd=prod_dir, output=False)
        prod_time_s = time.perf_counter() - t_prod0

    metrics = extract_dose_metrics(Path(sp_path), area, vol, prod_time_s)
    tot_time_s = gen_time_s + prod_time_s
    rel_err = metrics["rel_err_pct"] / 100.0
    fom_e2e = (
        1.0 / ((rel_err ** 2) * tot_time_s)
        if (np.isfinite(rel_err) and rel_err > 0.0 and tot_time_s > 0.0)
        else 0.0
    )

    front_mat, front_cm = layers[0]
    mid_bpe_cm = layers[1][1]
    rear_lead_cm = layers[2][1] if len(layers) == 3 else 0.0
    tot_dose = metrics["total_uSv_hr"]

    return {
        "run": run_id,
        "family": family,
        "config_label": label,
        "total_thickness_cm": total_cm,
        "front_mat": front_mat,
        "front_cm": front_cm,
        "mid_bpe_cm": mid_bpe_cm,
        "rear_lead_cm": rear_lead_cm,
        "areal_mass_kg_m2": mass,
        "areal_cost_usd_m2": cost,
        "gen_histories": gen_particles * gen_batches,
        "prod_histories": prod_particles * prod_batches,
        **metrics,
        "ww_gen_time_s": gen_time_s,
        "total_time_s": tot_time_s,
        "fom_e2e": fom_e2e,
        "passes_occ_25": bool(tot_dose <= NRC_OCC_LIMIT_USV_HR),
        "passes_pub_0p50": bool(tot_dose <= NRC_PUB_2000_LIMIT_USV_HR),
        "passes_pub_0p114": bool(tot_dose <= NRC_PUB_8760_LIMIT_USV_HR),
    }


def interpolate_compliance(
    df: pd.DataFrame,
    mats: dict[str, openmc.Material],
) -> pd.DataFrame:
    """Log-linearly interpolate minimum thickness, areal mass, and cost at NRC limits."""
    rows = []
    for family in FAMILIES:
        sub = df[(df["family"] == family) & (df["total_uSv_hr"] > 0.0)].sort_values(
            "total_thickness_cm"
        ).reset_index(drop=True)

        for limit_name, limit_val in LIMITS:
            status = "insufficient_positive_data"
            b_low, b_high = np.nan, np.nan
            min_t, min_mass, min_cost = np.nan, np.nan, np.nan

            if len(sub) >= 2:
                bracket_idx = None
                for i in range(len(sub) - 1):
                    d0 = float(sub.loc[i, "total_uSv_hr"])
                    d1 = float(sub.loc[i + 1, "total_uSv_hr"])
                    if d0 >= limit_val >= d1:
                        bracket_idx = i
                        break

                if bracket_idx is not None:
                    r0, r1 = sub.loc[bracket_idx], sub.loc[bracket_idx + 1]
                    ln0, ln1, lnt = np.log(r0["total_uSv_hr"]), np.log(r1["total_uSv_hr"]), np.log(limit_val)
                    frac = 0.0 if ln0 == ln1 else float((ln0 - lnt) / (ln0 - ln1))
                    min_t = float(r0["total_thickness_cm"] + frac * (r1["total_thickness_cm"] - r0["total_thickness_cm"]))
                    min_mass, min_cost = compute_mass_and_cost(make_family_layers(family, min_t), mats)
                    interp_mass = float(r0["areal_mass_kg_m2"] + frac * (r1["areal_mass_kg_m2"] - r0["areal_mass_kg_m2"]))
                    interp_cost = float(r0["areal_cost_usd_m2"] + frac * (r1["areal_cost_usd_m2"] - r0["areal_cost_usd_m2"]))
                    if not (np.isclose(min_mass, interp_mass, rtol=1e-5) and np.isclose(min_cost, interp_cost, rtol=1e-5)):
                        raise AssertionError(f"Mass/cost interpolation mismatch for {family} at {limit_val}")
                    status = "bracketed"
                    b_low = float(r0["total_thickness_cm"])
                    b_high = float(r1["total_thickness_cm"])
                elif float(sub.loc[0, "total_uSv_hr"]) < limit_val:
                    r0, r1 = sub.loc[0], sub.loc[1]
                    if limit_val == NRC_OCC_LIMIT_USV_HR and r0["total_uSv_hr"] > r1["total_uSv_hr"]:
                        # Keep Panel B comparable across all 3 families if 80 cm already passes 25 uSv/hr.
                        ln0, ln1, lnt = np.log(r0["total_uSv_hr"]), np.log(r1["total_uSv_hr"]), np.log(limit_val)
                        frac = float((ln0 - lnt) / (ln0 - ln1))
                        min_t = float(r0["total_thickness_cm"] + frac * (r1["total_thickness_cm"] - r0["total_thickness_cm"]))
                        min_mass, min_cost = compute_mass_and_cost(make_family_layers(family, min_t), mats)
                        status = "extrapolated_below_80cm"
                        b_low = float(r0["total_thickness_cm"])
                        b_high = float(r1["total_thickness_cm"])
                    else:
                        status = "already_below_at_80cm"
                else:
                    status = "not_reached_by_140cm"

            rows.append({
                "family": family,
                "limit_name": limit_name,
                "limit_uSv_hr": limit_val,
                "status": status,
                "bracket_low_cm": b_low,
                "bracket_high_cm": b_high,
                "min_thickness_cm": min_t,
                "min_areal_mass_kg_m2": min_mass,
                "min_areal_cost_usd_m2": min_cost,
            })

    return pd.DataFrame(rows)


def plot_scaling(df: pd.DataFrame, comp_df: pd.DataFrame, out_file: Path) -> None:
    """Create 220-DPI 2-panel NRC compliance scaling and mass/cost figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8))

    styles = {
        "Lead -> BPE": {"color": "#dc2626", "marker": "o", "short": "Lead -> BPE"},
        "Tungsten -> BPE": {"color": "#6d28d9", "marker": "s", "short": "Tungsten -> BPE"},
        "SS316L -> BPE -> Lead 5": {"color": "#16a34a", "marker": "D", "short": "SS316L -> BPE -> Pb 5"},
    }

    # --- Panel A: Log-Scale Total Dose Rate vs Total Thickness ---
    for family in FAMILIES:
        sub = df[(df["family"] == family) & (df["total_uSv_hr"] > 0.0)].sort_values("total_thickness_cm")
        if sub.empty:
            continue
        y = sub["total_uSv_hr"].to_numpy()
        yerr = sub["total_err"].to_numpy()
        # Clip lower error bar on log axes when noisy smoke runs have yerr >= y.
        lower_err = np.minimum(yerr, 0.95 * y)
        st = styles[family]
        ax1.errorbar(
            sub["total_thickness_cm"],
            y,
            yerr=[lower_err, yerr],
            color=st["color"],
            marker=st["marker"],
            linewidth=2.1,
            markersize=6.5,
            capsize=4,
            label=family,
        )

    ax1.axhline(
        NRC_OCC_LIMIT_USV_HR,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.5,
        label="NRC Occupational (25 µSv/hr)",
    )
    ax1.axhline(
        NRC_PUB_2000_LIMIT_USV_HR,
        color="#0369a1",
        linestyle="--",
        linewidth=1.5,
        label="NRC Public 2,000 hr/yr (0.50 µSv/hr)",
    )
    ax1.set_yscale("log")
    ax1.set_xticks(THICKNESSES_CM)
    ax1.set_xlim(76.0, 144.0)
    ax1.set_xlabel("Total Shield Thickness [cm]", fontsize=11)
    ax1.set_ylabel("Total Effective Dose Rate [µSv/hr]", fontsize=11)
    ax1.set_title("A. Dose Rate Scaling vs. U.S. NRC Limits (MAGIC WW)", fontsize=10.8)
    ax1.grid(True, which="both", linestyle="--", alpha=0.32)
    ax1.legend(loc="upper right", fontsize=8.6, frameon=True)

    # --- Panel B: Minimum Areal Mass & Material Cost at 25 uSv/hr ---
    occ = comp_df[comp_df["limit_uSv_hr"] == NRC_OCC_LIMIT_USV_HR].set_index("family")
    x = np.arange(len(FAMILIES))
    width = 0.35

    masses, costs, thicks, is_lower_bound, dose_140 = [], [], [], [], []
    for f in FAMILIES:
        m_val = float(occ.loc[f, "min_areal_mass_kg_m2"]) if f in occ.index else np.nan
        c_val = float(occ.loc[f, "min_areal_cost_usd_m2"]) if f in occ.index else np.nan
        t_val = float(occ.loc[f, "min_thickness_cm"]) if f in occ.index else np.nan
        status_f = str(occ.loc[f, "status"]) if f in occ.index else ""
        if status_f == "not_reached_by_140cm":
            row_140 = df[(df["family"] == f) & (df["total_thickness_cm"] == 140.0)]
            if not row_140.empty:
                masses.append(float(row_140.iloc[0]["areal_mass_kg_m2"]))
                costs.append(float(row_140.iloc[0]["areal_cost_usd_m2"]))
                thicks.append(140.0)
                is_lower_bound.append(True)
                dose_140.append(float(row_140.iloc[0]["total_uSv_hr"]))
                continue
        masses.append(m_val)
        costs.append(c_val)
        thicks.append(t_val)
        is_lower_bound.append(False)
        dose_140.append(np.nan)

    mass_plot = [m if np.isfinite(m) else 0.0 for m in masses]
    cost_plot = [c if np.isfinite(c) else 0.0 for c in costs]

    ax2_cost = ax2.twinx()
    bars_m = ax2.bar(
        x - width / 2.0,
        mass_plot,
        width=width,
        color="#2563eb",
        edgecolor="#1e293b",
        label="Min. Areal Mass [kg/m²]",
    )
    bars_c = ax2_cost.bar(
        x + width / 2.0,
        cost_plot,
        width=width,
        color="#f59e0b",
        edgecolor="#1e293b",
        hatch="//",
        label="Min. Material Cost [USD/m²]",
    )

    for idx_b, lb in enumerate(is_lower_bound):
        if lb:
            bars_m[idx_b].set_alpha(0.42)
            bars_m[idx_b].set_linestyle("--")
            bars_c[idx_b].set_alpha(0.42)
            bars_c[idx_b].set_linestyle("--")

    max_m = max(mass_plot) if any(mass_plot) else 1.0
    max_c = max(cost_plot) if any(cost_plot) else 1.0
    ax2.set_ylim(0.0, max_m * 1.32)
    ax2_cost.set_ylim(0.0, max_c * 1.32)

    for bar, m_val, lb in zip(bars_m, masses, is_lower_bound):
        if np.isfinite(m_val):
            prefix_gt = ">" if lb else ""
            suffix_lb = "\n(140 cm floor)" if lb else ""
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                m_val + 0.02 * max_m,
                f"{prefix_gt}{m_val:,.0f}\nkg/m²{suffix_lb}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#1d4ed8",
            )

    for bar, c_val, lb in zip(bars_c, costs, is_lower_bound):
        if np.isfinite(c_val):
            prefix_gt = ">" if lb else ""
            c_txt = f"{prefix_gt}${c_val / 1e3:,.1f}k/m²" if c_val >= 10_000.0 else f"{prefix_gt}${c_val:,.0f}/m²"
            ax2_cost.text(
                bar.get_x() + bar.get_width() * (0.58 if lb else 0.50),
                c_val + 0.02 * max_c,
                c_txt,
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#b45309",
            )

    x_labels = []
    for f, t, lb, d140 in zip(FAMILIES, thicks, is_lower_bound, dose_140):
        if lb:
            x_labels.append(f"{styles[f]['short']}\n(>140 cm; {d140:.1f} µSv/hr)")
        elif np.isfinite(t):
            x_labels.append(f"{styles[f]['short']}\n({t:.1f} cm)")
        else:
            x_labels.append(f"{styles[f]['short']}\n(N/A)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(x_labels, fontsize=9.3)
    ax2.set_ylabel("Minimum Areal Mass [kg/m²]", fontsize=10.8, color="#1d4ed8")
    ax2_cost.set_ylabel("Minimum Material Cost [USD/m²]", fontsize=10.8, color="#b45309")
    ax2.set_title("B. Compliance Footprint at 25 µSv/hr NRC Occupational Limit", fontsize=10.8)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax2_cost.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1e3:,.0f}k" if v >= 1_000 else f"${v:,.0f}"))
    ax2.grid(axis="y", linestyle="--", alpha=0.30)

    legend_handles = [
        Patch(facecolor="#2563eb", edgecolor="#1e293b", label="Min. Areal Mass [kg/m²]"),
        Patch(facecolor="#f59e0b", edgecolor="#1e293b", hatch="//", label="Min. Material Cost [USD/m²]"),
    ]
    if any(is_lower_bound):
        legend_handles.append(
            Patch(facecolor="#94a3b8", edgecolor="#1e293b", alpha=0.42, linestyle="--", label="140 cm Lower Bound (>25 µSv/hr)")
        )
    ax2.legend(handles=legend_handles, loc="upper right", fontsize=8.4, frameon=True)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    plt.close(fig)


def _gen_schedule(total_cm: float, smoke: bool) -> tuple[int, int, int, int, int]:
    """Return (gen_particles, gen_batches, max_realizations, prod_particles, prod_batches)."""
    if smoke:
        return 2_000, 2, 1, 2_000, 2
    if total_cm <= 100.0:
        return 25_000, 14, 14, 50_000, 20
    if total_cm <= 120.0:
        return 30_000, 18, 18, 50_000, 20
    return 35_000, 20, 20, 50_000, 20


def _print_run_line(row: dict) -> None:
    """Print one compact summary line per completed simulation run."""
    print(
        f"[{row['run']:2d}/12] {row['family']:23s} | {row['total_thickness_cm']:5.0f} cm | "
        f"{row['config_label']:27s} | Dose={row['total_uSv_hr']:9.4f}+/-{row['total_err']:7.4f} uSv/hr "
        f"(Err={row['rel_err_pct']:5.2f}%, Gamma={row['gamma_frac_pct']:4.1f}%) | "
        f"Gen={row['ww_gen_time_s']:5.1f}s Prod={row['runtime_s']:5.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 07 Hybrid NRC Scaling Study")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke gate (2,000 x 2 batches, 1 MAGIC iter)")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from existing CSVs")
    args = parser.parse_args()

    out_data = Path("runs/smoke_out") if args.smoke else Path("data")
    out_fig = Path("runs/smoke_out") if args.smoke else Path("figures")
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    csv_path = out_data / "exp07_hybrid_nrc.csv"
    comp_path = out_data / "exp07_nrc_compliance.csv"
    fig_path = out_fig / "exp07_hybrid_nrc_scaling.png"

    if args.plot_only:
        df = pd.read_csv(csv_path)
        comp_df = pd.read_csv(comp_path)
        plot_scaling(df, comp_df, fig_path)
        print(f"Plot regenerated: {fig_path}")
        return

    mats = build_all_materials()
    prefix = "exp07_smoke_" if args.smoke else "exp07_"
    rows = []
    run_id = 0

    for fam_idx, family in enumerate(FAMILIES):
        for total_cm in THICKNESSES_CM:
            run_id += 1
            gp, gb, mr, pp, pb = _gen_schedule(total_cm, args.smoke)
            if not args.smoke and family == "Tungsten -> BPE" and total_cm >= 140.0:
                gp, gb, mr = 20_000, 12, 12
            run_name = f"{prefix}r{run_id:02d}_f{fam_idx + 1}_{int(total_cm)}cm"
            row = run_scaled_magic(
                run_id=run_id,
                family=family,
                total_cm=total_cm,
                run_name=run_name,
                gen_particles=gp,
                gen_batches=gb,
                max_realizations=mr,
                prod_particles=pp,
                prod_batches=pb,
                reuse_existing=not args.smoke,
            )
            rows.append(row)
            _print_run_line(row)

    df = pd.DataFrame(rows)[CSV_COLUMNS]
    comp_df = interpolate_compliance(df, mats)
    df.to_csv(csv_path, index=False)
    comp_df.to_csv(comp_path, index=False)
    plot_scaling(df, comp_df, fig_path)

    if not args.smoke:
        for row in rows:
            if not (np.isfinite(row["total_uSv_hr"]) and row["total_uSv_hr"] > 0.0):
                raise AssertionError(f"Non-positive or non-finite dose in run {row['run']}")

    print(f"Saved: {csv_path}, {comp_path}, {fig_path}")


if __name__ == "__main__":
    main()

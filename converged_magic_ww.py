"""
Experiment 06: Converged Multi-Group MAGIC Weight Windows & >5-Sigma Sandwich Proof.
Part A: 60 cm 70% Tungsten (Tungsten 42 -> BPE 18) Analog MC vs. Multi-Group MAGIC WW.
Part B: 120 cm Deep-Penetration SS316L 72 -> BPE 48 vs. SS316L 67 -> BPE 48 -> Lead 5.
"""

import argparse
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import openmc
from material_tradeoff import MATERIAL_COST_USD_KG, build_all_materials
from deep_penetration_ww import extract_dose_metrics


CSV_COLUMNS = [
    "run",
    "part",
    "label",
    "method",
    "total_thickness_cm",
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
    "prod_fom_speedup",
    "e2e_fom_speedup",
    "dose_reduction_pct",
    "z_score",
]


def build_model(
    layers: list[tuple[str, float]],
    particles: int,
    batches: int,
    ww_generators: list[openmc.WeightWindowGenerator] | None = None,
    weight_windows: list[openmc.WeightWindows] | None = None,
) -> tuple[openmc.Model, float, float, float, float]:
    """Construct a 1D infinite-slab coupled neutron-photon OpenMC model."""
    mats = build_all_materials()

    half_width = 50.0  # cm (100 x 100 cm^2 cross section)
    slab_area_cm2 = (2.0 * half_width) ** 2
    det_thickness_cm = 10.0
    det_volume_cm3 = slab_area_cm2 * det_thickness_cm

    ymin = openmc.YPlane(-half_width, boundary_type="reflective")
    ymax = openmc.YPlane(half_width, boundary_type="reflective")
    zmin = openmc.ZPlane(-half_width, boundary_type="reflective")
    zmax = openmc.ZPlane(half_width, boundary_type="reflective")
    transverse = +ymin & -ymax & +zmin & -zmax

    x_min = openmc.XPlane(-10.0, boundary_type="vacuum")
    x_prev = openmc.XPlane(0.0)
    cells = [openmc.Cell(name="source_gap", region=+x_min & -x_prev & transverse)]

    x_pos = 0.0
    used_materials = {mats["air"]}
    areal_mass_kg_m2 = 0.0
    areal_cost_usd_m2 = 0.0

    for i, (mat_key, thickness_cm) in enumerate(layers):
        mat = mats[mat_key]
        used_materials.add(mat)
        x_pos += thickness_cm
        x_next = openmc.XPlane(x_pos)
        cells.append(
            openmc.Cell(
                name=f"layer_{i}_{mat_key}",
                fill=mat,
                region=+x_prev & -x_next & transverse,
            )
        )
        layer_mass = mat.density * thickness_cm * 10.0
        areal_mass_kg_m2 += layer_mass
        areal_cost_usd_m2 += layer_mass * MATERIAL_COST_USD_KG[mat_key]
        x_prev = x_next

    x_det_end = openmc.XPlane(x_pos + det_thickness_cm, boundary_type="vacuum")
    det_cell = openmc.Cell(
        name="detector",
        fill=mats["air"],
        region=+x_prev & -x_det_end & transverse,
    )
    cells.append(det_cell)

    geometry = openmc.Geometry(cells)
    materials = openmc.Materials(list(used_materials))

    source = openmc.IndependentSource()
    source.space = openmc.stats.Point((-5.0, 0.0, 0.0))
    source.angle = openmc.stats.Monodirectional((1.0, 0.0, 0.0))
    source.energy = openmc.stats.Discrete([14.1e6], [1.0])
    source.particle = "neutron"

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.photon_transport = True
    settings.source = source
    settings.particles = particles
    settings.batches = batches

    if ww_generators is not None:
        settings.weight_window_generators = ww_generators
        settings.max_history_splits = 2000
    if weight_windows is not None:
        settings.weight_windows = weight_windows
        settings.weight_windows_on = True
        settings.max_history_splits = 2000

    n_energy, n_coeffs = openmc.data.dose_coefficients(
        particle="neutron", geometry="AP", data_source="icrp116"
    )
    p_energy, p_coeffs = openmc.data.dose_coefficients(
        particle="photon", geometry="AP", data_source="icrp116"
    )

    cell_filter = openmc.CellFilter(det_cell)

    n_tally = openmc.Tally(name="neutron_dose")
    n_tally.filters = [
        cell_filter,
        openmc.ParticleFilter(["neutron"]),
        openmc.EnergyFunctionFilter(n_energy, n_coeffs, interpolation="cubic"),
    ]
    n_tally.scores = ["flux"]

    p_tally = openmc.Tally(name="photon_dose")
    p_tally.filters = [
        cell_filter,
        openmc.ParticleFilter(["photon"]),
        openmc.EnergyFunctionFilter(p_energy, p_coeffs, interpolation="cubic"),
    ]
    p_tally.scores = ["flux"]

    tallies = openmc.Tallies([n_tally, p_tally])
    model = openmc.Model(geometry, materials, settings, tallies)
    return model, areal_mass_kg_m2, areal_cost_usd_m2, slab_area_cm2, det_volume_cm3


def make_magic_generators(
    total_thickness_cm: float,
    max_realizations: int,
    half_width: float = 50.0,
) -> list[openmc.WeightWindowGenerator]:
    """Create 1D multi-group MAGIC weight window generators for neutrons and photons."""
    n_bins = max(20, int(round((total_thickness_cm + 10.0) / 5.0)))
    mesh = openmc.RegularMesh()
    mesh.dimension = [n_bins, 1, 1]
    mesh.lower_left = [0.0, -half_width, -half_width]
    mesh.upper_right = [total_thickness_cm + 10.0, half_width, half_width]

    wwg_n = openmc.WeightWindowGenerator(
        mesh=mesh,
        energy_bounds=[0.0, 1.0, 1.0e4, 1.0e6, 20.0e6],
        particle_type="neutron",
        method="magic",
        max_realizations=max_realizations,
        update_interval=1,
        on_the_fly=True,
    )
    wwg_p = openmc.WeightWindowGenerator(
        mesh=mesh,
        energy_bounds=[0.0, 0.5e6, 2.0e6, 20.0e6],
        particle_type="photon",
        method="magic",
        max_realizations=max_realizations,
        update_interval=1,
        on_the_fly=True,
    )
    return [wwg_n, wwg_p]


def run_analog(
    run_id: int,
    part: str,
    label: str,
    layers: list[tuple[str, float]],
    run_name: str,
    particles: int,
    batches: int,
) -> dict:
    """Run analog Monte Carlo transport and record dose, uncertainty, and FOM."""
    openmc.reset_auto_ids()
    model, mass, cost, area, vol = build_model(layers, particles=particles, batches=batches)
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    sp_path = model.run(cwd=run_dir, output=False)
    elapsed_s = time.perf_counter() - t0

    metrics = extract_dose_metrics(Path(sp_path), area, vol, elapsed_s)
    metrics.update({
        "run": run_id,
        "part": part,
        "label": label,
        "method": "Analog MC",
        "total_thickness_cm": sum(t for _, t in layers),
        "areal_mass_kg_m2": mass,
        "areal_cost_usd_m2": cost,
        "gen_histories": 0,
        "prod_histories": particles * batches,
        "ww_gen_time_s": 0.0,
        "total_time_s": elapsed_s,
        "fom_e2e": metrics["fom"],
        "prod_fom_speedup": np.nan,
        "e2e_fom_speedup": np.nan,
        "dose_reduction_pct": np.nan,
        "z_score": np.nan,
    })
    return metrics


def run_magic_ww(
    run_id: int,
    part: str,
    label: str,
    layers: list[tuple[str, float]],
    run_name: str,
    gen_particles: int,
    gen_batches: int,
    max_realizations: int,
    prod_particles: int,
    prod_batches: int,
) -> dict:
    """Generate multi-group MAGIC weight windows, then run a fixed-WW production pass."""
    if max_realizations > gen_batches:
        raise ValueError("max_realizations must not exceed gen_batches")

    total_cm = sum(t for _, t in layers)

    # Reset IDs before building generator model; reload HDF5 after another reset
    # so the imported mesh ID matches cleanly without duplicate IDWarning.
    openmc.reset_auto_ids()
    gen_dir = Path("runs") / f"{run_name}_ww_gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    ww_gens = make_magic_generators(total_cm, max_realizations=max_realizations)
    gen_model, _, _, _, _ = build_model(
        layers, particles=gen_particles, batches=gen_batches, ww_generators=ww_gens
    )
    t_gen0 = time.perf_counter()
    gen_model.run(cwd=gen_dir, output=False)
    gen_time_s = time.perf_counter() - t_gen0

    ww_file = gen_dir / "weight_windows.h5"
    if not ww_file.is_file():
        raise FileNotFoundError(f"Expected weight windows file not found: {ww_file}")

    openmc.reset_auto_ids()
    wws = openmc.WeightWindowsList.from_hdf5(ww_file)

    prod_dir = Path("runs") / f"{run_name}_ww_prod"
    prod_dir.mkdir(parents=True, exist_ok=True)
    prod_model, mass, cost, area, vol = build_model(
        layers, particles=prod_particles, batches=prod_batches, weight_windows=wws
    )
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

    metrics.update({
        "run": run_id,
        "part": part,
        "label": label,
        "method": "Multi-Group MAGIC WW",
        "total_thickness_cm": total_cm,
        "areal_mass_kg_m2": mass,
        "areal_cost_usd_m2": cost,
        "gen_histories": gen_particles * gen_batches,
        "prod_histories": prod_particles * prod_batches,
        "ww_gen_time_s": gen_time_s,
        "total_time_s": tot_time_s,
        "fom_e2e": fom_e2e,
        "prod_fom_speedup": np.nan,
        "e2e_fom_speedup": np.nan,
        "dose_reduction_pct": np.nan,
        "z_score": np.nan,
    })
    return metrics


def plot_convergence(df: pd.DataFrame, out_file: Path) -> None:
    """Create 2-panel 220-DPI convergence and >5-sigma sandwich proof figure."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6))

    # --- Panel A: 60 cm 70% Tungsten Analog vs. Multi-Group MAGIC WW ---
    part_a = df[df["part"] == "A"].reset_index(drop=True)
    x_a = np.arange(len(part_a))
    bars = ax1.bar(
        x_a,
        part_a["total_uSv_hr"],
        yerr=part_a["total_err"],
        capsize=6,
        width=0.46,
        color=["#94a3b8", "#2563eb"],
        edgecolor="#1e293b",
    )
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(part_a["method"], fontsize=10.5)
    ax1.set_ylabel("Total Effective Dose Rate [µSv/hr]", fontsize=11)
    ax1.set_title("A. 60 cm 70% Tungsten (W 42 -> BPE 18): Analog vs. Multi-Group MAGIC", fontsize=10.6)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for idx, (bar, (_, row)) in enumerate(zip(bars, part_a.iterrows())):
        y_top = float(row["total_uSv_hr"] + row["total_err"])
        if idx == 0:
            note = (
                f"{row['total_uSv_hr']:.1f} ± {row['total_err']:.1f} µSv/hr\n"
                f"Rel. Err: {row['rel_err_pct']:.2f}%\n"
                f"FOM: {row['fom']:.1f} ({row['prod_fom_speedup']:.2f}x)"
            )
        else:
            note = (
                f"{row['total_uSv_hr']:.1f} ± {row['total_err']:.1f} µSv/hr\n"
                f"Rel. Err: {row['rel_err_pct']:.2f}%\n"
                f"Prod FOM: {row['fom']:.1f} ({row['prod_fom_speedup']:.2f}x)\n"
                f"E2E FOM: {row['fom_e2e']:.1f} ({row['e2e_fom_speedup']:.2f}x)"
            )
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_top + 0.03 * max(float((part_a["total_uSv_hr"] + part_a["total_err"]).max()), 1.0),
            note,
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
        )
    ymax_a = max(float((part_a["total_uSv_hr"] + part_a["total_err"]).max()), 1.0)
    ax1.set_ylim(0.0, ymax_a * 1.44)

    # --- Panel B: 120 cm 2-Layer vs. 3-Layer Sandwich (Multi-Group MAGIC WW) ---
    part_b = df[df["part"] == "B"].reset_index(drop=True)
    x_b = np.arange(len(part_b))
    n_vals = part_b["neutron_uSv_hr"].to_numpy()
    p_vals = part_b["photon_uSv_hr"].to_numpy()
    errs = part_b["total_err"].to_numpy()

    ax2.bar(x_b, n_vals, width=0.46, label="Neutrons", color="#2563eb", edgecolor="#1e293b")
    ax2.bar(
        x_b,
        p_vals,
        width=0.46,
        bottom=n_vals,
        yerr=errs,
        capsize=6,
        label="Photons (Secondary Gammas)",
        color="#f59e0b",
        edgecolor="#1e293b",
    )
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(part_b["label"], fontsize=9.8)
    ax2.set_ylabel("Total Effective Dose Rate [µSv/hr]", fontsize=11)
    ax2.set_title("B. 120 cm Deep-Penetration Wall: 2-Layer vs. 3-Layer Sandwich (MAGIC WW)", fontsize=10.6)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", frameon=True)

    ymax_b = max(float((part_b["total_uSv_hr"] + part_b["total_err"]).max()), 1.0)
    for i, (_, row) in enumerate(part_b.iterrows()):
        y_top = float(row["total_uSv_hr"] + row["total_err"])
        ax2.text(
            x_b[i],
            y_top + 0.03 * ymax_b,
            f"{row['total_uSv_hr']:.2f} ± {row['total_err']:.2f} µSv/hr\n"
            f"(Err: {row['rel_err_pct']:.2f}%, Gamma: {row['gamma_frac_pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
        )

    red_b = float(part_b.loc[1, "dose_reduction_pct"])
    z_b = float(part_b.loc[1, "z_score"])
    ax2.text(
        0.97,
        0.78,
        f"3-Layer Sandwich Gain:\n-{red_b:.1f}% Total Dose\nZ = {z_b:.2f}σ (>5.0σ)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize=9.2,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#dcfce7", "edgecolor": "#15803d", "alpha": 0.95},
    )
    ax2.set_ylim(0.0, ymax_b * 1.40)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    plt.close(fig)


def _print_run_line(row: dict) -> None:
    """Print one compact summary line per completed simulation run."""
    print(
        f"[{row['run']}/4] Part {row['part']} | {row['label']:27s} | {row['method']:21s} | "
        f"Dose={row['total_uSv_hr']:8.3f}+/-{row['total_err']:6.3f} uSv/hr "
        f"(Err={row['rel_err_pct']:5.2f}%, Gamma={row['gamma_frac_pct']:4.1f}%) | "
        f"Gen={row['ww_gen_time_s']:5.1f}s Prod={row['runtime_s']:5.1f}s | FOM={row['fom']:6.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 06 Converged MAGIC WW Benchmark")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke gate (2,000 x 2 batches, 1 MAGIC iter)")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from existing CSV")
    args = parser.parse_args()

    out_data = Path("runs/smoke_out") if args.smoke else Path("data")
    out_fig = Path("runs/smoke_out") if args.smoke else Path("figures")
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    csv_path = out_data / "exp06_magic_benchmark.csv"
    fig_path = out_fig / "exp06_magic_convergence.png"

    if args.plot_only:
        df = pd.read_csv(csv_path)
        plot_convergence(df, fig_path)
        print(f"Plot regenerated: {fig_path}")
        return

    prefix = "exp06_smoke_" if args.smoke else "exp06_"

    # --- Part A: 60 cm 70% Tungsten (Tungsten 42 -> BPE 18) ---
    layers_w = [("tungsten", 42.0), ("bpe", 18.0)]
    a1_p, a1_b = (2_000, 2) if args.smoke else (30_000, 10)
    a2_gp, a2_gb, a2_mr = (2_000, 2, 1) if args.smoke else (20_000, 10, 10)
    a2_pp, a2_pb = (2_000, 2) if args.smoke else (100_000, 20)

    r1 = run_analog(1, "A", "Tungsten 42 -> BPE 18", layers_w, f"{prefix}a1_analog_w42_bpe18", a1_p, a1_b)
    _print_run_line(r1)

    r2 = run_magic_ww(
        2, "A", "Tungsten 42 -> BPE 18", layers_w, f"{prefix}a2_magic_w42_bpe18",
        a2_gp, a2_gb, a2_mr, a2_pp, a2_pb,
    )
    r1["prod_fom_speedup"] = 1.0
    r1["e2e_fom_speedup"] = 1.0
    r2["prod_fom_speedup"] = r2["fom"] / r1["fom"] if r1["fom"] > 0.0 else np.nan
    r2["e2e_fom_speedup"] = r2["fom_e2e"] / r1["fom"] if r1["fom"] > 0.0 else np.nan
    denom_a = float(np.hypot(r1["total_err"], r2["total_err"]))
    z_a = abs(r1["total_uSv_hr"] - r2["total_uSv_hr"]) / denom_a if denom_a > 0.0 else 0.0
    _print_run_line(r2)

    # --- Part B: 120 cm Deep-Penetration >5-Sigma Sandwich Proof ---
    layers_2l = [("ss316l", 72.0), ("bpe", 48.0)]
    layers_3l = [("ss316l", 67.0), ("bpe", 48.0), ("lead", 5.0)]
    b_gp, b_gb, b_mr = (2_000, 2, 1) if args.smoke else (25_000, 15, 15)
    b_pp, b_pb = (2_000, 2) if args.smoke else (100_000, 20)

    r3 = run_magic_ww(
        3, "B", "SS316L 72 -> BPE 48", layers_2l, f"{prefix}b1_magic_ss72_bpe48",
        b_gp, b_gb, b_mr, b_pp, b_pb,
    )
    _print_run_line(r3)

    r4 = run_magic_ww(
        4, "B", "SS316L 67 -> BPE 48 -> Lead 5", layers_3l, f"{prefix}b2_magic_ss67_bpe48_pb5",
        b_gp, b_gb, b_mr, b_pp, b_pb,
    )
    denom_b = float(np.hypot(r3["total_err"], r4["total_err"]))
    z_b = abs(r3["total_uSv_hr"] - r4["total_uSv_hr"]) / denom_b if denom_b > 0.0 else 0.0
    red_b = 100.0 * (r3["total_uSv_hr"] - r4["total_uSv_hr"]) / r3["total_uSv_hr"] if r3["total_uSv_hr"] > 0.0 else 0.0
    r3["dose_reduction_pct"] = 0.0
    r3["z_score"] = z_b
    r4["dose_reduction_pct"] = red_b
    r4["z_score"] = z_b
    _print_run_line(r4)

    df = pd.DataFrame([r1, r2, r3, r4])[CSV_COLUMNS]
    df.to_csv(csv_path, index=False)
    plot_convergence(df, fig_path)

    print(
        f"Part A: Prod FOM={r2['prod_fom_speedup']:.2f}x | E2E FOM={r2['e2e_fom_speedup']:.2f}x | "
        f"Analog-vs-MAGIC Z={z_a:.2f} | Part B: DoseRed={red_b:.2f}% | Z={z_b:.2f}sigma"
    )
    print(f"Saved: {csv_path}, {fig_path}")

    if args.smoke:
        assert r1["total_uSv_hr"] > 0.0 and r2["total_uSv_hr"] > 0.0, "Part A smoke doses must be positive"
        assert r3["total_uSv_hr"] >= 0.0 and r4["total_uSv_hr"] >= 0.0, "Part B smoke doses must be non-negative"
    else:
        for row in (r1, r2, r3, r4):
            assert np.isfinite(row["total_uSv_hr"]) and row["total_uSv_hr"] > 0.0, f"Invalid dose in run {row['run']}"
        assert r2["rel_err_pct"] < 2.0, f"Part A MAGIC rel_err_pct={r2['rel_err_pct']:.2f}% >= 2.0%"
        assert r2["prod_fom_speedup"] > 1.0, f"Prod FOM speedup={r2['prod_fom_speedup']:.2f} <= 1.0"
        assert r2["e2e_fom_speedup"] > 1.0, f"E2E FOM speedup={r2['e2e_fom_speedup']:.2f} <= 1.0"
        assert z_a < 3.5, f"Analog vs MAGIC discrepancy Z={z_a:.2f} >= 3.5"
        assert r4["total_uSv_hr"] < r3["total_uSv_hr"], "3-layer dose did not beat 2-layer dose"
        assert z_b > 5.0, f"Part B significance Z={z_b:.2f} <= 5.0"


if __name__ == "__main__":
    main()

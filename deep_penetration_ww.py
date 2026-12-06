"""
Experiment 03: 100 cm Deep-Penetration Shielding Benchmark (OpenMC)
1. Compares Analog Monte Carlo vs. Multi-Group MAGIC Weight Windows on a
   100 cm Lead (60 cm) -> BPE (40 cm) shield and benchmarks Runtime, Rel. Error,
   and Figure of Merit (FOM).
2. Evaluates a 3-layer thin-rear sandwich (Lead 55 cm -> BPE 40 cm -> Lead 5 cm)
   at identical 100 cm thickness and areal mass using Multi-Group MAGIC WW.
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import openmc
from shield_starter import build_materials


def build_model(
    layers: list[tuple[str, float]],
    particles: int,
    batches: int,
    ww_generators: list[openmc.WeightWindowGenerator] | None = None,
    weight_windows: list[openmc.WeightWindows] | None = None,
) -> tuple[openmc.Model, float, float, float]:
    """Construct a 1D infinite-slab coupled neutron-photon OpenMC model."""
    mats = build_materials()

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
        areal_mass_kg_m2 += mat.density * thickness_cm * 10.0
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
        settings.max_history_splits = 1000
    if weight_windows is not None:
        settings.weight_windows = weight_windows
        settings.weight_windows_on = True
        settings.max_history_splits = 1000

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

    return model, areal_mass_kg_m2, slab_area_cm2, det_volume_cm3


def make_magic_generators(total_thickness_cm: float, half_width: float = 50.0) -> list[openmc.WeightWindowGenerator]:
    """Create 1D multi-group MAGIC weight window generators for neutrons and photons."""
    mesh = openmc.RegularMesh()
    mesh.dimension = [20, 1, 1]  # 5.5 cm bins across 100 cm shield + 10 cm detector
    mesh.lower_left = [0.0, -half_width, -half_width]
    mesh.upper_right = [total_thickness_cm + 10.0, half_width, half_width]

    # Separate thermal, epithermal, intermediate, and fast (>1 MeV) neutrons
    wwg_n = openmc.WeightWindowGenerator(
        mesh=mesh,
        energy_bounds=[0.0, 1.0, 1.0e4, 1.0e6, 20.0e6],
        particle_type="neutron",
        method="magic",
        max_realizations=10,
        update_interval=1,
        on_the_fly=True,
    )
    # Separate low-energy, capture (~0.5-2 MeV), and high-energy (>2 MeV) gammas
    wwg_p = openmc.WeightWindowGenerator(
        mesh=mesh,
        energy_bounds=[0.0, 0.5e6, 2.0e6, 20.0e6],
        particle_type="photon",
        method="magic",
        max_realizations=10,
        update_interval=1,
        on_the_fly=True,
    )
    return [wwg_n, wwg_p]


def extract_dose_metrics(
    sp_path: Path,
    slab_area_cm2: float,
    det_volume_cm3: float,
    runtime_s: float,
    source_flux_n_cm2_s: float = 1e6,
) -> dict:
    """Convert OpenMC statepoint tallies to uSv/hr, relative error, and FOM."""
    source_rate_n_s = source_flux_n_cm2_s * slab_area_cm2
    to_uSv_hr = (1.0 / det_volume_cm3) * source_rate_n_s * 1e-6 * 3600.0

    with openmc.StatePoint(sp_path) as sp:
        nt = sp.get_tally(name="neutron_dose")
        pt = sp.get_tally(name="photon_dose")

        n_uSv_hr = float(nt.mean.ravel()[0]) * to_uSv_hr
        n_err = float(nt.std_dev.ravel()[0]) * to_uSv_hr

        p_uSv_hr = float(pt.mean.ravel()[0]) * to_uSv_hr
        p_err = float(pt.std_dev.ravel()[0]) * to_uSv_hr

    tot_uSv_hr = n_uSv_hr + p_uSv_hr
    tot_err = float(np.hypot(n_err, p_err))
    rel_err = tot_err / tot_uSv_hr if tot_uSv_hr > 0.0 else np.nan
    fom = 1.0 / ((rel_err ** 2) * runtime_s) if (rel_err > 0.0 and runtime_s > 0.0) else 0.0
    gamma_frac_pct = 100.0 * p_uSv_hr / tot_uSv_hr if tot_uSv_hr > 0.0 else 0.0

    return {
        "neutron_uSv_hr": n_uSv_hr,
        "neutron_err": n_err,
        "photon_uSv_hr": p_uSv_hr,
        "photon_err": p_err,
        "total_uSv_hr": tot_uSv_hr,
        "total_err": tot_err,
        "rel_err_pct": 100.0 * rel_err,
        "runtime_s": runtime_s,
        "fom": fom,
        "gamma_frac_pct": gamma_frac_pct,
    }


def run_analog(
    label: str,
    layers: list[tuple[str, float]],
    run_name: str,
    particles: int = 50_000,
    batches: int = 10,
) -> dict:
    """Run standard analog Monte Carlo transport and time it."""
    openmc.reset_auto_ids()
    model, mass, area, vol = build_model(layers, particles=particles, batches=batches)
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    sp_path = model.run(cwd=run_dir, output=False)
    elapsed_s = time.perf_counter() - t0

    metrics = extract_dose_metrics(Path(sp_path), area, vol, elapsed_s)
    metrics.update({
        "label": label,
        "method": "Analog MC",
        "areal_mass_kg_m2": mass,
        "ww_gen_time_s": 0.0,
        "total_time_s": elapsed_s,
        "fom_incl_gen": metrics["fom"],
    })
    return metrics


def run_with_magic_ww(
    label: str,
    layers: list[tuple[str, float]],
    run_name: str,
    gen_particles: int = 20_000,
    gen_batches: int = 10,
    prod_particles: int = 50_000,
    prod_batches: int = 10,
) -> dict:
    """Two-step multi-group MAGIC workflow: (1) generate weight_windows.h5, (2) timed production run."""
    total_cm = sum(t for _, t in layers)

    # Step 1: Generate Weight Windows via Multi-Group MAGIC
    openmc.reset_auto_ids()
    gen_dir = Path("runs") / f"{run_name}_ww_gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    ww_gens = make_magic_generators(total_cm)
    gen_model, _, _, _ = build_model(
        layers, particles=gen_particles, batches=gen_batches, ww_generators=ww_gens
    )
    t_gen0 = time.perf_counter()
    gen_model.run(cwd=gen_dir, output=False)
    gen_time_s = time.perf_counter() - t_gen0

    # Step 2: Fixed Weight Window production run
    openmc.reset_auto_ids()
    ww_file = gen_dir / "weight_windows.h5"
    wws = openmc.WeightWindowsList.from_hdf5(ww_file)

    prod_dir = Path("runs") / f"{run_name}_ww_prod"
    prod_dir.mkdir(parents=True, exist_ok=True)
    prod_model, mass, area, vol = build_model(
        layers, particles=prod_particles, batches=prod_batches, weight_windows=wws
    )
    t_prod0 = time.perf_counter()
    sp_path = prod_model.run(cwd=prod_dir, output=False)
    prod_time_s = time.perf_counter() - t_prod0

    metrics = extract_dose_metrics(Path(sp_path), area, vol, prod_time_s)
    tot_time_s = gen_time_s + prod_time_s
    rel_err = metrics["rel_err_pct"] / 100.0
    fom_incl_gen = 1.0 / ((rel_err ** 2) * tot_time_s) if rel_err > 0.0 else 0.0

    metrics.update({
        "label": label,
        "method": "Multi-Group MAGIC WW",
        "areal_mass_kg_m2": mass,
        "ww_gen_time_s": gen_time_s,
        "total_time_s": tot_time_s,
        "fom_incl_gen": fom_incl_gen,
    })
    return metrics


def plot_benchmark(df: pd.DataFrame, out_file: Path):
    """Create 2-panel figure: (A) Analog vs Multi-Group MAGIC WW (with runtime), (B) 100 cm sandwich."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4))

    # --- Panel A: Analog MC vs Multi-Group MAGIC WW on 100 cm Lead(60)->BPE(40) ---
    bench = df.iloc[:2]
    x_a = np.arange(len(bench))
    bars = ax1.bar(
        x_a,
        bench["total_uSv_hr"],
        yerr=bench["total_err"],
        capsize=6,
        width=0.46,
        color=["#94a3b8", "#2563eb"],
        edgecolor="#1e293b",
    )
    ax1.set_xticks(x_a)
    ax1.set_xticklabels(bench["method"], fontsize=10.5)
    ax1.set_ylabel("Total Effective Dose Rate [µSv/hr]", fontsize=11)
    ax1.set_title("A. 100 cm Shield (Lead 60 -> BPE 40): Analog vs. Multi-Group MAGIC", fontsize=10.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for bar, (_, row) in zip(bars, bench.iterrows()):
        y_top = row["total_uSv_hr"] + row["total_err"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_top * 1.04,
            f"Rel. Err: {row['rel_err_pct']:.2f}%\nTime: {row['runtime_s']:.1f} s\nFOM: {row['fom']:.1f}",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
        )
    ax1.set_ylim(0, (bench["total_uSv_hr"] + bench["total_err"]).max() * 1.34)

    # --- Panel B: 100 cm Architecture Comparison (Both with Multi-Group MAGIC WW) ---
    arch_df = df.iloc[1:3]
    x_b = np.arange(len(arch_df))
    n_vals = arch_df["neutron_uSv_hr"].to_numpy()
    p_vals = arch_df["photon_uSv_hr"].to_numpy()
    errs = arch_df["total_err"].to_numpy()

    ax2.bar(x_b, n_vals, width=0.46, label="Neutrons", color="#2563eb")
    ax2.bar(
        x_b,
        p_vals,
        width=0.46,
        bottom=n_vals,
        yerr=errs,
        capsize=6,
        label="Photons (Secondary Gammas)",
        color="#f59e0b",
    )
    ax2.set_xticks(x_b)
    ax2.set_xticklabels(arch_df["label"], fontsize=9.8)
    ax2.set_ylabel("Total Effective Dose Rate [µSv/hr]", fontsize=11)
    ax2.set_title("B. 100 cm Layer Comparison (7,184 kg/m², Multi-Group MAGIC)", fontsize=10.8)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True)

    for i, (_, row) in enumerate(arch_df.iterrows()):
        y_top = row["total_uSv_hr"] + row["total_err"]
        ax2.text(
            x_b[i],
            y_top * 1.04,
            f"{row['total_uSv_hr']:.1f} ± {row['total_err']:.1f} µSv/hr\n(Gamma: {row['gamma_frac_pct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.2,
        )
    ax2.set_ylim(0, (arch_df["total_uSv_hr"] + arch_df["total_err"]).max() * 1.28)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    print(f"\nSaved figure to {out_file}")


def main():
    Path("data").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    layers_2layer = [("lead", 60.0), ("bpe", 40.0)]
    layers_sandwich = [("lead", 55.0), ("bpe", 40.0), ("lead", 5.0)]

    print("Running Updated Experiment 03 (100 cm Multi-Group MAGIC Benchmark)...")
    print("  [1/3] Analog MC: Lead (60 cm) -> BPE (40 cm)...")
    r1 = run_analog("Lead 60 -> BPE 40", layers_2layer, "exp03_01_analog_lead60_bpe40")

    print("  [2/3] Multi-Group MAGIC WW: Lead (60 cm) -> BPE (40 cm)...")
    r2 = run_with_magic_ww("Lead 60 -> BPE 40", layers_2layer, "exp03_02_mg_ww_lead60_bpe40")

    print("  [3/3] Multi-Group MAGIC WW: Lead (55 cm) -> BPE (40 cm) -> Lead (5 cm)...")
    r3 = run_with_magic_ww("Lead 55 -> BPE 40 -> Lead 5", layers_sandwich, "exp03_03_mg_ww_sandwich_55_40_5")

    df = pd.DataFrame([r1, r2, r3])
    csv_path = Path("data/exp03_ww_benchmark.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw results to {csv_path}\n")

    cols = [
        "label", "method", "areal_mass_kg_m2", "neutron_uSv_hr",
        "photon_uSv_hr", "total_uSv_hr", "rel_err_pct", "runtime_s", "ww_gen_time_s", "fom", "gamma_frac_pct",
    ]
    print(df[cols].to_string(index=False))

    if r1["fom"] > 0:
        print(f"\nProduction FOM Speedup (Multi-Group WW vs Analog):      {r2['fom'] / r1['fom']:.2f}x")
        print(f"End-to-End FOM Speedup (incl. WW generation time):      {r2['fom_incl_gen'] / r1['fom']:.2f}x")

    plot_benchmark(df, Path("figures/exp03_ww_benchmark.png"))


if __name__ == "__main__":
    main()
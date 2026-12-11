"""
Experiment 08: Sensitivity Study on the NRC-Compliant 105 cm Hybrid Shield
(SS316L 63.25 cm -> 5 wt% BPE 36.75 cm -> Lead 5.0 cm).
Evaluates 11 unique Multi-Group MAGIC WW simulations across three sweeps:
  A. Rear Lead cap thickness (0.0, 2.5, 5.0, 10.0 cm) at fixed 105 cm & 35% BPE
  B. Moderator chemistry (0%, 1%, 5%, 15% BPE, Sintered B4C) at fixed 63.25/36.75/5.0 cm
  C. Source energy & angular robustness (14.1 MeV Normal, 14.1 MeV Iso 2pi, 2.45 MeV D-D, Watt U-235)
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

from converged_magic_ww import make_magic_generators
from deep_penetration_ww import extract_dose_metrics
from hybrid_nrc_scaling import NRC_OCC_LIMIT_USV_HR, NRC_PUB_2000_LIMIT_USV_HR
from material_tradeoff import MATERIAL_COST_USD_KG, build_all_materials

TOTAL_THICKNESS_CM = 105.0
FIXED_MOD_FRAC = 0.35  # 36.75 cm at 105 cm total thickness
SLAB_HALF_WIDTH_CM = 50.0
SLAB_AREA_CM2 = (2.0 * SLAB_HALF_WIDTH_CM) ** 2
DET_THICKNESS_CM = 10.0
DET_VOLUME_CM3 = SLAB_AREA_CM2 * DET_THICKNESS_CM
SMOKE_FLOOR_USV_HR = 1e-4

EXP08_COST_USD_KG = {
    **MATERIAL_COST_USD_KG,
    "bpe_0": 4.00,
    "bpe_1": 6.00,
    "bpe_5": 8.00,
    "bpe_15": 16.00,
    "b4c": 250.00,
}

MOD_DISPLAY_NAMES = {
    "bpe_0": "0% BPE",
    "bpe_1": "1% BPE",
    "bpe_5": "5% BPE",
    "bpe_15": "15% BPE",
    "b4c": "Sintered B4C",
}

SOURCE_DISPLAY_NAMES = {
    "dt_normal": "14.1 MeV D-T Normal",
    "dt_iso_2pi": "14.1 MeV D-T Isotropic 2pi",
    "dd_normal": "2.45 MeV D-D Normal",
    "watt_u235_normal": "Watt U-235 Fission Normal",
}

CSV_COLUMNS = [
    "sweep",
    "sim_id",
    "sim_key",
    "reused_baseline",
    "variant_label",
    "config_label",
    "source_label",
    "total_thickness_cm",
    "ss316l_cm",
    "moderator_key",
    "moderator_cm",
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
    "dose_ratio_vs_baseline",
    "mass_ratio_vs_baseline",
    "cost_ratio_vs_baseline",
]


def build_exp08_materials() -> dict[str, openmc.Material]:
    """Build baseline SS316L/Lead/Air plus Sweep B moderator material variants."""
    mats = build_all_materials()

    bpe_specs = [
        ("bpe_0", "Pure HDPE (0 wt% B)", 0.95, 0.00),
        ("bpe_1", "Borated HDPE (1 wt% B)", 0.96, 0.01),
        ("bpe_5", "Borated HDPE (5 wt% B, Exp08)", 1.00, 0.05),
        ("bpe_15", "Borated HDPE (15 wt% B)", 1.08, 0.15),
    ]
    for key, name, density, b_frac in bpe_specs:
        mat = openmc.Material(name=name)
        mat.set_density("g/cm3", density)
        hdpe_frac = 1.0 - b_frac
        mat.add_element("H", hdpe_frac * 0.1437, "wo")
        mat.add_element("C", hdpe_frac * 0.8563, "wo")
        if b_frac > 0.0:
            mat.add_element("B", b_frac, "wo")
        mat.add_s_alpha_beta("c_H_in_CH2")
        mats[key] = mat

    b4c = openmc.Material(name="Sintered B4C")
    b4c.set_density("g/cm3", 2.52)
    b4c.add_element("B", 4.0, "ao")
    b4c.add_element("C", 1.0, "ao")
    mats["b4c"] = b4c

    return mats


def make_hybrid_layers(
    rear_lead_cm: float,
    mod_key: str = "bpe_5",
    total_cm: float = TOTAL_THICKNESS_CM,
) -> list[tuple[str, float]]:
    """Build exact 105 cm layer list; omit rear Lead when rear_lead_cm == 0.0."""
    mod_cm = round(FIXED_MOD_FRAC * total_cm, 6)
    lead_cm = round(rear_lead_cm, 6)
    ss_cm = round(total_cm - mod_cm - lead_cm, 6)

    layers = [("ss316l", ss_cm), (mod_key, mod_cm)]
    if lead_cm > 0.0:
        layers.append(("lead", lead_cm))

    if any(t <= 0.0 for _, t in layers):
        raise ValueError(f"Non-positive layer thickness in {layers}")
    if abs(sum(t for _, t in layers) - total_cm) >= 1e-6:
        raise ValueError(f"Layer sum != {total_cm} cm: {layers}")
    return layers


def format_config_label(layers: list[tuple[str, float]]) -> str:
    """Format readable layer stack string."""
    names = {"ss316l": "SS316L", "lead": "Lead", **MOD_DISPLAY_NAMES}
    return " -> ".join(f"{names[m]} {t:g}" for m, t in layers)


def compute_mass_and_cost(
    layers: list[tuple[str, float]],
    mats: dict[str, openmc.Material],
) -> tuple[float, float]:
    """Compute areal mass [kg/m^2] and material cost [USD/m^2]."""
    mass_kg_m2 = 0.0
    cost_usd_m2 = 0.0
    for mat_key, thickness_cm in layers:
        layer_mass = mats[mat_key].density * thickness_cm * 10.0
        mass_kg_m2 += layer_mass
        cost_usd_m2 += layer_mass * EXP08_COST_USD_KG[mat_key]
    return mass_kg_m2, cost_usd_m2


def make_source(source_key: str) -> openmc.IndependentSource:
    """Create one of the four neutron source energy/angular distributions."""
    source = openmc.IndependentSource()
    source.particle = "neutron"

    if source_key == "dt_normal":
        source.space = openmc.stats.Point((-5.0, 0.0, 0.0))
        source.angle = openmc.stats.Monodirectional((1.0, 0.0, 0.0))
        source.energy = openmc.stats.Discrete([14.1e6], [1.0])
    elif source_key == "dt_iso_2pi":
        # 1e-3 cm standoff inside [-10, 0] void avoids grazing mu->0 void event caps.
        source.space = openmc.stats.Point((-1.0e-3, 0.0, 0.0))
        source.angle = openmc.stats.PolarAzimuthal(
            mu=openmc.stats.Uniform(0.0, 1.0),
            phi=openmc.stats.Uniform(0.0, 2.0 * np.pi),
            reference_uvw=(1.0, 0.0, 0.0),
            reference_vwu=(0.0, 1.0, 0.0),
        )
        source.energy = openmc.stats.Discrete([14.1e6], [1.0])
    elif source_key == "dd_normal":
        source.space = openmc.stats.Point((-5.0, 0.0, 0.0))
        source.angle = openmc.stats.Monodirectional((1.0, 0.0, 0.0))
        source.energy = openmc.stats.Discrete([2.45e6], [1.0])
    elif source_key == "watt_u235_normal":
        source.space = openmc.stats.Point((-5.0, 0.0, 0.0))
        source.angle = openmc.stats.Monodirectional((1.0, 0.0, 0.0))
        source.energy = openmc.stats.Watt(a=0.988e6, b=2.249e-6)
    else:
        raise ValueError(f"Unknown source_key: {source_key}")

    return source


def build_sensitivity_model(
    layers: list[tuple[str, float]],
    source_key: str,
    particles: int,
    batches: int,
    max_history_splits: int = 1_000,
    ww_generators: list[openmc.WeightWindowGenerator] | None = None,
    weight_windows: list[openmc.WeightWindows] | None = None,
) -> tuple[openmc.Model, float, float]:
    """Build 1D slab coupled neutron-photon model with custom chemistry and source."""
    mats = build_exp08_materials()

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
        x_pos += thickness_cm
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
    settings.particles = particles
    settings.batches = batches
    settings.max_history_splits = max_history_splits

    if ww_generators is not None:
        settings.weight_window_generators = ww_generators
    if weight_windows is not None:
        settings.weight_windows = weight_windows
        settings.weight_windows_on = True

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

    mass, cost = compute_mass_and_cost(layers, mats)
    model = openmc.Model(geometry, materials, settings, openmc.Tallies([n_tally, p_tally]))
    return model, mass, cost


def run_sensitivity_case(
    sim_id: int,
    sim_key: str,
    rear_lead_cm: float,
    mod_key: str,
    source_key: str,
    run_name: str,
    gen_particles: int,
    gen_batches: int,
    max_realizations: int,
    prod_particles: int,
    prod_batches: int,
    max_history_splits: int = 1_000,
    reuse_existing: bool = False,
) -> dict:
    """Generate multi-group MAGIC weight windows (or reuse statepoints) and score dose."""
    layers = make_hybrid_layers(rear_lead_cm, mod_key=mod_key, total_cm=TOTAL_THICKNESS_CM)
    total_cm = sum(t for _, t in layers)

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
        mass, cost = compute_mass_and_cost(layers, build_exp08_materials())
        sp_path = prod_sp_path
    else:
        openmc.reset_auto_ids()
        gen_dir.mkdir(parents=True, exist_ok=True)
        ww_gens = make_magic_generators(total_cm, max_realizations=max_realizations)
        gen_model, _, _ = build_sensitivity_model(
            layers,
            source_key=source_key,
            particles=gen_particles,
            batches=gen_batches,
            max_history_splits=max_history_splits,
            ww_generators=ww_gens,
        )
        t_gen0 = time.perf_counter()
        gen_model.run(cwd=gen_dir, output=False)
        gen_time_s = time.perf_counter() - t_gen0

        ww_file = gen_dir / "weight_windows.h5"
        if not ww_file.is_file():
            raise FileNotFoundError(f"Expected weight windows file not found: {ww_file}")

        openmc.reset_auto_ids()
        wws = openmc.WeightWindowsList.from_hdf5(ww_file)

        prod_dir.mkdir(parents=True, exist_ok=True)
        prod_model, mass, cost = build_sensitivity_model(
            layers,
            source_key=source_key,
            particles=prod_particles,
            batches=prod_batches,
            max_history_splits=max_history_splits,
            weight_windows=wws,
        )
        t_prod0 = time.perf_counter()
        sp_path = prod_model.run(cwd=prod_dir, output=False)
        prod_time_s = time.perf_counter() - t_prod0

    metrics = extract_dose_metrics(Path(sp_path), SLAB_AREA_CM2, DET_VOLUME_CM3, prod_time_s)
    tot_time_s = gen_time_s + prod_time_s
    rel_err = metrics["rel_err_pct"] / 100.0
    fom_e2e = (
        1.0 / ((rel_err ** 2) * tot_time_s)
        if (np.isfinite(rel_err) and rel_err > 0.0 and tot_time_s > 0.0)
        else 0.0
    )

    return {
        "sim_id": sim_id,
        "sim_key": sim_key,
        "config_label": format_config_label(layers),
        "source_label": SOURCE_DISPLAY_NAMES[source_key],
        "total_thickness_cm": total_cm,
        "ss316l_cm": layers[0][1],
        "moderator_key": mod_key,
        "moderator_cm": layers[1][1],
        "rear_lead_cm": round(rear_lead_cm, 6),
        "areal_mass_kg_m2": mass,
        "areal_cost_usd_m2": cost,
        "gen_histories": gen_particles * gen_batches,
        "prod_histories": prod_particles * prod_batches,
        **metrics,
        "ww_gen_time_s": gen_time_s,
        "total_time_s": tot_time_s,
        "fom_e2e": fom_e2e,
    }


def _unique_simulation_specs() -> list[dict]:
    """Return the 11 unique simulation definitions (shared baseline run once)."""
    return [
        {"sim_id": 1, "sim_key": "pb_0p0", "rear_lead_cm": 0.0, "mod_key": "bpe_5", "source_key": "dt_normal"},
        {"sim_id": 2, "sim_key": "pb_2p5", "rear_lead_cm": 2.5, "mod_key": "bpe_5", "source_key": "dt_normal"},
        {"sim_id": 3, "sim_key": "baseline", "rear_lead_cm": 5.0, "mod_key": "bpe_5", "source_key": "dt_normal"},
        {"sim_id": 4, "sim_key": "pb_10p0", "rear_lead_cm": 10.0, "mod_key": "bpe_5", "source_key": "dt_normal"},
        {"sim_id": 5, "sim_key": "mod_bpe0", "rear_lead_cm": 5.0, "mod_key": "bpe_0", "source_key": "dt_normal"},
        {"sim_id": 6, "sim_key": "mod_bpe1", "rear_lead_cm": 5.0, "mod_key": "bpe_1", "source_key": "dt_normal"},
        {"sim_id": 7, "sim_key": "mod_bpe15", "rear_lead_cm": 5.0, "mod_key": "bpe_15", "source_key": "dt_normal"},
        {"sim_id": 8, "sim_key": "mod_b4c", "rear_lead_cm": 5.0, "mod_key": "b4c", "source_key": "dt_normal"},
        {"sim_id": 9, "sim_key": "src_dt_iso2pi", "rear_lead_cm": 5.0, "mod_key": "bpe_5", "source_key": "dt_iso_2pi"},
        {"sim_id": 10, "sim_key": "src_dd_2p45", "rear_lead_cm": 5.0, "mod_key": "bpe_5", "source_key": "dd_normal"},
        {"sim_id": 11, "sim_key": "src_watt_u235", "rear_lead_cm": 5.0, "mod_key": "bpe_5", "source_key": "watt_u235_normal"},
    ]


def build_sweep_dataframe(sim_cache: dict[str, dict]) -> pd.DataFrame:
    """Assemble the 13-row A/B/C sweep table reusing the single baseline simulation."""
    sweep_map = [
        ("A", "pb_0p0", "0.0 cm Lead", False),
        ("A", "pb_2p5", "2.5 cm Lead", False),
        ("A", "baseline", "5.0 cm Lead (Base)", False),
        ("A", "pb_10p0", "10.0 cm Lead", False),
        ("B", "mod_bpe0", "0% BPE", False),
        ("B", "mod_bpe1", "1% BPE", False),
        ("B", "baseline", "5% BPE (Base)", True),
        ("B", "mod_bpe15", "15% BPE", False),
        ("B", "mod_b4c", "Sintered B4C", False),
        ("C", "baseline", "14.1 MeV D-T Normal", True),
        ("C", "src_dt_iso2pi", "14.1 MeV D-T Iso 2pi", False),
        ("C", "src_dd_2p45", "2.45 MeV D-D Normal", False),
        ("C", "src_watt_u235", "Watt U-235 Fission", False),
    ]

    base = sim_cache["baseline"]
    base_dose = float(base["total_uSv_hr"])
    base_mass = float(base["areal_mass_kg_m2"])
    base_cost = float(base["areal_cost_usd_m2"])

    rows = []
    for sweep, key, variant_label, reused_base in sweep_map:
        rec = dict(sim_cache[key])
        dose = float(rec["total_uSv_hr"])
        rec.update({
            "sweep": sweep,
            "reused_baseline": reused_base,
            "variant_label": variant_label,
            "dose_ratio_vs_baseline": (dose / base_dose) if base_dose > 0.0 else np.nan,
            "mass_ratio_vs_baseline": float(rec["areal_mass_kg_m2"]) / base_mass,
            "cost_ratio_vs_baseline": float(rec["areal_cost_usd_m2"]) / base_cost,
        })
        rows.append(rec)

    return pd.DataFrame(rows)[CSV_COLUMNS]


def _format_dose_tag(val: float) -> str:
    if val >= 100.0:
        return f"{val:,.0f}"
    if val >= 1.0:
        return f"{val:.1f}"
    if val >= 0.01:
        return f"{val:.2f}"
    return f"{val:.1e}"


def plot_sensitivity(df: pd.DataFrame, out_file: Path) -> None:
    """Create 220-DPI 3-panel sensitivity figure across Sweeps A, B, and C."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.8, 5.8))

    # --- Panel A: Dose Rate & Gamma Fraction vs Rear Lead Thickness ---
    sub_a = df[df["sweep"] == "A"].sort_values("rear_lead_cm")
    x_a = sub_a["rear_lead_cm"].to_numpy()
    y_a = sub_a["total_uSv_hr"].to_numpy()
    e_a = sub_a["total_err"].to_numpy()
    g_a = sub_a["gamma_frac_pct"].to_numpy()

    y_a_pos = np.where(y_a > 0.0, y_a, SMOKE_FLOOR_USV_HR)
    low_a = np.minimum(e_a, 0.90 * y_a_pos)

    ax1.errorbar(
        x_a,
        y_a_pos,
        yerr=[low_a, e_a],
        color="#1d4ed8",
        marker="o",
        linewidth=2.1,
        markersize=6.5,
        capsize=4,
        label="Total Dose Rate [µSv/hr]",
    )
    base_a = sub_a[sub_a["sim_key"] == "baseline"]
    if not base_a.empty:
        bx = float(base_a.iloc[0]["rear_lead_cm"])
        by = max(float(base_a.iloc[0]["total_uSv_hr"]), SMOKE_FLOOR_USV_HR)
        ax1.scatter([bx], [by], s=120, facecolors="none", edgecolors="#16a34a", linewidths=2.2, zorder=5)
        ax1.annotate(
            f"Base: {by:.1f} µSv/hr",
            xy=(bx, by),
            xytext=(bx + 0.35, by * 1.35),
            fontsize=8.2,
            fontweight="bold",
            color="#15803d",
        )

    ax1.axhline(
        NRC_OCC_LIMIT_USV_HR,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.5,
        label="NRC Occ. (25 µSv/hr)",
    )
    ax1.set_yscale("log")
    ax1.set_xticks(x_a)
    ax1.set_xlim(-0.8, 10.8)
    ax1.set_xlabel("Rear Lead Cap Thickness [cm]", fontsize=10.5)
    ax1.set_ylabel("Total Dose Rate [µSv/hr]", fontsize=10.5, color="#1d4ed8")
    ax1.set_title("A. Rear Lead Cap Sweep (105 cm, 35% BPE)", fontsize=10.6)
    ax1.grid(True, which="both", linestyle="--", alpha=0.30)

    ax1_g = ax1.twinx()
    ax1_g.plot(
        x_a,
        g_a,
        color="#d97706",
        marker="s",
        linestyle="-.",
        linewidth=1.9,
        markersize=5.8,
        label="Gamma Fraction [%]",
    )
    ax1_g.set_ylim(0.0, 100.0)
    ax1_g.set_ylabel("Gamma Dose Share [%]", fontsize=10.5, color="#b45309")

    h1, l1 = ax1.get_legend_handles_labels()
    h1g, l1g = ax1_g.get_legend_handles_labels()
    ax1.legend(h1 + h1g, l1 + l1g, loc="upper right", fontsize=8.0, frameon=True)

    # --- Panel B: Dose Rate & Material Cost across Moderator Chemistry ---
    sub_b = df[df["sweep"] == "B"].reset_index(drop=True)
    x_b = np.arange(len(sub_b))
    w_b = 0.36
    y_b_raw = sub_b["total_uSv_hr"].to_numpy()
    e_b = sub_b["total_err"].to_numpy()
    c_b = sub_b["areal_cost_usd_m2"].to_numpy()
    y_b = np.where(y_b_raw > 0.0, y_b_raw, SMOKE_FLOOR_USV_HR)
    low_b = np.minimum(e_b, 0.90 * y_b)

    ax2_c = ax2.twinx()
    bars_d = ax2.bar(
        x_b - w_b / 2.0,
        y_b,
        width=w_b,
        color=["#2563eb" if k != "baseline" else "#16a34a" for k in sub_b["sim_key"]],
        edgecolor="#1e293b",
        alpha=0.88,
        label="Total Dose Rate [µSv/hr]",
    )
    ax2.errorbar(
        x_b - w_b / 2.0,
        y_b,
        yerr=[low_b, e_b],
        fmt="none",
        ecolor="#0f172a",
        elinewidth=1.2,
        capsize=3,
    )
    bars_c = ax2_c.bar(
        x_b + w_b / 2.0,
        c_b,
        width=w_b,
        color="#f59e0b",
        edgecolor="#1e293b",
        hatch="//",
        alpha=0.85,
        label="Shield Material Cost [USD/m²]",
    )
    line_occ_b = ax2.axhline(
        NRC_OCC_LIMIT_USV_HR,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.4,
        label="NRC Occ. (25 µSv/hr)",
    )

    ax2.set_yscale("log")
    ax2_c.set_yscale("log")
    d_max_b = max(float(np.max(y_b + e_b)), NRC_OCC_LIMIT_USV_HR * 2.0)
    d_min_b = min(float(np.min(y_b)), 1.0) * 0.45
    ax2.set_ylim(max(d_min_b, 1e-5), d_max_b * 4.5)
    ax2_c.set_ylim(5_000.0, max(float(np.max(c_b)), 1e4) * 3.5)

    for bar, d_raw, d_plot, err_val in zip(bars_d, y_b_raw, y_b, e_b):
        txt = "0 (smoke)" if d_raw <= 0.0 else _format_dose_tag(d_raw)
        y_txt = d_plot * 1.18 if d_raw <= 0.0 else (d_plot + err_val) * 1.12
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#1e3a8a",
        )
    for bar, cost_val in zip(bars_c, c_b):
        ax2_c.text(
            bar.get_x() + bar.get_width() / 2.0,
            cost_val * 1.15,
            f"${cost_val / 1e3:.1f}k",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#92400e",
        )

    ax2.set_xticks(x_b)
    ax2.set_xticklabels(sub_b["variant_label"], fontsize=8.4)
    ax2.set_ylabel("Total Dose Rate [µSv/hr]", fontsize=10.5, color="#1d4ed8")
    ax2_c.set_ylabel("Shield Material Cost [USD/m²]", fontsize=10.5, color="#b45309")
    ax2_c.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v / 1e3:,.0f}k"))
    ax2.set_title("B. Moderator Chemistry (63.25 / 36.75 / 5.0 cm)", fontsize=10.6)
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.28)
    ax2.legend(
        handles=[
            Patch(facecolor="#2563eb", edgecolor="#1e293b", label="Dose Rate [µSv/hr]"),
            Patch(facecolor="#16a34a", edgecolor="#1e293b", label="Baseline (5% BPE)"),
            Patch(facecolor="#f59e0b", edgecolor="#1e293b", hatch="//", label="Material Cost [USD/m²]"),
            line_occ_b,
        ],
        loc="upper left",
        fontsize=7.8,
        frameon=True,
    )

    # --- Panel C: Log-Scale Dose Rate across Source Regimes ---
    sub_c = df[df["sweep"] == "C"].reset_index(drop=True)
    x_c = np.arange(len(sub_c))
    y_c_raw = sub_c["total_uSv_hr"].to_numpy()
    e_c = sub_c["total_err"].to_numpy()
    g_c = sub_c["gamma_frac_pct"].to_numpy()
    is_zero = y_c_raw <= 0.0
    y_c = np.where(is_zero, SMOKE_FLOOR_USV_HR, y_c_raw)
    low_c = np.minimum(e_c, 0.90 * y_c)

    bar_colors_c = ["#16a34a", "#0284c7", "#7c3aed", "#dc2626"]
    bars_src = ax3.bar(x_c, y_c, width=0.52, color=bar_colors_c, edgecolor="#1e293b", alpha=0.88)
    for bar, zf in zip(bars_src, is_zero):
        if zf:
            bar.set_hatch("..")
            bar.set_alpha(0.35)

    nz = ~is_zero
    if np.any(nz):
        ax3.errorbar(
            x_c[nz],
            y_c[nz],
            yerr=[low_c[nz], e_c[nz]],
            fmt="none",
            ecolor="#0f172a",
            elinewidth=1.4,
            capsize=4,
        )

    ax3.axhline(
        NRC_OCC_LIMIT_USV_HR,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.5,
        label="NRC Occ. (25 µSv/hr)",
    )
    ax3.axhline(
        NRC_PUB_2000_LIMIT_USV_HR,
        color="#0369a1",
        linestyle=":",
        linewidth=1.6,
        label="NRC Public (0.50 µSv/hr)",
    )
    ax3.set_yscale("log")
    c_max = max(float(np.max(y_c + e_c)), NRC_OCC_LIMIT_USV_HR * 2.0)
    c_min = min(float(np.min(y_c)), NRC_PUB_2000_LIMIT_USV_HR * 0.2) * 0.35
    ax3.set_ylim(max(c_min, 1e-5), c_max * 5.5)

    for bar, d_raw, d_plot, err_val, gf in zip(bars_src, y_c_raw, y_c, e_c, g_c):
        txt = "0 (smoke)" if d_raw <= 0.0 else f"{_format_dose_tag(d_raw)} µSv/hr\n({gf:.0f}% γ)"
        y_txt = d_plot * 1.25 if d_raw <= 0.0 else (d_plot + err_val) * 1.15
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_txt,
            txt,
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color="#0f172a",
        )

    c_tick_labels = [lbl.replace(" D-", "\nD-").replace(" Fission", "\nFission") for lbl in sub_c["variant_label"]]
    ax3.set_xticks(x_c)
    ax3.set_xticklabels(c_tick_labels, fontsize=8.4)
    ax3.set_ylabel("Total Dose Rate [µSv/hr]", fontsize=10.5)
    ax3.set_title("C. Source Energy & Angle Robustness (105 cm Hybrid)", fontsize=10.6)
    ax3.grid(axis="y", which="both", linestyle="--", alpha=0.28)
    ax3.legend(loc="upper right", fontsize=8.0, frameon=True)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    plt.close(fig)


def _print_sim_line(row: dict) -> None:
    """Print one concise status line per unique OpenMC simulation."""
    print(
        f"[{row['sim_id']:2d}/11] {row['sim_key']:13s} | {row['config_label']:33s} | "
        f"{row['source_label']:25s} | Dose={row['total_uSv_hr']:8.3f}+/-{row['total_err']:6.3f} uSv/hr "
        f"(Err={row['rel_err_pct']:5.2f}%, Gamma={row['gamma_frac_pct']:4.1f}%) | "
        f"Gen={row['ww_gen_time_s']:5.1f}s Prod={row['runtime_s']:5.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 08: 105 cm Hybrid Shield Sensitivity Study")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (2,000 x 2 batches, 1 MAGIC iter)")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figure from existing CSV")
    args = parser.parse_args()

    out_data = Path("runs/smoke_out") if args.smoke else Path("data")
    out_fig = Path("runs/smoke_out") if args.smoke else Path("figures")
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    csv_path = out_data / "exp08_hybrid_sensitivity.csv"
    fig_path = out_fig / "exp08_hybrid_sensitivity.png"

    if args.plot_only:
        df = pd.read_csv(csv_path)
        plot_sensitivity(df, fig_path)
        print(f"Plot regenerated: {fig_path}")
        return

    if args.smoke:
        gp, gb, mr, pp, pb = 2_000, 2, 1, 2_000, 2
    else:
        gp, gb, mr, pp, pb = 25_000, 14, 14, 50_000, 20

    prefix = "exp08_smoke_" if args.smoke else "exp08_"
    sim_cache: dict[str, dict] = {}
    for spec in _unique_simulation_specs():
        row = run_sensitivity_case(
            sim_id=spec["sim_id"],
            sim_key=spec["sim_key"],
            rear_lead_cm=spec["rear_lead_cm"],
            mod_key=spec["mod_key"],
            source_key=spec["source_key"],
            run_name=f"{prefix}s{spec['sim_id']:02d}_{spec['sim_key']}",
            gen_particles=gp,
            gen_batches=gb,
            max_realizations=mr,
            prod_particles=pp,
            prod_batches=pb,
            max_history_splits=1_000,
            reuse_existing=not args.smoke,
        )
        sim_cache[spec["sim_key"]] = row
        _print_sim_line(row)

    df = build_sweep_dataframe(sim_cache)
    if not np.allclose(df["total_thickness_cm"], TOTAL_THICKNESS_CM, atol=1e-6):
        raise AssertionError("All runs must sum to exactly 105.0 cm")
    if not args.smoke and not np.all(df["total_uSv_hr"] > 0.0):
        raise AssertionError("Production sweep produced non-positive total dose")

    df.to_csv(csv_path, index=False)
    plot_sensitivity(df, fig_path)
    print(f"Saved: {csv_path}, {fig_path}")


if __name__ == "__main__":
    main()

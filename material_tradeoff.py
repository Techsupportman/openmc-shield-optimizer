"""
Experiment 04: Material Trade-Off Study (Lead vs. Tungsten vs. SS316L + BPE)
Evaluates 60 cm compact 14.1 MeV D-T fusion shields in the Metal -> BPE layout
across metal volume fractions (0%, 15%, 30%, 50%, 70%) and computes dual Pareto
frontiers: Dose Rate vs. Areal Mass [kg/m^2] and Dose Rate vs. Cost [$/m^2].
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import openmc


# Reference industrial bulk material costs [USD / kg]
MATERIAL_COST_USD_KG = {
    "bpe": 6.00,       # 5 wt% Borated HDPE sheet
    "lead": 2.50,      # Industrial lead plate/brick
    "ss316l": 4.50,    # 316L stainless steel plate
    "tungsten": 55.00, # Sintered tungsten plate
}


def build_all_materials() -> dict[str, openmc.Material]:
    """Define BPE, Lead, SS316L, Tungsten, and Air."""
    # 1. 5 wt% Borated HDPE
    bpe = openmc.Material(name="Borated HDPE (5 wt% B)")
    bpe.set_density("g/cm3", 0.95)
    bpe.add_element("H", 0.95 * 0.1437, "wo")
    bpe.add_element("C", 0.95 * 0.8563, "wo")
    bpe.add_element("B", 0.05, "wo")
    bpe.add_s_alpha_beta("c_H_in_CH2")

    # 2. Lead
    lead = openmc.Material(name="Lead")
    lead.set_density("g/cm3", 11.34)
    lead.add_element("Pb", 1.0, "wo")

    # 3. Stainless Steel 316L (standard nominal wt% composition)
    ss316l = openmc.Material(name="SS316L")
    ss316l.set_density("g/cm3", 8.00)
    ss316l.add_element("Fe", 0.6572, "wo")
    ss316l.add_element("Cr", 0.1700, "wo")
    ss316l.add_element("Ni", 0.1200, "wo")
    ss316l.add_element("Mo", 0.0250, "wo")
    ss316l.add_element("Mn", 0.0200, "wo")
    ss316l.add_element("Si", 0.0075, "wo")
    ss316l.add_element("C", 0.0003, "wo")

    # 4. Tungsten
    tungsten = openmc.Material(name="Tungsten")
    tungsten.set_density("g/cm3", 19.30)
    tungsten.add_element("W", 1.0, "wo")

    # 5. Air (detector)
    air = openmc.Material(name="Air")
    air.set_density("g/cm3", 0.001205)
    air.add_element("N", 0.78, "ao")
    air.add_element("O", 0.21, "ao")
    air.add_element("Ar", 0.01, "ao")

    return {
        "bpe": bpe,
        "lead": lead,
        "ss316l": ss316l,
        "tungsten": tungsten,
        "air": air,
    }


def run_material_case(
    layers: list[tuple[str, float]],
    run_name: str,
    particles: int = 30_000,
    batches: int = 10,
    source_flux_n_cm2_s: float = 1e6,
) -> dict:
    """Run coupled neutron-photon OpenMC simulation and compute dose, mass, and cost."""
    openmc.reset_auto_ids()
    mats = build_all_materials()

    half_width = 50.0  # cm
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
        layer_mass_kg_m2 = mat.density * thickness_cm * 10.0
        areal_mass_kg_m2 += layer_mass_kg_m2
        areal_cost_usd_m2 += layer_mass_kg_m2 * MATERIAL_COST_USD_KG[mat_key]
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

    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    model = openmc.Model(geometry, materials, settings, tallies)
    sp_path = model.run(cwd=run_dir, output=False)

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
    rel_err_pct = 100.0 * tot_err / tot_uSv_hr if tot_uSv_hr > 0.0 else np.nan
    gamma_frac_pct = 100.0 * p_uSv_hr / tot_uSv_hr if tot_uSv_hr > 0.0 else 0.0

    return {
        "areal_mass_kg_m2": areal_mass_kg_m2,
        "areal_cost_usd_m2": areal_cost_usd_m2,
        "neutron_uSv_hr": n_uSv_hr,
        "neutron_err": n_err,
        "photon_uSv_hr": p_uSv_hr,
        "photon_err": p_err,
        "total_uSv_hr": tot_uSv_hr,
        "total_err": tot_err,
        "rel_err_pct": rel_err_pct,
        "gamma_frac_pct": gamma_frac_pct,
    }


def find_pareto_front(df: pd.DataFrame, x_col: str, y_col: str = "total_uSv_hr") -> pd.DataFrame:
    """Return non-dominated rows minimizing both x_col and y_col."""
    sorted_df = df.sort_values(x_col).reset_index(drop=True)
    pareto_rows = []
    best_y = np.inf
    for _, row in sorted_df.iterrows():
        if row[y_col] < best_y:
            pareto_rows.append(row)
            best_y = row[y_col]
    return pd.DataFrame(pareto_rows)


def plot_tradeoff(
    df: pd.DataFrame,
    pareto_mass: pd.DataFrame,
    pareto_cost: pd.DataFrame,
    out_file: Path,
):
    """Plot 2-panel comparison: (A) Dose vs. Areal Mass, (B) Dose vs. Material Cost."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5))

    styles = {
        "Pure BPE": {"color": "#10b981", "marker": "D", "ls": "none"},
        "Lead -> BPE": {"color": "#3b82f6", "marker": "s", "ls": "-"},
        "SS316L -> BPE": {"color": "#f59e0b", "marker": "o", "ls": "-"},
        "Tungsten -> BPE": {"color": "#8b5cf6", "marker": "^", "ls": "-"},
    }

    for family, st in styles.items():
        sub = df[df["family"] == family].sort_values("metal_frac")
        # Panel A: Mass
        ax1.errorbar(
            sub["areal_mass_kg_m2"],
            sub["total_uSv_hr"],
            yerr=sub["total_err"],
            fmt=st["marker"],
            linestyle=st["ls"],
            color=st["color"],
            markersize=7.5,
            linewidth=1.8,
            capsize=3,
            label=family,
        )
        # Panel B: Cost
        ax2.errorbar(
            sub["areal_cost_usd_m2"],
            sub["total_uSv_hr"],
            yerr=sub["total_err"],
            fmt=st["marker"],
            linestyle=st["ls"],
            color=st["color"],
            markersize=7.5,
            linewidth=1.8,
            capsize=3,
            label=family,
        )

    # Overlay Pareto frontiers
    ax1.plot(
        pareto_mass["areal_mass_kg_m2"],
        pareto_mass["total_uSv_hr"],
        color="#111827",
        linestyle="--",
        linewidth=2.0,
        label="Mass Pareto Front",
        zorder=5,
    )
    ax2.plot(
        pareto_cost["areal_cost_usd_m2"],
        pareto_cost["total_uSv_hr"],
        color="#111827",
        linestyle="--",
        linewidth=2.0,
        label="Cost Pareto Front",
        zorder=5,
    )

    ax1.set_yscale("log")
    ax1.set_xlabel("Shield Areal Mass [kg/m²]", fontsize=11)
    ax1.set_ylabel("Total Effective Dose Rate [µSv/hr] (log scale)", fontsize=11)
    ax1.set_title("A. 60 cm Shield: Dose Rate vs. Areal Mass", fontsize=11.5)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Shield Material Cost [USD/m²] (log scale)", fontsize=11)
    ax2.set_ylabel("Total Effective Dose Rate [µSv/hr] (log scale)", fontsize=11)
    ax2.set_title("B. 60 cm Shield: Dose Rate vs. Material Cost", fontsize=11.5)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    print(f"\nSaved figure to {out_file}")


def main():
    Path("data").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    total_cm = 60.0
    metal_fractions = [0.15, 0.30, 0.50, 0.70]
    metals = [
        ("lead", "Lead -> BPE"),
        ("ss316l", "SS316L -> BPE"),
        ("tungsten", "Tungsten -> BPE"),
    ]

    cases = [{"family": "Pure BPE", "metal": "none", "metal_frac": 0.0, "layers": [("bpe", total_cm)]}]
    for m_key, family_label in metals:
        for f_m in metal_fractions:
            m_cm = round(total_cm * f_m, 2)
            bpe_cm = round(total_cm - m_cm, 2)
            cases.append({
                "family": family_label,
                "metal": m_key,
                "metal_frac": f_m,
                "layers": [(m_key, m_cm), ("bpe", bpe_cm)],
            })

    rows = []
    print(f"Running Experiment 04 ({len(cases)} coupled neutron-photon simulations at 60 cm)...")
    for idx, c in enumerate(cases, start=1):
        run_name = f"exp04_{idx:02d}_{c['metal']}_{int(c['metal_frac']*100)}pct"
        res = run_material_case(c["layers"], run_name=run_name)
        res["run"] = idx
        res["family"] = c["family"]
        res["metal"] = c["metal"]
        res["metal_frac_pct"] = int(c["metal_frac"] * 100)
        res["metal_frac"] = c["metal_frac"]
        rows.append(res)

        print(
            f"[{idx:2d}/{len(cases)}] {c['family']:15s} | Metal={res['metal_frac_pct']:2d}% | "
            f"Mass={res['areal_mass_kg_m2']:6.0f} kg/m² | Cost=${res['areal_cost_usd_m2']:8,.0f}/m² | "
            f"Dose={res['total_uSv_hr']:8.1f} µSv/hr (±{res['rel_err_pct']:4.2f}%, Gamma={res['gamma_frac_pct']:4.1f}%)"
        )

    df = pd.DataFrame(rows)
    csv_path = Path("data/exp04_material_tradeoff.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw results to {csv_path}")

    pareto_mass = find_pareto_front(df, x_col="areal_mass_kg_m2")
    pareto_cost = find_pareto_front(df, x_col="areal_cost_usd_m2")

    cols = ["run", "family", "metal_frac_pct", "areal_mass_kg_m2", "areal_cost_usd_m2", "total_uSv_hr", "rel_err_pct", "gamma_frac_pct"]
    print("\n=== MASS PARETO FRONTIER ===")
    print(pareto_mass[cols].to_string(index=False))

    print("\n=== COST PARETO FRONTIER ===")
    print(pareto_cost[cols].to_string(index=False))

    plot_tradeoff(df, pareto_mass, pareto_cost, Path("figures/exp04_material_tradeoff.png"))


if __name__ == "__main__":
    main()
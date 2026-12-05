"""
Multi-Layer Neutron + Secondary Gamma Radiation Shielding Simulator (OpenMC)
Compares ICRP-116 biological effective dose rates across layered shield designs.
"""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import openmc


def build_materials() -> dict[str, openmc.Material]:
    """Define shielding and detector materials."""
    # 1. 5 wt% Borated High-Density Polyethylene (BPE)
    # HDPE (CH2) is 85.63 wt% C, 14.37 wt% H -> scaled by 0.95 for 5 wt% natural Boron
    bpe = openmc.Material(name="Borated HDPE (5 wt% B)")
    bpe.set_density("g/cm3", 0.95)
    bpe.add_element("H", 0.95 * 0.1437, "wo")
    bpe.add_element("C", 0.95 * 0.8563, "wo")
    bpe.add_element("B", 0.05, "wo")
    # Thermal neutron scattering law S(alpha, beta) for hydrogen bound in polyethylene
    bpe.add_s_alpha_beta("c_H_in_CH2")

    # 2. Lead (high-Z gamma-ray attenuator)
    lead = openmc.Material(name="Lead")
    lead.set_density("g/cm3", 11.34)
    lead.add_element("Pb", 1.0, "wo")

    # 3. Air (detector scoring region)
    air = openmc.Material(name="Air")
    air.set_density("g/cm3", 0.001205)
    air.add_element("N", 0.78, "ao")
    air.add_element("O", 0.21, "ao")
    air.add_element("Ar", 0.01, "ao")

    return {"bpe": bpe, "lead": lead, "air": air}


def run_shield_simulation(
    layers: list[tuple[str, float]],
    run_name: str,
    particles: int = 50_000,
    batches: int = 20,
    source_flux_n_cm2_s: float = 1e6,
) -> dict:
    """
    Build and run a 1D infinite-slab coupled neutron-photon OpenMC model.

    Parameters
    ----------
    layers : list of (material_key, thickness_cm)
        Ordered shield layers from source side (x=0) to detector side.
    run_name : str
        Subdirectory name for OpenMC XML/HDF5 output files.
    particles : int
        Neutron histories per batch.
    batches : int
        Number of fixed-source batches (for statistical uncertainty).
    source_flux_n_cm2_s : float
        Reference incident neutron flux [n / (cm^2 * s)] for dose-rate scaling.
    """
    mats = build_materials()

    # Cross-sectional slab dimensions (reflective y/z => infinite 1D slab)
    half_width = 50.0  # cm -> 100 x 100 cm^2 face
    slab_area_cm2 = (2.0 * half_width) ** 2
    det_thickness_cm = 10.0
    det_volume_cm3 = slab_area_cm2 * det_thickness_cm

    ymin = openmc.YPlane(-half_width, boundary_type="reflective")
    ymax = openmc.YPlane(half_width, boundary_type="reflective")
    zmin = openmc.ZPlane(-half_width, boundary_type="reflective")
    zmax = openmc.ZPlane(half_width, boundary_type="reflective")
    transverse = +ymin & -ymax & +zmin & -zmax

    # Source vacuum gap: x in [-10, 0]
    x_min = openmc.XPlane(-10.0, boundary_type="vacuum")
    x_prev = openmc.XPlane(0.0)
    cells = [openmc.Cell(name="source_gap", region=+x_min & -x_prev & transverse)]

    # Shield layers starting at x = 0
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
        # Convert g/cm^3 * cm = g/cm^2 -> * 10 = kg/m^2
        areal_mass_kg_m2 += mat.density * thickness_cm * 10.0
        x_prev = x_next

    # Detector scoring cell behind the shield
    x_det_end = openmc.XPlane(x_pos + det_thickness_cm, boundary_type="vacuum")
    det_cell = openmc.Cell(
        name="detector",
        fill=mats["air"],
        region=+x_prev & -x_det_end & transverse,
    )
    cells.append(det_cell)

    geometry = openmc.Geometry(cells)
    materials = openmc.Materials(list(used_materials))

    # Fixed-source 14.1 MeV D-T fusion neutron beam along +x
    source = openmc.IndependentSource()
    source.space = openmc.stats.Point((-5.0, 0.0, 0.0))
    source.angle = openmc.stats.Monodirectional((1.0, 0.0, 0.0))
    source.energy = openmc.stats.Discrete([14.1e6], [1.0])
    source.particle = "neutron"

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.photon_transport = True  # Essential for secondary capture gammas
    settings.source = source
    settings.particles = particles
    settings.batches = batches

    # ICRP-116 Effective Dose Conversion Coefficients (Anterior-Posterior geometry)
    # Returns energy [eV] and dose_coeffs [pSv * cm^2]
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

    # Run inside an isolated directory so XML/HDF5 outputs don't collide
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = openmc.Model(geometry, materials, settings, tallies)
    sp_path = model.run(cwd=run_dir, output=False)

    # Unit conversion:
    # OpenMC flux tally with EnergyFunctionFilter [pSv*cm^2] has units:
    #   [pSv * cm^3 / source_particle]
    # Divide by detector volume [cm^3] -> [pSv / source_particle]
    # Multiply by total source rate S = flux * slab_area [particles/s],
    #   1e-6 [uSv / pSv], and 3600 [s / hr] -> [uSv / hr]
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

    return {
        "name": run_name,
        "areal_mass_kg_m2": areal_mass_kg_m2,
        "neutron_uSv_hr": n_uSv_hr,
        "neutron_err": n_err,
        "photon_uSv_hr": p_uSv_hr,
        "photon_err": p_err,
        "total_uSv_hr": tot_uSv_hr,
        "total_err": tot_err,
    }


def plot_comparison(results: list[dict], out_file: str = "shield_comparison.png"):
    """Create a publication-style stacked bar chart of neutron vs. gamma dose."""
    labels = [r["name"] for r in results]
    n_vals = np.array([r["neutron_uSv_hr"] for r in results])
    p_vals = np.array([r["photon_uSv_hr"] for r in results])
    tot_errs = np.array([r["total_err"] for r in results])

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    ax.bar(x, n_vals, width=0.5, label="Primary Neutrons", color="#2563eb")
    ax.bar(
        x,
        p_vals,
        width=0.5,
        bottom=n_vals,
        yerr=tot_errs,
        capsize=5,
        label="Secondary Photons (Gammas)",
        color="#f59e0b",
    )

    ax.set_ylabel("Effective Dose Rate [µSv/hr]")
    ax.set_title("14.1 MeV Fusion Neutron Shielding: Layer Order Comparison (40 cm Total)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    print(f"\nSaved plot to {out_file}")


def main():
    configs = [
        ("BPE (30cm) -> Lead (10cm)", [("bpe", 30.0), ("lead", 10.0)]),
        ("Lead (10cm) -> BPE (30cm)", [("lead", 10.0), ("bpe", 30.0)]),
    ]

    results = []
    print("Running OpenMC coupled neutron-photon simulations...")
    for label, layers in configs:
        folder = label.lower().replace(" ", "_").replace("->", "to").replace("(", "").replace(")", "")
        res = run_shield_simulation(layers, run_name=folder)
        res["name"] = label
        results.append(res)

        print(f"\n--- {label} (Areal Mass: {res['areal_mass_kg_m2']:.1f} kg/m^2) ---")
        print(f"  Neutron Dose: {res['neutron_uSv_hr']:10.2f} +/- {res['neutron_err']:6.2f} uSv/hr")
        print(f"  Gamma Dose:   {res['photon_uSv_hr']:10.2f} +/- {res['photon_err']:6.2f} uSv/hr")
        print(f"  TOTAL Dose:   {res['total_uSv_hr']:10.2f} +/- {res['total_err']:6.2f} uSv/hr")

    plot_comparison(results)


if __name__ == "__main__":
    main()

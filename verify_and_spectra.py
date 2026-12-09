"""
Experiment 05: Verification, 1/sqrt(N) Convergence & Neutron Energy Spectra (OpenMC 0.16.0)
Part A.1: Pure Fe and Pure Pb 14.1 MeV fast-neutron attenuation (10, 20, 30 cm)
          vs. analytical ENDF/B-VIII.0 removal cross-section (Sigma_R) estimates.
Part A.2: 1/sqrt(N) relative error convergence (1e4, 1e5, 1e6 histories) on
          40 cm Lead (10 cm) -> BPE (30 cm) shield.
Part B:   60-bin log-spaced neutron energy spectra (1e-2 eV to 15.0 MeV) behind
          the 30 cm front layer and in the 10 cm rear Air detector for 60 cm
          Pure BPE, Lead 30->BPE 30, SS316L 30->BPE 30, and Tungsten 30->BPE 30.
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import openmc
import openmc.data
import pandas as pd

from material_tradeoff import build_all_materials

SOURCE_FLUX_N_CM2_S = 1.0e6
HALF_WIDTH_CM = 50.0
SLAB_AREA_CM2 = (2.0 * HALF_WIDTH_CM) ** 2
SOURCE_RATE_N_S = SOURCE_FLUX_N_CM2_S * SLAB_AREA_CM2
DET_THICKNESS_CM = 10.0
MID_PROBE_THICKNESS_CM = 0.1


def get_exp05_materials() -> dict[str, openmc.Material]:
    """Reuse Experiment 04 materials and add pure Iron (7.874 g/cm^3)."""
    mats = build_all_materials()
    iron = openmc.Material(name="Pure Iron")
    iron.set_density("g/cm3", 7.874)
    iron.add_element("Fe", 1.0, "wo")
    mats["iron"] = iron
    return mats


def _mean_lab_cosine(ang, energy_ev: float, atomic_weight_ratio: float) -> float:
    """Evaluate mean lab elastic scattering cosine <mu_L> at energy_ev."""
    energies = np.asarray(ang.energy, dtype=float)
    idx = int(np.searchsorted(energies, energy_ev, side="right")) - 1
    idx = max(0, min(idx, len(energies) - 1))

    def _mu_from_dist(dist) -> float:
        x = np.asarray(dist.x, dtype=float)
        p = np.asarray(dist.p, dtype=float)
        mu_lab = (1.0 + atomic_weight_ratio * x) / np.sqrt(
            1.0 + atomic_weight_ratio**2 + 2.0 * atomic_weight_ratio * x
        )
        return float(np.trapezoid(mu_lab * p, x))

    mu0 = _mu_from_dist(ang.mu[idx])
    if idx + 1 < len(energies) and energies[idx + 1] > energies[idx]:
        frac = (energy_ev - energies[idx]) / (energies[idx + 1] - energies[idx])
        frac = float(np.clip(frac, 0.0, 1.0))
        mu1 = _mu_from_dist(ang.mu[idx + 1])
        return (1.0 - frac) * mu0 + frac * mu1
    return mu0


def compute_analytical_sigma_r(mat: openmc.Material, energy_ev: float = 14.1e6) -> dict[str, float]:
    """Compute macroscopic total, nonelastic, and transport-corrected Sigma_R [1/cm]."""
    lib = openmc.data.DataLibrary.from_xml(openmc.config["cross_sections"])
    sig_t = 0.0
    sig_el = 0.0
    mu_sig_el = 0.0

    for nuc, adens in mat.get_nuclide_atom_densities().items():
        inc = openmc.data.IncidentNeutron.from_hdf5(lib.get_by_material(nuc)["path"])
        temp = inc.temperatures[0]
        st = float(inc[1].xs[temp](energy_ev))
        se = float(inc[2].xs[temp](energy_ev))
        ang = inc[2].products[0].distribution[0].angle
        mu_bar = _mean_lab_cosine(ang, energy_ev, inc.atomic_weight_ratio)
        sig_t += adens * st
        sig_el += adens * se
        mu_sig_el += adens * se * mu_bar

    return {
        "sigma_t_cm1": sig_t,
        "sigma_nonel_cm1": sig_t - sig_el,
        "sigma_r_cm1": sig_t - mu_sig_el,
    }


def _make_base_slab(
    layers: list[tuple[str, float]],
    particles: int,
    batches: int,
    insert_mid_probe_after_layer0: bool = False,
) -> tuple[openmc.Geometry, openmc.Materials, openmc.Settings, dict]:
    """Build 1D reflective infinite-slab geometry, materials, and fixed-source settings."""
    mats = get_exp05_materials()

    ymin = openmc.YPlane(-HALF_WIDTH_CM, boundary_type="reflective")
    ymax = openmc.YPlane(HALF_WIDTH_CM, boundary_type="reflective")
    zmin = openmc.ZPlane(-HALF_WIDTH_CM, boundary_type="reflective")
    zmax = openmc.ZPlane(HALF_WIDTH_CM, boundary_type="reflective")
    transverse = +ymin & -ymax & +zmin & -zmax

    x_min = openmc.XPlane(-10.0, boundary_type="vacuum")
    x_prev = openmc.XPlane(0.0)
    cells = [openmc.Cell(name="source_gap", region=+x_min & -x_prev & transverse)]

    x_pos = 0.0
    used_materials = {mats["air"]}
    mid_cell = None
    slab_end_surface = None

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
        slab_end_surface = x_next
        x_prev = x_next

        if insert_mid_probe_after_layer0 and i == 0:
            x_pos += MID_PROBE_THICKNESS_CM
            x_probe = openmc.XPlane(x_pos)
            mid_cell = openmc.Cell(
                name="mid_probe",
                fill=None,
                region=+x_prev & -x_probe & transverse,
            )
            cells.append(mid_cell)
            x_prev = x_probe

    x_det_end = openmc.XPlane(x_pos + DET_THICKNESS_CM, boundary_type="vacuum")
    det_cell = openmc.Cell(
        name="detector",
        fill=mats["air"],
        region=+x_prev & -x_det_end & transverse,
    )
    cells.append(det_cell)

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

    return (
        openmc.Geometry(cells),
        openmc.Materials(list(used_materials)),
        settings,
        {"det_cell": det_cell, "mid_cell": mid_cell, "slab_end_surface": slab_end_surface},
    )


def run_attenuation_case(
    mat_key: str,
    mat_label: str,
    thickness_cm: float,
    sigma_r_analytical: float,
    particles: int,
    batches: int,
    run_name: str,
) -> dict:
    """Part A.1: Run fast-neutron (>10 MeV) attenuation check on a single-material slab."""
    openmc.reset_auto_ids()
    geom, mats, settings, refs = _make_base_slab([(mat_key, thickness_cm)], particles, batches)

    n_filter = openmc.ParticleFilter(["neutron"])
    fast_filter = openmc.EnergyFilter([10.0e6, 15.0e6])

    t_curr = openmc.Tally(name="fast_current")
    t_curr.filters = [openmc.SurfaceFilter(refs["slab_end_surface"]), n_filter, fast_filter]
    t_curr.scores = ["current"]

    t_flux = openmc.Tally(name="fast_flux")
    t_flux.filters = [openmc.CellFilter(refs["det_cell"]), n_filter, fast_filter]
    t_flux.scores = ["flux"]

    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    sp_path = openmc.Model(geom, mats, settings, openmc.Tallies([t_curr, t_flux])).run(
        cwd=run_dir, output=False
    )

    det_vol = SLAB_AREA_CM2 * DET_THICKNESS_CM
    flux_scale = SOURCE_RATE_N_S / det_vol

    openmc.reset_auto_ids()
    with openmc.StatePoint(sp_path) as sp:
        tc = sp.get_tally(name="fast_current")
        tf = sp.get_tally(name="fast_flux")
        mc_trans = float(tc.mean.ravel()[0])
        mc_trans_err = float(tc.std_dev.ravel()[0])
        mc_flux = float(tf.mean.ravel()[0]) * flux_scale
        mc_flux_err = float(tf.std_dev.ravel()[0]) * flux_scale

    analytical_trans = float(np.exp(-sigma_r_analytical * thickness_cm))
    rel_diff_pct = 100.0 * (mc_trans - analytical_trans) / analytical_trans

    return {
        "part": "A1_attenuation",
        "case": f"{mat_label} {thickness_cm:.0f} cm",
        "material": mat_label,
        "thickness_cm": thickness_cm,
        "histories": particles * batches,
        "sigma_r_analytical_cm1": sigma_r_analytical,
        "sigma_r_mc_fit_cm1": np.nan,
        "analytical_trans": analytical_trans,
        "mc_fast_trans": mc_trans,
        "mc_fast_trans_err": mc_trans_err,
        "mc_fast_flux_n_cm2_s": mc_flux,
        "mc_fast_flux_err": mc_flux_err,
        "rel_diff_pct": rel_diff_pct,
        "total_uSv_hr": np.nan,
        "total_err": np.nan,
        "rel_err_pct": np.nan,
        "fitted_slope": np.nan,
    }


def run_convergence_case(particles: int, batches: int, run_name: str) -> dict:
    """Part A.2: Run ICRP-116 coupled dose tally on 40 cm Lead 10 -> BPE 30."""
    openmc.reset_auto_ids()
    geom, mats, settings, refs = _make_base_slab(
        [("lead", 10.0), ("bpe", 30.0)], particles, batches
    )

    n_e, n_c = openmc.data.dose_coefficients(particle="neutron", geometry="AP", data_source="icrp116")
    p_e, p_c = openmc.data.dose_coefficients(particle="photon", geometry="AP", data_source="icrp116")
    det_filter = openmc.CellFilter(refs["det_cell"])

    t_n = openmc.Tally(name="neutron_dose")
    t_n.filters = [
        det_filter,
        openmc.ParticleFilter(["neutron"]),
        openmc.EnergyFunctionFilter(n_e, n_c, interpolation="cubic"),
    ]
    t_n.scores = ["flux"]

    t_p = openmc.Tally(name="photon_dose")
    t_p.filters = [
        det_filter,
        openmc.ParticleFilter(["photon"]),
        openmc.EnergyFunctionFilter(p_e, p_c, interpolation="cubic"),
    ]
    t_p.scores = ["flux"]

    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    sp_path = openmc.Model(geom, mats, settings, openmc.Tallies([t_n, t_p])).run(
        cwd=run_dir, output=False
    )

    det_vol = SLAB_AREA_CM2 * DET_THICKNESS_CM
    to_uSv_hr = (1.0 / det_vol) * SOURCE_RATE_N_S * 1e-6 * 3600.0

    openmc.reset_auto_ids()
    with openmc.StatePoint(sp_path) as sp:
        nt = sp.get_tally(name="neutron_dose")
        pt = sp.get_tally(name="photon_dose")
        n_dose = float(nt.mean.ravel()[0]) * to_uSv_hr
        n_err = float(nt.std_dev.ravel()[0]) * to_uSv_hr
        p_dose = float(pt.mean.ravel()[0]) * to_uSv_hr
        p_err = float(pt.std_dev.ravel()[0]) * to_uSv_hr

    tot_dose = n_dose + p_dose
    tot_err = float(np.hypot(n_err, p_err))
    rel_err_pct = 100.0 * tot_err / tot_dose

    return {
        "part": "A2_convergence",
        "case": f"Lead 10 -> BPE 30 (N={particles * batches})",
        "material": "Lead10_BPE30",
        "thickness_cm": 40.0,
        "histories": particles * batches,
        "sigma_r_analytical_cm1": np.nan,
        "sigma_r_mc_fit_cm1": np.nan,
        "analytical_trans": np.nan,
        "mc_fast_trans": np.nan,
        "mc_fast_trans_err": np.nan,
        "mc_fast_flux_n_cm2_s": np.nan,
        "mc_fast_flux_err": np.nan,
        "rel_diff_pct": np.nan,
        "total_uSv_hr": tot_dose,
        "total_err": tot_err,
        "rel_err_pct": rel_err_pct,
        "fitted_slope": np.nan,
    }


def run_spectrum_case(
    shield_label: str,
    front_key: str,
    energy_edges_ev: np.ndarray,
    particles: int,
    batches: int,
    run_name: str,
) -> list[dict]:
    """Part B: Tally 60-bin neutron spectrum behind 30 cm front layer and in rear Air detector."""
    openmc.reset_auto_ids()
    geom, mats, settings, refs = _make_base_slab(
        [(front_key, 30.0), ("bpe", 30.0)],
        particles,
        batches,
        insert_mid_probe_after_layer0=True,
    )

    n_filter = openmc.ParticleFilter(["neutron"])
    e_filter = openmc.EnergyFilter(energy_edges_ev)

    t_mid = openmc.Tally(name="interface_spectrum")
    t_mid.filters = [openmc.CellFilter(refs["mid_cell"]), n_filter, e_filter]
    t_mid.scores = ["flux"]

    t_det = openmc.Tally(name="detector_spectrum")
    t_det.filters = [openmc.CellFilter(refs["det_cell"]), n_filter, e_filter]
    t_det.scores = ["flux"]

    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    sp_path = openmc.Model(geom, mats, settings, openmc.Tallies([t_mid, t_det])).run(
        cwd=run_dir, output=False
    )

    mid_scale = SOURCE_RATE_N_S / (SLAB_AREA_CM2 * MID_PROBE_THICKNESS_CM)
    det_scale = SOURCE_RATE_N_S / (SLAB_AREA_CM2 * DET_THICKNESS_CM)

    rows = []
    openmc.reset_auto_ids()
    with openmc.StatePoint(sp_path) as sp:
        for loc_name, tally_name, scale in [
            ("behind_front_30cm", "interface_spectrum", mid_scale),
            ("rear_detector_60cm", "detector_spectrum", det_scale),
        ]:
            t = sp.get_tally(name=tally_name)
            means = t.mean.ravel() * scale
            errs = t.std_dev.ravel() * scale
            for b in range(len(energy_edges_ev) - 1):
                e_lo = float(energy_edges_ev[b])
                e_hi = float(energy_edges_ev[b + 1])
                du = float(np.log(e_hi / e_lo))
                dE_mev = (e_hi - e_lo) * 1e-6
                rows.append(
                    {
                        "shield": shield_label,
                        "front_material": front_key,
                        "location": loc_name,
                        "bin_index": b,
                        "e_low_ev": e_lo,
                        "e_high_ev": e_hi,
                        "e_mid_mev": float(np.sqrt(e_lo * e_hi) * 1e-6),
                        "flux_n_cm2_s": float(means[b]),
                        "flux_err_n_cm2_s": float(errs[b]),
                        "flux_per_lethargy_n_cm2_s": float(means[b] / du),
                        "flux_per_lethargy_err": float(errs[b] / du),
                        "flux_per_mev_n_cm2_s_mev": float(means[b] / dE_mev),
                    }
                )
    return rows


def plot_results(
    df_ver: pd.DataFrame,
    df_spec: pd.DataFrame,
    out_file: Path,
    slope: float,
    intercept: float,
):
    """Generate 220-DPI 2x2 publication figure covering verification, convergence, and spectra."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6))
    ax_a, ax_b = axes[0, 0], axes[0, 1]
    ax_c1, ax_c2 = axes[1, 0], axes[1, 1]

    # --- Panel A: Pure Fe & Pb Attenuation vs Analytical Sigma_R ---
    a1 = df_ver[df_ver["part"] == "A1_attenuation"]
    x_line = np.linspace(0.0, 32.0, 100)
    for mat_label, color, marker in [("Pure Fe", "#dc2626", "o"), ("Pure Pb", "#2563eb", "s")]:
        sub = a1[a1["material"] == mat_label].sort_values("thickness_cm")
        sig_ana = float(sub["sigma_r_analytical_cm1"].iloc[0])
        sig_mc = float(sub["sigma_r_mc_fit_cm1"].iloc[0])
        ax_a.plot(
            x_line,
            np.exp(-sig_ana * x_line),
            linestyle="--",
            color=color,
            linewidth=1.8,
            label=f"{mat_label} Analytical ($\\Sigma_R$={sig_ana:.4f} cm$^{{-1}}$)",
        )
        ax_a.errorbar(
            np.concatenate([[0.0], sub["thickness_cm"].to_numpy()]),
            np.concatenate([[1.0], sub["mc_fast_trans"].to_numpy()]),
            yerr=np.concatenate([[0.0], sub["mc_fast_trans_err"].to_numpy()]),
            fmt=marker,
            color=color,
            markersize=7,
            capsize=3,
            label=f"{mat_label} OpenMC ($\\Sigma_{{R,\\mathrm{{MC}}}}$={sig_mc:.4f} cm$^{{-1}}$)",
        )
    ax_a.set_yscale("log")
    ax_a.set_xlabel("Slab Thickness [cm]", fontsize=10.5)
    ax_a.set_ylabel("Fast Neutron Transmission $J_{>10\\,\\mathrm{MeV}}/\\Phi_0$", fontsize=10.5)
    ax_a.set_title("A. 14.1 MeV Fast-Neutron Attenuation vs. Analytical $\\Sigma_R$", fontsize=11)
    ax_a.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_a.legend(frameon=True, fontsize=8.4)

    # --- Panel B: 1/sqrt(N) Relative Error Convergence ---
    a2 = df_ver[df_ver["part"] == "A2_convergence"].sort_values("histories")
    n_vals = a2["histories"].to_numpy(dtype=float)
    err_vals = a2["rel_err_pct"].to_numpy(dtype=float)
    n_grid = np.geomspace(n_vals.min() * 0.8, n_vals.max() * 1.25, 100)

    ax_b.loglog(n_vals, err_vals, "o", color="#0f766e", markersize=8, label="OpenMC (Lead 10 $\\rightarrow$ BPE 30)")
    ax_b.loglog(
        n_grid,
        10.0 ** (slope * np.log10(n_grid) + intercept),
        "-",
        color="#0f766e",
        linewidth=2.0,
        label=f"Empirical Fit: slope = {slope:.3f}",
    )
    anchor_c = float(np.mean(err_vals * np.sqrt(n_vals)))
    ax_b.loglog(
        n_grid,
        anchor_c / np.sqrt(n_grid),
        "--",
        color="#374151",
        linewidth=1.6,
        label="Theoretical $N^{-0.500}$",
    )
    ax_b.set_xlabel("Total Neutron Histories $N$", fontsize=10.5)
    ax_b.set_ylabel("Total Dose Relative Error [%]", fontsize=10.5)
    ax_b.set_title("B. Monte Carlo $1/\\sqrt{N}$ Error Convergence (40 cm Shield)", fontsize=11)
    ax_b.grid(True, which="both", linestyle="--", alpha=0.35)
    ax_b.legend(frameon=True, fontsize=9)

    # --- Panels C1 & C2: Neutron Energy Spectra ---
    shield_styles = [
        ("Pure BPE", "#10b981"),
        ("Lead 30 -> BPE 30", "#3b82f6"),
        ("SS316L 30 -> BPE 30", "#f59e0b"),
        ("Tungsten 30 -> BPE 30", "#8b5cf6"),
    ]
    panels = [
        (ax_c1, "behind_front_30cm", "C. Neutron Spectrum Behind 30 cm Front Layer (x = 30 cm)"),
        (ax_c2, "rear_detector_60cm", "D. Transmitted Neutron Spectrum in Air Detector (x = 60 cm)"),
    ]

    for ax, loc, title in panels:
        ax.axvspan(0.5, 3.0, color="#fde68a", alpha=0.45, zorder=0, label="0.5–3.0 MeV Inelastic Band")
        for label, color in shield_styles:
            sub = df_spec[(df_spec["location"] == loc) & (df_spec["shield"] == label)].sort_values("bin_index")
            e_mev = sub["e_mid_mev"].to_numpy()
            y_leth = sub["flux_per_lethargy_n_cm2_s"].to_numpy()
            y_plot = np.where(y_leth > 0.0, y_leth, np.nan)
            ax.loglog(e_mev, y_plot, linewidth=1.9, color=color, label=label)
        ax.set_xlim(1e-8, 16.0)
        ax.set_xlabel("Neutron Energy [MeV]", fontsize=10.5)
        ax.set_ylabel("Lethargy Flux $E\\,\\phi(E)$ [n/(cm$^2\\cdot$s)]", fontsize=10.5)
        ax.set_title(title, fontsize=11)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=8.4, loc="best")

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    plt.close(fig)


def summarize_behind_metal_bands(df_spec: pd.DataFrame) -> None:
    """Print behind-front-30cm flux shares (<0.443, 0.443-2.579, >10 MeV) and mean energy."""
    sub = df_spec[df_spec["location"] == "behind_front_30cm"]
    print("\n=== Behind-Metal Neutron Flux Bands (x = 30 cm) ===")
    for shield, grp in sub.groupby("shield", sort=False):
        phi = grp["flux_n_cm2_s"].to_numpy()
        e_mid = grp["e_mid_mev"].to_numpy()
        tot = float(phi.sum())
        lt_0443 = 100.0 * float(phi[e_mid < 0.443].sum()) / tot
        band_0443_2579 = 100.0 * float(phi[(e_mid >= 0.443) & (e_mid <= 2.579)].sum()) / tot
        gt_10 = 100.0 * float(phi[e_mid >= 10.0].sum()) / tot
        mean_e = float(np.sum(phi * e_mid) / tot)
        print(
            f"[Band] {shield:21s} | <0.443MeV={lt_0443:5.2f}% | 0.443-2.579MeV={band_0443_2579:5.2f}% "
            f"| >10MeV={gt_10:5.2f}% | <E>={mean_e:.3f} MeV"
        )


def main():
    parser = argparse.ArgumentParser(description="Experiment 05 Verification and Neutron Spectra")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke test (1,000 x 2 batches)")
    parser.add_argument("--skip-part-b", action="store_true", help="Skip Part B runs and reuse data/exp05_spectra.csv")
    args = parser.parse_args()

    out_data = Path("runs/smoke_out") if args.smoke else Path("data")
    out_fig = Path("runs/smoke_out") if args.smoke else Path("figures")
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    mats = get_exp05_materials()
    ver_rows = []

    # --- Part A.1: Pure Fe & Pure Pb 14.1 MeV Attenuation ---
    a1_p, a1_b = (1_000, 2) if args.smoke else (25_000, 10)
    for mat_key, mat_label in [("iron", "Pure Fe"), ("lead", "Pure Pb")]:
        xs = compute_analytical_sigma_r(mats[mat_key])
        sig_r = xs["sigma_r_cm1"]
        assert 0.05 < sig_r < 0.25, f"Unexpected Sigma_R={sig_r} for {mat_label}"
        metal_rows = []
        for thick in [10.0, 20.0, 30.0]:
            rname = f"exp05_{'smoke_' if args.smoke else ''}a1_{mat_key}_{int(thick)}cm"
            row = run_attenuation_case(mat_key, mat_label, thick, sig_r, a1_p, a1_b, rname)
            metal_rows.append(row)
        x_fit = np.array([0.0, 10.0, 20.0, 30.0])
        y_fit = np.log(np.array([1.0] + [r["mc_fast_trans"] for r in metal_rows]))
        sig_mc_fit = float(-np.polyfit(x_fit, y_fit, 1)[0])
        for row in metal_rows:
            row["sigma_r_mc_fit_cm1"] = sig_mc_fit
            assert np.isfinite(row["mc_fast_trans"]) and row["mc_fast_trans"] > 0.0
            ver_rows.append(row)
            print(
                f"[A1] {row['case']:15s} | Trans={row['mc_fast_trans']:.4f}+/-{row['mc_fast_trans_err']:.4f} "
                f"| Ana={row['analytical_trans']:.4f} | Diff={row['rel_diff_pct']:+.2f}%"
            )

    # --- Part A.2: 1/sqrt(N) Convergence (100 batches for 99 DOF) ---
    conv_runs = (
        [(250, 2), (500, 2), (1_000, 2)]
        if args.smoke
        else [(100, 100), (300, 100), (1_000, 100), (3_000, 100), (10_000, 100)]
    )
    conv_rows = []
    for p_cnt, b_cnt in conv_runs:
        n_tot = p_cnt * b_cnt
        rname = f"exp05_{'smoke_' if args.smoke else ''}a2_N{n_tot}_b{b_cnt}"
        row = run_convergence_case(p_cnt, b_cnt, rname)
        assert np.isfinite(row["total_uSv_hr"]) and row["total_uSv_hr"] > 0.0
        conv_rows.append(row)

    n_arr = np.array([r["histories"] for r in conv_rows], dtype=float)
    e_arr = np.array([r["rel_err_pct"] for r in conv_rows], dtype=float)
    slope, intercept = [float(v) for v in np.polyfit(np.log10(n_arr), np.log10(e_arr), 1)]
    if not args.smoke:
        assert abs(slope + 0.5) < 0.25, f"Unexpected 1/sqrt(N) slope: {slope:.3f}"
    for row in conv_rows:
        row["fitted_slope"] = slope
        ver_rows.append(row)
        print(
            f"[A2] N={row['histories']:7d} | Dose={row['total_uSv_hr']:9.2f} uSv/hr "
            f"| RelErr={row['rel_err_pct']:5.2f}% | Slope={slope:.3f}"
        )

    df_ver = pd.DataFrame(ver_rows)
    ver_csv = out_data / "exp05_verification.csv"
    df_ver.to_csv(ver_csv, index=False)

    # --- Part B: 60-Bin Neutron Energy Spectra ---
    spec_csv = out_data / "exp05_spectra.csv"
    if args.skip_part_b:
        df_spec = pd.read_csv(spec_csv)
    else:
        energy_edges = np.geomspace(1.0e-2, 15.0e6, 61)
        sp_p, sp_b = (1_000, 2) if args.smoke else (50_000, 10)
        spec_configs = [
            ("Pure BPE", "bpe", "bpe"),
            ("Lead 30 -> BPE 30", "lead", "lead"),
            ("SS316L 30 -> BPE 30", "ss316l", "ss316l"),
            ("Tungsten 30 -> BPE 30", "tungsten", "tungsten"),
        ]
        spec_rows = []
        for label, front_key, tag in spec_configs:
            rname = f"exp05_{'smoke_' if args.smoke else ''}b_{tag}"
            rows = run_spectrum_case(label, front_key, energy_edges, sp_p, sp_b, rname)
            spec_rows.extend(rows)
            sub_df = pd.DataFrame(rows)
            for loc in ["behind_front_30cm", "rear_detector_60cm"]:
                loc_df = sub_df[sub_df["location"] == loc]
                tot_flux = float(loc_df["flux_n_cm2_s"].sum())
                band_flux = float(
                    loc_df[(loc_df["e_mid_mev"] >= 0.5) & (loc_df["e_mid_mev"] <= 3.0)][
                        "flux_n_cm2_s"
                    ].sum()
                )
                assert tot_flux > 0.0, f"Zero flux for {label} at {loc}"
                frac = 100.0 * band_flux / tot_flux
                print(f"[B ] {label:21s} | {loc:18s} | Total={tot_flux:.3e} | 0.5-3MeV={frac:5.1f}%")

        df_spec = pd.DataFrame(spec_rows)
        df_spec.to_csv(spec_csv, index=False)

    summarize_behind_metal_bands(df_spec)

    fig_path = out_fig / "exp05_verification_and_spectra.png"
    plot_results(df_ver, df_spec, fig_path, slope=slope, intercept=intercept)
    print(f"Saved: {ver_csv}, {spec_csv}, {fig_path}")


if __name__ == "__main__":
    main()

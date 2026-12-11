"""
Experiment 09 (Part 2): Full 3D Cylindrical Compact Tokamak Sector Validation (Stage 4).
Compares 4 shield architectures x 3 port configurations = 12 full 3D coupled runs at 1e7 histories:
  Port configs: solid_wall, straight_port (r=20 cm at z=0), stepped_port (r=20 cm dogleg + 15 cm jog + Pb collar)
  Architectures: Exp 07 SS316L->BPE->Pb5, Exp 07 W->BPE, AI Top Occupational, AI Top Public (0.50 uSv/hr)
Tallies:
  - 3D RegularMesh biological dose rate [uSv/hr] across (x, z) midplane
  - Port-mouth, z=0 line-of-sight, and off-axis bulk-wall biological dose rates [uSv/hr]
  - Front-wall heating-local nuclear heating [W/cm^3] scaled to 1.0 MW/m^2 fusion neutron wall load
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import openmc
import pandas as pd

from exp09_ai_shield_discovery import (
    COST_USD_KG,
    HealthWatchdog,
    RHO_G_CM3,
    format_layers_label,
    parse_common_args,
    run_openmc_subprocess,
    sync_to_gcs,
)
from hybrid_nrc_scaling import (
    NRC_OCC_LIMIT_USV_HR,
    NRC_PUB_2000_LIMIT_USV_HR,
    make_family_layers,
)
from hybrid_sensitivity_study import build_exp08_materials

# 3D Cylindrical Sector Geometry Constants
R_IN_CM = 300.0
R_PLASMA_SRC_CM = 150.0
Z_HALF_CM = 150.0
WEDGE_ANGLE_RAD = math.pi / 3.0  # 60-degree toroidal sector [-30 deg, +30 deg]
PORT_RADIUS_CM = 20.0
STEP_Z_CM = 45.0
JOG_HALF_RADIAL_CM = 7.5  # 15 cm radial jog plenum
COLLAR_THICK_CM = 10.0
FW_SLICE_CM = 5.0
DET_OUTER_CM = 20.0

# Normalization Constants
BASELINE_WALL_FLUX_N_CM2_S = 1.0e6
EV_TO_JOULE = 1.602176634e-19
REF_WALL_LOAD_W_CM2 = 100.0  # 1.0 MW/m^2 = 100 W/cm^2
E_DT_EV = 14.1e6

# 3D Midplane Mesh Dimensions for Dose & Heating Heatmaps
MESH_NX = 36
MESH_NZ = 40
MESH_Y_HALF = 10.0
MESH_Z_HALF = 120.0

PORT_CONFIGS = ["solid_wall", "straight_port", "stepped_port"]

CSV_COLUMNS_3D = [
    "run_key",
    "arch_id",
    "arch_label",
    "port_config",
    "layers_json",
    "total_thickness_cm",
    "areal_mass_kg_m2",
    "areal_cost_usd_m2",
    "gen_histories",
    "prod_histories",
    "port_mouth_dose_uSv_hr",
    "port_mouth_err_uSv_hr",
    "z0_los_dose_uSv_hr",
    "z0_los_err_uSv_hr",
    "bulk_wall_dose_uSv_hr",
    "bulk_wall_err_uSv_hr",
    "rel_err_pct",
    "gamma_frac_pct",
    "fw_heating_w_cm3",
    "fw_heating_err_w_cm3",
    "streaming_factor_vs_solid",
    "stepped_suppression_factor",
    "ww_gen_time_s",
    "runtime_s",
    "total_time_s",
    "status",
    "warning_count",
]


def load_4_architectures(out_data: Path) -> list[dict[str, Any]]:
    """Load Exp 07 baselines + top AI Occupational & Public optima (with deterministic fallbacks)."""
    occ_exp07 = [(m, round(t, 2)) for m, t in make_family_layers("SS316L -> BPE -> Lead 5", 104.15)]
    w_exp07 = [(m, round(t, 2)) for m, t in make_family_layers("Tungsten -> BPE", 82.62)]
    ai_occ_fallback = [("ss316l", 56.0), ("bpe_5", 34.0), ("b4c", 4.0), ("lead", 6.0)]
    ai_pub_fallback = [("ss316l", 68.0), ("bpe_15", 42.0), ("b4c", 8.0), ("tungsten", 12.0), ("lead", 8.0)]

    val_csv = out_data / "exp09_optima_validation_10M.csv"
    ai_occ_layers = ai_occ_fallback
    ai_pub_layers = ai_pub_fallback

    if val_csv.is_file():
        vdf = pd.read_csv(val_csv)
        vok = vdf[vdf["status"] == "ok"]
        occ_sub = vok[(vok["nrc_target"] == "NRC_Occupational") & (vok["total_uSv_hr"] <= NRC_OCC_LIMIT_USV_HR)]
        if occ_sub.empty:
            occ_sub = vok[vok["nrc_target"] == "NRC_Occupational"]
        if not occ_sub.empty:
            ai_occ_layers = json.loads(str(occ_sub.sort_values("areal_cost_usd_m2").iloc[0]["layers_json"]))

        pub_sub = vok[(vok["nrc_target"] == "NRC_Public_2000") & (vok["total_uSv_hr"] <= NRC_PUB_2000_LIMIT_USV_HR)]
        if pub_sub.empty:
            pub_sub = vok[vok["nrc_target"] == "NRC_Public_2000"]
        if not pub_sub.empty:
            ai_pub_layers = json.loads(str(pub_sub.sort_values("areal_cost_usd_m2").iloc[0]["layers_json"]))

    return [
        {"arch_id": "exp07_ss316l_hybrid", "arch_label": "Exp 07 SS316L->BPE->Pb 5", "layers": occ_exp07},
        {"arch_id": "exp07_tungsten_bpe", "arch_label": "Exp 07 Tungsten->BPE", "layers": w_exp07},
        {"arch_id": "ai_occ_5layer", "arch_label": "AI Top Occupational", "layers": ai_occ_layers},
        {"arch_id": "ai_pub_5layer", "arch_label": "AI Top Public (0.50)", "layers": ai_pub_layers},
    ]


def _split_layers_at_radii(layers: list[tuple[str, float]], split_radii: list[float]) -> list[tuple[float, float, str]]:
    """Split radial shield layers cleanly at required geometric radii (first wall, jog bounds)."""
    intervals: list[tuple[float, float, str]] = []
    r_cur = R_IN_CM
    for mat_key, thick in layers:
        r_end = r_cur + float(thick)
        cuts = sorted({r for r in split_radii if r_cur + 0.1 < r < r_end - 0.1})
        pts = [r_cur] + cuts + [r_end]
        for a, b in zip(pts[:-1], pts[1:]):
            intervals.append((a, b, mat_key))
        r_cur = r_end
    return intervals


def build_3d_tokamak_model(
    layers: list[tuple[str, float]],
    port_config: str,
    particles: int,
    batches: int,
    seed: int,
    max_history_splits: int = 500,
    ww_generators: list[openmc.WeightWindowGenerator] | None = None,
    weight_windows: list[openmc.WeightWindows] | None = None,
) -> tuple[openmc.Model, dict[str, float]]:
    """Build 3D 60-degree cylindrical tokamak sector with solid, straight, or stepped port."""
    mats = build_exp08_materials()
    total_cm = sum(t for _, t in layers)
    r_out = R_IN_CM + total_cm
    r_fw = R_IN_CM + min(FW_SLICE_CM, layers[0][1])
    r_mid = R_IN_CM + 0.5 * total_cm
    r_jog_lo = max(r_fw + 1.0, r_mid - JOG_HALF_RADIAL_CM)
    r_jog_hi = min(r_out - 1.0, r_mid + JOG_HALF_RADIAL_CM)
    r_det = r_out + DET_OUTER_CM

    # 60-degree reflective wedge centered on +x, plus reflecting top/bottom planes
    s3 = math.sqrt(3.0)
    p_phi_lo = openmc.Plane(a=1.0, b=s3, c=0.0, d=0.0, boundary_type="reflective")
    p_phi_hi = openmc.Plane(a=1.0, b=-s3, c=0.0, d=0.0, boundary_type="reflective")
    z_bot = openmc.ZPlane(-Z_HALF_CM, boundary_type="reflective")
    z_top = openmc.ZPlane(Z_HALF_CM, boundary_type="reflective")
    wedge = +p_phi_lo & +p_phi_hi & +z_bot & -z_top

    cyl_in = openmc.ZCylinder(r=R_IN_CM)
    cyl_out = openmc.ZCylinder(r=r_out)
    cyl_det = openmc.ZCylinder(r=r_det, boundary_type="vacuum")

    # Disjoint diagnostic port cylinders (z=0 and z=+45 cm; 5 cm edge clearance)
    c_port_z0 = openmc.XCylinder(y0=0.0, z0=0.0, r=PORT_RADIUS_CM)
    c_port_z45 = openmc.XCylinder(y0=0.0, z0=STEP_Z_CM, r=PORT_RADIUS_CM)
    c_col_z0 = openmc.XCylinder(y0=0.0, z0=0.0, r=PORT_RADIUS_CM + COLLAR_THICK_CM)
    c_col_z45 = openmc.XCylinder(y0=0.0, z0=STEP_Z_CM, r=PORT_RADIUS_CM + COLLAR_THICK_CM)

    # Dogleg jog plenum & 10 cm Lead collar box (completely disjoint from bulk outside collar)
    y_j_lo = openmc.YPlane(-PORT_RADIUS_CM)
    y_j_hi = openmc.YPlane(PORT_RADIUS_CM)
    z_j_lo = openmc.ZPlane(-PORT_RADIUS_CM)
    z_j_hi = openmc.ZPlane(STEP_Z_CM + PORT_RADIUS_CM)
    jog_box = +y_j_lo & -y_j_hi & +z_j_lo & -z_j_hi

    y_c_lo = openmc.YPlane(-(PORT_RADIUS_CM + COLLAR_THICK_CM))
    y_c_hi = openmc.YPlane(PORT_RADIUS_CM + COLLAR_THICK_CM)
    z_c_lo = openmc.ZPlane(-(PORT_RADIUS_CM + COLLAR_THICK_CM))
    z_c_hi = openmc.ZPlane(STEP_Z_CM + PORT_RADIUS_CM + COLLAR_THICK_CM)
    collar_box = +y_c_lo & -y_c_hi & +z_c_lo & -z_c_hi

    z_bulk_lo = openmc.ZPlane(-140.0)
    z_bulk_hi = openmc.ZPlane(-60.0)

    cells: list[openmc.Cell] = [openmc.Cell(name="plasma_chamber", fill=None, region=-cyl_in & wedge)]
    used_mats = {mats["air"], mats["lead"]}
    fw_cells: list[openmc.Cell] = []

    split_radii = [r_fw, r_jog_lo, r_jog_hi] if port_config == "stepped_port" else [r_fw]
    shells = _split_layers_at_radii(layers, split_radii)

    # Create radial cylindrical surfaces once per unique boundary
    rad_vals = sorted({a for a, _, _ in shells} | {b for _, b, _ in shells})
    rad_surfs = {R_IN_CM: cyl_in, r_out: cyl_out}
    for rv in rad_vals:
        if rv not in rad_surfs:
            rad_surfs[rv] = openmc.ZCylinder(r=rv)

    for idx, (ra, rb, mat_key) in enumerate(shells):
        mat = mats[mat_key]
        used_mats.add(mat)
        shell_reg = +rad_surfs[ra] & -rad_surfs[rb] & wedge
        is_fw = rb <= r_fw + 1e-6

        if port_config == "solid_wall":
            c = openmc.Cell(name=f"shield_{idx}_{mat_key}", fill=mat, region=shell_reg)
            cells.append(c)
            if is_fw:
                fw_cells.append(c)
        elif port_config == "straight_port":
            c_sh = openmc.Cell(name=f"shield_{idx}_{mat_key}", fill=mat, region=shell_reg & +c_port_z0)
            c_pt = openmc.Cell(name=f"port_{idx}", fill=mats["air"], region=shell_reg & -c_port_z0)
            cells.extend([c_sh, c_pt])
            if is_fw:
                fw_cells.append(c_sh)
        elif port_config == "stepped_port":
            if is_fw:
                c_sh = openmc.Cell(name=f"shield_{idx}_{mat_key}", fill=mat, region=shell_reg & +c_port_z0)
                c_pt = openmc.Cell(name=f"port_{idx}", fill=mats["air"], region=shell_reg & -c_port_z0)
                cells.extend([c_sh, c_pt])
                fw_cells.append(c_sh)
            elif rb <= r_jog_lo + 1e-6:
                cells.append(openmc.Cell(name=f"port_{idx}", fill=mats["air"], region=shell_reg & -c_port_z0))
                cells.append(openmc.Cell(name=f"collar_{idx}", fill=mats["lead"], region=shell_reg & +c_port_z0 & -c_col_z0))
                cells.append(openmc.Cell(name=f"shield_{idx}_{mat_key}", fill=mat, region=shell_reg & +c_col_z0))
            elif ra >= r_jog_hi - 1e-6:
                cells.append(openmc.Cell(name=f"port_{idx}", fill=mats["air"], region=shell_reg & -c_port_z45))
                cells.append(openmc.Cell(name=f"collar_{idx}", fill=mats["lead"], region=shell_reg & +c_port_z45 & -c_col_z45))
                cells.append(openmc.Cell(name=f"shield_{idx}_{mat_key}", fill=mat, region=shell_reg & +c_col_z45))
            else:
                cells.append(openmc.Cell(name=f"jog_air_{idx}", fill=mats["air"], region=shell_reg & jog_box))
                cells.append(openmc.Cell(name=f"jog_collar_{idx}", fill=mats["lead"], region=shell_reg & collar_box & ~jog_box))
                cells.append(openmc.Cell(name=f"shield_{idx}_{mat_key}", fill=mat, region=shell_reg & ~collar_box))
        else:
            raise ValueError(f"Unknown port_config: {port_config}")

    # Outer Air Detector Regions (+cyl_out & -cyl_det & wedge)
    det_shell = +cyl_out & -cyl_det & wedge
    det_z0_cell = openmc.Cell(name="det_z0", fill=mats["air"], region=det_shell & -c_port_z0)
    det_z45_cell = openmc.Cell(name="det_z45", fill=mats["air"], region=det_shell & -c_port_z45)
    det_bulk_cell = openmc.Cell(
        name="det_bulk",
        fill=mats["air"],
        region=det_shell & +c_port_z0 & +c_port_z45 & +z_bulk_lo & -z_bulk_hi,
    )
    det_rest_cell = openmc.Cell(
        name="det_rest",
        fill=mats["air"],
        region=det_shell & +c_port_z0 & +c_port_z45 & (~(+z_bulk_lo & -z_bulk_hi)),
    )
    cells.extend([det_z0_cell, det_z45_cell, det_bulk_cell, det_rest_cell])

    geometry = openmc.Geometry(cells)
    materials = openmc.Materials(list(used_mats))

    # 3D Isotropic 14.1 MeV cylindrical plasma ring source inside the 60-deg wedge
    source = openmc.IndependentSource()
    source.particle = "neutron"
    source.space = openmc.stats.CylindricalIndependent(
        r=openmc.stats.Discrete([R_PLASMA_SRC_CM], [1.0]),
        phi=openmc.stats.Uniform(-WEDGE_ANGLE_RAD / 2.0, WEDGE_ANGLE_RAD / 2.0),
        z=openmc.stats.Uniform(-Z_HALF_CM, Z_HALF_CM),
    )
    source.angle = openmc.stats.Isotropic()
    source.energy = openmc.stats.Discrete([E_DT_EV], [1.0])

    settings = openmc.Settings()
    settings.run_mode = "fixed source"
    settings.photon_transport = True
    settings.source = source
    settings.particles = int(particles)
    settings.batches = int(batches)
    settings.seed = int(seed)
    settings.max_history_splits = int(max_history_splits)

    if ww_generators is not None:
        settings.weight_window_generators = ww_generators
    if weight_windows is not None:
        settings.weight_windows = weight_windows
        settings.weight_windows_on = True

    # Volumes & Areas for exact normalization
    fw_area_cm2 = (WEDGE_ANGLE_RAD * R_IN_CM) * (2.0 * Z_HALF_CM)
    fw_solid_vol_cm3 = 0.5 * WEDGE_ANGLE_RAD * (r_fw ** 2 - R_IN_CM ** 2) * (2.0 * Z_HALF_CM)
    port_fw_cut_cm3 = 0.0 if port_config == "solid_wall" else math.pi * (PORT_RADIUS_CM ** 2) * (r_fw - R_IN_CM)
    fw_vol_cm3 = fw_solid_vol_cm3 - port_fw_cut_cm3

    det_cyl_vol_cm3 = math.pi * (PORT_RADIUS_CM ** 2) * DET_OUTER_CM
    bulk_angle_frac = WEDGE_ANGLE_RAD / (2.0 * math.pi)
    det_bulk_vol_cm3 = bulk_angle_frac * math.pi * (r_det ** 2 - r_out ** 2) * 80.0

    # Tallies (reuse single Filter instances across tallies to avoid OpenMC IDWarning)
    n_e, n_c = openmc.data.dose_coefficients(particle="neutron", geometry="AP", data_source="icrp116")
    p_e, p_c = openmc.data.dose_coefficients(particle="photon", geometry="AP", data_source="icrp116")
    pf_n = openmc.ParticleFilter(["neutron"])
    pf_p = openmc.ParticleFilter(["photon"])
    ef_n = openmc.EnergyFunctionFilter(n_e, n_c, interpolation="cubic")
    ef_p = openmc.EnergyFunctionFilter(p_e, p_c, interpolation="cubic")

    tallies_list: list[openmc.Tally] = []
    for tag, d_cell in [("z0", det_z0_cell), ("z45", det_z45_cell), ("bulk", det_bulk_cell)]:
        cf = openmc.CellFilter(d_cell)
        tn = openmc.Tally(name=f"{tag}_neutron_dose")
        tn.filters = [cf, pf_n, ef_n]
        tn.scores = ["flux"]
        tp = openmc.Tally(name=f"{tag}_photon_dose")
        tp.filters = [cf, pf_p, ef_p]
        tp.scores = ["flux"]
        tallies_list.extend([tn, tp])

    # Front-wall nuclear heating tally (heating-local)
    t_heat = openmc.Tally(name="fw_heating")
    t_heat.filters = [openmc.CellFilter(fw_cells)]
    t_heat.scores = ["heating-local"]
    tallies_list.append(t_heat)

    # 3D RegularMesh across midplane (x, z) slice for dose & radial heating heatmaps
    mesh = openmc.RegularMesh()
    mesh.dimension = [MESH_NX, 1, MESH_NZ]
    mesh.lower_left = [R_IN_CM, -MESH_Y_HALF, -MESH_Z_HALF]
    mesh.upper_right = [r_det, MESH_Y_HALF, MESH_Z_HALF]
    mf = openmc.MeshFilter(mesh)

    tm_n = openmc.Tally(name="mesh_neutron_dose")
    tm_n.filters = [mf, pf_n, ef_n]
    tm_n.scores = ["flux"]
    tm_p = openmc.Tally(name="mesh_photon_dose")
    tm_p.filters = [mf, pf_p, ef_p]
    tm_p.scores = ["flux"]
    tm_h = openmc.Tally(name="mesh_heating")
    tm_h.filters = [mf]
    tm_h.scores = ["heating-local"]
    tallies_list.extend([tm_n, tm_p, tm_h])

    areal_mass = sum(RHO_G_CM3[m] * t * 10.0 for m, t in layers)
    areal_cost = sum(RHO_G_CM3[m] * t * 10.0 * COST_USD_KG[m] for m, t in layers)
    mesh_voxel_vol_cm3 = ((r_det - R_IN_CM) / MESH_NX) * (2.0 * MESH_Y_HALF) * ((2.0 * MESH_Z_HALF) / MESH_NZ)

    meta = {
        "r_out_cm": r_out,
        "r_det_cm": r_det,
        "fw_area_cm2": fw_area_cm2,
        "fw_vol_cm3": fw_vol_cm3,
        "det_cyl_vol_cm3": det_cyl_vol_cm3,
        "det_bulk_vol_cm3": det_bulk_vol_cm3,
        "mesh_voxel_vol_cm3": mesh_voxel_vol_cm3,
        "total_thickness_cm": total_cm,
        "areal_mass_kg_m2": round(areal_mass, 3),
        "areal_cost_usd_m2": round(areal_cost, 3),
    }
    model = openmc.Model(geometry, materials, settings, openmc.Tallies(tallies_list))
    return model, meta


def make_3d_magic_generators(r_det_cm: float, max_realizations: int) -> list[openmc.WeightWindowGenerator]:
    """Create bounded 3D multi-group MAGIC WW generators covering the 60-degree wedge."""
    y_lim = r_det_cm * math.sin(WEDGE_ANGLE_RAD / 2.0) + 5.0
    x_min = R_IN_CM * math.cos(WEDGE_ANGLE_RAD / 2.0) - 5.0
    nx = max(12, int(round((r_det_cm - x_min) / 14.0)))
    mesh = openmc.RegularMesh()
    mesh.dimension = [nx, 8, 10]
    mesh.lower_left = [x_min, -y_lim, -Z_HALF_CM]
    mesh.upper_right = [r_det_cm, y_lim, Z_HALF_CM]

    return [
        openmc.WeightWindowGenerator(
            mesh=mesh,
            energy_bounds=[0.0, 1.0, 1.0e4, 1.0e6, 20.0e6],
            particle_type="neutron",
            method="magic",
            max_realizations=max_realizations,
            update_interval=1,
            on_the_fly=True,
        ),
        openmc.WeightWindowGenerator(
            mesh=mesh,
            energy_bounds=[0.0, 0.5e6, 2.0e6, 20.0e6],
            particle_type="photon",
            method="magic",
            max_realizations=max_realizations,
            update_interval=1,
            on_the_fly=True,
        ),
    ]


def run_3d_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Execute one 3D tokamak sector run (MAGIC WW gen + production) in hard-timeout subprocess."""
    run_key = task["run_key"]
    layers: list[tuple[str, float]] = task["layers"]
    port_config: str = task["port_config"]
    gen_p, gen_b = int(task["gen_particles"]), int(task["gen_batches"])
    prod_p, prod_b = int(task["prod_particles"]), int(task["prod_batches"])
    threads = int(task["threads"])
    max_run_seconds = int(task["max_run_seconds"])
    smoke = bool(task["smoke"])
    seed = int(task["seed"])

    mr = 1 if smoke else min(12, gen_b)
    prefix = f"exp09_3d_{'smoke_' if smoke else ''}{run_key}"
    gen_dir = Path("runs") / f"{prefix}_ww_gen"
    prod_dir = Path("runs") / f"{prefix}_ww_prod"

    try:
        openmc.reset_auto_ids()
        r_det_cm = R_IN_CM + sum(t for _, t in layers) + DET_OUTER_CM
        ww_gens = make_3d_magic_generators(r_det_cm, max_realizations=mr)

        gen_model, _ = build_3d_tokamak_model(
            layers, port_config, gen_p, gen_b, seed=seed, max_history_splits=500, ww_generators=ww_gens
        )
        gen_time_s, warn_gen = run_openmc_subprocess(gen_model, gen_dir, threads, max_run_seconds)

        ww_file = gen_dir / "weight_windows.h5"
        if not ww_file.is_file():
            raise FileNotFoundError(f"Missing weight_windows.h5 in {gen_dir}")

        openmc.reset_auto_ids()
        wws = openmc.WeightWindowsList.from_hdf5(ww_file)
        for ww in wws:
            ww.max_split = 5

        prod_model, meta = build_3d_tokamak_model(
            layers, port_config, prod_p, prod_b, seed=seed + 10_000, max_history_splits=500, weight_windows=wws
        )
        prod_time_s, warn_prod = run_openmc_subprocess(prod_model, prod_dir, threads, max_run_seconds)
        sp_path = prod_dir / f"statepoint.{prod_b}.h5"

        # Source normalization factors
        s_dose_rate = BASELINE_WALL_FLUX_N_CM2_S * meta["fw_area_cm2"]
        s_heat_rate = (REF_WALL_LOAD_W_CM2 * meta["fw_area_cm2"]) / (E_DT_EV * EV_TO_JOULE)

        with openmc.StatePoint(sp_path) as sp:
            def _read_cell_dose(tag: str, vol_cm3: float) -> tuple[float, float, float, float, float, float]:
                scale = (1.0 / vol_cm3) * s_dose_rate * 1e-6 * 3600.0
                nt = sp.get_tally(name=f"{tag}_neutron_dose")
                pt = sp.get_tally(name=f"{tag}_photon_dose")
                nv, ne = float(nt.mean.ravel()[0]) * scale, float(nt.std_dev.ravel()[0]) * scale
                pv, pe = float(pt.mean.ravel()[0]) * scale, float(pt.std_dev.ravel()[0]) * scale
                tot = nv + pv
                err = float(np.hypot(ne, pe))
                return tot, err, nv, pv, ne, pe

            z0_tot, z0_err, z0_n, z0_p, _, _ = _read_cell_dose("z0", meta["det_cyl_vol_cm3"])
            z45_tot, z45_err, z45_n, z45_p, _, _ = _read_cell_dose("z45", meta["det_cyl_vol_cm3"])
            blk_tot, blk_err, blk_n, blk_p, _, _ = _read_cell_dose("bulk", meta["det_bulk_vol_cm3"])

            if port_config == "stepped_port":
                pm_tot, pm_err, pm_n, pm_p = z45_tot, z45_err, z45_n, z45_p
                eval_tot, eval_err, eval_n, eval_p = pm_tot, pm_err, pm_n, pm_p
            elif port_config == "straight_port":
                pm_tot, pm_err, pm_n, pm_p = z0_tot, z0_err, z0_n, z0_p
                eval_tot, eval_err, eval_n, eval_p = pm_tot, pm_err, pm_n, pm_p
            else:
                pm_tot, pm_err, pm_n, pm_p = z0_tot, z0_err, z0_n, z0_p
                eval_tot, eval_err, eval_n, eval_p = blk_tot, blk_err, blk_n, blk_p

            th = sp.get_tally(name="fw_heating")
            heat_scale = s_heat_rate * EV_TO_JOULE / meta["fw_vol_cm3"]
            fw_heat = float(th.mean.ravel()[0]) * heat_scale
            fw_heat_err = float(th.std_dev.ravel()[0]) * heat_scale

            # Save 2D midplane mesh slice (.npz) for fast plot regeneration
            m_scale_dose = (1.0 / meta["mesh_voxel_vol_cm3"]) * s_dose_rate * 1e-6 * 3600.0
            m_scale_heat = s_heat_rate * EV_TO_JOULE / meta["mesh_voxel_vol_cm3"]
            mn = sp.get_tally(name="mesh_neutron_dose").mean.reshape((MESH_NZ, MESH_NX)) * m_scale_dose
            mp = sp.get_tally(name="mesh_photon_dose").mean.reshape((MESH_NZ, MESH_NX)) * m_scale_dose
            mh = sp.get_tally(name="mesh_heating").mean.reshape((MESH_NZ, MESH_NX)) * m_scale_heat

            mesh_npz = task["mesh_dir"] / f"{run_key}_mesh.npz"
            np.savez_compressed(
                mesh_npz,
                dose_xz=mn + mp,
                heat_xz=mh,
                x_edges=np.linspace(R_IN_CM, meta["r_det_cm"], MESH_NX + 1),
                z_edges=np.linspace(-MESH_Z_HALF, MESH_Z_HALF, MESH_NZ + 1),
            )

        rel_err_pct = 100.0 * eval_err / eval_tot if eval_tot > 0.0 else 100.0
        gamma_frac_pct = 100.0 * eval_p / eval_tot if eval_tot > 0.0 else 0.0
        all_warnings = warn_gen + warn_prod
        if all_warnings:
            print(f"[OpenMC 3D WARN {run_key}] {all_warnings[0]}", flush=True)

        return {
            "run_key": run_key,
            "arch_id": task["arch_id"],
            "arch_label": task["arch_label"],
            "port_config": port_config,
            "layers_json": json.dumps(layers),
            "total_thickness_cm": meta["total_thickness_cm"],
            "areal_mass_kg_m2": meta["areal_mass_kg_m2"],
            "areal_cost_usd_m2": meta["areal_cost_usd_m2"],
            "gen_histories": gen_p * gen_b,
            "prod_histories": prod_p * prod_b,
            "port_mouth_dose_uSv_hr": pm_tot,
            "port_mouth_err_uSv_hr": pm_err,
            "z0_los_dose_uSv_hr": z0_tot,
            "z0_los_err_uSv_hr": z0_err,
            "bulk_wall_dose_uSv_hr": blk_tot,
            "bulk_wall_err_uSv_hr": blk_err,
            "rel_err_pct": rel_err_pct,
            "gamma_frac_pct": gamma_frac_pct,
            "fw_heating_w_cm3": fw_heat,
            "fw_heating_err_w_cm3": fw_heat_err,
            "streaming_factor_vs_solid": np.nan,
            "stepped_suppression_factor": np.nan,
            "ww_gen_time_s": round(gen_time_s, 3),
            "runtime_s": round(prod_time_s, 3),
            "total_time_s": round(gen_time_s + prod_time_s, 3),
            "status": "ok",
            "warning_count": len(all_warnings),
            # Watchdog compatibility fields
            "neutron_uSv_hr": eval_n,
            "photon_uSv_hr": eval_p,
            "total_uSv_hr": eval_tot,
        }
    except Exception as exc:
        print(f"[3D Worker FAIL {run_key}] {exc}", file=sys.stderr, flush=True)
        return {
            "run_key": run_key,
            "arch_id": task["arch_id"],
            "arch_label": task["arch_label"],
            "port_config": port_config,
            "layers_json": json.dumps(layers),
            "total_thickness_cm": sum(t for _, t in layers),
            "areal_mass_kg_m2": sum(RHO_G_CM3[m] * t * 10.0 for m, t in layers),
            "areal_cost_usd_m2": sum(RHO_G_CM3[m] * t * 10.0 * COST_USD_KG[m] for m, t in layers),
            "gen_histories": gen_p * gen_b,
            "prod_histories": prod_p * prod_b,
            "port_mouth_dose_uSv_hr": np.nan,
            "port_mouth_err_uSv_hr": np.nan,
            "z0_los_dose_uSv_hr": np.nan,
            "z0_los_err_uSv_hr": np.nan,
            "bulk_wall_dose_uSv_hr": np.nan,
            "bulk_wall_err_uSv_hr": np.nan,
            "rel_err_pct": np.nan,
            "gamma_frac_pct": np.nan,
            "fw_heating_w_cm3": np.nan,
            "fw_heating_err_w_cm3": np.nan,
            "streaming_factor_vs_solid": np.nan,
            "stepped_suppression_factor": np.nan,
            "ww_gen_time_s": 0.0,
            "runtime_s": 0.0,
            "total_time_s": 0.0,
            "status": f"error: {type(exc).__name__}",
            "warning_count": 1,
        }


def compute_streaming_factors(df: pd.DataFrame) -> pd.DataFrame:
    """Populate streaming_factor_vs_solid and stepped_suppression_factor per architecture."""
    out = df.copy()
    for arch_id, grp in out.groupby("arch_id"):
        solid_r = grp[grp["port_config"] == "solid_wall"]
        str_r = grp[grp["port_config"] == "straight_port"]
        if solid_r.empty:
            continue
        solid_dose = float(solid_r.iloc[0]["bulk_wall_dose_uSv_hr"])
        str_dose = float(str_r.iloc[0]["port_mouth_dose_uSv_hr"]) if not str_r.empty else np.nan
        for idx in grp.index:
            pm = float(out.loc[idx, "port_mouth_dose_uSv_hr"])
            if solid_dose > 0.0 and np.isfinite(pm):
                out.loc[idx, "streaming_factor_vs_solid"] = pm / solid_dose
            if out.loc[idx, "port_config"] == "stepped_port" and pm > 0.0 and np.isfinite(str_dose):
                out.loc[idx, "stepped_suppression_factor"] = str_dose / pm
    return out


def plot_3d_tokamak_heatmaps(df: pd.DataFrame, mesh_dir: Path, out_file: Path) -> None:
    """Create 220-DPI 2x2 3D tokamak streaming & radial nuclear heating figure."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2))
    ax_s, ax_d, ax_bar, ax_h = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Pick AI Top Occupational (or first available architecture) for the 2D heatmaps
    pref = ["ai_occ_5layer", "exp07_ss316l_hybrid", "exp07_tungsten_bpe", "ai_pub_5layer"]
    chosen_arch = next((a for a in pref if a in set(df["arch_id"])), df["arch_id"].iloc[0])
    chosen_label = str(df[df["arch_id"] == chosen_arch]["arch_label"].iloc[0])

    # Load straight & stepped mesh slices for shared log-color scale
    def _load_mesh(arch_id: str, pcfg: str):
        p = mesh_dir / f"{arch_id}__{pcfg}_mesh.npz"
        return np.load(p) if p.is_file() else None

    m_str = _load_mesh(chosen_arch, "straight_port")
    m_stp = _load_mesh(chosen_arch, "stepped_port")
    vals = []
    for m in (m_str, m_stp):
        if m is not None:
            arr = m["dose_xz"]
            pos = arr[arr > 0.0]
            if len(pos):
                vals.append(pos)
    vmin = max(1e-2, float(np.min(np.concatenate(vals))) if vals else 1e-2)
    vmax = max(vmin * 10.0, float(np.max(np.concatenate(vals))) if vals else 1e6)

    for ax, m_data, title in [
        (ax_s, m_str, f"A. Straight 20 cm Port Streaming ({chosen_label})"),
        (ax_d, m_stp, f"B. Stepped Dogleg + 10 cm Pb Collar ({chosen_label})"),
    ]:
        if m_data is not None:
            dose_xz = np.where(m_data["dose_xz"] > 0.0, m_data["dose_xz"], vmin)
            xe = m_data["x_edges"]
            ze = m_data["z_edges"]
            im = ax.pcolormesh(
                xe,
                ze,
                np.log10(dose_xz),
                cmap="inferno",
                vmin=math.log10(vmin),
                vmax=math.log10(vmax),
                shading="auto",
            )
            cbar = plt.colorbar(im, ax=ax)
            cbar.set_label("log10(Dose Rate [µSv/hr])", fontsize=9.2)
        ax.set_xlabel("Radial Position R [cm]", fontsize=10.2)
        ax.set_ylabel("Vertical Position Z [cm]", fontsize=10.2)
        ax.set_title(title, fontsize=10.4)

    # Panel C: Port-Mouth & Bulk-Wall Dose Rates across all 4 architectures
    archs = list(dict.fromkeys(df["arch_id"]))
    x = np.arange(len(archs))
    w = 0.25
    floor_v = 1e-3
    for offset, pcfg, col, lbl in [
        (-w, "solid_wall", "#16a34a", "Solid Wall (Bulk)"),
        (0.0, "straight_port", "#dc2626", "Straight 20 cm Port"),
        (w, "stepped_port", "#2563eb", "Stepped Dogleg Port"),
    ]:
        ys, es = [], []
        for aid in archs:
            sub = df[(df["arch_id"] == aid) & (df["port_config"] == pcfg)]
            if sub.empty:
                ys.append(floor_v); es.append(0.0)
            else:
                v = float(sub.iloc[0]["bulk_wall_dose_uSv_hr"] if pcfg == "solid_wall" else sub.iloc[0]["port_mouth_dose_uSv_hr"])
                e = float(sub.iloc[0]["bulk_wall_err_uSv_hr"] if pcfg == "solid_wall" else sub.iloc[0]["port_mouth_err_uSv_hr"])
                ys.append(v if (np.isfinite(v) and v > 0.0) else floor_v)
                es.append(e if np.isfinite(e) else 0.0)
        y_arr = np.array(ys)
        e_arr = np.array(es)
        ax_bar.bar(x + offset, y_arr, width=w, color=col, edgecolor="#1e293b", label=lbl)
        ax_bar.errorbar(x + offset, y_arr, yerr=[np.minimum(e_arr, 0.9 * y_arr), e_arr], fmt="none", ecolor="#0f172a", capsize=2.5)

    ax_bar.axhline(NRC_OCC_LIMIT_USV_HR, color="#b91c1c", linestyle="--", linewidth=1.3, label="NRC Occ. (25 µSv/hr)")
    ax_bar.axhline(NRC_PUB_2000_LIMIT_USV_HR, color="#0284c7", linestyle=":", linewidth=1.4, label="NRC Pub. (0.50 µSv/hr)")
    ax_bar.set_yscale("log")
    ymax_bar = max(float(df["port_mouth_dose_uSv_hr"].max()), float(df["bulk_wall_dose_uSv_hr"].max()), 100.0)
    ax_bar.set_ylim(floor_v * 0.3, ymax_bar * 25.0)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([str(df[df["arch_id"] == a]["arch_label"].iloc[0]).replace(" ", "\n", 2) for a in archs], fontsize=8.2)
    ax_bar.set_ylabel("Biological Dose Rate [µSv/hr]", fontsize=10.2)
    ax_bar.set_title("C. 3D Sector Dose: Solid vs. Straight vs. Stepped Port", fontsize=10.5)
    ax_bar.grid(True, which="both", linestyle="--", alpha=0.30)
    ax_bar.legend(loc="upper center", ncol=2, fontsize=7.4, frameon=True)

    # Panel D: Radial Nuclear Heating Profile [W/cm^3] at 1 MW/m^2 wall load (off-axis solid zone)
    colors_h = ["#16a34a", "#7c3aed", "#2563eb", "#d97706"]
    for aid, col in zip(archs, colors_h):
        m_sol = _load_mesh(aid, "solid_wall")
        if m_sol is None:
            continue
        xe = m_sol["x_edges"]
        ze = m_sol["z_edges"]
        xm = 0.5 * (xe[:-1] + xe[1:])
        zm = 0.5 * (ze[:-1] + ze[1:])
        z_mask = (zm >= -120.0) & (zm <= -60.0)
        prof = np.mean(m_sol["heat_xz"][z_mask, :], axis=0)
        lbl = str(df[df["arch_id"] == aid]["arch_label"].iloc[0])
        fw_val = float(df[(df["arch_id"] == aid) & (df["port_config"] == "solid_wall")]["fw_heating_w_cm3"].iloc[0])
        pos = np.where(prof > 0.0, prof, np.nan)
        ax_h.plot(xm, pos, marker="o", markersize=3.5, linewidth=1.8, color=col, label=f"{lbl} (FW={fw_val:.2f} W/cm³)")

    ax_h.set_yscale("log")
    ax_h.set_xlabel("Radial Position R [cm]", fontsize=10.2)
    ax_h.set_ylabel("Nuclear Heating [W/cm³] @ 1 MW/m²", fontsize=10.2)
    ax_h.set_title("D. Radial Nuclear Heating Profile (heating-local)", fontsize=10.5)
    ax_h.grid(True, which="both", linestyle="--", alpha=0.30)
    ax_h.legend(loc="upper right", fontsize=7.6, frameon=True)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    plt.close(fig)


def main() -> None:
    args = parse_common_args("Experiment 09 Full 3D Cylindrical Tokamak Sector Validation", default_max_run_s=7200)
    out_data = Path("runs/smoke_out") if args.smoke else Path("data")
    out_fig = Path("runs/smoke_out") if args.smoke else Path("figures")
    mesh_dir = out_data / "exp09_3d_meshes"
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)
    mesh_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_data / "exp09_3d_tokamak_validation.csv"
    fig_path = out_fig / "exp09_3d_tokamak_heatmaps.png"

    if args.plot_only:
        df = pd.read_csv(csv_path)
        plot_3d_tokamak_heatmaps(df, mesh_dir, fig_path)
        print(f"Plot regenerated: {fig_path}", flush=True)
        return

    archs = load_4_architectures(out_data)
    gen_p, gen_b = (1_000, 2) if args.smoke else (50_000, 12)
    prod_p, prod_b = (2_000, 2) if args.smoke else (100_000, 100)

    tasks: list[dict[str, Any]] = []
    idx = 0
    for arch in archs:
        for pcfg in PORT_CONFIGS:
            idx += 1
            rk = f"{arch['arch_id']}__{pcfg}"
            tasks.append({
                "run_key": rk,
                "arch_id": arch["arch_id"],
                "arch_label": arch["arch_label"],
                "port_config": pcfg,
                "layers": arch["layers"],
                "gen_particles": gen_p,
                "gen_batches": gen_b,
                "prod_particles": prod_p,
                "prod_batches": prod_b,
                "threads": args.threads_per_worker,
                "max_run_seconds": args.max_run_seconds,
                "smoke": args.smoke,
                "seed": 7000 + idx,
                "mesh_dir": mesh_dir,
            })

    watchdog = HealthWatchdog(
        out_data=out_data,
        out_fig=out_fig,
        gcs_bucket=args.gcs_bucket,
        max_budget_usd=args.max_budget_usd,
        hourly_rate_usd=args.hourly_rate_usd,
        check_every=args.check_every,
        smoke=args.smoke,
        total_planned_runs=len(tasks),
    )

    existing_df = pd.read_csv(csv_path) if csv_path.is_file() else pd.DataFrame(columns=CSV_COLUMNS_3D)
    completed_keys = set(existing_df["run_key"].astype(str)) if not existing_df.empty else set()
    rows = existing_df.to_dict("records") if not existing_df.empty else []
    pending = [t for t in tasks if t["run_key"] not in completed_keys]

    if pending:
        with ProcessPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futures = {pool.submit(run_3d_worker, t): t for t in pending}
            for fut in as_completed(futures):
                row = fut.result()
                rows.append(row)
                completed_keys.add(row["run_key"])

                df_cur = compute_streaming_factors(pd.DataFrame(rows))
                df_cur[CSV_COLUMNS_3D].to_csv(csv_path, index=False)

                print(
                    f"[3D {len(rows):2d}/{len(tasks)}] {row['arch_label']:25s} | {row['port_config']:13s} | "
                    f"Port={row['port_mouth_dose_uSv_hr']:8.3g} | Bulk={row['bulk_wall_dose_uSv_hr']:8.3g} uSv/hr | "
                    f"FW={row['fw_heating_w_cm3']:6.3f} W/cm3 ({row['status']})",
                    flush=True,
                )

                # Watchdog check + GCS sync after every 3D run
                wd_rows = []
                for r in rows:
                    if "total_uSv_hr" in r:
                        wd_rows.append(r)
                    else:
                        d_tot = float(
                            r.get("bulk_wall_dose_uSv_hr", 0.0)
                            if r.get("port_config") == "solid_wall"
                            else r.get("port_mouth_dose_uSv_hr", 0.0)
                        )
                        gf = float(r.get("gamma_frac_pct", 0.0)) / 100.0
                        wd_rows.append({
                            **r,
                            "neutron_uSv_hr": d_tot * (1.0 - gf),
                            "photon_uSv_hr": d_tot * gf,
                            "total_uSv_hr": d_tot,
                        })
                watchdog.check_gate2_rolling(wd_rows, wd_rows, completed_keys)
                sync_to_gcs(args.gcs_bucket, out_data, out_fig)

    df_final = compute_streaming_factors(pd.DataFrame(rows))[CSV_COLUMNS_3D]
    df_final.to_csv(csv_path, index=False)
    plot_3d_tokamak_heatmaps(df_final, mesh_dir, fig_path)
    sync_to_gcs(args.gcs_bucket, out_data, out_fig)
    print(f"Exp 09 Part 2 complete. Saved: {csv_path}, {fig_path}", flush=True)


if __name__ == "__main__":
    main()

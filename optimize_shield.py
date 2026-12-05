"""
Experiment 02: Multi-Objective Shielding Optimizer (OpenMC)
Sweeps 2-layer and 3-layer (sandwich) BPE/Lead shield configurations for a
14.1 MeV D-T fusion neutron source, computes ICRP-116 effective dose rates,
identifies the Pareto-optimal frontier (Dose Rate vs. Areal Mass), and exports
CSV data + publication-ready figures.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shield_starter import run_shield_simulation


def find_pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    """Return non-dominated rows minimizing both areal_mass_kg_m2 and total_uSv_hr."""
    sorted_df = df.sort_values("areal_mass_kg_m2").reset_index(drop=True)
    pareto_rows = []
    best_dose = np.inf
    for _, row in sorted_df.iterrows():
        if row["total_uSv_hr"] < best_dose:
            pareto_rows.append(row)
            best_dose = row["total_uSv_hr"]
    return pd.DataFrame(pareto_rows)


def build_sweep_configs() -> list[dict]:
    """Generate 2-layer and 3-layer shield designs across thicknesses & Lead fractions."""
    configs = []
    total_thicknesses = [40.0, 60.0]  # cm
    lead_fractions = [0.0, 0.15, 0.30, 0.50, 0.70]

    for total_cm in total_thicknesses:
        for f_pb in lead_fractions:
            pb_cm = round(total_cm * f_pb, 2)
            bpe_cm = round(total_cm - pb_cm, 2)

            if pb_cm == 0.0:
                configs.append({
                    "arch": "Pure BPE",
                    "total_cm": total_cm,
                    "lead_frac": f_pb,
                    "layers": [("bpe", bpe_cm)],
                })
                continue

            # 1. BPE -> Lead (moderator first, gamma shield last)
            configs.append({
                "arch": "BPE -> Lead",
                "total_cm": total_cm,
                "lead_frac": f_pb,
                "layers": [("bpe", bpe_cm), ("lead", pb_cm)],
            })

            # 2. Lead -> BPE (inelastic fast-neutron degrader first)
            configs.append({
                "arch": "Lead -> BPE",
                "total_cm": total_cm,
                "lead_frac": f_pb,
                "layers": [("lead", pb_cm), ("bpe", bpe_cm)],
            })

            # 3. 3-Layer Sandwich: 70% Lead front (fast-n degrader), 30% back (gamma shield)
            pb_front = round(0.7 * pb_cm, 2)
            pb_back = round(pb_cm - pb_front, 2)
            configs.append({
                "arch": "Lead -> BPE -> Lead (Sandwich)",
                "total_cm": total_cm,
                "lead_frac": f_pb,
                "layers": [("lead", pb_front), ("bpe", bpe_cm), ("lead", pb_back)],
            })

    return configs


def plot_results(df: pd.DataFrame, pareto: pd.DataFrame, out_file: Path):
    """Create a 2-panel figure: Pareto Frontier + Secondary Gamma Fraction."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

    styles = {
        "Pure BPE": {"color": "#10b981", "marker": "D"},
        "BPE -> Lead": {"color": "#ef4444", "marker": "o"},
        "Lead -> BPE": {"color": "#3b82f6", "marker": "s"},
        "Lead -> BPE -> Lead (Sandwich)": {"color": "#8b5cf6", "marker": "^"},
    }

    # --- Panel A: Dose Rate vs. Areal Mass (Pareto Frontier) ---
    for arch, group in df.groupby("arch"):
        st = styles[arch]
        ax1.errorbar(
            group["areal_mass_kg_m2"],
            group["total_uSv_hr"],
            yerr=group["total_err"],
            fmt=st["marker"],
            color=st["color"],
            markersize=7,
            capsize=3,
            label=arch,
            alpha=0.88,
        )

    ax1.plot(
        pareto["areal_mass_kg_m2"],
        pareto["total_uSv_hr"],
        color="#111827",
        linestyle="--",
        linewidth=2.0,
        label="Pareto Frontier",
        zorder=5,
    )

    ax1.set_yscale("log")
    ax1.set_xlabel("Shield Areal Mass [kg/m²]", fontsize=11)
    ax1.set_ylabel("Total Effective Dose Rate [µSv/hr] (log scale)", fontsize=11)
    ax1.set_title("A. Dose Rate vs. Areal Mass Pareto Frontier (40 & 60 cm)", fontsize=11.5)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(frameon=True, fontsize=9)

    # --- Panel B: Secondary Gamma Dose Share at 60 cm ---
    df60 = df[(df["total_cm"] == 60.0) & (df["lead_frac"] > 0)].sort_values("lead_frac")
    for arch in ["BPE -> Lead", "Lead -> BPE", "Lead -> BPE -> Lead (Sandwich)"]:
        sub = df60[df60["arch"] == arch]
        st = styles[arch]
        ax2.plot(
            sub["lead_frac"] * 100.0,
            sub["gamma_frac_pct"],
            marker=st["marker"],
            color=st["color"],
            linewidth=2.0,
            markersize=7,
            label=arch,
        )

    ax2.set_xlabel("Lead Volume Fraction [% of 60 cm Shield]", fontsize=11)
    ax2.set_ylabel("Secondary Gamma Share of Total Dose [%]", fontsize=11)
    ax2.set_title("B. Secondary Capture-Gamma Contribution (60 cm Shield)", fontsize=11.5)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, fontsize=9)

    plt.tight_layout()
    plt.savefig(out_file, dpi=220)
    print(f"\nSaved figure to {out_file}")


def main():
    Path("data").mkdir(exist_ok=True)
    Path("figures").mkdir(exist_ok=True)

    configs = build_sweep_configs()
    rows = []

    print(f"Running {len(configs)} OpenMC coupled neutron-photon simulations...")
    for idx, cfg in enumerate(configs, start=1):
        arch_slug = (
            cfg["arch"]
            .lower()
            .replace(" ", "_")
            .replace("->", "to")
            .replace("(", "")
            .replace(")", "")
        )
        run_name = f"exp02_{idx:02d}_{arch_slug}_{int(cfg['total_cm'])}cm"
        res = run_shield_simulation(
            layers=cfg["layers"],
            run_name=run_name,
            particles=25_000,
            batches=10,
        )
        res["arch"] = cfg["arch"]
        res["total_cm"] = cfg["total_cm"]
        res["lead_frac"] = cfg["lead_frac"]
        res["rel_err_pct"] = 100.0 * res["total_err"] / max(res["total_uSv_hr"], 1e-12)
        res["gamma_frac_pct"] = 100.0 * res["photon_uSv_hr"] / max(res["total_uSv_hr"], 1e-12)
        rows.append(res)

        print(
            f"[{idx:2d}/{len(configs)}] {cfg['arch']:30s} | {cfg['total_cm']:4.0f} cm | "
            f"Pb={cfg['lead_frac']*100:4.0f}% | Mass={res['areal_mass_kg_m2']:6.0f} kg/m² | "
            f"Total={res['total_uSv_hr']:9.1f} µSv/hr (±{res['rel_err_pct']:4.2f}%, Gamma={res['gamma_frac_pct']:4.1f}%)"
        )

    df = pd.DataFrame(rows)
    csv_path = Path("data/exp02_sweep_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved raw results to {csv_path}")

    pareto = find_pareto_front(df)
    print("\n=== PARETO-OPTIMAL SHIELD DESIGNS ===")
    cols = ["arch", "total_cm", "lead_frac", "areal_mass_kg_m2", "total_uSv_hr", "rel_err_pct", "gamma_frac_pct"]
    print(pareto[cols].to_string(index=False))

    plot_results(df, pareto, Path("figures/exp02_pareto_frontier.png"))


if __name__ == "__main__":
    main()
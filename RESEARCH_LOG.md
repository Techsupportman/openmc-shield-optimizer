# OpenMC Radiation Shielding Research Log

## Environment & Physics Baseline
- **Code:** OpenMC 0.16.0 (WSL2 Ubuntu)
- **Nuclear Data Library:** ENDF/B-VIII.0 (continuous-energy neutron + photon + thermal scattering)
- **Dose Conversion:** ICRP-116 Effective Dose Coefficients (Anterior–Posterior geometry)
- **Thermal Scattering:** `c_H_in_CH2` $S(\alpha,\beta)$ applied to hydrogen in Borated HDPE
- **Source:** 14.1 MeV D–T fusion monodirectional neutron beam, reference flux $\Phi_0 = 10^6\ \text{n}/(\text{cm}^2\cdot\text{s})$
- **Geometry:** 1D infinite slab (reflective $y, z$ boundaries at $\pm 50\text{ cm}$), 10 cm air scoring cell behind shield

---

## Experiment 01 — Baseline 40 cm Layer-Order Study (2026-12-04)
- **Script:** `shield_starter.py` (`50,000` particles/batch × `20` batches = $10^6$ histories)
- **Hypothesis:** Placing 5 wt% Borated HDPE (BPE) in front of Lead will minimize total dose by moderating/capturing neutrons first and blocking secondary capture gammas at the back.
- **Results (Identical 40 cm thickness & $1419.0\ \text{kg/m}^2$ areal mass):**

| Configuration | Neutron Dose [µSv/hr] | Secondary Gamma Dose [µSv/hr] | Total Dose [µSv/hr] | Rel. Error |
| :--- | :---: | :---: | :---: | :---: |
| BPE (30 cm) → Lead (10 cm) | 316,602.07 ± 1,329.73 | 390.77 ± 6.27 | 316,992.84 ± 1,329.74 | 0.42% |
| Lead (10 cm) → BPE (30 cm) | 156,578.68 ± 1,074.63 | 2,934.39 ± 13.12 | 159,513.07 ± 1,074.71 | 0.67% |

- **Key Finding (Hypothesis Refuted):** Putting Lead in front cut total effective dose by **49.7%** at identical mass. At 14.1 MeV, hydrogen's elastic cross section is low, so fast neutrons stream through front-placed BPE. Front-placed Lead slows 14.1 MeV neutrons via $(n, n'\gamma)$ inelastic scattering and $(n, 2n)$ reactions into the ~1–2 MeV range where BPE moderates them far more efficiently.
- **Trade-off Observed:** Moving Lead to the front increased secondary gamma dose by **7.5×** (391 → 2,934 µSv/hr) because capture gammas from BPE are unshielded at the rear.
- **Plot:** `figures/exp01_layer_order_40cm.png`
- **Next Iteration (Experiment 02):** Test a 3-layer **Lead → BPE → Lead** sandwich architecture alongside 2-layer designs across 40 cm and 60 cm thicknesses to map the Dose Rate vs. Areal Mass Pareto frontier.

# OpenMC Radiation Shielding Research Log

## Simulation Baseline
OpenMC 0.16.0 runs on WSL2 Ubuntu. OpenMC 0.16.0 reads cross sections from ENDF/B-VIII.0. The model applies ICRP-116 dose coefficients in Anterior-Posterior geometry. The model applies `c_H_in_CH2` thermal scattering to hydrogen in 5 wt% Borated High-Density Polyethylene (BPE). The source emits a monodirectional 14.1 MeV neutron beam along the +x axis. The 14.1 MeV neutron beam has a flux of $10^6\ \text{n}/(\text{cm}^2\cdot\text{s})$. The geometry models a 1D shield with reflective y and z boundaries at $\pm 50\ \text{cm}$. A 10 cm Air detector cell sits behind the shield. OpenMC 0.16.0 tracks neutrons and photons in fixed-source mode.

## Experiment 01 (2026-12-04)
Code for Experiment 01 resides on branch `experiment-1`. Experiment 01 ran `shield_starter.py` with 50,000 particles per batch across 20 batches. Each run in Experiment 01 simulated 1,000,000 neutron histories. Experiment 01 tested two shield configurations with a 40.0 cm shield thickness and a 1,419.0 kg/m² areal mass.

Run 1 placed 30.0 cm of BPE in front of 10.0 cm of Lead (`BPE -> Lead`). Run 1 produced a neutron dose rate of 316,602.07 ± 1,329.73 µSv/hr. Run 1 produced a gamma dose rate of 390.77 ± 6.27 µSv/hr. Run 1 produced a total dose rate of 316,992.84 ± 1,329.74 µSv/hr. Run 1 produced a relative error of 0.42%.

Run 2 placed 10.0 cm of Lead in front of 30.0 cm of BPE (`Lead -> BPE`). Run 2 produced a neutron dose rate of 156,578.68 ± 1,074.63 µSv/hr. Run 2 produced a gamma dose rate of 2,934.39 ± 13.12 µSv/hr. Run 2 produced a total dose rate of 159,513.07 ± 1,074.71 µSv/hr. Run 2 produced a relative error of 0.67%.

Run 2 reduced the total dose rate by 49.7% relative to Run 1. Run 2 increased the gamma dose rate by a factor of 7.5 relative to Run 1.

![Experiment 01 Layer Order Comparison](figures/exp01_layer_order_40cm.png)

## Experiment 02 (2026-12-05)
Code and raw CSV data for Experiment 02 reside on branch `experiment-2`. Experiment 02 executed 26 runs with 25,000 particles per batch across 10 batches. Each run in Experiment 02 simulated 250,000 neutron histories. Experiment 02 tested shield thicknesses of 40.0 cm and 60.0 cm. Experiment 02 tested Lead volume fractions of 0%, 15%, 30%, 50%, and 70%. Experiment 02 tested four shield configurations: `Pure BPE`, `BPE -> Lead`, `Lead -> BPE`, and `Lead -> BPE -> Lead`. The `Lead -> BPE -> Lead` shield configuration placed 70% of the Lead in front of BPE. The `Lead -> BPE -> Lead` shield configuration placed 30% of the Lead behind BPE.

Six runs formed the Pareto frontier for areal mass and total dose rate:

| Shield Configuration | Shield Thickness [cm] | Lead Volume Fraction [%] | Areal Mass [kg/m²] | Total Dose Rate [µSv/hr] | Relative Error [%] | Gamma Share [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure BPE | 40.0 | 0 | 380.0 | 213,188.7 | 0.67 | 1.77 |
| Pure BPE | 60.0 | 0 | 570.0 | 43,923.4 | 1.69 | 4.32 |
| Lead -> BPE | 60.0 | 15 | 1,505.1 | 35,035.5 | 2.11 | 3.98 |
| Lead -> BPE | 60.0 | 30 | 2,440.2 | 27,026.5 | 1.48 | 3.60 |
| Lead -> BPE | 60.0 | 50 | 3,687.0 | 19,413.1 | 1.95 | 4.39 |
| Lead -> BPE | 60.0 | 70 | 4,933.8 | 15,378.9 | 4.05 | 7.62 |

Zero `BPE -> Lead` runs appeared on the Pareto frontier. Zero `Lead -> BPE -> Lead` runs appeared on the Pareto frontier. In the `BPE -> Lead` shield configuration, total dose rate increased as Lead volume fraction increased.

Run 26 tested `Lead -> BPE -> Lead` at 60.0 cm shield thickness, 70% Lead volume fraction, and 4,934 kg/m² areal mass. Run 26 produced a total dose rate of 32,975.1 µSv/hr. Run 26 produced a relative error of 1.43%. Run 26 produced a gamma share of 0.1%. At 60.0 cm shield thickness and 70% Lead volume fraction, Run 26 reduced the gamma share from 7.62% to 0.1%. At 60.0 cm shield thickness and 70% Lead volume fraction, Run 26 increased the total dose rate from 15,378.9 µSv/hr to 32,975.1 µSv/hr.

![Experiment 02 Pareto Frontier](figures/exp02_pareto_frontier.png)

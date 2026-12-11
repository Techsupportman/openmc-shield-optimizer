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

## Experiment 03 (2026-12-05)
Code and raw CSV data for Experiment 03 reside on branch `experiment-3`. Experiment 03 tested two 100.0 cm shield configurations with a 7,184.0 kg/m² areal mass. Each production run simulated 50,000 particles per batch across 10 batches for 500,000 neutron histories. Each MAGIC weight window generation run used 20,000 particles per batch across 10 batches on a 20-bin 1D mesh. The MAGIC weight window generator used four neutron energy groups (`[0, 1 eV, 10 keV, 1 MeV, 20 MeV]`) and three photon energy groups (`[0, 0.5 MeV, 2 MeV, 20 MeV]`).

| Run | Shield Configuration | Method | Neutron Dose Rate [µSv/hr] | Gamma Dose Rate [µSv/hr] | Total Dose Rate [µSv/hr] | Relative Error [%] | Runtime [s] | WW Gen Time [s] | FOM | Gamma Share [%] |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Lead 60 -> BPE 40 | Analog MC | 285.26 | 152.77 | 438.02 | 6.97 | 8.51 | 0.00 | 24.21 | 34.88 |
| 2 | Lead 60 -> BPE 40 | Multi-Group MAGIC WW | 313.69 | 155.01 | 468.70 | 2.80 | 41.79 | 18.73 | 30.58 | 33.07 |
| 3 | Lead 55 -> BPE 40 -> Lead 5 | Multi-Group MAGIC WW | 439.21 | 2.38 | 441.59 | 4.44 | 68.28 | 34.39 | 7.43 | 0.54 |

An initial 1-group MAGIC test (`0.0–20.0 MeV`) increased runtime from 7.97 s to 25.46 s while reducing relative error from 6.97% to 6.94% (0.32x FOM ratio). Switching to Multi-Group MAGIC in Run 2 increased production runtime from 8.51 s to 41.79 s due to particle splitting and reduced relative error from 6.97% to 2.80%. Run 2 produced a 1.26x production Figure of Merit speedup and a 0.87x end-to-end Figure of Merit ratio relative to Run 1.

Run 3 tested `Lead 55 -> BPE 40 -> Lead 5` using Multi-Group MAGIC WW. Run 3 reduced the gamma dose rate from 155.01 µSv/hr to 2.38 µSv/hr and reduced the gamma share from 33.07% to 0.54% relative to Run 2. Run 3 increased the neutron dose rate from 313.69 µSv/hr to 439.21 µSv/hr and produced a total dose rate of 441.59 ± 19.61 µSv/hr relative to 468.70 ± 13.11 µSv/hr in Run 2.

![Experiment 03 Deep Penetration Benchmark](figures/exp03_ww_benchmark.png)

## Experiment 04 (2026-12-05)
Code and raw CSV data for Experiment 04 reside on branch `experiment-4`. Experiment 04 executed 13 runs with 30,000 particles per batch across 10 batches. Each run in Experiment 04 simulated 300,000 neutron histories. Experiment 04 tested a 60.0 cm shield thickness across four shield configurations: `Pure BPE`, `Lead -> BPE`, `SS316L -> BPE`, and `Tungsten -> BPE`. Experiment 04 tested metal volume fractions of 0%, 15%, 30%, 50%, and 70%. The cost model applied reference unit prices of $6.00/kg for BPE, $2.50/kg for Lead, $4.50/kg for SS316L, and $55.00/kg for Tungsten.

| Run | Shield Configuration | Metal Volume Fraction [%] | Areal Mass [kg/m²] | Material Cost [USD/m²] | Total Dose Rate [µSv/hr] | Relative Error [%] | Gamma Share [%] | Pareto Frontier |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Pure BPE | 0 | 570.0 | 3,420.0 | 43,972.3 | 1.51 | 4.31 | Mass & Cost |
| 2 | Lead -> BPE | 15 | 1,505.1 | 5,458.5 | 35,003.0 | 1.78 | 4.01 | Cost Only |
| 6 | SS316L -> BPE | 15 | 1,204.5 | 6,147.0 | 26,377.8 | 1.90 | 7.33 | Mass & Cost |
| 7 | SS316L -> BPE | 30 | 1,839.0 | 8,874.0 | 14,837.1 | 3.13 | 7.85 | Mass & Cost |
| 8 | SS316L -> BPE | 50 | 2,685.0 | 12,510.0 | 6,442.5 | 3.22 | 11.67 | Mass & Cost |
| 9 | SS316L -> BPE | 70 | 3,531.0 | 16,146.0 | 3,317.9 | 6.57 | 20.41 | Mass & Cost |
| 12 | Tungsten -> BPE | 50 | 6,075.0 | 320,160.0 | 2,282.6 | 6.19 | 13.99 | Mass & Cost |
| 13 | Tungsten -> BPE | 70 | 8,277.0 | 446,856.0 | 596.5 | 13.11 | 23.49 | Mass & Cost |

Seven runs formed the areal mass Pareto frontier: Run 1, Run 6, Run 7, Run 8, Run 9, Run 12, and Run 13. Zero `Lead -> BPE` runs appeared on the areal mass Pareto frontier. Eight runs formed the material cost Pareto frontier, adding Run 2 (`Lead -> BPE` at 15% metal volume fraction).

Run 9 (`SS316L -> BPE`, 70% metal) produced a total dose rate of 3,317.9 µSv/hr at 3,531.0 kg/m² and $16,146.0/m². Run 13 (`Tungsten -> BPE`, 70% metal) produced a total dose rate of 596.5 µSv/hr at 8,277.0 kg/m² and $446,856.0/m². Run 13 reduced the total dose rate by a factor of 5.6 relative to Run 9. Run 13 increased the material cost by a factor of 27.7 relative to Run 9. Run 13 produced a relative error of 13.11% in analog Monte Carlo mode.

![Experiment 04 Material Trade-Off](figures/exp04_material_tradeoff.png)

## Experiment 05 (2026-12-08)
Code and raw CSV data for Experiment 05 reside on branch `experiment-5`. Experiment 05 ran `verify_and_spectra.py` in three parts. Part A.1 compared 14.1 MeV fast-neutron attenuation in Pure Fe and Pure Pb slabs with analytical removal cross sections. Part A.2 measured the relative error convergence against the number of neutron histories. Part B tallied 60-bin neutron energy spectra for four shield configurations.

### Part A.1: Fast-Neutron Attenuation
Part A.1 tested slab thicknesses of 10.0 cm, 20.0 cm, and 30.0 cm. Each run in Part A.1 simulated 25,000 particles per batch across 10 batches for 250,000 neutron histories. The fast-neutron transmission is the neutron surface current above 10 MeV at the slab exit divided by the source flux. The analytical transmission is $e^{-\Sigma_R x}$, where $\Sigma_R$ is the analytical removal cross section. A log-linear fit of the OpenMC fast-neutron transmission gave the fitted removal cross section $\Sigma_{R,\text{MC}}$. The fit included a transmission of 1.0 at 0.0 cm.

| Case | Slab Thickness [cm] | Analytical $\Sigma_R$ [cm⁻¹] | Fitted $\Sigma_{R,\text{MC}}$ [cm⁻¹] | Analytical Transmission | OpenMC Fast-Neutron Transmission | Relative Difference [%] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure Fe | 10.0 | 0.1370 | 0.1355 | 0.2540 | 0.2754 ± 0.0006 | +8.39 |
| Pure Fe | 20.0 | 0.1370 | 0.1355 | 0.0645 | 0.0692 ± 0.0004 | +7.28 |
| Pure Fe | 30.0 | 0.1370 | 0.1355 | 0.0164 | 0.0173 ± 0.0003 | +5.43 |
| Pure Pb | 10.0 | 0.0996 | 0.1001 | 0.3693 | 0.3892 ± 0.0009 | +5.39 |
| Pure Pb | 20.0 | 0.0996 | 0.1001 | 0.1364 | 0.1417 ± 0.0007 | +3.90 |
| Pure Pb | 30.0 | 0.0996 | 0.1001 | 0.0504 | 0.0498 ± 0.0005 | −1.12 |

For Pure Fe, the fitted removal cross section of 0.1355 cm⁻¹ is 1.08% lower than the analytical removal cross section of 0.1370 cm⁻¹. For Pure Pb, the fitted removal cross section of 0.1001 cm⁻¹ is 0.48% higher than the analytical removal cross section of 0.0996 cm⁻¹. In Pure Fe, the OpenMC fast-neutron transmission exceeded the analytical transmission by 5.43% to 8.39%. In Pure Pb, the relative difference ranged from −1.12% to +5.39%.

### Part A.2: Relative Error Convergence
Part A.2 used the Experiment 01 Run 2 shield configuration (`Lead 10 -> BPE 30`, 40.0 cm shield thickness). Each run in Part A.2 used 100 batches with 100, 300, 1,000, 3,000, or 10,000 particles per batch.

| Neutron Histories | Particles per Batch | Total Dose Rate [µSv/hr] | Relative Error [%] |
| :---: | :---: | :---: | :---: |
| 10,000 | 100 | 164,828.73 ± 7,144.05 | 4.33 |
| 30,000 | 300 | 156,287.19 ± 3,806.59 | 2.44 |
| 100,000 | 1,000 | 157,095.61 ± 2,088.18 | 1.33 |
| 300,000 | 3,000 | 158,883.89 ± 1,560.97 | 0.98 |
| 1,000,000 | 10,000 | 159,513.07 ± 911.72 | 0.57 |

A log-log fit of relative error against neutron histories gave an empirical slope of −0.431. The theoretical slope for $1/\sqrt{N}$ convergence is −0.500. From 10,000 to 1,000,000 neutron histories, the relative error decreased from 4.33% to 0.57%. This decrease is a factor of 7.58. The theoretical factor for a 100-fold increase in neutron histories is 10.0.

The 1,000,000-history run produced the Experiment 01 Run 2 mean total dose rate of 159,513.07 µSv/hr. The 100-batch standard deviation of 911.72 µSv/hr is lower than the 20-batch standard deviation of 1,074.71 µSv/hr in Experiment 01. The four lower-history total dose rates differ from the 1,000,000-history total dose rate by 0.35 to 1.06 standard deviations.

### Part B: Neutron Energy Spectra
Part B tested four shield configurations with a 60.0 cm shield thickness: `Pure BPE`, `Lead 30 -> BPE 30`, `SS316L 30 -> BPE 30`, and `Tungsten 30 -> BPE 30`. Each run in Part B simulated 50,000 particles per batch across 10 batches for 500,000 neutron histories. An `openmc.EnergyFilter` divided the range from 0.01 eV to 15.0 MeV into 60 logarithmic bins. A probe cell tallied neutron flux behind the 30.0 cm front layer (x = 30 cm). The Air detector cell tallied neutron flux behind the shield (x = 60 cm).

Each band share is the fraction of total neutron flux in bins grouped by geometric midpoint energy. The `<0.443 MeV` band contains bins 0–49 (0.01 eV to 0.443 MeV). The `0.443–2.579 MeV` band contains bins 50–54. The `2.579–10.55 MeV` band contains bins 55–58. The `>10 MeV` band contains bin 59 (10.55–15.0 MeV). The mean energy `<E>` is the flux-weighted average of the bin midpoint energies.

Behind-metal neutron flux (x = 30 cm):

| Shield Configuration | Total Neutron Flux [n/(cm²·s)] | <0.443 MeV [%] | 0.443–2.579 MeV [%] | 2.579–10.55 MeV [%] | >10 MeV [%] | Mean Energy `<E>` [MeV] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure BPE | 420,230.5 | 27.54 | 15.17 | 28.99 | 28.30 | 5.589 |
| Lead 30 -> BPE 30 | 2,373,639.7 | 58.96 | 35.79 | 2.65 | 2.60 | 0.867 |
| SS316L 30 -> BPE 30 | 1,038,744.2 | 79.63 | 17.38 | 1.16 | 1.82 | 0.506 |
| Tungsten 30 -> BPE 30 | 444,266.2 | 89.59 | 8.19 | 0.74 | 1.48 | 0.365 |

Air detector neutron flux (x = 60 cm):

| Shield Configuration | Total Neutron Flux [n/(cm²·s)] | <0.443 MeV [%] | 0.443–2.579 MeV [%] | 2.579–10.55 MeV [%] | >10 MeV [%] | Mean Energy `<E>` [MeV] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure BPE | 29,713.0 | 12.97 | 14.68 | 39.81 | 32.54 | 6.825 |
| Lead 30 -> BPE 30 | 12,630.0 | 12.71 | 13.81 | 36.62 | 36.86 | 7.138 |
| SS316L 30 -> BPE 30 | 3,724.8 | 13.28 | 12.19 | 36.92 | 37.61 | 7.222 |
| Tungsten 30 -> BPE 30 | 1,328.2 | 12.55 | 14.22 | 36.84 | 36.38 | 7.214 |

At x = 30 cm, the three metal front layers decreased the `>10 MeV` share from 28.30% (Pure BPE) to a range of 1.48% to 2.60%. At x = 30 cm, the three metal front layers decreased the mean energy `<E>` from 5.589 MeV (Pure BPE) to a range of 0.365 MeV to 0.867 MeV.

At x = 30 cm, the Lead front layer increased the `0.443–2.579 MeV` share from 15.17% (Pure BPE) to 35.79%. The SS316L front layer produced a `0.443–2.579 MeV` share of 17.38%. The Tungsten front layer produced a `0.443–2.579 MeV` share of 8.19%.

At x = 30 cm, the `<0.443 MeV` share increased from 27.54% (Pure BPE) to 58.96% (Lead), 79.63% (SS316L), and 89.59% (Tungsten). The mean energy `<E>` decreased from 0.867 MeV (Lead) to 0.506 MeV (SS316L) and 0.365 MeV (Tungsten). At x = 30 cm, the Lead front layer produced a total neutron flux of 2,373,639.7 n/(cm²·s). This value is 2.37 times the source flux of $10^6\ \text{n}/(\text{cm}^2\cdot\text{s})$.

At x = 60 cm, the `<0.443 MeV` share ranged from 12.55% to 13.28% for all four shield configurations. At x = 60 cm, the `0.443–2.579 MeV` share ranged from 12.19% to 14.68%. At x = 60 cm, the `>10 MeV` share ranged from 32.54% to 37.61%. At x = 60 cm, the mean energy `<E>` ranged from 6.825 MeV to 7.222 MeV. At x = 60 cm, `Tungsten 30 -> BPE 30` reduced the total neutron flux by a factor of 22.4 relative to `Pure BPE`. At x = 60 cm, `SS316L 30 -> BPE 30` reduced the total neutron flux by a factor of 8.0 relative to `Pure BPE`. At x = 60 cm, `Lead 30 -> BPE 30` reduced the total neutron flux by a factor of 2.4 relative to `Pure BPE`.

![Experiment 05 Verification and Neutron Spectra](figures/exp05_verification_and_spectra.png)

## Experiment 06 (2026-12-09)
Code and raw CSV data for Experiment 06 reside on branch `experiment-6`. Experiment 06 ran `converged_magic_ww.py` in two parts. Part A compared Analog MC with Multi-Group MAGIC WW for a 60.0 cm Tungsten shield configuration. Part B compared a two-layer shield configuration with a three-layer shield configuration at 120.0 cm shield thickness. The Multi-Group MAGIC weight window generator used four neutron energy groups: `[0, 1 eV, 10 keV, 1 MeV, 20 MeV]`. The Multi-Group MAGIC weight window generator used three photon energy groups: `[0, 0.5 MeV, 2 MeV, 20 MeV]`.

### Part A: Tungsten Multi-Group MAGIC Convergence
Part A tested `Tungsten 42 -> BPE 18` at 60.0 cm shield thickness, 8,277.0 kg/m² areal mass, and $446,856.0/m² material cost. Run 1 used Analog MC with 30,000 particles per batch across 10 batches for 300,000 neutron histories. Run 2 generated Multi-Group MAGIC weight windows on a 20-bin 1D mesh with 20,000 particles per batch across 10 batches (200,000 histories). Run 2 ran production transport with 100,000 particles per batch across 20 batches for 2,000,000 neutron histories.

| Run | Shield Configuration | Method | Neutron Dose Rate [µSv/hr] | Gamma Dose Rate [µSv/hr] | Total Dose Rate [µSv/hr] | Relative Error [%] | Gamma Share [%] | WW Gen Time [s] | Runtime [s] | Production FOM | End-to-End FOM |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Tungsten 42 -> BPE 18 | Analog MC | 456.41 ± 78.06 | 140.14 ± 4.29 | 596.55 ± 78.18 | 13.11 | 23.49 | 0.00 | 7.43 | 7.83 | 7.83 |
| 2 | Tungsten 42 -> BPE 18 | Multi-Group MAGIC WW | 474.03 ± 5.18 | 141.96 ± 1.08 | 615.99 ± 5.29 | 0.86 | 23.05 | 13.52 | 111.20 | 122.03 | 108.79 |

Run 2 reduced the relative error from 13.11% to 0.86% relative to Run 1. This reduction equals a factor of 15.3. Run 2 increased the production Figure of Merit from 7.83 to 122.03, a 15.58x speedup over Run 1. Run 2 increased the end-to-end Figure of Merit from 7.83 to 108.79, a 13.89x speedup over Run 1. Run 2 increased total runtime from 7.43 s to 124.73 s. This total runtime includes 13.52 s of weight window generation time. Run 1 and Run 2 total dose rates differ by 19.45 µSv/hr. This difference yields a Z-score of 0.25.

### Part B: 120 cm Deep-Penetration Sandwich Comparison
Part B tested two 120.0 cm shield configurations using Multi-Group MAGIC WW on a 26-bin 1D mesh. Each run generated weight windows with 25,000 particles per batch across 15 batches for 375,000 neutron histories. Each run simulated production transport with 100,000 particles per batch across 20 batches for 2,000,000 neutron histories. Run 3 tested `SS316L 72 -> BPE 48`. Run 4 tested `SS316L 67 -> BPE 48 -> Lead 5`.

| Run | Shield Configuration | Areal Mass [kg/m²] | Material Cost [USD/m²] | Neutron Dose Rate [µSv/hr] | Gamma Dose Rate [µSv/hr] | Total Dose Rate [µSv/hr] | Relative Error [%] | Gamma Share [%] | WW Gen Time [s] | Runtime [s] |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 3 | SS316L 72 -> BPE 48 | 6,216.0 | 28,656.0 | 1.89 ± 0.09 | 37.19 ± 0.57 | 39.08 ± 0.58 | 1.47 | 95.16 | 48.35 | 227.30 |
| 4 | SS316L 67 -> BPE 48 -> Lead 5 | 6,383.0 | 28,273.5 | 3.84 ± 0.21 | 2.84 ± 0.12 | 6.68 ± 0.24 | 3.62 | 42.48 | 49.38 | 230.34 |

In Run 3, the gamma dose rate of 37.19 ± 0.57 µSv/hr accounted for 95.16% of the total dose rate. In Run 3, the neutron dose rate equaled 1.89 ± 0.09 µSv/hr. Run 4 replaced 5.0 cm of front SS316L with 5.0 cm of rear Lead. Run 4 reduced the gamma dose rate from 37.19 ± 0.57 µSv/hr to 2.84 ± 0.12 µSv/hr. This change reduced the gamma dose rate by 92.37%. Run 4 reduced the gamma share from 95.16% to 42.48%. Run 4 increased the neutron dose rate from 1.89 ± 0.09 µSv/hr to 3.84 ± 0.21 µSv/hr, a 102.88% increase.

Run 4 reduced the total dose rate from 39.08 ± 0.58 µSv/hr to 6.68 ± 0.24 µSv/hr. This reduction equals 82.91% (a factor of 5.85). The total dose rate difference between Run 3 and Run 4 yields a Z-score of 51.85. Run 4 increased the areal mass by 167.0 kg/m² (+2.69%), from 6,216.0 kg/m² to 6,383.0 kg/m². Run 4 reduced the material cost by $382.5/m² (−1.33%), from $28,656.0/m² to $28,273.5/m².

![Experiment 06 Multi-Group MAGIC Convergence and 120 cm Sandwich Proof](figures/exp06_magic_convergence.png)

## Experiment 07 (2026-12-11)
Code and raw CSV data for Experiment 07 reside on branch `experiment-7`. Experiment 07 ran `hybrid_nrc_scaling.py` across 12 runs using Multi-Group MAGIC WW. Experiment 07 tested three shield families across shield thicknesses of 80.0 cm, 100.0 cm, 120.0 cm, and 140.0 cm. The `Lead -> BPE` shield family placed 70% Lead in front of 30% BPE. The `Tungsten -> BPE` shield family placed 70% Tungsten in front of 30% BPE. The `SS316L -> BPE -> Lead 5` shield family placed 5.0 cm of rear Lead behind 35% BPE and front SS316L.

Each production run simulated 50,000 particles per batch across 20 batches for 1,000,000 neutron histories. The Multi-Group MAGIC weight window generator used four neutron energy groups: `[0, 1 eV, 10 keV, 1 MeV, 20 MeV]`. The Multi-Group MAGIC weight window generator used three photon energy groups: `[0, 0.5 MeV, 2 MeV, 20 MeV]`. Runs at 80.0 cm and 100.0 cm generated weight windows with 25,000 particles per batch across 14 batches (350,000 histories). Runs at 120.0 cm generated weight windows with 30,000 particles per batch across 18 batches (540,000 histories). Run 4 and Run 12 at 140.0 cm generated weight windows with 35,000 particles per batch across 20 batches (700,000 histories).

Run 8 (`Tungsten 98 -> BPE 42`, 140.0 cm) applied bounded particle splitting to prevent weight window splitting blowup. Run 8 used a 10 cm weight window mesh (15 bins across 150 cm). Run 8 ran 12 MAGIC iterations with 20,000 particles per batch for 240,000 histories. Run 8 set `max_split=5` and `max_history_splits=200`.

| Run | Shield Configuration | Shield Thickness [cm] | Areal Mass [kg/m²] | Material Cost [USD/m²] | Neutron Dose Rate [µSv/hr] | Gamma Dose Rate [µSv/hr] | Total Dose Rate [µSv/hr] | Relative Error [%] | Gamma Share [%] | WW Gen Time [s] | Runtime [s] |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Lead 56 -> BPE 24 | 80.0 | 6,578.4 | 17,244.0 | 1,836.89 ± 31.85 | 528.19 ± 2.14 | 2,365.08 ± 31.92 | 1.35 | 22.33 | 34.05 | 86.62 |
| 2 | Lead 70 -> BPE 30 | 100.0 | 8,223.0 | 21,555.0 | 230.99 ± 8.25 | 257.74 ± 2.17 | 488.73 ± 8.53 | 1.74 | 52.74 | 35.92 | 98.63 |
| 3 | Lead 84 -> BPE 36 | 120.0 | 9,867.6 | 25,866.0 | 29.99 ± 2.16 | 126.62 ± 1.10 | 156.61 ± 2.42 | 1.55 | 80.85 | 87.10 | 147.54 |
| 4 | Lead 98 -> BPE 42 | 140.0 | 11,512.2 | 30,177.0 | 3.63 ± 0.24 | 64.83 ± 0.63 | 68.46 ± 0.67 | 0.98 | 94.70 | 152.80 | 143.52 |
| 5 | Tungsten 56 -> BPE 24 | 80.0 | 11,036.0 | 595,808.0 | 19.95 ± 0.48 | 15.88 ± 0.37 | 35.83 ± 0.60 | 1.69 | 44.32 | 35.77 | 77.35 |
| 6 | Tungsten 70 -> BPE 30 | 100.0 | 13,795.0 | 744,760.0 | 0.754 ± 0.033 | 1.541 ± 0.047 | 2.295 ± 0.058 | 2.51 | 67.14 | 38.58 | 95.03 |
| 7 | Tungsten 84 -> BPE 36 | 120.0 | 16,554.0 | 893,712.0 | 0.0297 ± 0.0012 | 0.1458 ± 0.0068 | 0.1756 ± 0.0069 | 3.91 | 83.06 | 101.20 | 123.54 |
| 8 | Tungsten 98 -> BPE 42 | 140.0 | 19,313.0 | 1,042,664.0 | 0.00104 ± 0.00006 | 0.01167 ± 0.00046 | 0.01271 ± 0.00046 | 3.62 | 91.79 | 162.31 | 622.35 |
| 9 | SS316L 47 -> BPE 28 -> Lead 5 | 80.0 | 4,593.0 | 19,933.5 | 413.20 ± 7.63 | 13.82 ± 0.54 | 427.02 ± 7.65 | 1.79 | 3.24 | 181.20 | 471.48 |
| 10 | SS316L 60 -> BPE 35 -> Lead 5 | 100.0 | 5,699.5 | 25,012.5 | 32.79 ± 1.26 | 5.75 ± 0.21 | 38.53 ± 1.28 | 3.32 | 14.91 | 217.00 | 577.67 |
| 11 | SS316L 73 -> BPE 42 -> Lead 5 | 120.0 | 6,806.0 | 30,091.5 | 2.21 ± 0.14 | 2.58 ± 0.16 | 4.78 ± 0.21 | 4.46 | 53.86 | 387.39 | 644.17 |
| 12 | SS316L 86 -> BPE 49 -> Lead 5 | 140.0 | 7,912.5 | 35,170.5 | 0.158 ± 0.016 | 0.986 ± 0.068 | 1.145 ± 0.070 | 6.11 | 86.16 | 575.40 | 763.74 |

### U.S. NRC Dose Limit Compliance
Log-linear interpolation between adjacent shield thicknesses gave the minimum shield thickness, areal mass, and material cost for three U.S. NRC limits. The occupational limit equals 25.0 µSv/hr (50 mSv/yr at 2,000 hr/yr). The public limit equals 0.50 µSv/hr (1 mSv/yr at 2,000 hr/yr). The continuous public limit equals 0.114 µSv/hr (1 mSv/yr at 8,760 hr/yr).

| Shield Family | NRC Limit | Limit [µSv/hr] | Status | Bracket [cm] | Min Shield Thickness [cm] | Areal Mass [kg/m²] | Material Cost [USD/m²] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lead -> BPE | Occupational (2,000 hr/yr) | 25.0 | Not reached by 140 cm | — | — | — | — |
| Lead -> BPE | Public (2,000 hr/yr) | 0.50 | Not reached by 140 cm | — | — | — | — |
| Lead -> BPE | Public Continuous (8,760 hr/yr) | 0.114 | Not reached by 140 cm | — | — | — | — |
| Tungsten -> BPE | Occupational (2,000 hr/yr) | 25.0 | Bracketed | 80.0–100.0 | 82.62 | 11,397.3 | 615,312.7 |
| Tungsten -> BPE | Public (2,000 hr/yr) | 0.50 | Bracketed | 100.0–120.0 | 111.86 | 15,430.8 | 833,070.6 |
| Tungsten -> BPE | Public Continuous (8,760 hr/yr) | 0.114 | Bracketed | 120.0–140.0 | 123.29 | 17,007.9 | 918,215.3 |
| SS316L -> BPE -> Lead 5 | Occupational (2,000 hr/yr) | 25.0 | Bracketed | 100.0–120.0 | 104.15 | 5,929.0 | 26,065.7 |
| SS316L -> BPE -> Lead 5 | Public (2,000 hr/yr) | 0.50 | Not reached by 140 cm | — | — | — | — |
| SS316L -> BPE -> Lead 5 | Public Continuous (8,760 hr/yr) | 0.114 | Not reached by 140 cm | — | — | — | — |

The `Lead -> BPE` shield family did not reach the 25.0 µSv/hr occupational limit by 140.0 cm. Run 4 (`Lead 98 -> BPE 42`, 140.0 cm) produced a total dose rate of 68.46 ± 0.67 µSv/hr at 11,512.2 kg/m² areal mass. In Run 4, the gamma dose rate of 64.83 ± 0.63 µSv/hr produced a gamma share of 94.70%.

The `Tungsten -> BPE` shield family reached all three NRC limits within 140.0 cm. At the 25.0 µSv/hr occupational limit, `Tungsten -> BPE` required 82.62 cm shield thickness, 11,397.3 kg/m² areal mass, and $615,312.7/m² material cost. At the 0.50 µSv/hr public limit, `Tungsten -> BPE` required 111.86 cm shield thickness, 15,430.8 kg/m² areal mass, and $833,070.6/m² material cost. At the 0.114 µSv/hr continuous public limit, `Tungsten -> BPE` required 123.29 cm shield thickness, 17,007.9 kg/m² areal mass, and $918,215.3/m² material cost.

At the 25.0 µSv/hr occupational limit, `SS316L -> BPE -> Lead 5` required 104.15 cm shield thickness, 5,929.0 kg/m² areal mass, and $26,065.7/m² material cost. Relative to `Tungsten -> BPE` at 25.0 µSv/hr, `SS316L -> BPE -> Lead 5` increased shield thickness by 21.53 cm (+26.06%). Relative to `Tungsten -> BPE` at 25.0 µSv/hr, `SS316L -> BPE -> Lead 5` reduced areal mass by 47.98% (a factor of 1.92). Relative to `Tungsten -> BPE` at 25.0 µSv/hr, `SS316L -> BPE -> Lead 5` reduced material cost by 95.76% (a factor of 23.6). At 140.0 cm, Run 12 (`SS316L 86 -> BPE 49 -> Lead 5`) produced a total dose rate of 1.145 ± 0.070 µSv/hr. The `SS316L -> BPE -> Lead 5` shield family did not reach the 0.50 µSv/hr public limit by 140.0 cm.

![Experiment 07 Hybrid Shield NRC Scaling](figures/exp07_hybrid_nrc_scaling.png)

## Experiment 08 (2026-12-11)
Code and raw CSV data for Experiment 08 reside on branch `experiment-8`. Experiment 08 ran `hybrid_sensitivity_study.py` across 11 unique runs using Multi-Group MAGIC WW. Every run held shield thickness at 105.0 cm and moderator thickness at 36.75 cm (35%). Run 3 defined the shared baseline shield configuration (`SS316L 63.25 -> 5% BPE 36.75 -> Lead 5`) under a 14.1 MeV D-T Normal source.

Each run generated weight windows with 25,000 particles per batch across 14 batches (350,000 histories). Each production run simulated 50,000 particles per batch across 20 batches for 1,000,000 neutron histories. The Multi-Group MAGIC weight window generator used four neutron energy groups: `[0, 1 eV, 10 keV, 1 MeV, 20 MeV]`. The Multi-Group MAGIC weight window generator used three photon energy groups: `[0, 0.5 MeV, 2 MeV, 20 MeV]`. Every run set `max_history_splits=1000`.

The cost model applied unit prices of $4.50/kg for SS316L, $2.50/kg for Lead, and $250.00/kg for Sintered B4C. For polyethylene moderators, the cost model applied $4.00/kg for 0% BPE, $6.00/kg for 1% BPE, $8.00/kg for 5% BPE, and $16.00/kg for 15% BPE.

| Run | Sweep | Shield Configuration | Source | Areal Mass [kg/m²] | Material Cost [USD/m²] | Neutron Dose Rate [µSv/hr] | Gamma Dose Rate [µSv/hr] | Total Dose Rate [µSv/hr] | Relative Error [%] | Gamma Share [%] | Dose Ratio |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | A | SS316L 68.25 -> 5% BPE 36.75 | 14.1 MeV D-T Normal | 5,827.5 | 27,510.00 | 8.02 ± 0.52 | 66.62 ± 0.99 | 74.64 ± 1.12 | 1.51 | 89.26 | 4.16 |
| 2 | A | SS316L 65.75 -> 5% BPE 36.75 -> Lead 2.5 | 14.1 MeV D-T Normal | 5,911.0 | 27,318.75 | 11.42 ± 1.04 | 14.19 ± 0.50 | 25.61 ± 1.15 | 4.50 | 55.42 | 1.43 |
| 3 | A, B, C | SS316L 63.25 -> 5% BPE 36.75 -> Lead 5 | 14.1 MeV D-T Normal | 5,994.5 | 27,127.50 | 13.63 ± 0.54 | 4.30 ± 0.19 | 17.93 ± 0.58 | 3.22 | 23.98 | 1.00 |
| 4 | A | SS316L 58.25 -> 5% BPE 36.75 -> Lead 10 | 14.1 MeV D-T Normal | 6,161.5 | 26,745.00 | 25.66 ± 1.36 | 0.62 ± 0.10 | 26.28 ± 1.36 | 5.17 | 2.36 | 1.47 |
| 5 | B | SS316L 63.25 -> 0% BPE 36.75 -> Lead 5 | 14.1 MeV D-T Normal | 5,976.1 | 25,584.00 | 16.76 ± 1.37 | 20.17 ± 0.45 | 36.94 ± 1.44 | 3.91 | 54.61 | 2.06 |
| 6 | B | SS316L 63.25 -> 1% BPE 36.75 -> Lead 5 | 14.1 MeV D-T Normal | 5,979.8 | 26,304.30 | 15.13 ± 0.63 | 6.38 ± 0.35 | 21.51 ± 0.72 | 3.37 | 29.66 | 1.20 |
| 7 | B | SS316L 63.25 -> 15% BPE 36.75 -> Lead 5 | 14.1 MeV D-T Normal | 6,023.9 | 30,537.90 | 13.21 ± 0.98 | 3.58 ± 0.15 | 16.80 ± 0.99 | 5.89 | 21.32 | 0.94 |
| 8 | B | SS316L 63.25 -> Sintered B4C 36.75 -> Lead 5 | 14.1 MeV D-T Normal | 6,553.1 | 255,712.50 | 6.28 ± 0.22 | 1.11 ± 0.08 | 7.39 ± 0.23 | 3.18 | 14.99 | 0.41 |
| 9 | C | SS316L 63.25 -> 5% BPE 36.75 -> Lead 5 | 14.1 MeV D-T Isotropic 2pi | 5,994.5 | 27,127.50 | 2.38 ± 0.19 | 2.74 ± 0.16 | 5.12 ± 0.24 | 4.78 | 53.54 | 0.29 |
| 10 | C | SS316L 63.25 -> 5% BPE 36.75 -> Lead 5 | 2.45 MeV D-D Normal | 5,994.5 | 27,127.50 | 0.0006 ± 0.0002 | 2.83 ± 0.20 | 2.83 ± 0.20 | 7.00 | 99.98 | 0.16 |
| 11 | C | SS316L 63.25 -> 5% BPE 36.75 -> Lead 5 | Watt U-235 Fission Normal | 5,994.5 | 27,127.50 | 0.0183 ± 0.0052 | 3.10 ± 0.15 | 3.12 ± 0.15 | 4.80 | 99.41 | 0.17 |

### Sweep A: Rear Lead Cap Thickness
Sweep A varied rear Lead thickness from 0.0 cm to 10.0 cm by trading front SS316L thickness at 105.0 cm shield thickness. Without rear Lead, Run 1 produced a total dose rate of 74.64 ± 1.12 µSv/hr and a gamma share of 89.26%. Adding 2.5 cm of rear Lead in Run 2 reduced the total dose rate by 65.69% to 25.61 ± 1.15 µSv/hr. Run 2 reduced the gamma share from 89.26% to 55.42%.

Increasing rear Lead thickness to 5.0 cm in Run 3 produced the lowest Sweep A total dose rate at 17.93 ± 0.58 µSv/hr. Relative to Run 1, Run 3 reduced the total dose rate by 75.97% (a factor of 4.16, Z = 44.87). Run 3 reduced the gamma dose rate by 93.55%, from 66.62 ± 0.99 µSv/hr to 4.30 ± 0.19 µSv/hr. Run 3 reduced the gamma share from 89.26% to 23.98%. Run 3 increased the neutron dose rate by 70.03%, from 8.02 ± 0.52 µSv/hr to 13.63 ± 0.54 µSv/hr. Relative to Run 1, Run 3 increased areal mass by 167.0 kg/m² (+2.87%) and reduced material cost by $382.50/m² (−1.39%).

Increasing rear Lead thickness to 10.0 cm in Run 4 reduced the gamma share to 2.36% (0.62 ± 0.10 µSv/hr). Run 4 removed 5.0 cm of front SS316L relative to Run 3. That removal increased the neutron dose rate by 88.23%, from 13.63 ± 0.54 µSv/hr to 25.66 ± 1.36 µSv/hr. Relative to Run 3, Run 4 increased the total dose rate by 46.56% to 26.28 ± 1.36 µSv/hr (Z = 5.65). Run 4 increased areal mass by 167.0 kg/m² (+2.79%) and reduced material cost by $382.50/m² (−1.41%) relative to Run 3. Run 3 is the only Sweep A shield configuration below the 25.0 µSv/hr U.S. NRC occupational limit.

### Sweep B: Moderator Chemistry and Sintered B4C Benchmark
Sweep B tested five moderator materials at fixed layer thicknesses (`SS316L 63.25 cm`, moderator 36.75 cm, `Lead 5.0 cm`). Run 5 (0% BPE, pure HDPE) produced a total dose rate of 36.94 ± 1.44 µSv/hr and a gamma share of 54.61%. Adding 1 wt% boron in Run 6 reduced the gamma dose rate by 68.38%, from 20.17 ± 0.45 µSv/hr to 6.38 ± 0.35 µSv/hr. Run 6 reduced the total dose rate by 41.77% to 21.51 ± 0.72 µSv/hr.

Increasing boron loading to 5 wt% in Run 3 reduced the total dose rate by 16.61% relative to Run 6 (Z = 3.86). Relative to Run 5, Run 3 reduced the total dose rate by 51.45% (a factor of 2.06, Z = 12.22). Increasing boron loading to 15 wt% in Run 7 produced a total dose rate of 16.80 ± 0.99 µSv/hr. That 6.34% decrease yielded Z = 0.99 relative to Run 3 and increased material cost by $3,410.40/m² (+12.57%). The boron-loading knee occurs between 1 wt% and 5 wt% BPE.

Replacing 5% BPE with Sintered B4C in Run 8 produced a total dose rate of 7.39 ± 0.23 µSv/hr. Relative to Run 3, Run 8 reduced the total dose rate by 58.78% (a factor of 2.43, Z = 16.90). Run 8 reduced the gamma share from 23.98% to 14.99%. Run 8 increased areal mass by 558.6 kg/m² (+9.32%), from 5,994.5 kg/m² to 6,553.1 kg/m². Run 8 increased material cost by a factor of 9.43 (+$228,585.00/m²), from $27,127.50/m² to $255,712.50/m².

### Sweep C: Source Angular and Spectral Sensitivity
Sweep C evaluated the Run 3 baseline shield configuration (`SS316L 63.25 -> 5% BPE 36.75 -> Lead 5`) across four neutron sources. Every Sweep C run held areal mass at 5,994.5 kg/m² and material cost at $27,127.50/m². All four sources produced total dose rates below the 25.0 µSv/hr U.S. NRC occupational limit.

Run 3 (14.1 MeV D-T Normal) produced the highest total dose rate at 17.93 ± 0.58 µSv/hr, 28.27% below 25.0 µSv/hr. Run 9 (14.1 MeV D-T Isotropic 2pi) produced a total dose rate of 5.12 ± 0.24 µSv/hr. That value equals a dose ratio of 0.29 (a factor of 3.50 below Run 3). Oblique incident paths in Run 9 increased effective shield thickness and reduced the neutron dose rate to 2.38 ± 0.19 µSv/hr.

Run 10 (2.45 MeV D-D Normal) produced a total dose rate of 2.83 ± 0.20 µSv/hr (dose ratio 0.16, 6.34x below Run 3). Run 11 (Watt U-235 Fission Normal) produced a total dose rate of 3.12 ± 0.15 µSv/hr (dose ratio 0.17, 5.74x below Run 3). In Run 10 and Run 11, the neutron dose rate decreased to 0.0006 ± 0.0002 µSv/hr and 0.0183 ± 0.0052 µSv/hr. Gamma dose rates accounted for 99.98% of total dose rate in Run 10 and 99.41% in Run 11.

![Experiment 08 Hybrid Shield Sensitivity Study](figures/exp08_hybrid_sensitivity.png)

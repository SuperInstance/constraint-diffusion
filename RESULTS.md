# Simulation results — constraint-native diffusion

Thor CPU, numpy, exact-score DDIM, paired seeds, n=4000/variant, 50 steps unless noted. Script: `sim/sim.py`; raw: `sim/results.json`.

## mild regime (sigma=0.03, reference accept rate 0.764)

| variant | viol rate | mean \|sum-C\| | neg rate | energy | mean err | cov err | std ratio | steps | law err en route |
|---|---|---|---|---|---|---|---|---|---|
| unconstrained | 1.000 | 0.0443 | 0.006 | 0.00146 | 0.00563 | 0.00172 | 0.918 | 50.0 | 1.43 |
| final | 0.000 | 6.05e-17 | 0.000 | 0.00183 | 0.00545 | 0.00160 | 0.903 | 50.0 | 1.43 |
| x0_projected | 0.000 | 6e-17 | 0.000 | 0.00183 | 0.00545 | 0.00160 | 0.903 | 50.0 | 1.43 |
| tangent | 0.000 | 5.46e-17 | 0.000 | 0.00183 | 0.00545 | 0.00160 | 0.903 | 50.0 | 1.58e-16 |
| iterate | 0.000 | 5.57e-17 | 0.000 | 0.13061 | 0.11616 | 0.02756 | 0.007 | 50.0 | 4.41e-17 |
| deadband | 0.000 | 4.59e-17 | 0.000 | 0.05705 | 0.01020 | 0.01710 | 0.530 | 30.3 | 1.7e-16 |

Step ablation (energy distance): 5 steps: unconstrained 0.04834, final 0.04846, tangent 0.04846, iterate 0.12193; 10 steps: unconstrained 0.01467, final 0.01488, tangent 0.01488, iterate 0.11571; 20 steps: unconstrained 0.00527, final 0.00575, tangent 0.00575, iterate 0.11032; 50 steps: unconstrained 0.00146, final 0.00183, tangent 0.00183, iterate 0.13061

Deadband sweep: db=0.0003: saved 13.4%, energy 0.00687, std ratio 0.820; db=0.001: saved 39.4%, energy 0.05705, std ratio 0.530; db=0.003: saved 54.0%, energy 0.10510, std ratio 0.117; db=0.01: saved 54.0%, energy 0.10510, std ratio 0.117

Unarmed deadband (failure mode): mean steps 6.3, energy 0.10920, std ratio 0.282

## hard regime (sigma=0.045, reference accept rate 0.288)

| variant | viol rate | mean \|sum-C\| | neg rate | energy | mean err | cov err | std ratio | steps | law err en route |
|---|---|---|---|---|---|---|---|---|---|
| unconstrained | 1.000 | 0.0774 | 0.338 | 0.06650 | 0.12818 | 0.02236 | 1.178 | 50.0 | 1.44 |
| final | 0.000 | 6.25e-17 | 0.000 | 0.06498 | 0.12395 | 0.01875 | 1.104 | 50.0 | 1.44 |
| x0_projected | 0.000 | 5.66e-17 | 0.000 | 0.06497 | 0.12394 | 0.01875 | 1.104 | 50.0 | 1.43 |
| tangent | 0.000 | 5.51e-17 | 0.000 | 0.06497 | 0.12394 | 0.01875 | 1.104 | 50.0 | 1.59e-16 |
| iterate | 0.000 | 6.91e-17 | 0.000 | 0.38779 | 0.27893 | 0.02902 | 0.010 | 50.0 | 5.36e-17 |
| deadband | 0.000 | 5.4e-17 | 0.000 | 0.07482 | 0.11962 | 0.00574 | 0.910 | 39.0 | 1.64e-16 |

Step ablation (energy distance): 5 steps: unconstrained 0.10025, final 0.10053, tangent 0.10053, iterate 0.20895; 10 steps: unconstrained 0.07545, final 0.07594, tangent 0.07594, iterate 0.24028; 20 steps: unconstrained 0.07042, final 0.07065, tangent 0.07065, iterate 0.37603; 50 steps: unconstrained 0.06650, final 0.06498, tangent 0.06497, iterate 0.38779

Deadband sweep: db=0.0003: saved 5.6%, energy 0.05578, std ratio 1.070; db=0.001: saved 22.0%, energy 0.07482, std ratio 0.910; db=0.003: saved 50.3%, energy 0.16072, std ratio 0.377; db=0.01: saved 54.0%, energy 0.17564, std ratio 0.191

Unarmed deadband (failure mode): mean steps 19.9, energy 0.11528, std ratio 0.733

## Sheaf / graph diffusion

- L_rowsum_max: 0
- clean_heat_mass_err: 1.78e-15
- clean_heat_min: 0.289
- noisy_unprojected_mass_err: 2.17
- noisy_unprojected_min: 0.111
- noisy_projected_mass_err: 0
- noisy_projected_min: 0.179

## Refusal-by-construction

- floors exceed budget: refused: infeasible frame: sum of floors exceeds budget
- negative budget: refused: negative quantity in frame
- negative floor: refused: negative quantity in frame
- zero budget, positive floor: refused: infeasible frame: sum of floors exceeds budget
- valid: sampled

Wall time (Thor): 11.1 s

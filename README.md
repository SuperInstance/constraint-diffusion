# constraint-diffusion

**Constraint-native diffusion sampling**: generate samples that obey a
budget law *by construction* — `sum x = C`, `x_i >= f_i` — instead of
generating first and apologizing to the constraints later.

```rust
use constraint_diffusion::{Frame, Mode, Sampler};

// Budget 1.0 across 8 line items, each keeping a 0.02 reserve floor.
let frame = Frame::uniform(8, 1.0, 0.02, 1e-9)?;
let sampler = Sampler::new(frame, Mode::Tangent)?;
let sample = sampler.run(&x_init, &alphas, |x_t, alpha| predict_x0(x_t, alpha), None)?;
// sample.x sums to 1.0, every entry >= 0.02, and the law held at
// every intermediate noise level: sample.law_err_trace ~ 1e-16.
```

No dependencies, no unsafe, MIT. The predictor (exact score, learned
network, anything mapping `(x_t, alpha_t)` to a clean estimate) is
yours; the constraint handling lives outside it, where it cannot be
talked out of the law.

## The frame

A sampling task is stated before any noise is drawn:

| Field | Meaning |
|---|---|
| **Budget** `C` | total mass / allocation / probability to distribute |
| **Law** | `sum x = C` at the end, and (tangent mode) `sum x_t = alpha_t C` at every step |
| **Floor** `f_i` | per-coordinate reserve that may not be spent; allocatable pool is `C - sum f` |
| **Deadband** | tolerance inside which a deviation is not a violation; also the early-stopping threshold |
| **Tells** | `law_err_trace` (law error during the trajectory), `Violation { sum_err, shortfall }` |

**Refusal-by-construction.** If `sum f > C`, or the budget/floors are
negative or non-finite, `Frame::validate` returns a `Refusal` naming
the failing field and *no sample is attempted*. There is no code path
from an infeasible frame to an output vector. An out-of-budget request
is not repaired into a plausible-looking allocation; it is refused.

## The projection operator

Exact Euclidean projection onto the floored simplex
`S(C, f) = {sum x = C, x_i >= f_i}`: shift by the floors, project onto
the plain simplex by the classical sort algorithm (find `theta` with
`sum max(y_i - theta, 0) = C - sum f`), shift back. `O(d log d)`, no
iteration, no tolerance knob, idempotent, non-expansive, and it never
moves a feasible point. Feasibility of the output is exact to
floating-point rounding (~1e-16), not approximate.

## Where constraints enter the trajectory — measured

Simulation (`sim/sim.py`, run on Thor CPU; full tables in
`RESULTS.md`): exact-score DDIM, 50 steps, `d = 8`, `C = 1`,
floor `0.02`, `n = 4000` paired-seed samples per variant. Target is a
2-component Gaussian mixture *conditioned* on the floored simplex;
reference samples are exact (closed-form conditioning on `sum = C`,
rejection on floors). The sampler knows only the unconditioned score.
No learned network — this isolates constraint handling from model error.

**Mild regime** (modes comfortably feasible, reference accept rate 76%):

| variant | violation rate | mean \|sum−C\| | energy dist ↓ | mean err | cov err | law err en route |
|---|---|---|---|---|---|---|
| unconstrained | **1.000** | 0.0443 | 0.00146 | 0.00563 | 0.00172 | 1.43 |
| final-only projection | 0 | ~6e-17 | 0.00183 | 0.00545 | 0.00160 | 1.43 |
| x0-projected each step | 0 | ~6e-17 | 0.00183 | 0.00545 | 0.00160 | 1.43 |
| **tangent noise** | 0 | ~5e-17 | 0.00183 | 0.00545 | 0.00160 | **1.6e-16** |
| iterate projection | 0 | ~6e-17 | **0.131** | 0.116 | 0.0276 | 4e-17 |

Findings, deficits first:

1. **Iterate projection is catastrophic.** Projecting the noisy iterate
   onto the scaled simplex every step collapses diversity (sample std
   ratio vs reference **0.007**). The noisy iterate is *supposed* to
   leave the manifold; truncating it destroys the noise the reverse
   process needs. Included in the crate for reproduction, labelled.
2. **Per-step x0 projection is a near-no-op vs final-only** (final
   samples agree to ~1e-4 in the mixture, machine epsilon for a single
   isotropic Gaussian). Recomputing the implied noise absorbs the
   projection displacement. It costs a projection per step and buys
   nothing measurable with an exact score.
3. **Tangent noise buys the trajectory, not the endpoint.** Removing
   the mean from the DDIM noise makes `sum x_t = alpha_t C` exact at
   every step (law error 1.6e-16 vs 1.43 mean for final-only) with
   *identical* final-sample quality. That matters when intermediate
   states are consumed, checkpointed, composed with other stages, or
   audited — the law holds throughout, not just after repair.
4. **Projection bias is real and small in the mild regime**: energy
   distance worsens slightly vs unconstrained (0.00183 vs 0.00146)
   even as feasibility goes from 0% to 100% and moment errors improve.
   Feasibility is not free; it is just cheap here.
5. **Hard regime** (one mode sitting on the floor; conditioning
   reweights modes 55/45 → mostly the feasible mode): every projected
   variant has mean error **0.124** vs the conditioned reference.
   Projection enforces feasibility; it does *not* reweight modes by
   feasible mass. If your target is a conditioned distribution and
   conditioning bites, you need conditioning-aware guidance or
   training — projection alone will hand you feasible samples from
   the wrong mixture. Unconstrained violation there: 100% of samples,
   mean \|sum−C\| 0.077, 33.8% contain a negative entry.
6. **Coarse schedules are not rescued by projection.** At 5/10/20
   steps, energy distance is dominated by discretization error in all
   variants (mild: 0.048/0.015/0.0057 vs 0.0018 at 50 steps).

## Deadband stopping — measured, mostly a bad trade

Stop when the projected clean estimate moves `< deadband` (∞-norm,
patience 2), armed only for `alpha >= 0.6`:

| deadband | steps saved (mild) | energy dist (mild) | std ratio (mild) | steps saved (hard) | energy dist (hard) |
|---|---|---|---|---|---|
| — (full 50) | 0% | 0.00183 | 0.90 | 0% | 0.0650 |
| 3e-4 | 13.4% | 0.00687 | 0.82 | 5.6% | 0.0558 |
| 1e-3 | 39.4% | 0.0570 | 0.53 | 22.0% | 0.0748 |
| 3e-3 | 54.0% | 0.105 | 0.12 | 50.3% | 0.161 |

Early stopping emits a shrinkage estimate: variance deflates
monotonically with steps saved. In the mild regime even 13% saved
costs 3.7× energy distance. (In the hard regime the projected sampler
is *over*-dispersed, std ratio 1.10, so mild shrinkage accidentally
helps at 3e-4 — do not count on that.) **Arming is not optional:**
unarmed, the stopper fires on the early shrinkage plateau
(`x0_hat ≈ prior mean`, barely moving) after ~6 steps and returns a
near-mean sample (energy 0.109, std ratio 0.28). The crate's
`DeadbandStopper` makes the arm threshold explicit for this reason.
Use deadband stopping only when predictor evaluations dominate cost
*and* variance deflation is acceptable — and measure it on your target.

## Sheaf diffusion link (coboundary-core)

For a graph, `delta` maps node values to edge disagreements and
`L = delta^T delta` is the Laplacian. Heat flow `x ← x − eta Lx`
conserves total mass *exactly* for any graph and any `eta`
(`sum Lx = 0`: each edge contributes `+d`/`−d` to its endpoints) —
the budget law in field form. Measured (cycle graph, 32 nodes, mass
10, 200 steps): clean heat mass error 1.8e-15. Inject generative
noise (`sigma = 0.02`/step) and mass drifts by **2.17** unprojected;
projecting each step onto `{sum = 10, x >= 0}` holds it at exactly 0.
Heat flow alone does not guarantee nonnegativity at large `eta`
(tested counterexample in the crate); projection restores floors.
`constraint_diffusion::sheaf` provides `laplacian_apply`, `heat_step`,
and `heat_step_projected`.

## Limitations

- Exact-score simulation only; a learned score's errors interact with
  projection in ways not measured here (guidance/conditioning methods
  may behave differently — per-step projection could matter more, or
  less, with an approximate score and stochastic sampling).
- One constraint family (floored simplex). General convex sets need
  their own projection; non-convex manifolds are out of scope.
- DDIM (deterministic) only; no SDE/DDPM stochastic sampler.
- Projection ≠ conditioning (finding 5). Mode reweighting is not
  performed and not approximated.
- Deadband numbers are for this target/schedule; the variance-deflation
  mechanism is general, the exchange rate is not.
- `f64` throughout; allocation per projection (fine at these sizes;
  not a GPU kernel).

## Reproduce

```sh
cargo test
cargo run --example budget_allocation
python3 sim/sim.py results.json   # numpy; ~45 s CPU
```

## License

MIT

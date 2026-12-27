//! # constraint-diffusion
//!
//! Constraint-native diffusion sampling on the **floored budget simplex**
//!
//! ```text
//! S(C, f) = { x in R^d : sum_i x_i = C,  x_i >= f_i for all i }
//! ```
//!
//! `C` is the budget (total mass, total allocation, total probability);
//! `f_i` is a per-coordinate floor (reserve that may not be spent).
//! In conservation-core vocabulary: the law is `sum x = C`, the floor is
//! `f`, the freely allocatable pool is `C - sum f`, and a frame with
//! `sum f > C` is not a hard sampling problem — it is *refused*, by
//! construction, before any noise is drawn ([`Frame::validate`]).
//!
//! ## What this crate provides
//!
//! - [`Frame`] + [`Refusal`]: typed constraint frame, validated up front.
//!   Infeasible frames cannot produce a sample; there is no code path
//!   from an invalid frame to an output vector.
//! - [`project`]: exact Euclidean projection onto `S(C, f)`
//!   (sort-based, `O(d log d)`, no iteration, no tolerance knob).
//! - [`tangent_project`]: projection of a noise/score vector onto the
//!   simplex tangent space `{v : sum v = 0}`. With tangent noise and a
//!   projected clean estimate, the DDIM iterate satisfies the law at
//!   *every* noise level: `sum x_t = alpha_t * C` exactly.
//! - [`DeadbandStopper`]: early stopping when the projected clean
//!   estimate stops moving — *armed* only above an `alpha` threshold,
//!   because unarmed it fires on the early shrinkage plateau and
//!   returns a near-mean sample (measured; see README).
//! - [`Sampler`]: DDIM wrapper generic over a clean-estimate predictor
//!   `x0_hat(x_t, alpha_t)`. Modes: final-only projection, per-step
//!   `x0` projection, tangent noise, iterate projection (included
//!   because it is the obvious idea — and measured to collapse sample
//!   diversity; see README before using it).
//! - [`sheaf`]: graph/sheaf diffusion `L = delta^T delta` heat steps,
//!   which conserve total mass exactly for any graph, and the
//!   projection that restores mass/nonnegativity once noise is injected.
//!
//! ## Honest scope
//!
//! Projection enforces *feasibility*, not *distribution*. If the true
//! constrained target is an unconstrained distribution conditioned on
//! `S(C, f)`, conditioning reweights modes by their feasible mass;
//! projection does not, and the bias is measured in the README's
//! simulation (energy distance, moment error) rather than hidden.
//! This crate contains no learned model and no training code.

#![forbid(unsafe_code)]

use std::fmt;

/// Why a frame (or a sampling request) was refused. Refusal is a
/// first-class output, not an error path: the failing field is named.
#[derive(Debug, Clone, PartialEq)]
pub enum Refusal {
    /// No coordinates: a budget over nothing is not a frame.
    EmptyDimension,
    /// Budget `C < 0`.
    NegativeBudget { budget: f64 },
    /// Some floor `f_i < 0` (first offending index).
    NegativeFloor { index: usize, floor: f64 },
    /// `sum f > C`: the reserves alone exceed the budget. No feasible
    /// point exists, so no sample is attempted.
    FloorsExceedBudget { floor_sum: f64, budget: f64 },
    /// NaN or infinite quantity in the frame.
    NonFinite { field: &'static str },
    /// Deadband `< 0`.
    NegativeDeadband { deadband: f64 },
    /// Input vector length does not match the frame dimension.
    DimensionMismatch { expected: usize, got: usize },
    /// Alpha schedule empty, non-finite, outside `(0, 1]`, or not
    /// non-decreasing toward the clean end.
    BadSchedule,
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::EmptyDimension => write!(f, "refused: frame has no coordinates"),
            Refusal::NegativeBudget { budget } => {
                write!(f, "refused: negative budget {budget}")
            }
            Refusal::NegativeFloor { index, floor } => {
                write!(f, "refused: negative floor {floor} at index {index}")
            }
            Refusal::FloorsExceedBudget { floor_sum, budget } => write!(
                f,
                "refused: floors sum to {floor_sum}, exceeding budget {budget}; \
                 no feasible point exists"
            ),
            Refusal::NonFinite { field } => write!(f, "refused: non-finite {field}"),
            Refusal::NegativeDeadband { deadband } => {
                write!(f, "refused: negative deadband {deadband}")
            }
            Refusal::DimensionMismatch { expected, got } => {
                write!(f, "refused: expected dimension {expected}, got {got}")
            }
            Refusal::BadSchedule => write!(f, "refused: bad alpha schedule"),
        }
    }
}

impl std::error::Error for Refusal {}

/// A constraint frame: budget law `sum x = C`, per-coordinate floors,
/// and the deadband inside which a deviation is not a violation.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Total budget / mass `C >= 0`.
    pub budget: f64,
    /// Per-coordinate floors `f_i >= 0`, with `sum f <= C`.
    pub floors: Vec<f64>,
    /// Tolerance: `|sum x - C| <= deadband` and shortfalls
    /// `<= deadband` count as feasible in [`Frame::violation`].
    pub deadband: f64,
}

impl Frame {
    /// Uniform-floor frame: every coordinate keeps at least `floor`.
    pub fn uniform(dim: usize, budget: f64, floor: f64, deadband: f64) -> Result<Self, Refusal> {
        let frame = Frame {
            budget,
            floors: vec![floor; dim],
            deadband,
        };
        frame.validate()?;
        Ok(frame)
    }

    /// Validate the frame. Every public entry point calls this first;
    /// an infeasible frame is refused before any sampling work.
    pub fn validate(&self) -> Result<(), Refusal> {
        if self.floors.is_empty() {
            return Err(Refusal::EmptyDimension);
        }
        if !self.budget.is_finite() {
            return Err(Refusal::NonFinite { field: "budget" });
        }
        if self.budget < 0.0 {
            return Err(Refusal::NegativeBudget {
                budget: self.budget,
            });
        }
        if !self.deadband.is_finite() {
            return Err(Refusal::NonFinite { field: "deadband" });
        }
        if self.deadband < 0.0 {
            return Err(Refusal::NegativeDeadband {
                deadband: self.deadband,
            });
        }
        let mut floor_sum = 0.0;
        for (index, &floor) in self.floors.iter().enumerate() {
            if !floor.is_finite() {
                return Err(Refusal::NonFinite { field: "floor" });
            }
            if floor < 0.0 {
                return Err(Refusal::NegativeFloor { index, floor });
            }
            floor_sum += floor;
        }
        // Exact feasibility, with only floating-point slack: a frame
        // whose floors exceed the budget by more than rounding is refused.
        if floor_sum > self.budget + 1e-12 * (1.0 + self.budget.abs()) {
            return Err(Refusal::FloorsExceedBudget {
                floor_sum,
                budget: self.budget,
            });
        }
        Ok(())
    }

    pub fn dim(&self) -> usize {
        self.floors.len()
    }

    /// Freely allocatable pool above the floors: `C - sum f >= 0`.
    pub fn allocatable(&self) -> f64 {
        self.budget - self.floors.iter().sum::<f64>()
    }

    /// Measure how far `x` is from feasibility under this frame.
    pub fn violation(&self, x: &[f64]) -> Result<Violation, Refusal> {
        self.validate()?;
        if x.len() != self.dim() {
            return Err(Refusal::DimensionMismatch {
                expected: self.dim(),
                got: x.len(),
            });
        }
        let sum_err = (x.iter().sum::<f64>() - self.budget).abs();
        let mut total_shortfall = 0.0;
        let mut max_shortfall = 0.0f64;
        for (xi, fi) in x.iter().zip(&self.floors) {
            let s = (fi - xi).max(0.0);
            total_shortfall += s;
            max_shortfall = max_shortfall.max(s);
        }
        Ok(Violation {
            sum_err,
            total_shortfall,
            max_shortfall,
            feasible: sum_err <= self.deadband && max_shortfall <= self.deadband,
        })
    }
}

/// Constraint violation of a candidate sample. All magnitudes are in
/// the frame's own units (budget units), never normalized away.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Violation {
    /// `|sum x - C|`: breach of the conservation law.
    pub sum_err: f64,
    /// Sum over coordinates of `max(f_i - x_i, 0)`.
    pub total_shortfall: f64,
    /// Worst single-coordinate floor breach.
    pub max_shortfall: f64,
    /// Both errors within the frame's deadband.
    pub feasible: bool,
}

/// Exact Euclidean projection of `x` onto the floored simplex
/// `{sum = C, x_i >= f_i}`.
///
/// Method: shift by the floors (`y = x - f`), project `y` onto the
/// plain simplex `{sum = C - sum f, y >= 0}` by the classical sort
/// algorithm — find the threshold `theta` with
/// `sum_i max(y_i - theta, 0) = C - sum f` — then shift back.
/// `O(d log d)`, exact up to floating-point rounding; the result
/// satisfies the law and floors to ~1e-16 relative error, and the
/// projection is idempotent and non-expansive (it is the nearest
/// feasible point, so it never moves a feasible point).
pub fn project(x: &[f64], frame: &Frame) -> Result<Vec<f64>, Refusal> {
    frame.validate()?;
    if x.len() != frame.dim() {
        return Err(Refusal::DimensionMismatch {
            expected: frame.dim(),
            got: x.len(),
        });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(Refusal::NonFinite { field: "input" });
    }
    let pool = frame.allocatable().max(0.0);
    let y: Vec<f64> = x
        .iter()
        .zip(&frame.floors)
        .map(|(xi, fi)| xi - fi)
        .collect();
    let mut sorted = y.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    // Find rho = number of coordinates that stay above the floor.
    let mut cumsum = 0.0;
    // pool == 0 edge: theta = max(y), everything sits on its floor.
    let mut theta = sorted[0] - pool;
    for (i, &u) in sorted.iter().enumerate() {
        cumsum += u;
        let t = (cumsum - pool) / (i + 1) as f64;
        if u - t > 0.0 {
            theta = t;
        } else {
            break;
        }
    }
    Ok(y.iter()
        .zip(&frame.floors)
        .map(|(yi, fi)| (yi - theta).max(0.0) + fi)
        .collect())
}

/// Project a vector onto the simplex tangent space `{v : sum v = 0}`
/// by removing its mean. Applied to DDIM noise, this makes the law
/// hold at every noise level (see [`Mode::Tangent`]).
pub fn tangent_project(v: &[f64]) -> Vec<f64> {
    if v.is_empty() {
        return Vec::new();
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    v.iter().map(|vi| vi - mean).collect()
}

/// How constraints enter the DDIM trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// No constraint handling during the trajectory; project only the
    /// final sample. Cheapest; the trajectory itself breaks the law.
    FinalOnly,
    /// Project the predicted clean estimate `x0_hat` at every step and
    /// recompute the implied noise. Measured (README): with an exact
    /// score this changes the final sample negligibly vs `FinalOnly`,
    /// because the projection displacement is absorbed into the noise.
    X0Projected,
    /// `X0Projected` plus tangent-projected noise. The iterate obeys
    /// `sum x_t = alpha_t * C` at every step (mass law during the
    /// trajectory, not just at the end), at the same final-sample
    /// quality as `FinalOnly` in the exact-score simulation.
    Tangent,
    /// Project the noisy iterate itself onto the scaled simplex
    /// `{sum = alpha C, x_i >= alpha f_i}` every step. **Warning:**
    /// measured to collapse sample diversity almost completely
    /// (std ratio 0.007 vs reference) — the noisy iterate is supposed
    /// to leave the manifold; truncating it destroys the noise the
    /// reverse process needs. Included for reproduction, not use.
    Iterate,
}

/// Armed deadband early stopping.
///
/// Stops when successive projected clean estimates move by less than
/// `deadband` (infinity norm) for `patience` consecutive steps —
/// but only counts movement once `alpha >= arm_alpha`. Arming matters:
/// early in reverse diffusion `x0_hat` is shrunk toward the prior mean
/// and barely moves, so an unarmed stopper fires immediately and
/// returns a near-mean, variance-deflated sample. Even armed, the
/// measured trade is poor in the README simulation (steps saved are
/// paid for in variance deflation); this type exists so the trade can
/// be made deliberately, with the numbers in view.
#[derive(Debug, Clone)]
pub struct DeadbandStopper {
    pub deadband: f64,
    pub arm_alpha: f64,
    pub patience: usize,
    prev: Option<Vec<f64>>,
    calm: usize,
}

impl DeadbandStopper {
    pub fn new(deadband: f64, arm_alpha: f64, patience: usize) -> Self {
        DeadbandStopper {
            deadband,
            arm_alpha,
            patience: patience.max(1),
            prev: None,
            calm: 0,
        }
    }

    /// Observe the projected clean estimate at noise level `alpha`.
    /// Returns `true` when sampling should stop and emit this estimate.
    pub fn observe(&mut self, alpha: f64, projected_x0: &[f64]) -> bool {
        let mut stop = false;
        if alpha >= self.arm_alpha {
            if let Some(prev) = &self.prev {
                let move_inf = projected_x0
                    .iter()
                    .zip(prev)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                if move_inf < self.deadband {
                    self.calm += 1;
                    stop = self.calm >= self.patience;
                } else {
                    self.calm = 0;
                }
            }
        }
        self.prev = Some(projected_x0.to_vec());
        stop
    }

    pub fn reset(&mut self) {
        self.prev = None;
        self.calm = 0;
    }
}

/// One finished sample, with its accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// The sample. For every mode, feasible under the frame up to
    /// floating-point rounding (final projection is always applied,
    /// except an early deadband stop, which emits an already-projected
    /// clean estimate).
    pub x: Vec<f64>,
    /// Predictor evaluations actually spent.
    pub steps_used: usize,
    /// Whether the deadband stopper ended the trajectory early.
    pub stopped_early: bool,
    /// `|sum x_t - alpha_t C|` after each step: the law error *during*
    /// the trajectory, not just at the end.
    pub law_err_trace: Vec<f64>,
}

/// DDIM sampler wrapping a clean-estimate predictor.
///
/// The predictor maps `(x_t, alpha_t)` to an estimate of the clean
/// sample `x0` (Tweedie form). It may be an exact score, a learned
/// network, or anything else; constraint handling lives here, outside
/// the predictor, so it cannot be talked out of the law.
#[derive(Debug, Clone)]
pub struct Sampler {
    pub frame: Frame,
    pub mode: Mode,
}

impl Sampler {
    pub fn new(frame: Frame, mode: Mode) -> Result<Self, Refusal> {
        frame.validate()?;
        Ok(Sampler { frame, mode })
    }

    /// Run reverse DDIM from `x_init` over `alphas`, which must be
    /// non-decreasing, each in `(0, 1]`, last conventionally `1.0`
    /// (clean end). `alphas.len() - 1` predictor evaluations at most.
    ///
    /// DDIM update, with `x0` the (possibly projected) clean estimate
    /// and `eps = (x_t - alpha_t x0) / sqrt(1 - alpha_t^2)`:
    /// `x_{t+1} = alpha_{t+1} x0 + sqrt(1 - alpha_{t+1}^2) eps`,
    /// with `eps` tangent-projected in [`Mode::Tangent`].
    pub fn run<F>(
        &self,
        x_init: &[f64],
        alphas: &[f64],
        mut predict_x0: F,
        stopper: Option<&mut DeadbandStopper>,
    ) -> Result<Sample, Refusal>
    where
        F: FnMut(&[f64], f64) -> Vec<f64>,
    {
        self.frame.validate()?;
        if x_init.len() != self.frame.dim() {
            return Err(Refusal::DimensionMismatch {
                expected: self.frame.dim(),
                got: x_init.len(),
            });
        }
        if alphas.len() < 2
            || alphas
                .iter()
                .any(|a| !a.is_finite() || *a <= 0.0 || *a > 1.0)
            || alphas.windows(2).any(|w| w[1] < w[0])
        {
            return Err(Refusal::BadSchedule);
        }
        let mut stopper = stopper;
        let mut x = x_init.to_vec();
        let mut law_err_trace = Vec::with_capacity(alphas.len() - 1);
        let steps = alphas.len() - 1;
        for i in 0..steps {
            let (ai, aj) = (alphas[i], alphas[i + 1]);
            let x0_hat = predict_x0(&x, ai);
            if x0_hat.len() != self.frame.dim() {
                return Err(Refusal::DimensionMismatch {
                    expected: self.frame.dim(),
                    got: x0_hat.len(),
                });
            }
            // Deadband stopping is defined on the projected clean
            // estimate regardless of mode: that is the object that
            // would be emitted.
            let projected =
                if stopper.is_some() || matches!(self.mode, Mode::X0Projected | Mode::Tangent) {
                    Some(project(&x0_hat, &self.frame)?)
                } else {
                    None
                };
            let x0_use = match self.mode {
                Mode::FinalOnly | Mode::Iterate => x0_hat,
                Mode::X0Projected | Mode::Tangent => projected.clone().unwrap(),
            };
            if let Some(s) = stopper.as_deref_mut() {
                let projected = projected.unwrap();
                if s.observe(ai, &projected) {
                    return Ok(Sample {
                        x: projected,
                        steps_used: i + 1,
                        stopped_early: true,
                        law_err_trace,
                    });
                }
            }
            let denom = (1.0 - ai * ai).max(1e-24).sqrt();
            let mut eps: Vec<f64> = x
                .iter()
                .zip(&x0_use)
                .map(|(xi, x0i)| (xi - ai * x0i) / denom)
                .collect();
            if self.mode == Mode::Tangent {
                eps = tangent_project(&eps);
            }
            let noise_scale = (1.0 - aj * aj).max(0.0).sqrt();
            x = x0_use
                .iter()
                .zip(&eps)
                .map(|(x0i, ei)| aj * x0i + noise_scale * ei)
                .collect();
            if self.mode == Mode::Iterate {
                let scaled = Frame {
                    budget: aj * self.frame.budget,
                    floors: self.frame.floors.iter().map(|f| aj * f).collect(),
                    deadband: self.frame.deadband,
                };
                x = project(&x, &scaled)?;
            }
            law_err_trace.push((x.iter().sum::<f64>() - aj * self.frame.budget).abs());
        }
        Ok(Sample {
            x: project(&x, &self.frame)?,
            steps_used: steps,
            stopped_early: false,
            law_err_trace,
        })
    }
}

/// Sheaf/graph diffusion: the coboundary link.
///
/// For a graph with oriented edges, the coboundary `delta` maps node
/// values to edge disagreements `(delta x)_e = x_head - x_tail`, and
/// `L = delta^T delta` is the graph Laplacian. Heat flow
/// `x <- x - eta L x` redistributes mass along edges and conserves
/// the total *exactly* (`sum Lx = 0` for any graph, because each edge
/// contributes `+d` to one endpoint and `-d` to the other) — the same
/// conservation law as the budget simplex, in field form. What heat
/// flow does not guarantee is nonnegativity for large `eta`, and once
/// generative noise is injected neither mass nor nonnegativity
/// survives without the projection in this crate.
pub mod sheaf {
    use super::{project, Frame, Refusal};

    /// Apply `L = delta^T delta` for the given oriented edges
    /// `(tail, head)`. Self-loops contribute nothing.
    pub fn laplacian_apply(edges: &[(usize, usize)], x: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; x.len()];
        for &(tail, head) in edges {
            if tail == head || tail >= x.len() || head >= x.len() {
                continue;
            }
            let d = x[head] - x[tail];
            out[tail] -= d;
            out[head] += d;
        }
        out
    }

    /// One heat step `x - eta L x`. Conserves `sum x` up to rounding
    /// for any `eta`; may go negative for large `eta` (documented,
    /// tested) — pair with [`project`] if floors must hold.
    pub fn heat_step(edges: &[(usize, usize)], x: &[f64], eta: f64) -> Vec<f64> {
        let lx = laplacian_apply(edges, x);
        x.iter().zip(&lx).map(|(xi, li)| xi - eta * li).collect()
    }

    /// Heat step followed by projection onto the frame: mass and
    /// floors restored exactly, at the price of the projection bias
    /// discussed in the crate docs.
    pub fn heat_step_projected(
        edges: &[(usize, usize)],
        x: &[f64],
        eta: f64,
        frame: &Frame,
    ) -> Result<Vec<f64>, Refusal> {
        project(&heat_step(edges, x, eta), frame)
    }
}

impl Frame {
    /// Lego stud: worst of sum error and floor shortfall (inf if refused).
    pub fn max_constraint_error(&self, x: &[f64]) -> f64 {
        match self.violation(x) {
            Ok(v) => v.sum_err.max(v.max_shortfall),
            Err(_) => f64::INFINITY,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Frame {
        Frame::uniform(4, 1.0, 0.1, 1e-9).unwrap()
    }

    #[test]
    fn projection_known_cases() {
        let f = Frame::uniform(3, 1.0, 0.0, 1e-12).unwrap();
        let p = project(&[0.2, 0.3, 0.5], &f).unwrap();
        assert!(p
            .iter()
            .zip([0.2, 0.3, 0.5])
            .all(|(a, b)| (a - b).abs() < 1e-12));
        // All mass on one coordinate stays; negatives are lifted.
        let p = project(&[2.0, -1.0, 0.0], &f).unwrap();
        assert!((p[0] - 1.0).abs() < 1e-12 && p[1].abs() < 1e-12 && p[2].abs() < 1e-12);
        // Floors: uniform point is the projection of zero.
        let f = frame();
        let p = project(&[0.0; 4], &f).unwrap();
        assert!(p.iter().all(|v| (v - 0.25).abs() < 1e-12));
        // Budget exactly consumed by floors: only one feasible point.
        let f = Frame::uniform(4, 0.4, 0.1, 1e-12).unwrap();
        let p = project(&[9.0, -3.0, 0.5, 0.5], &f).unwrap();
        assert!(p.iter().all(|v| (v - 0.1).abs() < 1e-12));
    }

    #[test]
    fn projection_is_nearest_feasible() {
        // Brute-force grid check on a small case: no feasible grid
        // point is closer to x than the projection (up to grid slack).
        let f = Frame::uniform(3, 1.0, 0.05, 1e-12).unwrap();
        let x = [0.9, -0.2, 0.1];
        let p = project(&x, &f).unwrap();
        let dp: f64 = p.iter().zip(&x).map(|(a, b)| (a - b).powi(2)).sum();
        let n = 200;
        for i in 0..=n {
            for j in 0..=(n - i) {
                let a = 0.05 + 0.85 * i as f64 / n as f64;
                let b = 0.05 + 0.85 * j as f64 / n as f64;
                let c = 1.0 - a - b;
                if c < 0.05 {
                    continue;
                }
                let dg: f64 = [a, b, c].iter().zip(&x).map(|(u, v)| (u - v).powi(2)).sum();
                assert!(dp <= dg + 1e-9, "grid point closer: {dp} vs {dg}");
            }
        }
    }

    #[test]
    fn projection_idempotent_and_feasible() {
        let f = Frame::uniform(8, 2.5, 0.02, 1e-12).unwrap();
        // Deterministic pseudo-random inputs (no rng dependency).
        let mut s = 0x1234_5678u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((s >> 33) as f64) / (1u64 << 31) as f64 - 0.5
        };
        for _ in 0..200 {
            let x: Vec<f64> = (0..8).map(|_| next() * 3.0).collect();
            let p = project(&x, &f).unwrap();
            let v = f.violation(&p).unwrap();
            assert!(v.sum_err < 1e-12 && v.max_shortfall == 0.0, "{v:?}");
            let pp = project(&p, &f).unwrap();
            assert!(p.iter().zip(&pp).all(|(a, b)| (a - b).abs() < 1e-12));
        }
    }

    #[test]
    fn refusal_by_construction() {
        assert!(matches!(
            Frame::uniform(8, 1.0, 0.2, 0.0),
            Err(Refusal::FloorsExceedBudget { .. })
        ));
        assert!(matches!(
            Frame::uniform(4, -1.0, 0.0, 0.0),
            Err(Refusal::NegativeBudget { .. })
        ));
        assert!(matches!(
            Frame::uniform(4, 1.0, -0.01, 0.0),
            Err(Refusal::NegativeFloor { .. })
        ));
        assert!(matches!(
            Frame::uniform(0, 1.0, 0.0, 0.0),
            Err(Refusal::EmptyDimension)
        ));
        assert!(matches!(
            Frame::uniform(4, f64::NAN, 0.0, 0.0),
            Err(Refusal::NonFinite { .. })
        ));
        assert!(matches!(
            Frame::uniform(4, 1.0, 0.0, -1e-3),
            Err(Refusal::NegativeDeadband { .. })
        ));
        // A hand-built invalid frame is refused at the sampler door too.
        let bad = Frame {
            budget: 1.0,
            floors: vec![0.6, 0.6],
            deadband: 0.0,
        };
        assert!(Sampler::new(bad, Mode::Tangent).is_err());
    }

    #[test]
    fn tangent_noise_sums_to_zero() {
        let v = tangent_project(&[1.0, -2.0, 0.5, 3.0]);
        assert!(v.iter().sum::<f64>().abs() < 1e-15);
    }

    #[test]
    fn deadband_arming() {
        // Unarmed: fires on a constant (shrinkage-plateau) estimate.
        let mut s = DeadbandStopper::new(1e-3, 0.0, 2);
        assert!(!s.observe(0.1, &[0.25; 4]));
        assert!(!s.observe(0.2, &[0.25; 4]));
        assert!(s.observe(0.3, &[0.25; 4]));
        // Armed at 0.6: same plateau below the arm never stops.
        let mut s = DeadbandStopper::new(1e-3, 0.6, 2);
        for a in [0.1, 0.2, 0.3, 0.4, 0.5] {
            assert!(!s.observe(a, &[0.25; 4]));
        }
        // First armed observation compares against the last unarmed
        // estimate (a legitimate movement measure): calm 1, then stop.
        assert!(!s.observe(0.7, &[0.25; 4]));
        assert!(s.observe(0.8, &[0.25; 4]));
        // Real movement resets the calm counter.
        let mut s = DeadbandStopper::new(1e-3, 0.0, 2);
        s.observe(0.1, &[0.25; 4]);
        s.observe(0.2, &[0.25; 4]);
        assert!(!s.observe(0.3, &[0.30, 0.25, 0.25, 0.20]));
    }

    /// Exact clean-estimate predictor for x0 ~ N(mu, sigma^2 I):
    /// posterior mean given x_t = alpha x0 + sqrt(1-alpha^2) eps.
    fn gaussian_predictor(mu: Vec<f64>, sigma: f64) -> impl FnMut(&[f64], f64) -> Vec<f64> {
        move |x: &[f64], alpha: f64| {
            let var = alpha * alpha * sigma * sigma + (1.0 - alpha * alpha);
            let k = alpha * sigma * sigma / var;
            mu.iter()
                .zip(x)
                .map(|(m, xi)| m + k * (xi - alpha * m))
                .collect()
        }
    }

    fn alphas(steps: usize) -> Vec<f64> {
        (0..=steps)
            .map(|i| {
                let t = 1.0 - i as f64 / steps as f64;
                (t * std::f64::consts::FRAC_PI_2).cos().clamp(0.02, 1.0)
            })
            .collect()
    }

    #[test]
    fn sampler_modes_all_feasible_tangent_law_exact() {
        let mu = vec![0.4, 0.3, 0.2, 0.1];
        let x_init = vec![1.5, -0.7, 0.3, 2.1];
        for mode in [
            Mode::FinalOnly,
            Mode::X0Projected,
            Mode::Tangent,
            Mode::Iterate,
        ] {
            let sampler = Sampler::new(frame(), mode).unwrap();
            let s = sampler
                .run(
                    &x_init,
                    &alphas(50),
                    gaussian_predictor(mu.clone(), 0.06),
                    None,
                )
                .unwrap();
            let v = frame().violation(&s.x).unwrap();
            assert!(
                v.sum_err < 1e-12 && v.max_shortfall == 0.0,
                "{mode:?} {v:?}"
            );
            assert_eq!(s.steps_used, 50);
            if mode == Mode::Tangent {
                assert!(
                    s.law_err_trace.iter().all(|e| *e < 1e-12),
                    "tangent law trace: {:?}",
                    s.law_err_trace
                );
            }
            if mode == Mode::FinalOnly {
                // The unconstrained trajectory breaks the law badly
                // en route even though the final sample is repaired.
                assert!(s.law_err_trace.iter().cloned().fold(0.0, f64::max) > 0.1);
            }
        }
    }

    #[test]
    fn sampler_deadband_saves_steps_and_stays_feasible() {
        let mu = vec![0.4, 0.3, 0.2, 0.1];
        let sampler = Sampler::new(frame(), Mode::Tangent).unwrap();
        let mut stopper = DeadbandStopper::new(1e-3, 0.6, 2);
        let s = sampler
            .run(
                &[0.8, -0.4, 1.2, 0.1],
                &alphas(50),
                gaussian_predictor(mu, 0.06),
                Some(&mut stopper),
            )
            .unwrap();
        let v = frame().violation(&s.x).unwrap();
        assert!(v.sum_err < 1e-12 && v.max_shortfall == 0.0);
        if s.stopped_early {
            assert!(s.steps_used < 50);
        }
    }

    #[test]
    fn sampler_refuses_bad_schedule_and_dims() {
        let sampler = Sampler::new(frame(), Mode::Tangent).unwrap();
        let pred = gaussian_predictor(vec![0.25; 4], 0.06);
        assert!(matches!(
            sampler.run(&[0.0; 4], &[0.5, 0.4, 1.0], pred, None),
            Err(Refusal::BadSchedule)
        ));
        let pred = gaussian_predictor(vec![0.25; 4], 0.06);
        assert!(matches!(
            sampler.run(&[0.0; 3], &[0.02, 1.0], pred, None),
            Err(Refusal::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn sheaf_heat_conserves_mass() {
        // Cycle graph, L = delta^T delta.
        let n = 16;
        let edges: Vec<(usize, usize)> = (0..n).map(|i| (i, (i + 1) % n)).collect();
        let mut x: Vec<f64> = (0..n)
            .map(|i| (i as f64 * 0.37).sin().abs() + 0.1)
            .collect();
        let mass: f64 = x.iter().sum();
        for _ in 0..500 {
            x = sheaf::heat_step(&edges, &x, 0.2);
        }
        assert!((x.iter().sum::<f64>() - mass).abs() < 1e-9);
        assert!(x.iter().all(|v| *v > 0.0));
        // Laplacian row sums are zero: sum(Lx) = 0 for arbitrary x.
        let lx = sheaf::laplacian_apply(&edges, &x);
        assert!(lx.iter().sum::<f64>().abs() < 1e-12);
    }

    #[test]
    fn sheaf_large_eta_goes_negative_projection_repairs() {
        let edges = vec![(0usize, 1usize), (1, 2), (2, 0)];
        let x = vec![1.0, 0.0, 0.0];
        let y = sheaf::heat_step(&edges, &x, 2.0);
        assert!(y.iter().any(|v| *v < 0.0), "expected negativity, got {y:?}");
        // Mass is still conserved even when positivity fails.
        assert!((y.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let f = Frame::uniform(3, 1.0, 0.0, 1e-12).unwrap();
        let p = sheaf::heat_step_projected(&edges, &x, 2.0, &f).unwrap();
        let v = f.violation(&p).unwrap();
        assert!(v.sum_err < 1e-12 && v.max_shortfall == 0.0);
    }
}

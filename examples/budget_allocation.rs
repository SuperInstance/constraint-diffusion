//! Sample budget allocations that sum to 1.0 with a 0.02 floor per line
//! item, from an exact-score Gaussian-mixture predictor, and show the
//! law holding at every step under tangent noise. Also shows refusal.
use constraint_diffusion::{DeadbandStopper, Frame, Mode, Sampler};

fn main() {
    let frame = Frame::uniform(8, 1.0, 0.02, 1e-9).expect("valid frame");
    let mus = [
        [0.25, 0.19, 0.15, 0.12, 0.10, 0.08, 0.06, 0.05],
        [0.05, 0.06, 0.08, 0.10, 0.13, 0.16, 0.19, 0.23],
    ];
    let (w, sig): ([f64; 2], f64) = ([0.55, 0.45], 0.03);
    let predict = |x: &[f64], alpha: f64| -> Vec<f64> {
        let var = alpha * alpha * sig * sig + (1.0 - alpha * alpha);
        let mut logp = [0.0; 2];
        for k in 0..2 {
            let d2: f64 = x
                .iter()
                .zip(&mus[k])
                .map(|(xi, m)| (xi - alpha * m).powi(2))
                .sum();
            logp[k] = -0.5 * d2 / var + w[k].ln();
        }
        let mx = logp[0].max(logp[1]);
        let r: Vec<f64> = logp.iter().map(|l| (l - mx).exp()).collect();
        let rsum: f64 = r.iter().sum();
        (0..8)
            .map(|i| {
                (0..2)
                    .map(|k| {
                        (r[k] / rsum)
                            * (mus[k][i] + alpha * sig * sig / var * (x[i] - alpha * mus[k][i]))
                    })
                    .sum()
            })
            .collect()
    };
    let alphas: Vec<f64> = (0..=50)
        .map(|i| {
            let t = 1.0 - i as f64 / 50.0;
            (t * std::f64::consts::FRAC_PI_2).cos().clamp(0.02, 1.0)
        })
        .collect();
    let x_init = [1.2, -0.6, 0.4, 0.9, -1.1, 0.2, 1.7, -0.3];

    for mode in [Mode::FinalOnly, Mode::Tangent] {
        let sampler = Sampler::new(frame.clone(), mode).unwrap();
        let s = sampler.run(&x_init, &alphas, predict, None).unwrap();
        let v = frame.violation(&s.x).unwrap();
        let worst_law = s.law_err_trace.iter().cloned().fold(0.0, f64::max);
        println!(
            "{mode:?}: x={:?} sum_err={:.2e} shortfall={:.2e} worst law err en route={:.2e}",
            s.x.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>(),
            v.sum_err,
            v.max_shortfall,
            worst_law
        );
    }

    let sampler = Sampler::new(frame.clone(), Mode::Tangent).unwrap();
    let mut stopper = DeadbandStopper::new(3e-4, 0.6, 2);
    let s = sampler
        .run(&x_init, &alphas, predict, Some(&mut stopper))
        .unwrap();
    println!(
        "tangent+deadband: steps_used={}/50 stopped_early={}",
        s.steps_used, s.stopped_early
    );

    // Refusal-by-construction: floors alone exceed the budget.
    match Frame::uniform(8, 1.0, 0.2, 1e-9) {
        Ok(_) => println!("BUG: infeasible frame accepted"),
        Err(e) => println!("{e}"),
    }
}

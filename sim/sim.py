#!/usr/bin/env python3
"""Constraint-native diffusion: final simulation (ships with the crate).

Exact-score DDIM, 2-component Gaussian mixture. Intended target = mixture
conditioned on floored budget simplex {sum x = C, x >= floor}. Sampler knows
only the unconditioned score. Variants (paired initial noise):

  unconstrained   plain DDIM
  final           plain DDIM + Euclidean projection of final sample
  x0_projected    project predicted clean x0_hat every step, eps recomputed
  tangent         x0_hat projected AND noise projected to simplex tangent
                  (sum eps = 0): sum x_t = alpha_t*C exactly at every step
  iterate         DDIM update projected onto scaled floored simplex
                  {sum = alpha_{t+1} C, x >= alpha_{t+1} floor} every step
  tangent+deadband  tangent, stop when projected x0_hat moves < deadband
                  (inf-norm, patience 2, armed only for alpha>=0.6)

Two regimes: mild (modes comfortably feasible) and hard (a mode sits on the
floor; conditioning reweights modes -- projection cannot, honest loss).
Reference: exact conditional sampling (condition on sum=C in closed form,
reject floor violations). No learned network: isolates constraint handling.
"""
import json, math, sys, time
import numpy as np

D, C, FLOOR, N, SEED = 8, 1.0, 0.02, 4000, 20261227
REGIMES = {
    "mild": dict(
        mus=np.array([[.25,.19,.15,.12,.10,.08,.06,.05],
                      [.05,.06,.08,.10,.13,.16,.19,.23]]),
        w=np.array([.55,.45]), sig=0.03),
    "hard": dict(
        mus=np.array([[.34,.24,.16,.10,.07,.04,.03,.02],
                      [.04,.06,.08,.12,.16,.22,.18,.14]]),
        w=np.array([.55,.45]), sig=0.045),
}

def project(X, c, floor):
    X = np.atleast_2d(np.asarray(X, float)); d = X.shape[1]
    budget = c - d*floor
    if budget < -1e-12:
        raise ValueError("infeasible frame: sum of floors exceeds budget")
    Y = X - floor
    U = np.sort(Y, axis=1)[:, ::-1]
    css = np.cumsum(U, axis=1) - budget
    ind = np.arange(1, d+1)
    rho = (U - css/ind > 0).sum(1) - 1
    theta = css[np.arange(len(X)), rho]/(rho+1.0)
    return np.maximum(Y - theta[:, None], 0.0) + floor

def alphas(steps):
    ts = np.linspace(1.0, 0.0, steps+1)
    a = np.clip(np.cos(ts*math.pi/2), 0.02, 1.0); a[-1] = 1.0
    return a

def x0_hat(x, a, reg):
    mus, w, sig = reg["mus"], reg["w"], reg["sig"]
    var = a*a*sig*sig + (1-a*a)
    diff = x[:, None, :] - a*mus[None]
    logp = -0.5*(diff**2).sum(-1)/var + np.log(w)[None]
    logp -= logp.max(1, keepdims=True)
    r = np.exp(logp); r /= r.sum(1, keepdims=True)
    post = mus[None] + (a*sig*sig/var)*diff
    return (r[:, :, None]*post).sum(1)

def run(x_init, mode, reg, steps=50, deadband=1e-3, arm=0.6, patience=2):
    a = alphas(steps); x = x_init.copy(); n = len(x)
    used = np.full(n, steps); out = np.zeros_like(x); done = np.zeros(n, bool)
    prev = None; calm = np.zeros(n, int)
    law_trace = []   # mean |sum x_t - alpha_t C| after each update
    for i in range(steps):
        ai, aj = a[i], a[i+1]
        x0h = x0_hat(x, ai, reg)
        x0u = project(x0h, C, FLOOR) if mode in ("x0_projected","tangent","deadband") else x0h
        eps = (x - ai*x0u)/math.sqrt(max(1-ai*ai, 1e-12))
        if mode in ("tangent","deadband"):
            eps = eps - eps.mean(1, keepdims=True)   # tangent: sum eps = 0
        if mode == "deadband":
            if prev is not None and ai >= arm:
                move = np.max(np.abs(x0u-prev), axis=1)
                calm = np.where(move < deadband, calm+1, 0)
                newly = (~done) & (calm >= patience)
                if newly.any():
                    out[newly] = x0u[newly]; used[newly] = i+1; done[newly] = True
                    if done.all():
                        return out, used, law_trace
            prev = x0u.copy()
        x = aj*x0u + math.sqrt(max(1-aj*aj, 0.0))*eps
        if mode == "iterate":
            x = project(x, aj*C, aj*FLOOR)
        if done.any():
            x[done] = out[done]
        live = ~done
        law_trace.append(float(np.abs(x[live].sum(1) - aj*C).mean()) if live.any() else 0.0)
    if mode == "deadband":
        if (~done).any():
            out[~done] = project(x[~done], C, FLOOR)
        return out, used, law_trace
    if mode in ("final","x0_projected","tangent","iterate"):
        return project(x, C, FLOOR), used, law_trace
    return x, used, law_trace

def reference(n, rng, reg):
    mus, w, sig = reg["mus"], reg["w"], reg["sig"]
    out, got, tries, accepted = [], 0, 0, 0
    while got < n:
        m = max(4*(n-got), 1000); tries += m
        k = rng.choice(len(mus), size=m, p=w)
        z = rng.normal(0, sig, size=(m, D)); z -= z.mean(1, keepdims=True)
        x = mus[k] + z
        ok = x[np.all(x >= FLOOR, axis=1)]
        out.append(ok); got += len(ok); accepted += len(ok)
    # accept rate over all candidates drawn
    return np.vstack(out)[:n], (tries, accepted)

def energy(X, Y, rng, m=1500):
    xi = X[rng.choice(len(X), m, replace=False)]
    yi = Y[rng.choice(len(Y), m, replace=False)]
    md = lambda A, B: np.sqrt(((A[:,None,:]-B[None])**2).sum(-1)).mean()
    return float(2*md(xi, yi) - md(xi, xi) - md(yi, yi))

def metrics(X, ref):
    sum_err = np.abs(X.sum(1)-C)
    short = np.maximum(FLOOR-X, 0)
    return {
        "violation_rate": float(((sum_err > 1e-9) | (short.max(1) > 1e-12)).mean()),
        "mean_abs_sum_err": float(sum_err.mean()),
        "mean_floor_shortfall": float(short.sum(1).mean()),
        "negativity_rate": float((X < 0).any(1).mean()),
        "mean_err_l2": float(np.linalg.norm(X.mean(0)-ref.mean(0))),
        "cov_fro_err": float(np.linalg.norm(np.cov(X.T)-np.cov(ref.T))),
        "energy_distance": energy(X, ref, np.random.default_rng(99)),
        "std_ratio_vs_ref": float((X.std(0)/ref.std(0)).mean()),
    }

def sheaf(rng):
    n = 32
    delta = np.zeros((n, n))
    for i in range(n):
        delta[i, i] = -1.0; delta[i, (i+1) % n] = 1.0
    L = delta.T @ delta
    x0 = np.abs(rng.normal(0, 1, n)); x0 = x0/x0.sum()*10.0
    x = x0.copy()
    for _ in range(200):
        x = x - 0.2*(L @ x)
    xn, xp = x0.copy(), x0.copy()
    r2, r3 = np.random.default_rng(7), np.random.default_rng(7)
    for _ in range(200):
        xn = xn - 0.2*(L @ xn) + r2.normal(0, 0.02, n)
        xp = xp - 0.2*(L @ xp) + r3.normal(0, 0.02, n)
        xp = project(xp[None], 10.0, 0.0)[0]
    return {"L_rowsum_max": float(np.abs(L.sum(1)).max()),
            "clean_heat_mass_err": float(abs(x.sum()-10)),
            "clean_heat_min": float(x.min()),
            "noisy_unprojected_mass_err": float(abs(xn.sum()-10)),
            "noisy_unprojected_min": float(xn.min()),
            "noisy_projected_mass_err": float(abs(xp.sum()-10)),
            "noisy_projected_min": float(xp.min())}

def refusal():
    frames = [("floors exceed budget", 1.0, 0.2), ("negative budget", -1.0, 0.0),
              ("negative floor", 1.0, -0.01), ("zero budget, positive floor", 0.0, 0.01),
              ("valid", 1.0, 0.02)]
    res = {}
    for name, c, f in frames:
        try:
            if c < 0 or f < 0:
                raise ValueError("negative quantity in frame")
            project(np.zeros((1, D)), c, f); res[name] = "sampled"
        except ValueError as e:
            res[name] = f"refused: {e}"
    return res

def main():
    t0 = time.time(); R = {"config": {"d": D, "C": C, "floor": FLOOR, "n": N,
                                       "seed": SEED, "steps": 50}, "regimes": {}}
    for name, reg in REGIMES.items():
        rng = np.random.default_rng(SEED)
        ref, (tries, accepted) = reference(N, rng, reg)
        x_init = rng.normal(size=(N, D))
        entry = {"mus": reg["mus"].tolist(), "sig": reg["sig"],
                 "reference_accept_rate": accepted/tries,
                 "reference_mean": [round(float(v),4) for v in ref.mean(0)],
                 "variants": {}, "step_ablation": {}, "deadband_sweep": {}}
        for mode in ["unconstrained","final","x0_projected","tangent","iterate","deadband"]:
            X, used, trace = run(x_init, mode, reg)
            m = metrics(X, ref)
            m["mean_steps_used"] = float(used.mean())
            m["steps_saved_frac"] = float(1-used.mean()/50)
            m["mean_law_err_during_trajectory"] = float(np.mean(trace)) if trace else None
            m["max_law_err_during_trajectory"] = float(np.max(trace)) if trace else None
            entry["variants"][mode] = m
            print(name, mode, json.dumps(m))
        for steps in [5, 10, 20, 50]:
            entry["step_ablation"][str(steps)] = {}
            for mode in ["unconstrained","final","tangent","iterate"]:
                X, _, _ = run(x_init, mode, reg, steps=steps)
                m = metrics(X, ref)
                entry["step_ablation"][str(steps)][mode] = {
                    k: m[k] for k in ["violation_rate","energy_distance","mean_err_l2","cov_fro_err"]}
                print(name, "steps", steps, mode, entry["step_ablation"][str(steps)][mode])
        for db in [3e-4, 1e-3, 3e-3, 1e-2]:
            X, used, _ = run(x_init, "deadband", reg, deadband=db)
            m = metrics(X, ref)
            entry["deadband_sweep"][str(db)] = {
                "mean_steps": float(used.mean()), "saved_frac": float(1-used.mean()/50),
                "energy_distance": m["energy_distance"], "mean_err_l2": m["mean_err_l2"],
                "cov_fro_err": m["cov_fro_err"], "std_ratio_vs_ref": m["std_ratio_vs_ref"],
                "violation_rate": m["violation_rate"]}
            print(name, "deadband", db, entry["deadband_sweep"][str(db)])
        # unarmed deadband failure mode (documented): fires on shrinkage plateau
        X, used, _ = run(x_init, "deadband", reg, deadband=1e-3, arm=0.0)
        entry["unarmed_deadband"] = {"mean_steps": float(used.mean()),
                                     **{k: metrics(X, ref)[k] for k in
                                        ["energy_distance","std_ratio_vs_ref"]}}
        print(name, "unarmed_deadband", entry["unarmed_deadband"])
        R["regimes"][name] = entry
    R["sheaf"] = sheaf(np.random.default_rng(3)); print("sheaf", R["sheaf"])
    R["refusal"] = refusal(); print("refusal", R["refusal"])
    R["wall_s"] = time.time()-t0
    json.dump(R, open(sys.argv[1] if len(sys.argv) > 1 else "results.json", "w"), indent=2)

if __name__ == "__main__":
    main()

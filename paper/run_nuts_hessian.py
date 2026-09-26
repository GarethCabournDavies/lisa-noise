"""NUTS with the Laplace Hessian as its mass matrix (no window adaptation).

Same likelihood, segment, box and logit transform as ``run_nuts.py``. The
inverse mass matrix is the pseudo-inverse of the observed information at the
zoom maximum, with every eigen-direction of width larger than ``SIGMA_MAX``
(in log10 of the spectrum), including the non-positive ones, floored at that
width, and mapped into the transformed coordinates with the Jacobian of the
logit at the start point. Only the step size is tuned, by a short pilot over a
grid. Outputs ``paper/output/nuts_hessian_segment{k}.npz`` and ``.json``.

Usage: ``.venv/bin/python paper/run_nuts_hessian.py [segment] [n_samples] [max_depth]``
"""

from __future__ import annotations

import sys
import time

import numpy as np

import jax
import jax.numpy as jnp
import blackjax

from common import OUT, SEED, save_json, setup
from run_nuts import iat

SIGMA_MAX = 2.0  # log10 units: floor on the width of any eigen-direction of the Laplace covariance
PILOT_STEPS = 40
PILOT_GRID = (0.03, 0.06, 0.12, 0.25, 0.5, 1.0, 2.0)


def main(segment: int = 0, n_samples: int = 1000, max_depth: int = 8) -> None:
    S = setup(segment)
    print(f"set-up {S.t_setup:.0f} s", flush=True)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    x_mle = np.asarray(mle["x_zoom20"])
    lb_np, ub_np = (np.asarray(b) for b in S.bounds)
    width_np = ub_np - lb_np
    lb, width = jnp.asarray(lb_np), jnp.asarray(width_np)

    def to_x(u):
        return lb + width * jax.nn.sigmoid(u)

    def logpost(u):
        s = jax.nn.sigmoid(u)
        return S.logl(to_x(u)) + jnp.sum(jnp.log(width) + jnp.log(s) + jnp.log1p(-s))

    # ── mass matrix from the Laplace Hessian ─────────────────────────────────
    gamma = np.asarray(mle["gamma"])  # observed information, x-space
    e, V = np.linalg.eigh(0.5 * (gamma + gamma.T))
    e_floor = 1.0 / SIGMA_MAX**2
    n_floored = int((e < e_floor).sum())
    cov_x = (V / np.maximum(e, e_floor)) @ V.T
    s0 = np.clip((x_mle - lb_np) / width_np, 1e-6, 1 - 1e-6)
    u0_np = np.log(s0 / (1.0 - s0))
    jac = width_np * s0 * (1.0 - s0)  # dx/du at the start
    inv_mass = cov_x / np.outer(jac, jac)  # covariance in u-space
    inv_mass = 0.5 * (inv_mass + inv_mass.T)
    print(
        f"Hessian eigenvalues: {e.min():.3g} to {e.max():.3g}; {n_floored} directions floored at "
        f"sigma = {SIGMA_MAX} (log10); widths used: {np.sqrt(np.diag(cov_x)).min():.3f} to "
        f"{np.sqrt(np.diag(cov_x)).max():.2f}",
        flush=True,
    )

    kernel = blackjax.nuts.build_kernel()
    init = blackjax.nuts.init
    inv_mass_j = jnp.asarray(inv_mass)

    @jax.jit
    def step(key, state, eps):
        return kernel(key, state, logpost, eps, inv_mass_j, max_num_doublings=max_depth)

    def run(state, key, eps, n):
        def body(st, k):
            st, info = step(k, st, eps)
            return st, (
                st.position,
                info.num_integration_steps,
                info.acceptance_rate,
                info.is_divergent,
            )

        return jax.lax.scan(body, state, jax.random.split(key, n))

    run_j = jax.jit(run, static_argnums=3)
    key = jax.random.PRNGKey(SEED + 7)
    state = init(jnp.asarray(u0_np), logpost)

    # ── pilot: pick the largest step size that still accepts ≥ 0.75 ───────────
    t = time.perf_counter()
    pilot = []
    for eps in PILOT_GRID:
        key, k = jax.random.split(key)
        st, (_, nl, acc, div) = run_j(state, k, eps, PILOT_STEPS)
        jax.block_until_ready(st.position)
        pilot.append((eps, float(np.mean(acc)), float(np.mean(nl)), int(np.sum(div))))
        print(
            f"  pilot eps {eps:5.2f}: acceptance {pilot[-1][1]:.2f}, {pilot[-1][2]:6.1f} leapfrogs, "
            f"{pilot[-1][3]} divergent",
            flush=True,
        )
    ok = [p for p in pilot if p[1] >= 0.75]
    eps = max(ok, key=lambda p: p[0])[0] if ok else min(pilot, key=lambda p: -p[1])[0]
    t_pilot = time.perf_counter() - t
    print(f"pilot: {t_pilot:.0f} s; chosen step size {eps}", flush=True)

    # ── sampling ─────────────────────────────────────────────────────────────
    t = time.perf_counter()
    key, k = jax.random.split(key)
    _, (pos, n_leap, acc, div) = run_j(state, k, eps, n_samples)
    pos = np.asarray(pos)
    n_leap = np.asarray(n_leap)
    acc = np.asarray(acc)
    div = np.asarray(div)
    t_run = time.perf_counter() - t
    x = np.asarray(jax.vmap(to_x)(jnp.asarray(pos)))
    print(
        f"sampling: {n_samples} draws in {t_run:.0f} s; mean {n_leap.mean():.1f} leapfrogs per draw "
        f"(median {np.median(n_leap):.0f}, at cap {np.mean(n_leap >= 2**max_depth - 1):.2f}), "
        f"acceptance {acc.mean():.2f}, divergences {int(div.sum())}",
        flush=True,
    )

    # ── efficiency and comparison ────────────────────────────────────────────
    tau = np.array([iat(x[:, d]) for d in range(x.shape[1])])
    ess = n_samples / tau
    t_total = t_pilot + t_run
    base = np.load(OUT / "eryn_baseline.npz")
    s_ens = np.load(OUT / f"mcmc_segment{segment}.npz")["samples"]
    m_n, sd_n, m_e, sd_e = x.mean(0), x.std(0), s_ens.mean(0), s_ens.std(0)
    print(
        "\nknot        NUTS-H mean±sd    Eryn mean±sd     Δmean/sd   sd ratio   tau     ESS"
    )
    for d, name in enumerate(S.names):
        print(
            f"{name:8s}  {m_n[d]:8.3f}±{sd_n[d]:<6.3f}  {m_e[d]:8.3f}±{sd_e[d]:<6.3f}  "
            f"{(m_n[d] - m_e[d]) / sd_e[d]:+7.2f}   {sd_n[d] / sd_e[d]:6.2f}   {tau[d]:5.1f}  {ess[d]:6.0f}"
        )
    e_min, e_med = ess.min() / t_total, np.median(ess) / t_total
    b_min, b_med = (
        base["ess"].min() / float(base["time_seconds"]),
        np.median(base["ess"]) / float(base["time_seconds"]),
    )
    print(
        f"\nNUTS-Hessian: {n_samples} draws, {int(n_leap.sum())} gradients, {t_total:.0f} s incl. pilot; "
        f"ESS min {ess.min():.0f} / median {np.median(ess):.0f}; ESS/s min {e_min:.2f}, median {e_med:.2f}"
    )
    print(f"Eryn        : ESS/s min {b_min:.2f}, median {b_med:.2f}")
    print(
        f"speed-up in ESS/s: min-ESS {e_min / b_min:.2f}x, median-ESS {e_med / b_med:.2f}x"
    )
    np.savez(
        OUT / f"nuts_hessian_segment{segment}.npz",
        samples=x,
        n_leap=n_leap,
        acc=acc,
        div=div,
        tau=tau,
        ess=ess,
        t_pilot=t_pilot,
        t_run=t_run,
        step_size=eps,
        inv_mass=inv_mass,
        pilot=np.array(pilot),
    )
    save_json(
        OUT / f"nuts_hessian_segment{segment}.json",
        dict(
            segment=segment,
            n_samples=n_samples,
            max_depth=max_depth,
            sigma_max=SIGMA_MAX,
            n_floored=n_floored,
            step_size=eps,
            pilot=pilot,
            t_pilot=t_pilot,
            t_run=t_run,
            n_grad=int(n_leap.sum()),
            mean_leapfrogs=float(n_leap.mean()),
            acceptance=float(acc.mean()),
            divergences=int(div.sum()),
            tau=tau,
            ess=ess,
            ess_per_s_min=float(e_min),
            ess_per_s_median=float(e_med),
            speedup_min=float(e_min / b_min),
            speedup_median=float(e_med / b_med),
            names=S.names,
            nuts_mean=m_n,
            nuts_std=sd_n,
            eryn_mean=m_e,
            eryn_std=sd_e,
        ),
    )
    print("written", OUT / f"nuts_hessian_segment{segment}.npz")


if __name__ == "__main__":
    main(*[int(v) for v in sys.argv[1:]])

"""NUTS on the same likelihood, segment and prior box as ``run_mcmc.py``.

The box prior is handled by a logit transform of each knot onto the real line,
with the log-Jacobian added to the log-posterior. Warm-up adapts the step size
and a dense inverse mass matrix (Stan's window scheme); the chain then runs
from the zoom maximum. Effective sample sizes come from the integrated
autocorrelation time of each knot, and the posterior is compared knot by knot
with the ensemble-sampler chain of ``mcmc_segment{k}.npz``.

Outputs ``paper/output/nuts_segment{k}.npz`` and ``.json``.

Usage: ``.venv/bin/python paper/run_nuts.py [segment] [n_warmup] [n_samples] [max_depth]``
"""

from __future__ import annotations

import sys
import time

import numpy as np

import jax
import jax.numpy as jnp
import blackjax

from common import OUT, SEED, save_json, setup


def iat(x: np.ndarray) -> float:
    """Integrated autocorrelation time of a 1-D chain (Sokal's window, c = 5)."""
    x = np.asarray(x, float) - np.mean(x)
    n = x.size
    f = np.fft.rfft(x, 2 * n)
    acf = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    acf /= acf[0]
    taus = 2.0 * np.cumsum(acf) - 1.0
    for m in range(1, n):
        if m >= 5.0 * taus[m]:
            return float(max(taus[m], 1.0))
    return float(max(taus[-1], 1.0))


def main(
    segment: int = 0, n_warmup: int = 500, n_samples: int = 1500, max_depth: int = 8
) -> None:
    S = setup(segment)
    print(f"set-up {S.t_setup:.0f} s", flush=True)
    mle = np.load(OUT / f"mle_segment{segment}.npz")
    x_mle = np.asarray(mle["x_zoom20"])
    lb, ub = (jnp.asarray(b) for b in S.bounds)
    width = ub - lb

    def to_x(u):
        return lb + width * jax.nn.sigmoid(u)

    def logpost(u):
        s = jax.nn.sigmoid(u)
        log_jac = jnp.sum(jnp.log(width) + jnp.log(s) + jnp.log1p(-s))
        return S.logl(to_x(u)) + log_jac

    s0 = np.clip((x_mle - np.asarray(lb)) / np.asarray(width), 1e-6, 1 - 1e-6)
    u0 = jnp.asarray(np.log(s0 / (1.0 - s0)))
    key = jax.random.PRNGKey(SEED)
    k_warm, k_run = jax.random.split(key)

    # ── warm-up: step size + dense inverse mass matrix ───────────────────────
    t = time.perf_counter()
    warm = blackjax.window_adaptation(
        blackjax.nuts,
        logpost,
        is_mass_matrix_diagonal=False,
        initial_step_size=0.05,
        target_acceptance_rate=0.8,
        max_num_doublings=max_depth,
    )
    (state, params), _ = warm.run(k_warm, u0, num_steps=n_warmup)
    jax.block_until_ready(
        state.position
    )  # JAX dispatches asynchronously: wait before timing
    t_warm = time.perf_counter() - t
    print(
        f"warm-up: {n_warmup} steps in {t_warm:.0f} s; step size {float(params['step_size']):.4f}",
        flush=True,
    )

    # ── sampling ─────────────────────────────────────────────────────────────
    kernel = blackjax.nuts(
        logpost,
        params["step_size"],
        params["inverse_mass_matrix"],
        max_num_doublings=max_depth,
    ).step

    @jax.jit
    def one_step(state, k):
        state, info = kernel(k, state)
        return state, (
            state.position,
            info.num_integration_steps,
            info.acceptance_rate,
            info.is_divergent,
        )

    def run(state, keys):
        return jax.lax.scan(one_step, state, keys)

    t = time.perf_counter()
    keys = jax.random.split(k_run, n_samples)
    _, (pos, n_leap, acc, div) = jax.jit(run)(state, keys)
    pos = np.asarray(pos)
    n_leap = np.asarray(n_leap)
    acc = np.asarray(acc)
    div = np.asarray(div)
    t_run = time.perf_counter() - t
    x = np.asarray(jax.vmap(to_x)(jnp.asarray(pos)))
    print(
        f"sampling: {n_samples} draws in {t_run:.0f} s; mean {n_leap.mean():.1f} leapfrogs per draw "
        f"(max {n_leap.max()}), acceptance {acc.mean():.2f}, divergences {int(div.sum())}",
        flush=True,
    )

    # ── efficiency and comparison with the ensemble chain ────────────────────
    tau = np.array([iat(x[:, d]) for d in range(x.shape[1])])
    ess = n_samples / tau
    t_total = t_warm + t_run
    n_grad = int(n_leap.sum())
    mc = np.load(OUT / f"mcmc_segment{segment}.npz")
    s_ens = mc["samples"]
    base = np.load(OUT / "eryn_baseline.npz")
    m_n, sd_n = x.mean(0), x.std(0)
    m_e, sd_e = s_ens.mean(0), s_ens.std(0)
    logl_n = np.array([float(S.logl(jnp.asarray(xi))) for xi in x[::50]])

    print(
        "\nknot        NUTS mean±sd      Eryn mean±sd     Δmean/sd   sd ratio   tau_NUTS  ESS_NUTS"
    )
    for d, name in enumerate(S.names):
        print(
            f"{name:8s}  {m_n[d]:8.3f}±{sd_n[d]:<6.3f}  {m_e[d]:8.3f}±{sd_e[d]:<6.3f}  "
            f"{(m_n[d] - m_e[d]) / sd_e[d]:+7.2f}   {sd_n[d] / sd_e[d]:6.2f}    {tau[d]:6.1f}   {ess[d]:7.0f}"
        )
    print(
        f"\nNUTS : {n_samples} draws, {n_grad} gradients, {t_total:.0f} s incl. warm-up; "
        f"ESS min {ess.min():.0f} / median {np.median(ess):.0f}; ESS/s min {ess.min() / t_total:.2f}, median {np.median(ess) / t_total:.2f}"
    )
    print(
        f"Eryn : {s_ens.shape[0]} draws, {float(base['time_seconds']):.0f} s; "
        f"ESS min {base['ess'].min():.0f} / median {np.median(base['ess']):.0f}; "
        f"ESS/s min {base['ess'].min() / float(base['time_seconds']):.2f}, median {np.median(base['ess']) / float(base['time_seconds']):.2f}"
    )
    print(
        f"speed-up in ESS/s: min-ESS {ess.min() / t_total / (base['ess'].min() / float(base['time_seconds'])):.1f}x, "
        f"median-ESS {np.median(ess) / t_total / (np.median(base['ess']) / float(base['time_seconds'])):.1f}x"
    )

    np.savez(
        OUT / f"nuts_segment{segment}.npz",
        samples=x,
        u=pos,
        n_leap=n_leap,
        acc=acc,
        div=div,
        tau=tau,
        ess=ess,
        t_warm=t_warm,
        t_run=t_run,
        step_size=float(params["step_size"]),
        inv_mass=np.asarray(params["inverse_mass_matrix"]),
        logl_thinned=logl_n,
    )
    save_json(
        OUT / f"nuts_segment{segment}.json",
        dict(
            segment=segment,
            n_warmup=n_warmup,
            n_samples=n_samples,
            max_depth=max_depth,
            t_warm=t_warm,
            t_run=t_run,
            n_grad=n_grad,
            mean_leapfrogs=float(n_leap.mean()),
            acceptance=float(acc.mean()),
            divergences=int(div.sum()),
            step_size=float(params["step_size"]),
            tau=tau,
            ess=ess,
            ess_per_s_min=float(ess.min() / t_total),
            ess_per_s_median=float(np.median(ess) / t_total),
            eryn_ess_per_s_min=float(base["ess"].min() / float(base["time_seconds"])),
            eryn_ess_per_s_median=float(
                np.median(base["ess"]) / float(base["time_seconds"])
            ),
            names=S.names,
            nuts_mean=m_n,
            nuts_std=sd_n,
            eryn_mean=m_e,
            eryn_std=sd_e,
        ),
    )
    print("written", OUT / f"nuts_segment{segment}.npz")


if __name__ == "__main__":
    a = [int(v) for v in sys.argv[1:]]
    main(*a)

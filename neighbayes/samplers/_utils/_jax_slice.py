"""JAX-accelerated slice sampler for 1-D distributions.

Implements Neal (2003) slice sampling as a pure JAX function, enabling
JIT compilation and eliminating Python dispatch overhead when the
log-density is also a JAX function.

The key advantage over the Python slice sampler is that the entire
stepping-out and shrinkage loop runs inside a single XLA kernel,
with no Python→JAX dispatch between log-density evaluations.

References
----------
Neal, R. M. (2003). Slice sampling. *Annals of Statistics*, 31(3), 705–767.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def jax_slice_sample_1d(
    log_density,
    x0,
    lower,
    upper,
    *,
    key,
    w=1.0,
    max_steps_out=50,
    max_shrink_iters=200,
    return_steps=False,
    log_density_x0=None,
):
    """Draw one sample from a univariate distribution via slice sampling.

    JAX-accelerated version of ``slice_sample_1d`` that runs the entire
    stepping-out and shrinkage loop inside a single JIT-compiled function.

    Parameters
    ----------
    log_density : callable
        Log-density function that takes a JAX scalar and returns a JAX
        scalar. Must be JIT-compatible (no Python side effects).
    x0 : float or jax.numpy scalar
        Current state (starting point).
    lower, upper : float or jax.numpy scalar
        Support bounds for the variable.
    key : jax.random.PRNGKey
        JAX random key for reproducibility.
    w : float, default 1.0
        Initial step-out width for interval expansion.
    max_steps_out : int, default 50
        Maximum number of stepping-out iterations per side.
    max_shrink_iters : int, default 200
        Maximum number of shrinkage iterations (safety limit).
    return_steps : bool, default False
        Also return the left and right stepping-out counts, which drive warmup
        width adaptation (:func:`adapt_slice_width`).
    log_density_x0 : jax.numpy scalar, optional
        ``log_density(x0)`` when the caller already has it, saving one
        evaluation (worth it when each costs a factorization).

    Returns
    -------
    x_new : jax.numpy scalar
        New sample point.
    log_density_new : jax.numpy scalar
        Log-density evaluated at ``x_new``.
    steps_left, steps_right : jax.numpy scalar
        Stepping-out counts; returned only when ``return_steps``.
    """
    # Split key for all random draws needed
    key, key_u, key_Lu, key_Ru = jax.random.split(key, 4)

    # Evaluate log-density at current point
    log_y0 = log_density(x0) if log_density_x0 is None else log_density_x0

    # Draw vertical level: log(u) where u ~ Uniform(0, f(x0))
    log_u = log_y0 + jnp.log(jax.random.uniform(key_u))

    # --- Stepping out ---
    # Initialize interval [L, R] around x0
    u_L = jax.random.uniform(key_Lu)
    L = jnp.maximum(x0 - u_L * w, lower)
    R = jnp.minimum(L + w, upper)

    # Step out left: expand L until log_density(L) <= log_u or L hits lower bound
    def _step_left_cond(carry):
        L, ld_L, i = carry
        return (ld_L > log_u) & (i < max_steps_out) & (L > lower)

    def _step_left_body(carry):
        L, ld_L, i = carry
        L_new = jnp.maximum(L - w, lower)
        ld_L_new = log_density(L_new)
        return L_new, ld_L_new, i + 1

    L, _, steps_left = jax.lax.while_loop(
        _step_left_cond,
        _step_left_body,
        (L, log_density(L), jnp.array(0)),
    )

    # Step out right: expand R until log_density(R) <= log_u or R hits upper bound
    def _step_right_cond(carry):
        R, ld_R, i = carry
        return (ld_R > log_u) & (i < max_steps_out) & (R < upper)

    def _step_right_body(carry):
        R, ld_R, i = carry
        R_new = jnp.minimum(R + w, upper)
        ld_R_new = log_density(R_new)
        return R_new, ld_R_new, i + 1

    R, _, steps_right = jax.lax.while_loop(
        _step_right_cond,
        _step_right_body,
        (R, log_density(R), jnp.array(0)),
    )

    # --- Shrinkage ---
    # Sample from [L, R] and shrink until we find a point above log_u.
    # Start with ld_init = -inf so the loop always executes at least once.
    # Use fold_in for deterministic key splitting per iteration.
    def _shrink_cond(carry):
        L, R, x_new, ld_new, i = carry
        accepted = ld_new > log_u
        collapsed = (R - L) < 1e-15
        return (~accepted) & (~collapsed) & (i < max_shrink_iters)

    def _shrink_body(carry):
        L, R, x_new, ld_new, i = carry
        # Generate proposal using fold_in for deterministic key splitting
        key_i = jax.random.fold_in(key, i)
        x_prop = L + jax.random.uniform(key_i) * (R - L)
        ld_prop = log_density(x_prop)

        # Accept if above slice
        accepted = ld_prop > log_u

        # Shrink interval
        L_new = jnp.where(x_prop < x0, x_prop, L)
        R_new = jnp.where(x_prop >= x0, x_prop, R)

        # Update if accepted
        x_out = jnp.where(accepted, x_prop, x_new)
        ld_out = jnp.where(accepted, ld_prop, ld_new)

        return L_new, R_new, x_out, ld_out, i + 1

    # Initial values for shrinkage: start with -inf log-density so the
    # loop always executes at least once (proposing a new point from [L,R]).
    x_init = x0
    ld_init = jnp.float64(-jnp.inf)

    # Run shrinkage loop
    _, _, x_new, ld_new, _ = jax.lax.while_loop(
        _shrink_cond,
        _shrink_body,
        (L, R, x_init, ld_init, jnp.array(0)),
    )

    if return_steps:
        return x_new, ld_new, steps_left, steps_right
    return x_new, ld_new


def adapt_slice_width(width, steps_left, steps_right, tuning=True):
    """Tune a slice width from one draw's stepping-out counts (JAX-traceable).

    The NumPy samplers' rule (:func:`._slice.update_slice_width`), with its
    constants taken from :class:`._slice.SliceWidthState`: widen when either
    side needed more than ``target_steps`` step-outs, narrow when neither side
    needed any, and clamp to ``[w_min, w_max]``.  ``tuning``, a traced boolean,
    gates the update, so a sweep can call this unconditionally and hold the
    width fixed after warmup.

    Every step-out and every rejected shrinkage proposal costs a log-density
    evaluation.  A width far wider than the posterior spends them shrinking; a
    far narrower one spends them stepping out.
    """
    from ._slice import SliceWidthState

    rule = SliceWidthState()
    grow = jnp.maximum(steps_left, steps_right) > rule.target_steps
    shrink = (steps_left == 0) & (steps_right == 0)
    tuned = jnp.where(
        grow,
        width * rule.expand_factor,
        jnp.where(shrink, width * rule.shrink_factor, width),
    )
    return jnp.where(tuning, jnp.clip(tuned, rule.w_min, rule.w_max), width)


def jax_slice_along(f, f0, aux0, carry0, w, key, max_steps=16, max_shrinks=200):
    """One slice on ``t ↦ f(t)`` from ``t = 0``, for a move along a fixed line.

    The traceable :func:`._slice.slice_along`.  ``f(t, carry)`` returns ``(log
    density, aux, carry)``: ``aux`` comes back from the accepted point, and
    ``carry`` threads through every evaluation (a solver's warm start, say);
    ``f0`` and ``aux0`` are the values at 0.  The stepping-out budget is
    shared between the sides at random (Neal 2003, Fig. 3), so the slice stays
    reversible when the budget binds.  One loop runs the stepping out and the
    shrinkage, so ``f`` is traced once.  Returns ``(t, log density, aux,
    carry)``, ``t = 0`` when the shrinkage budget runs out.
    """
    k_lvl, k_pos, k_split, k_shr = jax.random.split(key, 4)
    level = f0 - jax.random.exponential(k_lvl)
    lo = -w * jax.random.uniform(k_pos)
    left = jnp.floor(max_steps * jax.random.uniform(k_split)).astype(jnp.int32)
    right = max_steps - 1 - left

    # Stages: 0 steps out left, 1 right, 2 shrinks, 3 is done.
    def body(s):
        stage, lo, hi, left, right, t_new, f_new, aux, carry, i, shrinks = s
        u = jax.random.uniform(jax.random.fold_in(k_shr, i))
        t = jnp.where(stage == 0, lo, jnp.where(stage == 1, hi, lo + u * (hi - lo)))
        ft, aux_t, carry = f(t, carry)
        above = ft > level
        out_l, out_r = (stage == 0) & above, (stage == 1) & above
        lo = jnp.where(out_l, lo - w, lo)
        hi = jnp.where(out_r, hi + w, hi)
        left = left - out_l.astype(jnp.int32)
        right = right - out_r.astype(jnp.int32)
        shrink = stage == 2
        accept = shrink & above
        lo = jnp.where(shrink & ~above & (t < 0), t, lo)
        hi = jnp.where(shrink & ~above & (t >= 0), t, hi)
        t_new = jnp.where(accept, t, t_new)
        f_new = jnp.where(accept, ft, f_new)
        aux = jax.tree.map(lambda a, b: jnp.where(accept, a, b), aux_t, aux)
        shrinks = shrinks + shrink.astype(jnp.int32)
        stage = jnp.select(
            [stage == 0, stage == 1],
            [
                jnp.where(out_l & (left > 0), 0, jnp.where(right > 0, 1, 2)),
                jnp.where(out_r & (right > 0), 1, 2),
            ],
            jnp.where(accept | (shrinks >= max_shrinks), 3, 2),
        ).astype(jnp.int32)
        return stage, lo, hi, left, right, t_new, f_new, aux, carry, i + 1, shrinks

    stage = jnp.where(left > 0, 0, jnp.where(right > 0, 1, 2)).astype(jnp.int32)
    zero = jnp.int32(0)
    s = jax.lax.while_loop(
        lambda s: s[0] < 3,
        body,
        (stage, lo, lo + w, left, right, jnp.zeros_like(lo), f0, aux0, carry0,
         zero, zero),
    )  # fmt: skip
    return s[5], s[6], s[7], s[8]

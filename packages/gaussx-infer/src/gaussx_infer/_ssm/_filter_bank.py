"""A bank of Kalman filters: several explanations of the readings at once.

One Kalman filter has one answer to a surprising reading, which is to move
the state. A bank carries K weighted filters, each one a history of modes
such as "nothing changed", "this reading is bad" or "the sensor jumped",
weights each by how well it predicted the reading, and keeps the best K
(Duran-Martin et al. 2025, arXiv:2411.10153). What the modes are is the
caller's choice.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float, Int

from gaussx_infer._einx import einsum, rearrange, repeat
from gaussx_infer._gaussians._gaussian import _LOG_2PI
from gaussx_infer._ssm._parallel_kalman_factor import _solve_lower
from gaussx_infer._ssm._sqrt_step import _sqrt_marginal, sqrt_kalman_update
from gaussx_linalg._primitives._logdet import cholesky_logdet


class FilterBankModes(eqx.Module):
    """What each of the J modes does while it lasts, and when it is entered.

        i = j:   x_t = F_j x_t−1 + η_t,             η_t ~ 𝒩(0, Σ_η,j)
        i ≠ j:   x_t = F_in,j x_t−1 + b_in,j + η_t,  η_t ~ 𝒩(0, Σ_η,in,j)
        y_t = H x_t + ε_t,                          ε_t ~ 𝒩(0, Σ_ε,j)
        Π_ij = p(j_t = j ∣ j_t−1 = i)

    with i the mode at t − 1 and j the mode at t. The entry rule is what
    makes a mode an event:

    - a bad reading is a mode with a large Σ_ε,j;
    - a sensor step adds entry variance to the level alone, so the rest of
      the state is kept;
    - a new component is a block of the state that every mode carries, with
      zero variance outside its own mode;
    - a full reset has F_in,j = 0, with the prior's mean and factor as
      b_in,j and L_η,in,j.

    A mode with no entry rule of its own repeats its ``transition`` and
    ``chol_process_noise``, with a zero offset.

    Attributes:
        transition: Dynamics F_j while mode j lasts.
        chol_process_noise: Square-root factors L_η,j of Σ_η,j.
        chol_obs_noise: Square-root factors L_ε,j of Σ_ε,j.
        entry_transition: Dynamics F_in,j of the step that enters mode j.
        entry_offset: Offset b_in,j of that step.
        entry_chol_process_noise: Square-root factors L_η,in,j of that step.
        log_mode_transition: log Π, row i to column j; ``-inf`` forbids a
            transition.

    Examples:
        A random walk whose readings are sometimes bad:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> F, L_eta = jnp.ones((2, 1, 1)), 0.1 * jnp.ones((2, 1, 1))
        >>> modes = gaussx_infer.FilterBankModes(
        ...     transition=F,
        ...     chol_process_noise=L_eta,
        ...     chol_obs_noise=jnp.array([[[0.1]], [[10.0]]]),
        ...     entry_transition=F,
        ...     entry_offset=jnp.zeros((2, 1)),
        ...     entry_chol_process_noise=L_eta,
        ...     log_mode_transition=jnp.log(jnp.array([[0.9, 0.1], [0.9, 0.1]])),
        ... )
        >>> modes.transition.shape
        (2, 1, 1)
    """

    transition: Float[Array, "J N N"]
    chol_process_noise: Float[Array, "J N N"]
    chol_obs_noise: Float[Array, "J M M"]
    entry_transition: Float[Array, "J N N"]
    entry_offset: Float[Array, "J N"]
    entry_chol_process_noise: Float[Array, "J N N"]
    log_mode_transition: Float[Array, "J J"]


class FilterBankState(eqx.Module):
    """K weighted Gaussians, the most probable first.

        p(x_t, y_1:t) ≈ ∑ₖ exp(ℓ⁽ᵏ⁾) 𝒩(x_t; μ⁽ᵏ⁾, L⁽ᵏ⁾ L⁽ᵏ⁾ᵀ)

    Attributes:
        mean: Filtered means μ⁽ᵏ⁾.
        chol: Square-root factors L⁽ᵏ⁾ of the filtered covariances.
        log_weight: Unnormalised log-weights ℓ⁽ᵏ⁾, in decreasing order.
            Their ``logsumexp`` is the log evidence log p(y_1:t); an unused
            slot holds ``-inf``.
        mode: Current mode of each slot, from 0 to J − 1.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> state = gaussx_infer.filter_bank_init(
        ...     jnp.zeros(2), jnp.eye(2), jnp.log(jnp.array([0.9, 0.1])), size=4
        ... )
        >>> state.mean.shape, state.chol.shape
        ((4, 2), (4, 2, 2))
    """

    mean: Float[Array, "K N"]
    chol: Float[Array, "K N N"]
    log_weight: Float[Array, " K"]
    mode: Int[Array, " K"]


def _keep_best(
    log_weight: Float[Array, " C"], size: int
) -> tuple[Float[Array, " K"], Int[Array, " K"]]:
    """The K = min(size, C) largest log-weights and where they are.

    An impossible path (weight ``-inf``) is replaced by a copy of the best
    one, still with weight ``-inf``. It counts for nothing either way, but
    its own moments may grow without bound over a long record, and a zero
    weight times an infinite moment is NaN.

    Args:
        log_weight: Log-weights of the C candidates.
        size: Number of slots K.

    Returns:
        Tuple ``(log_weight, index)`` of the kept candidates, best first.
    """
    kept_weight, index = jax.lax.top_k(log_weight, min(size, log_weight.shape[0]))
    return kept_weight, jnp.where(kept_weight > -jnp.inf, index, index[0])


def filter_bank_init(
    mean: Float[Array, " N"],
    chol: Float[Array, "N N"],
    log_mode_prior: Float[Array, " J"],
    *,
    size: int,
) -> FilterBankState:
    """Start a bank of filters from one Gaussian and a prior over the modes.

        ℓ⁽ᵏ⁾ = log p(j_0 = k),   μ⁽ᵏ⁾ = μ_x,0,   L⁽ᵏ⁾ = L_x,0

    Each mode takes one slot, the most probable first. With more slots than
    modes the rest start unused, with weight ``-inf``; with fewer, only the
    most probable modes are kept.

    Args:
        mean: Prior mean μ_x,0 of the state before the first step.
        chol: Square-root factor L_x,0 of its covariance.
        log_mode_prior: Log-probabilities of the modes before the first step.
        size: Number of slots K.

    Raises:
        ValueError: If ``size`` is less than 1.

    Returns:
        The `FilterBankState` before the first reading.

    Examples:
        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> state = gaussx_infer.filter_bank_init(
        ...     jnp.zeros(1), jnp.eye(1), jnp.log(jnp.array([0.2, 0.8])), size=3
        ... )
        >>> state.mode[:2].tolist()
        [1, 0]
        >>> [round(w, 3) for w in state.log_weight.tolist()]
        [-0.223, -1.609, -inf]
    """
    if size < 1:
        raise ValueError(f"filter_bank_init: size must be at least 1, got {size}.")
    kept_weight, kept_mode = _keep_best(log_mode_prior, size)
    num_unused = size - kept_weight.shape[0]
    return FilterBankState(
        mean=repeat(mean, "state -> slot state", slot=size),
        chol=repeat(chol, "row col -> slot row col", slot=size),
        log_weight=jnp.pad(kept_weight, (0, num_unused), constant_values=-jnp.inf),
        mode=jnp.pad(kept_mode, (0, num_unused), mode="edge"),
    )


def _advance(
    mean: Float[Array, " N"],
    chol: Float[Array, "N N"],
    transition: Float[Array, "N N"],
    offset: Float[Array, " N"],
    chol_process_noise: Float[Array, "N N"],
    chol_obs_noise: Float[Array, "M M"],
    obs_model: Float[Array, "M N"],
    y: Float[Array, " M"],
    mask: Bool[Array, ""],
) -> tuple[Float[Array, " N"], Float[Array, "N N"], Float[Array, ""]]:
    """Predict and update one slot under one mode, and score the reading.

        μ_x,t|t−1 = F μ_x,t−1|t−1 + b
        L_x,t|t−1 = tria([F L_x,t−1|t−1, L_η])
        log 𝒩(r; 0, L_y L_yᵀ) = −½ (‖L_y⁻¹ r‖² + 2 ∑ᵢ log L_y,ii + D_y log 2π)

    The predicted factor takes the derivative that drops the factor's
    rotation, unlike `sqrt_kalman_predict`: a component with zero variance
    makes the stack rank deficient, and everything downstream depends on
    the factor through L Lᵀ alone.

    Args:
        mean: Filtered mean of the slot.
        chol: Square-root factor of its covariance.
        transition: Dynamics F of this slot under this mode.
        offset: Offset b.
        chol_process_noise: Square-root factor L_η.
        chol_obs_noise: Square-root factor L_ε.
        obs_model: Observation operator H.
        y: Observation, finite even when it is missing.
        mask: Whether to use the reading.

    Returns:
        Tuple ``(mean, chol, log_likelihood)``; without the reading, the
        prediction and zero.
    """
    # μ_x,t|t−1 = F μ_x,t−1|t−1 + b,   L_x,t|t−1 = tria([F L_x,t−1|t−1, L_η])
    predicted_mean, predicted_chol = _sqrt_marginal(
        mean, chol, transition, offset, chol_process_noise
    )
    # Unit noise where the update is discarded, so that it cannot be singular
    unit = jnp.eye(y.shape[0], dtype=chol_obs_noise.dtype)
    chol_obs_noise = jnp.where(mask, chol_obs_noise, unit)
    updated_mean, updated_chol, innovation, chol_innovation = sqrt_kalman_update(
        predicted_mean, predicted_chol, obs_model, chol_obs_noise, y
    )
    # L_y⁻¹ r
    whitened = _solve_lower(chol_innovation, innovation)
    # log 𝒩(r; 0, L_y L_yᵀ)
    log_likelihood = -0.5 * (
        whitened @ whitened + cholesky_logdet(chol_innovation) + y.shape[0] * _LOG_2PI
    )
    return (
        jnp.where(mask, updated_mean, predicted_mean),
        jnp.where(mask, updated_chol, predicted_chol),
        jnp.where(mask, log_likelihood, 0.0),
    )


def filter_bank_step(
    state: FilterBankState,
    modes: FilterBankModes,
    obs_model: Float[Array, "M N"],
    y: Float[Array, " M"],
    *,
    mask: Bool[Array, ""] | None = None,
) -> FilterBankState:
    """One step of a bank of Kalman filters: branch, score, keep the best K.

        ℓ_t⁽ᵏʲ⁾ = ℓ_t−1⁽ᵏ⁾ + log Π_ij + log 𝒩(r_t⁽ᵏʲ⁾; 0, Σ_y,t⁽ᵏʲ⁾),   i = mode of k
        log p̂(y_1:t) = logsumexpₖ ℓ_t⁽ᵏ⁾ ≤ log p(y_1:t)

    Each of the K slots continues in each of the J modes. The K J children
    are scored by their joint density with the readings so far, and the K
    best are kept (Duran-Martin et al. 2025). The weights stay unnormalised,
    so their ``logsumexp`` sums p(y_1:t, modes) over the kept histories: the
    log evidence, exact when no history was dropped and a lower bound
    otherwise.

    Algorithm:
        1. For each slot k in mode i and each mode j, take the dynamics of j,
           or its entry rule when i ≠ j.
        2. Predict and update each child in square-root form, and add
           log Π_ij and the innovation's log-density to its weight.
        3. Keep the K largest weights.

    Note:
        A step costs O(K J (D_x³ + D_y³)) and the bank holds O(K D_x²)
        numbers, whatever the length of the record, against J^T histories
        for the exact answer. Keeping the K best at each step is greedy: a
        larger K usually tightens the bound, but need not.

        The gradient is that of the kept histories. It is exact away from a
        change in which ones are kept, and stays finite with a component of
        zero variance or a forbidden transition; second derivatives are not
        supported there. The factors in the state
        are differentiable through L Lᵀ, not entry by entry.

        The log-weights grow with the record, and in float32 their rounding
        error swamps the differences between slots after some thousands of
        steps, which spoils the mode chances. A step does not care about a
        constant added to every weight, so on a long float32 stream move the
        ``logsumexp`` into a total of your own after each step (see the
        examples).

    Args:
        state: Bank after the previous reading, or from `filter_bank_init`.
        modes: The J modes.
        obs_model: Observation operator H, shared by the modes.
        y: Observation y_t.
        mask: ``False`` when the reading is missing. The bank then only
            predicts and moves between modes, and ``y`` is not read, so it
            may be NaN. ``None`` means there is a reading.

    Returns:
        The `FilterBankState` after this reading, with the same K slots.

    Examples:
        One wild reading. The bank blames the reading, not the state:

        >>> import jax
        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> F, L_eta = jnp.ones((2, 1, 1)), 0.1 * jnp.ones((2, 1, 1))
        >>> modes = gaussx_infer.FilterBankModes(
        ...     transition=F,
        ...     chol_process_noise=L_eta,
        ...     chol_obs_noise=jnp.array([[[0.1]], [[10.0]]]),
        ...     entry_transition=F,
        ...     entry_offset=jnp.zeros((2, 1)),
        ...     entry_chol_process_noise=L_eta,
        ...     log_mode_transition=jnp.log(jnp.array([[0.9, 0.1], [0.9, 0.1]])),
        ... )
        >>> state = gaussx_infer.filter_bank_init(
        ...     jnp.zeros(1), jnp.eye(1), jnp.log(jnp.array([0.9, 0.1])), size=4
        ... )
        >>> def step(state, y):
        ...     state = gaussx_infer.filter_bank_step(state, modes, jnp.eye(1), y)
        ...     return state, gaussx_infer.filter_bank_moments(state, num_modes=2)
        >>> ys = jnp.array([[0.0], [0.1], [8.0], [0.0]])
        >>> state, (mean, cov, chance) = jax.lax.scan(step, state, ys)
        >>> chance[:, 1].round(1).tolist() == [0.0, 0.0, 1.0, 0.0]
        True
        >>> bool(jnp.abs(mean[2, 0]) < 0.2)
        True
        >>> log_evidence = jax.nn.logsumexp(state.log_weight)
        >>> log_evidence.shape
        ()

        On a long float32 stream, keep the evidence apart from the weights:

        >>> import equinox as eqx
        >>> def rebased_step(carry, y):
        ...     state, total = carry
        ...     state = gaussx_infer.filter_bank_step(state, modes, jnp.eye(1), y)
        ...     shift = jax.nn.logsumexp(state.log_weight)
        ...     weights = state.log_weight - shift
        ...     state = eqx.tree_at(lambda s: s.log_weight, state, weights)
        ...     return (state, total + shift), None
        >>> start = gaussx_infer.filter_bank_init(
        ...     jnp.zeros(1), jnp.eye(1), jnp.log(jnp.array([0.9, 0.1])), size=4
        ... )
        >>> (_, total), _ = jax.lax.scan(rebased_step, (start, jnp.zeros(())), ys)
        >>> bool(jnp.allclose(total, log_evidence, atol=1e-4))
        True
    """
    size, num_modes = state.log_weight.shape[0], modes.log_mode_transition.shape[0]
    is_reading = jnp.asarray(True if mask is None else mask)
    y = jnp.where(is_reading, y, jnp.zeros_like(y))

    # Child c = k J + j continues slot k in mode j
    parent = repeat(jnp.arange(size), "slot -> (slot mode)", mode=num_modes)
    child_mode = repeat(
        jnp.arange(num_modes, dtype=state.mode.dtype),
        "mode -> (slot mode)",
        slot=size,
    )
    # ℓ_t−1⁽ᵏ⁾ + log Π_ij
    prior_weight = (
        state.log_weight[parent]
        + modes.log_mode_transition[state.mode[parent], child_mode]
    )

    def child(
        mean: Float[Array, " N"],
        chol: Float[Array, "N N"],
        previous: Int[Array, ""],
        current: Int[Array, ""],
        prior_weight: Float[Array, ""],
    ) -> tuple[Float[Array, " N"], Float[Array, "N N"], Float[Array, ""]]:
        # Continue one slot in mode j, by j's entry rule when i ≠ j
        stays = previous == current
        offset = modes.entry_offset[current]
        return _advance(
            mean,
            chol,
            jnp.where(
                stays, modes.transition[current], modes.entry_transition[current]
            ),
            jnp.where(stays, jnp.zeros_like(offset), offset),
            jnp.where(
                stays,
                modes.chol_process_noise[current],
                modes.entry_chol_process_noise[current],
            ),
            modes.chol_obs_noise[current],
            obs_model,
            y,
            # An impossible child is dropped whatever the reading says
            is_reading & (prior_weight > -jnp.inf),
        )

    child_mean, child_chol, log_likelihood = jax.vmap(child)(
        state.mean[parent],
        state.chol[parent],
        state.mode[parent],
        child_mode,
        prior_weight,
    )
    # ℓ_t⁽ᵏʲ⁾ = ℓ_t−1⁽ᵏ⁾ + log Π_ij + log 𝒩(r; 0, Σ_y)
    log_weight, kept = _keep_best(prior_weight + log_likelihood, size)
    return FilterBankState(
        mean=child_mean[kept],
        chol=child_chol[kept],
        log_weight=log_weight,
        mode=child_mode[kept],
    )


def filter_bank_moments(
    state: FilterBankState, *, num_modes: int
) -> tuple[Float[Array, " N"], Float[Array, "N N"], Float[Array, " J"]]:
    """Mean and covariance of the bank's mixture, and the chance of each mode.

        w⁽ᵏ⁾ = softmax(ℓ)ₖ
        μ_x = ∑ₖ w⁽ᵏ⁾ μ⁽ᵏ⁾
        Σ_x = ∑ₖ w⁽ᵏ⁾ (L⁽ᵏ⁾ L⁽ᵏ⁾ᵀ + (μ⁽ᵏ⁾ − μ_x)(μ⁽ᵏ⁾ − μ_x)ᵀ)
        p(j_t = j ∣ y_1:t) = ∑ w⁽ᵏ⁾ over the slots k in mode j

    These are the filtered moments and mode probabilities given y_1:t, over
    the histories the bank kept.

    Args:
        state: Bank of filters.
        num_modes: Number of modes J.

    Returns:
        Tuple ``(mean, covariance, mode_probability)``.

    Examples:
        Two equal slots, two apart, widen the mixture:

        >>> import jax.numpy as jnp
        >>> import gaussx_infer
        >>> state = gaussx_infer.FilterBankState(
        ...     mean=jnp.array([[-1.0], [1.0]]),
        ...     chol=jnp.ones((2, 1, 1)),
        ...     log_weight=jnp.zeros(2),
        ...     mode=jnp.array([0, 2]),
        ... )
        >>> mean, cov, chance = gaussx_infer.filter_bank_moments(state, num_modes=3)
        >>> round(float(mean[0]), 4), round(float(cov[0, 0]), 4)
        (0.0, 2.0)
        >>> chance.round(4).tolist()
        [0.5, 0.0, 0.5]
    """
    # w⁽ᵏ⁾ = softmax(ℓ)ₖ
    weight = jax.nn.softmax(state.log_weight)
    # μ_x = ∑ₖ w⁽ᵏ⁾ μ⁽ᵏ⁾
    mean = weight @ state.mean
    # [L⁽ᵏ⁾, μ⁽ᵏ⁾ − μ_x], whose Gram matrix is slot k's share of Σ_x
    spread = rearrange(state.mean - mean, "slot row -> slot row 1")
    stack = jnp.concatenate([state.chol, spread], axis=-1)
    # Σ_x = ∑ₖ w⁽ᵏ⁾ (L⁽ᵏ⁾ L⁽ᵏ⁾ᵀ + (μ⁽ᵏ⁾ − μ_x)(μ⁽ᵏ⁾ − μ_x)ᵀ)
    weighted = einsum(weight, stack, "slot, slot row col -> slot row col")
    covariance = einsum(weighted, stack, "slot row col, slot other col -> row other")
    mode_probability = jax.ops.segment_sum(weight, state.mode, num_segments=num_modes)
    return mean, covariance, mode_probability

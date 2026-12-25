"""Tests for the bank of Kalman filters (gaussx#998)."""

import itertools

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

import gaussx_infer
from gaussx_infer._einx import einsum, rearrange


NUM_MODES = 3
NUM_STEPS = 5


def _modes(**changes):
    # 0: quiet, 1: bad reading that also shifts the level, 2: noisier regime.
    # 1 → 2 is forbidden, and 1 enters by a reset of the level alone.
    transition = jnp.array(
        [[[1.0, 0.1], [0.0, 0.9]], [[0.95, 0.1], [0.0, 0.9]], [[1.0, 0.0], [0.2, 0.8]]]
    )
    noise = einsum(
        jnp.array([0.1, 0.1, 0.5]), jnp.eye(2), "mode, row col -> mode row col"
    )
    parts = {
        "transition": transition,
        "chol_process_noise": noise,
        "chol_obs_noise": jnp.array([[[0.3]], [[2.0]], [[0.3]]]),
        "entry_transition": transition.at[1, 0].set(0.0),
        "entry_offset": jnp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.5]]),
        "entry_chol_process_noise": noise.at[1, 0, 0].set(2.0).at[2].add(jnp.eye(2)),
        "log_mode_transition": jnp.log(
            jnp.array([[0.9, 0.05, 0.05], [0.6, 0.4, 0.0], [0.2, 0.1, 0.7]])
        ),
    }
    return gaussx_infer.FilterBankModes(**(parts | changes))


def _problem():
    return {
        "mean": jnp.array([0.2, -0.1]),
        "chol": jnp.array([[1.0, 0.0], [0.3, 0.8]]),
        "log_mode_prior": jnp.log(jnp.array([0.8, 0.1, 0.1])),
        "obs_model": jnp.array([[1.0, 0.5]]),
        "ys": jnp.cumsum(jr.normal(jr.key(3), (NUM_STEPS, 1)), axis=0),
    }


def _run(modes, mean, chol, log_mode_prior, obs_model, ys, *, size, mask=None):
    # The bank over a whole record: the final state, and it after every step
    if mask is None:
        mask = jnp.ones(ys.shape[0], dtype=bool)

    def step(state, inputs):
        y, is_reading = inputs
        state = gaussx_infer.filter_bank_step(
            state, modes, obs_model, y, mask=is_reading
        )
        return state, state

    init = gaussx_infer.filter_bank_init(mean, chol, log_mode_prior, size=size)
    return jax.lax.scan(step, init, (ys, mask))


def _log_evidence(modes, *, size, **problem):
    final, _ = _run(modes, size=size, **problem)
    return jax.nn.logsumexp(final.log_weight)


def _sum_over_paths(modes, mean, chol, log_mode_prior, obs_model, ys):
    # Oracle: for each mode path, build the dense joint Gaussian of the last
    # state and every reading, and condition it; no filter is involved.
    m = jax.tree.map(np.asarray, modes)
    H, y = np.asarray(obs_model), np.asarray(ys)[:, 0]
    mean, cov0 = np.asarray(mean), np.asarray(chol @ chol.T)
    n, steps = mean.shape[0], y.shape[0]
    weights, means, covs, last = [], [], [], []
    for path in itertools.product(range(NUM_MODES), repeat=steps + 1):
        log_prior = float(log_mode_prior[path[0]])
        # x_t = A_t [x_0; η_1; …; η_T] + c_t
        blocks = [cov0]
        A = np.hstack([np.eye(n), np.zeros((n, n * steps))])
        c, rows, offsets, noise = mean, [], [], []
        for t, (i, j) in enumerate(itertools.pairwise(path), start=1):
            log_prior += m.log_mode_transition[i, j]
            if i == j:
                F, b, L = m.transition[j], np.zeros(n), m.chol_process_noise[j]
            else:
                F, b = m.entry_transition[j], m.entry_offset[j]
                L = m.entry_chol_process_noise[j]
            A, c = F @ A, F @ c + b
            A[:, n * t : n * (t + 1)] = np.eye(n)
            blocks.append(L @ L.T)
            rows.append(H @ A)
            offsets.append(H @ c)
            noise.append(m.chol_obs_noise[j, 0, 0] ** 2)
        if np.isneginf(log_prior):
            continue
        prior = np.zeros((n * (steps + 1),) * 2)
        for t, block in enumerate(blocks):
            prior[n * t : n * (t + 1), n * t : n * (t + 1)] = block
        G, residual = np.vstack(rows), y - np.concatenate(offsets)
        cov_y = G @ prior @ G.T + np.diag(noise)
        cross = A @ prior @ G.T
        quad = residual @ np.linalg.solve(cov_y, residual)
        logdet = np.linalg.slogdet(2 * np.pi * cov_y)[1]
        weights.append(log_prior - 0.5 * (quad + logdet))
        means.append(c + cross @ np.linalg.solve(cov_y, residual))
        covs.append(A @ prior @ A.T - cross @ np.linalg.solve(cov_y, cross.T))
        last.append(path[-1])
    weights, means, covs = np.array(weights), np.array(means), np.array(covs)
    evidence = np.logaddexp.reduce(weights)
    w = np.exp(weights - evidence)
    mix = w @ means
    spread = means - mix
    cov = np.einsum("k,kij->ij", w, covs) + np.einsum("k,ki,kj->ij", w, spread, spread)
    chance = np.bincount(last, weights=w, minlength=NUM_MODES)
    return evidence, mix, cov, chance


class TestAgainstEveryPath:
    @pytest.mark.x64_only(reason="matches the sum over every path to 1e-9")
    def test_all_paths_kept(self):
        modes, problem = _modes(), _problem()
        # 3⁵⁺¹ slots hold every mode path, so nothing is dropped
        final, _ = _run(modes, size=NUM_MODES ** (NUM_STEPS + 1), **problem)
        moments = gaussx_infer.filter_bank_moments(final, num_modes=NUM_MODES)
        evidence, *expected = _sum_over_paths(modes, **problem)
        assert jnp.allclose(jax.nn.logsumexp(final.log_weight), evidence, atol=1e-9)
        for value, reference in zip(moments, expected, strict=True):
            assert jnp.allclose(value, reference, atol=1e-9)

    @pytest.mark.x64_only(reason="compares a bound with the exact value it bounds")
    @pytest.mark.parametrize("size", [1, 2, 4, 16, 64])
    def test_pruned_evidence_is_a_lower_bound(self, size):
        modes, problem = _modes(), _problem()
        evidence = _sum_over_paths(modes, **problem)[0]
        assert _log_evidence(modes, size=size, **problem) < evidence

    def test_one_mode_is_the_kalman_filter(self):
        modes, problem = jax.tree.map(lambda x: x[:1], _modes()), _problem()
        modes = eqx.tree_at(lambda m: m.log_mode_transition, modes, jnp.zeros((1, 1)))
        problem["log_mode_prior"] = jnp.zeros(1)
        # The spare slots stay unused, so three slots change nothing
        for size in (1, 3):
            final, steps = _run(modes, size=size, **problem)
            L_eta, L_eps = modes.chol_process_noise[0], modes.chol_obs_noise[0]
            reference = gaussx_infer.kalman_filter(
                modes.transition[0],
                problem["obs_model"],
                L_eta @ L_eta.T,
                L_eps @ L_eps.T,
                problem["ys"],
                problem["mean"],
                problem["chol"] @ problem["chol"].T,
            )
            covs = einsum(
                steps.chol[:, 0],
                steps.chol[:, 0],
                "t row col, t other col -> t row other",
            )
            assert jnp.allclose(steps.mean[:, 0], reference.filtered_means, atol=1e-5)
            assert jnp.allclose(covs, reference.filtered_covs, atol=1e-5)
            assert jnp.allclose(
                final.log_weight[0], reference.log_likelihood, atol=1e-4
            )
            assert jnp.all(jnp.isneginf(final.log_weight[1:]))


class TestInit:
    def test_best_modes_first(self):
        prior = jnp.log(jnp.array([0.1, 0.7, 0.2]))
        state = gaussx_infer.filter_bank_init(jnp.ones(2), jnp.eye(2), prior, size=2)
        assert state.mode.tolist() == [1, 2]
        assert jnp.allclose(state.log_weight, prior[jnp.array([1, 2])])
        assert state.mean.shape == (2, 2) and state.chol.shape == (2, 2, 2)

    def test_rejects_an_empty_bank(self):
        with pytest.raises(ValueError, match="size must be at least 1"):
            gaussx_infer.filter_bank_init(jnp.ones(2), jnp.eye(2), jnp.zeros(1), size=0)


class TestMask:
    def test_missing_reading_only_predicts(self):
        modes, problem = _modes(), _problem()
        state, _ = _run(modes, size=4, **problem)
        # A NaN reading is never read
        after = gaussx_infer.filter_bank_step(
            state,
            modes,
            problem["obs_model"],
            jnp.array([jnp.nan]),
            mask=jnp.asarray(False),
        )
        prior = (
            rearrange(state.log_weight, "slot -> slot 1")
            + modes.log_mode_transition[state.mode]
        )
        expected = jnp.sort(
            rearrange(prior, "slot mode -> (slot mode)"), descending=True
        )[:4]
        assert jnp.allclose(after.log_weight, expected, rtol=1e-5)
        assert jnp.all(jnp.isfinite(after.mean)) and jnp.all(jnp.isfinite(after.chol))

    @pytest.mark.x64_only(reason="matches the sum over every path to 1e-9")
    def test_missing_reading_keeps_the_evidence(self):
        # With every path kept, a step without a reading adds Σ_j Π_ij = 1
        modes, problem = _modes(), _problem()
        problem["ys"] = problem["ys"][:3]
        before = _log_evidence(modes, size=NUM_MODES**4, **problem)
        ys = jnp.concatenate([problem.pop("ys"), jnp.full((1, 1), jnp.nan)])
        mask = jnp.array([True, True, True, False])
        after = _log_evidence(modes, size=NUM_MODES**5, ys=ys, mask=mask, **problem)
        assert jnp.allclose(after, before, atol=1e-9)


def _event_modes():
    # State: level, and an oscillation (cosine and sine parts).
    # 0: quiet, 1: bad reading, 2: after a bad reading, 3: after a level step.
    angle = 2 * jnp.pi / 24
    rotation = jnp.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, jnp.cos(angle), jnp.sin(angle)],
            [0.0, -jnp.sin(angle), jnp.cos(angle)],
        ]
    )
    transition = jnp.broadcast_to(rotation, (4, 3, 3))
    noise = jnp.broadcast_to(0.005 * jnp.eye(3), (4, 3, 3))
    chance = jnp.array(
        [
            [0.98, 0.01, 0.0, 0.01],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    return gaussx_infer.FilterBankModes(
        transition=transition,
        chol_process_noise=noise,
        chol_obs_noise=jnp.array([[[0.05]], [[5.0]], [[0.05]], [[0.05]]]),
        entry_transition=transition,
        entry_offset=jnp.zeros((4, 3)),
        # A step moves the level, and leaves the oscillation alone
        entry_chol_process_noise=noise.at[3, 0, 0].set(1.0),
        log_mode_transition=jnp.log(chance),
    )


def _event_run(event):
    times = jnp.arange(1, 61)
    wave = jnp.cos(2 * jnp.pi * times / 24)
    ys = wave + 0.05 * jr.normal(jr.key(0), times.shape)
    added = {
        "none": jnp.zeros_like(wave),
        "bad reading": jnp.where(times == 40, 1.5, 0.0),
        "step": jnp.where(times >= 40, 1.5, 0.0),
    }[event]
    final, steps = _run(
        _event_modes(),
        jnp.zeros(3),
        jnp.eye(3),
        jnp.log(jnp.array([1.0, 0.0, 0.0, 0.0])),
        jnp.array([[1.0, 1.0, 0.0]]),
        rearrange(ys + added, "time -> time 1"),
        size=16,
    )
    return gaussx_infer.filter_bank_moments(final, num_modes=4), steps


class TestNamesTheEvent:
    @pytest.mark.parametrize(
        ("event", "mode", "level"),
        [("none", 0, 0.0), ("bad reading", 2, 0.0), ("step", 3, 1.5)],
    )
    def test_event(self, event, mode, level):
        (mean, _, chance), _ = _event_run(event)
        assert chance[mode] > 0.9
        # The level moves only for the step; the oscillation (phase 60/24 = ½
        # turn, so −1 and 0) survives all three. The filtered standard
        # deviation is about 0.02 each, so 0.1 is five of them.
        assert jnp.allclose(mean, jnp.array([level, -1.0, 0.0]), atol=0.1)


class TestGradients:
    @staticmethod
    def _padded():
        # Pad the state with a block that only mode 2 gives any variance
        problem = _problem()
        pad = lambda x: jnp.pad(x, ((0, 0), (0, 1), (0, 1)))
        base = _modes()
        entry = pad(base.entry_chol_process_noise).at[2, 2, 2].set(0.7)
        modes = gaussx_infer.FilterBankModes(
            transition=pad(base.transition).at[:, 2, 2].set(0.8),
            chol_process_noise=pad(base.chol_process_noise),
            chol_obs_noise=base.chol_obs_noise,
            entry_transition=pad(base.entry_transition).at[0, 2, 2].set(0.8),
            entry_offset=jnp.pad(base.entry_offset, ((0, 0), (0, 1))),
            entry_chol_process_noise=entry,
            log_mode_transition=base.log_mode_transition,
        )
        problem["mean"] = jnp.pad(problem["mean"], (0, 1))
        problem["chol"] = jnp.pad(problem["chol"], ((0, 1), (0, 1)))
        problem["obs_model"] = jnp.array([[1.0, 0.5, 1.0]])
        return modes, problem

    @pytest.mark.parametrize("size", [4, 12])
    def test_finite_with_zero_variance_and_forbidden_transitions(self, size):
        modes, problem = self._padded()

        def loss(modes, problem):
            final, _ = _run(modes, size=size, **problem)
            mean, cov, chance = gaussx_infer.filter_bank_moments(
                final, num_modes=NUM_MODES
            )
            evidence = jax.nn.logsumexp(final.log_weight)
            return evidence + mean.sum() + cov.sum() + chance[0]

        grads = jax.grad(loss, argnums=(0, 1))(modes, problem)
        for leaf in jax.tree.leaves(grads):
            assert jnp.all(jnp.isfinite(leaf))

    @pytest.mark.x64_only(reason="central differences need float64")
    @pytest.mark.parametrize(
        "name",
        [
            "transition",
            "chol_process_noise",
            "chol_obs_noise",
            "entry_transition",
            "entry_offset",
            "entry_chol_process_noise",
            "log_mode_transition",
        ],
    )
    def test_matches_central_differences(self, name):
        modes, problem = self._padded()

        def along(step):
            # Scale one parameter: zeros and -inf stay where they are
            value = getattr(modes, name)
            scaled = value + step * jnp.where(jnp.isfinite(value), value, 0.0)
            changed = eqx.tree_at(lambda m: getattr(m, name), modes, scaled)
            return _log_evidence(changed, size=6, **problem)

        # O(h²) truncation at h = 1e-5, rounding ε/h ~ 1e-11
        h = 1e-5
        numeric = (along(h) - along(-h)) / (2 * h)
        assert jnp.allclose(jax.grad(along)(0.0), numeric, rtol=1e-6, atol=1e-8)


class TestTransforms:
    def test_vmap_over_records_under_jit(self):
        modes, problem = _modes(), _problem()
        ys = problem.pop("ys")
        records = jnp.stack([ys, ys + 1.0, -ys])
        evidence = lambda ys: _log_evidence(modes, size=5, ys=ys, **problem)
        batched = jax.jit(jax.vmap(evidence))(records)
        expected = jnp.stack([evidence(record) for record in records])
        assert jnp.allclose(batched, expected, rtol=1e-5)

    def test_preserves_float32(self):
        modes, problem = jax.tree.map(
            lambda x: x.astype(jnp.float32), (_modes(), _problem())
        )
        final, _ = _run(modes, size=4, **problem)
        moments = gaussx_infer.filter_bank_moments(final, num_modes=NUM_MODES)
        for leaf in (final.mean, final.chol, final.log_weight, *moments):
            assert leaf.dtype == jnp.float32

    @pytest.mark.x64_only(reason="compares a float32 stream with a float64 one")
    def test_long_float32_stream_with_rebased_weights(self):
        # Two modes that share dynamics, and readings of both noise levels
        def chances(dtype):
            cast = lambda x: jnp.asarray(x, dtype=dtype)
            F, L_eta = (
                cast(0.95 * jnp.ones((2, 1, 1))),
                cast(0.01 * jnp.ones((2, 1, 1))),
            )
            modes = gaussx_infer.FilterBankModes(
                transition=F,
                chol_process_noise=L_eta,
                chol_obs_noise=cast([[[0.01]], [[0.03]]]),
                entry_transition=F,
                entry_offset=cast(jnp.zeros((2, 1))),
                entry_chol_process_noise=L_eta,
                log_mode_transition=jnp.log(cast([[0.9, 0.1], [0.5, 0.5]])),
            )
            H = cast(jnp.eye(1))

            def step(state, y):
                state = gaussx_infer.filter_bank_step(state, modes, H, y)
                weights = state.log_weight - jax.nn.logsumexp(state.log_weight)
                state = eqx.tree_at(lambda s: s.log_weight, state, weights)
                return state, gaussx_infer.filter_bank_moments(state, num_modes=2)[2]

            prior = jnp.log(cast([0.9, 0.1]))
            init = gaussx_infer.filter_bank_init(cast([0.0]), H, prior, size=8)
            return jax.lax.scan(step, init, cast(ys))[1]

        ys = 0.015 * jr.normal(jr.key(0), (10_000, 1))
        # Without the shift the error reaches 0.3 by this length
        assert jnp.allclose(chances(jnp.float32), chances(jnp.float64), atol=1e-4)

    def test_discarded_update_never_raises(self):
        # Exact readings of a known state: a singular innovation, but only in
        # the forbidden mode 1, or where there is no reading
        def modes(noise):
            zeros = jnp.zeros((2, 1, 1))
            return gaussx_infer.FilterBankModes(
                transition=zeros + 1.0,
                chol_process_noise=zeros,
                chol_obs_noise=rearrange(jnp.array(noise), "mode -> mode 1 1"),
                entry_transition=zeros + 1.0,
                entry_offset=zeros[:, 0],
                entry_chol_process_noise=zeros,
                log_mode_transition=jnp.log(jnp.eye(2)),
            )

        state = gaussx_infer.filter_bank_init(
            jnp.ones(1), jnp.zeros((1, 1)), jnp.array([0.0, -jnp.inf]), size=2
        )
        H, y = jnp.eye(1), jnp.ones(1)
        used = gaussx_infer.filter_bank_step(state, modes([1.0, 0.0]), H, y)
        assert jnp.allclose(used.log_weight[0], -0.5 * jnp.log(2 * jnp.pi))
        missing = gaussx_infer.filter_bank_step(
            state, modes([0.0, 0.0]), H, y, mask=jnp.asarray(False)
        )
        assert missing.log_weight[0] == 0.0

    def test_unused_slots_stay_finite(self):
        # Mode 1 is never reached and its dynamics explode
        modes = _modes()
        grow = 1e3 * jnp.eye(2)
        modes = eqx.tree_at(
            lambda m: (m.transition, m.entry_transition, m.log_mode_transition),
            modes,
            (
                modes.transition.at[1].set(grow),
                modes.entry_transition.at[1].set(grow),
                jnp.log(jnp.eye(NUM_MODES)),
            ),
        )
        problem = _problem()
        problem["log_mode_prior"] = jnp.log(jnp.array([1.0, 0.0, 0.0]))
        problem["ys"] = jnp.zeros((200, 1))
        final, _ = _run(modes, size=6, **problem)
        moments = gaussx_infer.filter_bank_moments(final, num_modes=NUM_MODES)
        for leaf in (final.mean, final.chol, *moments):
            assert jnp.all(jnp.isfinite(leaf))
        assert moments[2].tolist() == [1.0, 0.0, 0.0]

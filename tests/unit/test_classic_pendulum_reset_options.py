"""Gymnasium Pendulum's reset options ``x_init`` and ``y_init`` on every CPU backend."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("pygame")
torch = pytest.importorskip("torch")

import stable_envs as se  # noqa: E402
from stable_envs import get_field  # noqa: E402
from stable_envs.envs.classic_control.simulation.local import _PHYSICS_SPACES  # noqa: E402

NUM_ENVS = 4
#: ``(reset options, seed)``; the first case gives Gymnasium's defaults explicitly.
CASES = [
    ({"x_init": np.pi, "y_init": 1.0}, 0),
    ({"x_init": 1.0, "y_init": 0.5}, 3),
    ({"x_init": 0.2, "y_init": 3.0}, 11),
    ({"x_init": 2}, 29),
    ({"y_init": 0.0}, 7),
    ({"x_init": 0.0, "y_init": 8.0}, 2**20),
]


def _references(state, seed, options):
    """Gymnasium Pendulums reset with ``options``, holding the physical constants of ``state``.

    Constants without a constructor option are the ``float32`` values of their leaves.
    """
    references = [gym.make("Pendulum-v1") for _ in range(NUM_ENVS)]
    for i, reference in enumerate(references):
        for name in _PHYSICS_SPACES["pendulum"]:
            setattr(reference.unwrapped, name, get_field(state, f"physics/{name}")[i, 0].item())
    observation = np.stack([r.reset(seed=seed + i, options=options)[0] for i, r in enumerate(references)])
    return references, observation


def _sim_state(state):
    return np.concatenate([get_field(state, name).numpy() for name in ("theta", "theta_dot")], 1)


@pytest.mark.parametrize("backend", ["gym", "numpy", "torch"])
@pytest.mark.parametrize("options,seed", CASES)
def test_reset_options_match_gymnasium_over_an_episode(options, seed, backend):
    """The initial state and every step of one 200-step episode equal Gymnasium reset with the same options.

    The exact backends roll out freely. Torch agrees to rounding, so each Torch step starts from the State of a
    NumPy twin, which rolls out freely.
    """
    env = se.make("Pendulum", num_envs=NUM_ENVS, device="cpu", simulation_backend=backend)
    twin = (
        se.make("Pendulum", num_envs=NUM_ENVS, device="cpu", simulation_backend="numpy")
        if backend == "torch"
        else None
    )
    references = []
    try:
        state = env.reset(seed=seed, options=options)
        if twin is not None:
            twin.reset(seed=seed, options=options)
        references, observation = _references(state, seed, options)
        initial = np.stack([r.unwrapped.state for r in references])
        np.testing.assert_array_equal(_sim_state(state), initial)
        x, y = options.get("x_init", np.pi), options.get("y_init", 1.0)
        assert (np.abs(initial[:, 0]) <= x).all() and (np.abs(initial[:, 1]) <= y).all()
        rng = np.random.default_rng(seed)
        atol = 1e-9 if backend == "torch" else 0.0
        loose = 1e-6 if atol else 0.0
        for t in range(env.max_episode_steps):
            actions = rng.uniform(-2.5, 2.5, (NUM_ENVS, 1)).astype(np.float32)
            if twin is not None:
                env.set_state(twin.get_state())
                twin.step(torch.as_tensor(actions), frames=None)
            out = env.step(torch.as_tensor(actions), frames=None)
            results = [r.step(a) for r, a in zip(references, actions)]
            observation = np.stack([r[0] for r in results])
            reward = np.asarray([r[1] for r in results], np.float64)
            np.testing.assert_allclose(out["reward"].reshape(-1).numpy(), reward, rtol=0, atol=atol, err_msg=f"t={t}")
            np.testing.assert_array_equal(out["terminated"].reshape(-1).numpy(), [r[2] for r in results])
            np.testing.assert_array_equal(out["truncated"].reshape(-1).numpy(), [r[3] for r in results])
            np.testing.assert_allclose(
                out["observation"].reshape(NUM_ENVS, -1).numpy(), observation, rtol=loose, atol=loose
            )
            held = np.stack([np.asarray(r.unwrapped.state, np.float64) for r in references])
            np.testing.assert_allclose(_sim_state(out["state"]), held, rtol=0, atol=atol, err_msg=f"t={t}")
        assert t == 199 and out["truncated"].all()
    finally:
        env.close()
        if twin is not None:
            twin.close()
        for r in references:
            r.close()


@pytest.mark.parametrize("backend", ["gym", "numpy", "torch"])
def test_reset_options_with_row_seeds_give_the_rows_of_a_fresh_reset(backend):
    """A per-row seeded reset of some rows with the options gives the initial states of a fresh reset of all rows."""
    options = {"x_init": 0.3, "y_init": 2.0}
    with se.make("Pendulum", num_envs=NUM_ENVS, device="cpu", simulation_backend=backend) as env:
        env.reset(seed=1)
        before = _sim_state(env.get_state())
        rows = np.array([False, True, False, True])
        state = env.reset(seed=np.array([0, 40, 0, 41]), rows=rows, options=options)
        got = _sim_state(state)
        np.testing.assert_array_equal(got[~rows], before[~rows])
        for i, seed in ((1, 40), (3, 41)):
            reference = gym.make("Pendulum-v1")
            reference.reset(seed=seed, options=options)
            np.testing.assert_array_equal(got[i], reference.unwrapped.state)
            reference.close()


def test_reset_options_apply_to_one_reset():
    """A reset without options draws from Gymnasium's default bounds again."""
    with se.make("Pendulum", num_envs=NUM_ENVS, device="cpu") as env:
        narrow = _sim_state(env.reset(seed=5, options={"x_init": 0.0, "y_init": 0.0}))
        np.testing.assert_array_equal(narrow, 0.0)
        default = _sim_state(env.reset(seed=5))
        reference = gym.make("Pendulum-v1")
        reference.reset(seed=5)
        np.testing.assert_array_equal(default[0], reference.unwrapped.state)
        reference.close()


def test_other_reset_bounds_options_raise():
    with se.make("Pendulum", num_envs=1, device="cpu") as env:
        with pytest.raises(ValueError, match="does not accept"):
            env.reset(seed=0, options={"low": -0.1, "high": 0.1})

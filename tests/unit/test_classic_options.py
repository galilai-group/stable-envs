"""Gymnasium's classic-control constructor options and time limits, and colour leaves at reset."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("pygame")
torch = pytest.importorskip("torch")

import stable_envs as se  # noqa: E402
from stable_envs import get_field  # noqa: E402
from stable_envs.envs.classic_control.simulation.local import (  # noqa: E402
    _ENV_IDS,
    _PHYSICS_ATTRIBUTES,
    _PHYSICS_SPACES,
    _STATE_NAMES,
)
from stable_envs.envs.classic_control.simulation.numba_step import STEPS  # noqa: E402

NUM_ENVS = 4
CLASSES = {
    "cartpole": "CartPole",
    "pendulum": "Pendulum",
    "acrobot": "Acrobot",
    "mountain_car": "MountainCar",
    "mountain_car_continuous": "MountainCarContinuous",
}
#: ``(domain, Gymnasium constructor options, max_episode_steps)``; each case differs from the registered id.
CASES = [
    ("cartpole", {"sutton_barto_reward": True}, 200),
    ("cartpole", {"sutton_barto_reward": False}, 200),
    ("mountain_car", {"goal_velocity": 0.035}, 250),
    ("mountain_car_continuous", {"goal_velocity": 0.03}, None),
    ("mountain_car_continuous", {"goal_velocity": 0.0123456789}, 400),
    ("pendulum", {"g": 9.81}, None),
    ("pendulum", {"g": 16.5}, 300),
    ("acrobot", {}, 300),
]
BACKENDS = ["gym", "numpy", "numba", "torch"]


def _policy(domain, observation, rng):
    """Actions from Gymnasium's observations; MountainCar actions pump energy so that cars reach the goal."""
    if domain == "cartpole":
        return np.asarray(rng.integers(0, 2, (NUM_ENVS, 1)), np.int64)
    if domain == "acrobot":
        return np.asarray(rng.integers(0, 3, (NUM_ENVS, 1)), np.int64)
    if domain == "mountain_car":
        push = np.where(observation[:, 1] >= 0, 2, 0)
        return np.where(rng.random(NUM_ENVS) < 0.15, 1, push).astype(np.int64)[:, None]
    if domain == "mountain_car_continuous":
        size = rng.choice([0.4, 1.0, 1.3], NUM_ENVS)
        return (np.where(observation[:, 1] >= 0, 1.0, -1.0) * size).astype(np.float32)[:, None]
    return rng.uniform(-2.5, 2.5, (NUM_ENVS, 1)).astype(np.float32)


def _references(domain, options, max_steps, state, seed):
    """Gymnasium environments made with the options, holding the physical constants of ``state``.

    The references take the values of the State, except the options, which the State must hold exactly.
    """
    envs = [gym.make(_ENV_IDS[domain], max_episode_steps=max_steps, **options) for _ in range(NUM_ENVS)]
    observations = []
    for i, env in enumerate(envs):
        base = env.unwrapped
        for name in _PHYSICS_SPACES[domain]:
            value = get_field(state, f"physics/{name}")[i, 0].item()
            if name in options:
                assert value == options[name] == getattr(base, name)
            setattr(base, _PHYSICS_ATTRIBUTES.get(domain, {}).get(name, name), value)
        if domain == "cartpole":
            base.total_mass = base.masspole + base.masscart
            base.polemass_length = base.masspole * base.length
        observations.append(env.reset(seed=seed + i)[0])
    return envs, np.stack(observations)


def _sim_state(domain, state):
    return np.concatenate([get_field(state, name).numpy() for name in _STATE_NAMES[domain]], 1)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("domain,options,max_steps", CASES)
def test_options_match_gymnasium_over_an_episode(domain, options, max_steps, backend):
    """Every step of one full episode, with each option, equals Gymnasium made with the same option.

    The exact backends roll out freely. Torch agrees to rounding, so each Torch step starts from the State of a
    NumPy twin, which rolls out freely.
    """
    if backend == "numba" and domain not in STEPS:
        pytest.skip(f"no compiled {domain} step")
    kwargs = {**options, "max_episode_steps": max_steps}
    name, seed = CLASSES[domain], 21
    env = se.make(name, num_envs=NUM_ENVS, device="cpu", simulation_backend=backend, **kwargs)
    twin = (
        se.make(name, num_envs=NUM_ENVS, device="cpu", simulation_backend="numpy", **kwargs)
        if backend == "torch"
        else None
    )
    try:
        assert env.max_episode_steps == (max_steps or gym.spec(_ENV_IDS[domain]).max_episode_steps)
        assert all(env.gymnasium_options[key] == value for key, value in options.items())
        state = env.reset(seed=seed)
        if twin is not None:
            twin.reset(seed=seed)
        references, observation = _references(domain, options, max_steps, state, seed)
        np.testing.assert_array_equal(_sim_state(domain, state), np.stack([r.unwrapped.state for r in references]))
        rng = np.random.default_rng(5)
        atol = 1e-9 if backend == "torch" else 0.0
        ends = 0
        for t in range(env.max_episode_steps):
            actions = _policy(domain, observation, rng)
            if twin is not None:
                env.set_state(twin.get_state())
                twin.step(torch.as_tensor(actions), frames=None)
            out = env.step(torch.as_tensor(actions), frames=None)
            results = [
                r.step(a if domain in ("pendulum", "mountain_car_continuous") else a.item())
                for r, a in zip(references, actions)
            ]
            observation = np.stack([r[0] for r in results])
            reward = np.asarray([r[1] for r in results], np.float64)
            terminated = np.asarray([r[2] for r in results])
            truncated = np.asarray([r[3] for r in results])
            np.testing.assert_allclose(out["reward"].reshape(-1).numpy(), reward, rtol=0, atol=atol, err_msg=f"t={t}")
            np.testing.assert_array_equal(out["terminated"].reshape(-1).numpy(), terminated, err_msg=f"t={t}")
            np.testing.assert_array_equal(out["truncated"].reshape(-1).numpy(), truncated, err_msg=f"t={t}")
            loose = 1e-6 if atol else 0.0
            np.testing.assert_allclose(
                out["observation"].reshape(NUM_ENVS, -1).numpy(), observation, rtol=loose, atol=loose
            )
            held = np.stack([np.asarray(r.unwrapped.state, np.float64) for r in references])
            np.testing.assert_allclose(_sim_state(domain, out["state"]), held, rtol=0, atol=atol, err_msg=f"t={t}")
            ends += int(terminated.sum())
            if t < env.max_episode_steps - 1:
                assert not truncated.any()
        assert truncated.all()
        if domain in ("cartpole", "mountain_car", "mountain_car_continuous"):
            assert ends, "no episode reached its end, so the option was not exercised"
    finally:
        env.close()
        if twin is not None:
            twin.close()


def test_mountain_car_goal_velocity_decides_termination():
    """A car at the goal ends the episode only at the goal velocity or faster."""
    for name in ("MountainCar", "MountainCarContinuous"):
        for backend in ("gym", "numpy", "torch"):
            with se.make(name, num_envs=2, device="cpu", simulation_backend=backend, goal_velocity=0.02) as env:
                state = env.reset(seed=0)
                get_field(state, "position").fill_(0.55)
                get_field(state, "velocity").copy_(torch.tensor([[0.005], [0.03]], dtype=torch.float64))
                env.set_state(state)
                action = torch.ones((2, 1), dtype=env.action_spec.dtype)
                out = env.step(action, frames=None)
                assert out["terminated"].reshape(-1).tolist() == [False, True], (name, backend)


def test_cartpole_sutton_barto_reward_rule():
    with se.make("CartPole", num_envs=1, device="cpu", sutton_barto_reward=True, simulation_backend="numpy") as env:
        state = env.reset(seed=0)
        assert env.step(torch.zeros((1, 1), dtype=torch.int64), frames=None)["reward"].item() == 0.0
        get_field(state, "theta").fill_(0.5)
        env.set_state(state)
        rewards = [env.step(torch.zeros((1, 1), dtype=torch.int64), frames=None)["reward"].item() for _ in range(3)]
        assert rewards == [-1.0, -1.0, -1.0]


@pytest.mark.parametrize("value", [0, -3, True, 2.5])
def test_max_episode_steps_must_be_a_positive_integer(value):
    with pytest.raises(ValueError, match="max_episode_steps"):
        se.make("Acrobot", num_envs=1, device="cpu", max_episode_steps=value)


def test_unknown_gymnasium_option_raises():
    with pytest.raises(TypeError):
        se.make("Acrobot", num_envs=1, device="cpu", goal_velocity=0.1)


def test_pendulum_g_is_the_gravity_leaf():
    """``g`` is the default of ``physics.g``, also outside the leaf's bounds, and reset restores it."""
    with se.make("Pendulum", num_envs=2, device="cpu", g=9.81) as env:
        assert env.variation_values()["physics"]["g"] == pytest.approx([9.81])
        assert get_field(env.get_state(), "physics/g").tolist() == [[9.81], [9.81]]
        env.reset(seed=1, options={"variation_values": {"physics.g": [12.0]}})
        assert get_field(env.get_state(), "physics/g").tolist() == [[12.0], [12.0]]
        assert get_field(env.reset(seed=1), "physics/g").tolist() == [[9.81], [9.81]]
    with se.make("Pendulum", num_envs=1, device="cpu", g=20.0) as env:
        node = env.variation_space["physics"]["g"]
        assert float(node.high[0]) == 20.0 and float(node.low[0]) == 5.0
        assert get_field(env.get_state(), "physics/g").item() == 20.0


def _colour_leaves(env):
    return sorted(env.appearance_variation_leaves)


def _columns(env, paths):
    offsets = {path: (off, width) for path, off, width in env.variation_space.flat_layout()}
    values = env.get_variation().cpu().numpy()
    return {path: values[:, offsets[path][0] : offsets[path][0] + offsets[path][1]] for path in paths}


@pytest.mark.parametrize("name", list(CLASSES.values()))
def test_every_colour_leaf_is_sampled_and_set_at_reset(name):
    with se.make(name, num_envs=NUM_ENVS, device="cpu") as env:
        leaves = _colour_leaves(env)
        expected = {p for p, _, _ in env.variation_space.flat_layout() if p.endswith("color")}
        assert set(leaves) == expected
        assert set(leaves) <= env.reset_sample_paths and set(leaves) <= env.reset_value_paths
        default = _columns(env, leaves)
        before = env.render()
        env.reset(seed=3, options={"variation": ["all"]})
        sampled = _columns(env, leaves + sorted(env.dynamics_variation_leaves))
        for path in leaves:
            assert not np.array_equal(sampled[path], default[path]), path
            assert len({tuple(row) for row in sampled[path]}) > 1, path
        for path in sorted(env.dynamics_variation_leaves):
            assert len(set(sampled[path][:, 0].tolist())) > 1, path
        assert len({sampled[path][0].tobytes() for path in leaves}) == len(leaves), "leaves share a stream"
        assert _columns(env, ["rendering.antialias"])["rendering.antialias"].tolist() == [[1.0]] * NUM_ENVS
        assert not torch.equal(env.render(), before)

        values = np.asarray([[10 * i, 200 - i, 37] for i in range(NUM_ENVS)], np.float32)
        set_values = {path: values for path in leaves}
        state = env.reset(seed=4, options={"variation_values": set_values})
        for path, got in _columns(env, leaves).items():
            np.testing.assert_array_equal(got, values, err_msg=path)
        frames = env.render()
        with se.make(name, num_envs=NUM_ENVS, device="cpu") as plain:
            assert torch.equal(frames, plain.render(state, variation=set_values))
            assert not torch.equal(frames, plain.render(state))

        env.reset(seed=4)
        np.testing.assert_array_equal(
            np.concatenate(list(_columns(env, leaves).values()), 1), np.concatenate(list(default.values()), 1)
        )


def test_variation_groups_name_their_leaves():
    with se.make("MountainCar", num_envs=3, device="cpu") as env:
        default = _columns(env, sorted(env.reset_sample_paths))
        env.reset(seed=2, options={"variation": ["flag"]})
        now = _columns(env, sorted(env.reset_sample_paths))
        changed = {path for path in now if not np.array_equal(now[path], default[path])}
        assert changed == {"flag.color", "flag.pole_color"}
        env.reset(seed=2, options={"variation": ["physics", "car.color"]})
        now = _columns(env, sorted(env.reset_sample_paths))
        changed = {path for path in now if not np.array_equal(now[path], default[path])}
        assert changed == {"car.color"} | set(env.dynamics_variation_leaves)
        with pytest.raises(NotImplementedError):
            env.reset(seed=2, options={"variation": ["rendering"]})


@pytest.mark.parametrize("name", list(CLASSES.values()))
def test_row_seeds_give_each_row_the_variation_of_a_fresh_reset(name):
    seeds = [11, 12, 13, 14]
    options = {"variation": ["all"]}
    with (
        se.make(name, num_envs=NUM_ENVS, device="cpu") as fresh,
        se.make(name, num_envs=NUM_ENVS, device="cpu") as env,
    ):
        assert type(env).row_seeds
        want = fresh.reset(seed=seeds, options=options)
        want_variation = fresh.get_variation().clone()
        env.reset(seed=0, options=options)
        kept = env.get_variation().clone()
        kept_frames = env.render()
        got = env.reset(seed=[None, 12, None, 14], options=options, rows=[1, 3])
        variation = env.get_variation()
        for row in (1, 3):
            assert torch.equal(variation[row], want_variation[row])
            assert all(torch.equal(got[key][row], want[key][row]) for key in want.keys(True, True))
        for row in (0, 2):
            assert torch.equal(variation[row], kept[row])
        frames = env.render()
        assert torch.equal(frames[[0, 2]], kept_frames[[0, 2]])
        assert torch.equal(frames[[1, 3]], fresh.render()[[1, 3]])


@pytest.mark.parametrize("name", list(CLASSES.values()))
def test_set_state_rows_keeps_each_row_variation(name):
    with se.make(name, num_envs=NUM_ENVS, device="cpu") as env:
        saved = env.reset(seed=7, options={"variation": ["all"]})
        saved_variation = env.get_variation().clone()
        env.reset(seed=8, options={"variation": ["all"]})
        current = env.get_variation().clone()
        frames = env.render()
        env.set_state(saved, rows=[2])
        variation = env.get_variation()
        colours = [
            o
            for path, off, width in env.variation_space.flat_layout()
            if path.endswith("color")
            for o in range(off, off + width)
        ]
        physics = [off for path, off, _ in env.variation_space.flat_layout() if path.startswith("physics.")]
        assert torch.equal(variation[:, colours], current[:, colours])
        assert torch.equal(variation[[0, 1, 3]], current[[0, 1, 3]])
        assert torch.equal(variation[2, physics], saved_variation[2, physics])
        after = env.render()
        assert torch.equal(after[[0, 1, 3]], frames[[0, 1, 3]])
        with se.make(name, num_envs=NUM_ENVS, device="cpu") as plain:
            assert torch.equal(after[2], plain.render(saved, variation=variation.cpu().numpy())[2])


def _torque_rows(count, seed=0):
    rng = np.random.default_rng(seed)
    torque = rng.uniform(-2.0, 2.0, count)
    torque[:4] = [2.0, -2.0, 0.37, -1.11]
    return np.stack([rng.uniform(-np.pi, np.pi, count), torque], 1).astype(np.float32)


@pytest.mark.parametrize("backend", ["source", "port"])
def test_pendulum_arrow_default_draws_gymnasium_pixels(backend):
    from stable_envs.envs.classic_control import Pendulum

    rows = _torque_rows(32)
    reference = Pendulum.reference_env()
    try:
        want = Pendulum.reference_render(reference, rows)
    finally:
        reference.close()
    with se.make("Pendulum", num_envs=1, device="cpu") as env:
        assert env.variation_values()["arrow"]["color"].tolist() == [0, 0, 0]
        got = env.render(torch.as_tensor(rows), backend=backend).numpy()
    mse = float(((got.astype(np.float64) - want.astype(np.float64)) ** 2).mean())
    print(f"Pendulum arrow.color default, backend={backend}: raw MSE {mse}")
    assert mse == 0.0


def test_pendulum_arrow_colour_recolours_only_the_arrow():
    rows = torch.as_tensor(_torque_rows(16, 1))
    red = {"arrow.color": np.asarray([230, 20, 10], np.float32)}
    with se.make("Pendulum", num_envs=1, device="cpu") as env:
        black = env.render(rows, backend="port")
        coloured = env.render(rows, backend="port", variation=red)
        env.use_fused_render = False
        primitive = env.render(rows, backend="port", variation=red)
    assert torch.equal(coloured, primitive)
    changed = (coloured != black).any(-1)
    assert changed.any()
    window = torch.zeros_like(changed[0])
    # The sprite window of the drawing, whose rows the frame shows flipped.
    first, size = 250 - 113 // 2, 113
    window[500 - first - size : 500 - first, first : first + size] = True
    assert not (changed & ~window).any()
    assert (coloured[..., 0][changed] >= black[..., 0][changed]).all()


@pytest.mark.parametrize("backend", BACKENDS)
def test_physics_variation_values_keep_their_float64_value(backend):
    """``variation_values`` physics stay float64: ``dt=0.04`` gives Gymnasium's Pendulum with ``dt=0.04``."""
    if backend == "numba" and "pendulum" not in STEPS:
        pytest.skip("no compiled pendulum step")
    seed, steps = 3, 200
    with se.make("Pendulum", num_envs=NUM_ENVS, device="cpu", simulation_backend=backend) as env:
        default = get_field(env.reset(seed=seed), "physics/dt").clone()
        dt = np.array([0.04, 0.03, 0.07, 0.04])
        state = env.reset(seed=seed, options={"variation_values": {"physics.dt": dt[:, None], "physics.g": 9.81}})
        assert get_field(state, "physics/dt").reshape(-1).tolist() == dt.tolist()
        assert get_field(state, "physics/g").reshape(-1).tolist() == [9.81] * NUM_ENVS
        references = [gym.make("Pendulum-v1", g=9.81).unwrapped for _ in range(NUM_ENVS)]
        for i, ref in enumerate(references):
            ref.dt = float(dt[i])
            ref.reset(seed=seed + i)
        np.testing.assert_array_equal(_sim_state("pendulum", state), np.stack([r.state for r in references]))
        rng = np.random.default_rng(1)
        # Torch agrees to rounding, so each Torch step starts from the references' state.
        atol = 1e-9 if backend == "torch" else 0.0
        for t in range(steps):
            actions = rng.uniform(-2.0, 2.0, (NUM_ENVS, 1)).astype(np.float32)
            if backend == "torch":
                state = env.get_state()
                for k, name in enumerate(_STATE_NAMES["pendulum"]):
                    get_field(state, name).copy_(torch.tensor([[r.state[k]] for r in references], dtype=torch.float64))
                env.set_state(state)
            out = env.step(torch.as_tensor(actions), frames=None)
            rewards = [ref.step(a)[1] for ref, a in zip(references, actions, strict=True)]
            held = np.stack([np.asarray(r.state, np.float64) for r in references])
            np.testing.assert_allclose(_sim_state("pendulum", out["state"]), held, rtol=0, atol=atol, err_msg=f"t={t}")
            np.testing.assert_allclose(out["reward"].reshape(-1).numpy(), rewards, rtol=0, atol=atol, err_msg=f"t={t}")
        assert torch.equal(get_field(env.reset(seed=seed), "physics/dt"), default)

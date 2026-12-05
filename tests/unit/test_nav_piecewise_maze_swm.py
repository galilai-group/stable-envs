"""Piecewise and SimplePointMaze against stable-worldmodel's Piecewise and SimplePointMaze.

stable-worldmodel is the original source of these tasks. Every source leaf can be sampled at reset: a leaf alone, a
group, or ``["all"]``, from the distributions, in the order and with the rules of the source. An int seed draws the
values that the source draws with it, and the constructor arguments build the variation space of the source's
arguments of the same names.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_envs as snv
from stable_envs.envs.navigation import envs as SN

pytestmark = pytest.mark.unit

SEEDS = (0, 3, 9, 21)
PIECEWISE_BACKENDS = ("torch", "numba")
FLAGS = ("rendering.render_zones", "rendering.render_target", "rendering.render_bias_field")
SHOW_GOAL = "rendering.show_goal"
#: Wall settings of the source constructor: (max_walls, min_walls, wall_min_size, wall_max_size).
WALL_SETTINGS = ((6, 4, 0.5, 1.5), (8, 2, 0.3, 1.0), (5, 5, 0.25, 0.75), (10, 3, 0.2, 0.6))
WALL_KEYS = ("max_walls", "min_walls", "wall_min_size", "wall_max_size")


def _leaf(env, path):
    offset, width = env._style.layout[path]
    return env.get_variation()[:, offset : offset + width].detach().cpu().numpy()


def _swm_leaf(source, path):
    node = source.variation_space
    for part in path.split("."):
        node = node[part]
    return np.asarray(node.value, np.float32).reshape(-1)


def _mse(a, b):
    return float(((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean())


def _reference(domain, n, **kwargs):
    pytest.importorskip("stable_worldmodel")
    from tests.helpers.reference.native_navigation_semantics import NativeNavigationReference

    return NativeNavigationReference(domain, n, **kwargs)


def _swm_reset(ref, seed, options):
    """Reset each source with ``seed + i``; False when a source refuses, as its reset raises."""
    ref.options = options
    try:
        ref.reset(seed)
    except (AssertionError, RuntimeError):
        return False
    return True


def _assert_leaves(env, ref, paths, what):
    for path in paths:
        want = np.stack([_swm_leaf(source, path) for source in ref.envs])
        np.testing.assert_array_equal(_leaf(env, path), want, err_msg=f"{path} {what}")


def _assert_state(env_state, ref):
    from tests.helpers.reference.semantics import compare_state

    compare_state(env_state, ref.get_state())


# Piecewise


def _piecewise_leaves(grid_n=2):
    return [p for p in SN._piecewise_order(grid_n * grid_n) if p not in ("agent.position", "target.position")]


@pytest.mark.swm
@pytest.mark.parametrize("leaf", SN._piecewise_order(4))
def test_every_piecewise_leaf_samples_as_the_source_samples_it(leaf):
    """One leaf named alone: the State and every leaf of the source at every seed."""
    options = {"variation": [leaf]}
    for seed in SEEDS:
        ref = _reference("piecewise", 3)
        assert _swm_reset(ref, seed, options)
        with snv.make("Piecewise", num_envs=3, device="cpu") as env:
            state = env.reset(seed=seed, options=options)
            _assert_state(state, ref)
            _assert_leaves(env, ref, _piecewise_leaves(), f"seed {seed}")


def test_every_piecewise_leaf_can_be_named_and_set():
    with snv.make("Piecewise", num_envs=2, device="cpu") as env:
        assert set(env.variation_names) == set(_piecewise_leaves())
        assert env.reset_sample_paths == env.reset_value_paths == frozenset(_piecewise_leaves())
        assert env.row_seeds
        values = {
            "zones.color_2": [10, 20, 30],
            "task.min_steps": 40,
            "rendering.render_zones": 1,
            "zones.bias_3": [3.5, -4.0],
            "agent.speed": [10.5],
        }
        env.reset(seed=0, options={"variation": [], "variation_values": values})
        for path, value in values.items():
            assert (_leaf(env, path) == np.asarray(value, np.float32).reshape(-1)).all(), path
        env.reset(seed=0)
        assert (_leaf(env, "rendering.render_zones") == 0).all()
        with pytest.raises(NotImplementedError):
            env.reset(seed=1, options={"variation": ["zones.color_4"]})
        with pytest.raises(NotImplementedError):
            env.reset(seed=1, options={"variation": ["all", "zones"]})


@pytest.mark.swm
@pytest.mark.parametrize("backend", PIECEWISE_BACKENDS)
@pytest.mark.parametrize("grid_n", [2, 3])
@pytest.mark.parametrize("names", [["all"], ["zones", "agent"], ["rendering", "target", "agent.radius"]])
def test_piecewise_sampled_leaves_and_rollout_against_the_source(backend, grid_n, names, record_property):
    """Sampled zones, flags and agents: the reset, the frames and a rollout of the source."""
    options = {"variation": names}
    for seed in SEEDS:
        ref = _reference("piecewise", 3, grid_n=grid_n)
        assert _swm_reset(ref, seed, options)
        with snv.make("Piecewise", num_envs=3, device="cpu", simulation_backend=backend, grid_n=grid_n) as env:
            state = env.reset(seed=seed, options=options)
            _assert_state(state, ref)
            _assert_leaves(env, ref, _piecewise_leaves(grid_n), f"seed {seed}")
            mse = _mse(env.render().numpy(), np.stack([source.render() for source in ref.envs]))
            record_property(f"mse_seed{seed}", mse)
            assert mse <= 1e-3
            actions = np.random.default_rng(seed).uniform(-1, 1, (24, 3, 2)).astype(np.float32)
            for action in actions:
                ours = env.step(torch.as_tensor(action), frames=None)
                theirs = ref.step(action)
                _assert_state(ours["state"], ref)
                assert torch.equal(ours["terminated"], theirs["terminated"])
                assert torch.equal(ours["observation"], theirs["observation"].to(ours["observation"].dtype))
            mse = _mse(env.render().numpy(), np.stack([source.render() for source in ref.envs]))
            record_property(f"mse_rollout_seed{seed}", mse)
            assert mse <= 1e-3


@pytest.mark.swm
@pytest.mark.parametrize("flags", [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 0, 1)])
@pytest.mark.parametrize("grid_n", [2, 3])
def test_piecewise_render_flags_against_the_source(flags, grid_n, record_property):
    """Each flag draws the zone tint, the target or the bias arrows as the source draws them, also in the goal frame."""
    values = dict(zip(FLAGS, flags, strict=True))
    for seed in SEEDS[:2]:
        ref = _reference("piecewise", 3, grid_n=grid_n)
        assert _swm_reset(ref, seed, {"variation_values": values})
        with snv.make("Piecewise", num_envs=3, device="cpu", grid_n=grid_n) as env:
            state = env.reset(seed=seed, options={"variation_values": values})
            _assert_state(state, ref)
            mse = _mse(env.render().numpy(), np.stack([source.render() for source in ref.envs]))
            record_property(f"mse_seed{seed}", mse)
            assert mse <= 1e-3
            goal = env.render(env.goal_render_state(state)).numpy()
            want = np.stack([source._target_img.permute(1, 2, 0).numpy() for source in ref.envs])
            mse = _mse(goal, want)
            record_property(f"goal_mse_seed{seed}", mse)
            assert mse <= 1e-3
            # The same frames from a full State and from variation= in place of the installed variation.
            assert np.array_equal(env.render(state).numpy(), env.render().numpy())
            env.reset(seed=seed)
            assert np.array_equal(env.render(state, variation=values).numpy(), env.render(state).numpy()) == (
                not any(flags)
            )


@pytest.mark.parametrize("backend", [None, "torch"])
def test_render_zones_draws_what_piecewise_zones_draws(backend):
    """Piecewise rows with the tint on draw PiecewiseZones' frames; rows with it off draw the plain arena."""
    kw = {} if backend is None else {"backend": backend}
    with (
        snv.make("Piecewise", num_envs=4, device="cpu", grid_n=3, **kw) as env,
        snv.make("PiecewiseZones", num_envs=4, device="cpu", grid_n=3, **kw) as zones,
    ):
        state = env.reset(seed=5)
        rows = snv.get_field(state, "agent.position").numpy()
        plain = env.render(rows).numpy()
        tinted = zones.render(rows).numpy()
        assert not np.array_equal(plain, tinted)
        env.set_variation({"rendering.render_zones": [[1], [0], [1], [0]]})
        mixed = env.render(rows).numpy()
        on = np.asarray([True, False, True, False])
        assert np.array_equal(mixed[on], tinted[on])
        assert np.array_equal(mixed[~on], plain[~on])
        assert np.array_equal(env.render().numpy(), env.render(state).numpy())


@pytest.mark.swm
@pytest.mark.parametrize("grid_n", [1, 2, 3, 4])
def test_grid_n_builds_the_variation_space_of_the_source(grid_n):
    """The leaves, their bounds and their defaults, and the zone of each position, follow grid_n as in the source."""
    ref = _reference("piecewise", 2, grid_n=grid_n)
    source = ref.envs[0]
    names = sorted(source.variation_space.names())
    with snv.make("Piecewise", num_envs=2, device="cpu", grid_n=grid_n) as env:
        assert sorted(env.variation_names) == sorted(set(names) - {"agent.position", "target.position"})
        assert env.dynamics_variation_leaves == {
            "agent.speed",
            "agent.radius",
            *(f"zones.bias_{i}" for i in range(grid_n * grid_n)),
        }
        for path in env.variation_names:
            node = source.variation_space
            mine = env.variation_space
            for part in path.split("."):
                node, mine = node[part], mine[part]
            np.testing.assert_array_equal(
                np.asarray(mine.init_value, np.float32).reshape(-1),
                np.asarray(node.init_value, np.float32).reshape(-1),
                err_msg=path,
            )
            if hasattr(node, "low"):
                np.testing.assert_array_equal(np.broadcast_to(mine.low, node.low.shape), node.low, err_msg=path)
                np.testing.assert_array_equal(np.broadcast_to(mine.high, node.high.shape), node.high, err_msg=path)
            else:
                assert (int(mine.n), int(mine.start)) == (int(node.n), int(node.start)), path
        # Each zone moves the agent with its own bias, at the zone that the source computes.
        points = np.linspace(20.0, 204.0, 9, dtype=np.float32)
        for x in points[::2]:
            for y in points[1::2]:
                pos = np.asarray([x, y], np.float32)
                assert source._get_zone(torch.as_tensor(pos)) == _zone_of(env, pos), (x, y)


def _zone_of(env, pos):
    """The zone whose bias moves the agent at ``pos``, found by setting one bias at a time."""
    state = env.reset(seed=0, options={"state": np.stack([pos, pos])})
    base = env.get_variation().clone()
    for zone in range(env.grid_n**2):
        env.set_variation(base)
        env.set_variation({f"zones.bias_{zone}": [[3.0, 3.0]] * 2})
        env.set_state(state)
        moved = snv.get_field(env.step(torch.zeros(2, 2), frames=None)["state"], "agent.position")[0].numpy()
        env.set_variation(base)
        env.set_state(state)
        still = snv.get_field(env.step(torch.zeros(2, 2), frames=None)["state"], "agent.position")[0].numpy()
        if not np.array_equal(moved, still):
            return zone
    raise AssertionError(f"no zone moves the agent at {pos}")


@pytest.mark.swm
def test_piecewise_zones_samples_its_leaves_as_the_source():
    """PiecewiseZones has a part of the source leaves; each draws the value of the source."""
    for seed in SEEDS:
        ref = _reference("piecewise", 3, grid_n=3)
        assert _swm_reset(ref, seed, {"variation": ["all"]})
        with snv.make("PiecewiseZones", num_envs=3, device="cpu", grid_n=3) as env:
            state = env.reset(seed=seed, options={"variation": ["all"]})
            want = torch.stack([source.agent_position for source in ref.envs])
            assert torch.equal(snv.get_field(state, "agent.position"), want)
            _assert_leaves(env, ref, env.variation_names, f"seed {seed}")


def test_unseeded_piecewise_samples_cover_the_source_support():
    with snv.make("Piecewise", num_envs=512, device="cpu") as env:
        env.reset(options={"variation": ["all"]})
        for flag in FLAGS:
            assert set(np.unique(_leaf(env, flag))) == {0.0, 1.0}
        bias = np.concatenate([_leaf(env, f"zones.bias_{i}") for i in range(4)])
        assert bias.min() >= -4 and bias.max() <= 4 and bias.min() < -3.5 and bias.max() > 3.5
        speed = _leaf(env, "agent.speed")
        assert speed.min() >= 1.75 and speed.max() <= 10.5
        steps = _leaf(env, "task.min_steps")
        assert steps.min() >= 15 and steps.max() <= 114


@pytest.mark.parametrize("name", ["Piecewise", "PiecewiseZones", "SimplePointMaze"])
def test_row_reset_draws_the_rows_of_their_own_seeds(name):
    """A row reset with seed s equals row 0 of a full reset with seed s: State, sampled variation and steps."""
    options = {"variation": ["all"]}
    kwargs = {"grid_n": 3} if name.startswith("Piecewise") else {}
    scale = 0.2 if name == "SimplePointMaze" else 1.0
    with (
        snv.make(name, num_envs=4, device="cpu", **kwargs) as env,
        snv.make(name, num_envs=1, device="cpu", **kwargs) as one,
    ):
        env.reset(seed=100, options=options)
        before_state, before_variation = env.get_state(), env.get_variation().clone()
        state = env.reset(seed=np.asarray([0, 7, 0, 11]), options=options, rows=[1, 3])
        variation = env.get_variation()
        for row, seed in ((1, 7), (3, 11)):
            fresh = one.reset(seed=seed, options=options)
            for key, value in fresh.items(True, True):
                assert torch.equal(state[key][row], value[0]), (key, row)
            assert torch.equal(variation[row], one.get_variation()[0])
        for row in (0, 2):
            assert torch.equal(variation[row], before_variation[row])
            for key, value in before_state.items(True, True):
                assert torch.equal(state[key][row], value[row]), (key, row)
        full = env.reset(seed=7, options=options)
        fresh = one.reset(seed=7, options=options)
        for key, value in fresh.items(True, True):
            assert torch.equal(full[key][0], value[0]), key
        assert torch.equal(env.get_variation()[0], one.get_variation()[0])
        env.reset(seed=np.asarray([0, 7, 0, 11]), options=options, rows=[1, 3])
        one.reset(seed=11, options=options)
        actions = np.random.default_rng(0).uniform(-scale, scale, (16, 4, 2)).astype(np.float32)
        for action in actions:
            ours = env.step(torch.as_tensor(action), frames=None)["state"]
            theirs = one.step(torch.as_tensor(action[3:4]), frames=None)["state"]
            assert torch.equal(snv.get_field(ours, "agent.position")[3], snv.get_field(theirs, "agent.position")[0])


@pytest.mark.parametrize(
    ("name", "backend"),
    [("Piecewise", "torch"), ("Piecewise", "numba"), ("PiecewiseZones", "numba"), ("SimplePointMaze", None)],
)
def test_set_state_keeps_the_sampled_variation_of_each_row(name, backend):
    kwargs = {} if backend is None else {"simulation_backend": backend}
    scale = 0.2 if name == "SimplePointMaze" else 1.0
    with snv.make(name, num_envs=4, device="cpu", **kwargs) as env:
        start = env.reset(seed=3, options={"variation": ["all"]})
        variation = env.get_variation().clone()
        actions = torch.as_tensor(np.random.default_rng(1).uniform(-scale, scale, (12, 4, 2)).astype(np.float32))
        first = [env.step(a, frames=None)["state"] for a in actions]
        env.set_state(start)
        assert torch.equal(env.get_variation(), variation)
        again = [env.step(a, frames=None)["state"] for a in actions]
        for a, b in zip(first, again, strict=True):
            assert torch.equal(snv.get_field(a, "agent.position"), snv.get_field(b, "agent.position"))
        env.set_state(start, rows=[2])
        assert torch.equal(env.get_variation(), variation)
        assert torch.equal(
            snv.get_field(env.get_state(), "agent.position")[2], snv.get_field(start, "agent.position")[2]
        )
        row = env.step(actions[0], frames=None)["state"]
        assert torch.equal(snv.get_field(row, "agent.position")[2], snv.get_field(first[0], "agent.position")[2])


# SimplePointMaze


def _maze_leaves():
    return [p for p in SN._MAZE_ORDER if p not in ("agent.position", "goal.position")]


def _maze_case(n, seed, options, settings=None, show_goal=True):
    """Reset ``n`` sources and ``n`` environments; None for both when both refuse."""
    kwargs = dict(zip(WALL_KEYS, settings or WALL_SETTINGS[0], strict=True))
    ref = _reference("simple_point_maze", n, show_goal=show_goal, **kwargs)
    accepted = _swm_reset(ref, seed, options)
    env = snv.make("SimplePointMaze", num_envs=n, device="cpu", **kwargs)
    env.set_variation({SHOW_GOAL: int(show_goal)})
    if not accepted:
        with pytest.raises(ValueError):
            env.reset(seed=seed, options=options)
        env.close()
        ref.close()
        return None, None, None
    return ref, env, env.reset(seed=seed, options=options)


@pytest.mark.swm
@pytest.mark.parametrize("leaf", SN._MAZE_ORDER)
def test_every_maze_leaf_samples_as_the_source_samples_it(leaf):
    """One leaf named alone: the State, the goal-image start and every leaf of the source, or its refusal."""
    for seed in SEEDS:
        ref, env, state = _maze_case(3, seed, {"variation": [leaf]})
        if ref is None:
            continue
        with env:
            _assert_state(state, ref)
            _assert_leaves(env, ref, _maze_leaves(), f"seed {seed}")
        ref.close()


def test_every_maze_leaf_can_be_named_and_set():
    with snv.make("SimplePointMaze", num_envs=2, device="cpu") as env:
        assert set(env.variation_names) == set(_maze_leaves()) | {SHOW_GOAL}
        assert env.reset_sample_paths == frozenset(_maze_leaves())
        assert env.reset_value_paths == frozenset(_maze_leaves()) | {SHOW_GOAL}
        assert env.row_seeds
        values = {"walls.number": 4, "walls.color": [9, 8, 7], SHOW_GOAL: 0, "agent.speed": [2.0]}
        env.reset(seed=0, options={"variation": [], "variation_values": values})
        for path, value in values.items():
            assert (_leaf(env, path) == np.asarray(value, np.float32).reshape(-1)).all(), path
        with pytest.raises(NotImplementedError):
            env.reset(seed=1, options={"variation": [SHOW_GOAL]})
        # A wall set on the goal breaks the wall rule: the reset raises and the variation does not change.
        before = env.get_variation().clone()
        walls = np.asarray(SN.DEFAULT_WALL_POS).copy()
        walls[0] = (4.3, 4.3)
        with pytest.raises(ValueError, match="goal.position|walls.positions"):
            env.reset(seed=0, options={"variation_values": {"walls.positions": walls}})
        assert torch.equal(env.get_variation(), before)


@pytest.mark.swm
@pytest.mark.parametrize("names", [["all"], ["walls"], ["agent", "goal"], ["walls", "agent.radius"], ["goal"]])
def test_maze_sampled_leaves_and_rollout_against_the_source(names, record_property):
    """Sampled walls, agents and goals: the reset, the frames, the goal image and a rollout of the source."""
    options = {"variation": names}
    for seed in SEEDS:
        ref, env, state = _maze_case(3, seed, options)
        if ref is None:
            continue
        with env:
            _assert_state(state, ref)
            _assert_leaves(env, ref, _maze_leaves(), f"seed {seed}")
            mse = _mse(env.render().numpy(), np.stack([source.render() for source in ref.envs]))
            record_property(f"mse_seed{seed}", mse)
            assert mse <= 5.0
            goal = np.stack([source._goal for source in ref.envs])
            assert np.array_equal(env._cached_goal_image.numpy(), goal)
            actions = np.random.default_rng(seed).uniform(-0.2, 0.2, (24, 3, 2)).astype(np.float32)
            for action in actions:
                ours = env.step(torch.as_tensor(action), frames=None)
                theirs = ref.step(action)
                _assert_state(ours["state"], ref)
                assert torch.equal(ours["terminated"], theirs["terminated"])
                assert torch.equal(ours["reward"], theirs["reward"])
        ref.close()


def test_sampled_mazes_keep_the_source_rules():
    """Over many rows: each wall lies in the arena and touches neither disc, and neither disc touches a wall.

    Like the source, a reset raises when a leaf finds no value that keeps its rule in 1000 draws; the batches of these
    seeds are left out, and at least 256 rows of each name list are checked.
    """
    n = 16
    for names in (["all"], ["walls"], ["walls", "agent", "goal"]):
        checked = 0
        with snv.make("SimplePointMaze", num_envs=n, device="cpu") as env:
            for seed in range(0, 64 * n, n):
                if checked >= 256:
                    break
                try:
                    state = env.reset(seed=seed, options={"variation": names})
                except ValueError as refusal:
                    assert "1000 draws" in str(refusal), refusal
                    continue
                checked += n
                number = _leaf(env, "walls.number")[:, 0].astype(int)
                shape = _leaf(env, "walls.shape").reshape(n, -1, 2).astype(np.float64)
                corner = _leaf(env, "walls.positions").reshape(n, -1, 2).astype(np.float64)
                assert ((number >= 4) & (number <= 6)).all()
                assert ((shape >= 0.5) & (shape <= 1.5)).all()
                discs = {
                    "agent": snv.get_field(state, "agent.position").numpy(),
                    "goal": snv.get_field(state, "goal.position").numpy(),
                    "goal image agent": snv.get_field(state, "task.cached_goal_agent_position").numpy(),
                }
                radius = {"agent": _leaf(env, "agent.radius")[:, 0], "goal": _leaf(env, "goal.radius")[:, 0]}
                radius["goal image agent"] = radius["agent"]
                for row in range(n):
                    lo, hi = corner[row, : number[row]], corner[row, : number[row]] + shape[row, : number[row]]
                    assert (lo >= 0).all() and (hi <= SN.WORLD + 1e-6).all(), (names, seed, row)
                    for what, centers in discs.items():
                        closest = np.clip(centers[row], lo, hi)
                        gap = np.sqrt(((closest - centers[row]) ** 2).sum(-1))
                        assert (gap > radius[what][row] - 1e-6).all(), (names, seed, row, what)
        assert checked >= 256, (names, checked)


@pytest.mark.swm
@pytest.mark.parametrize("show_goal", [True, False])
def test_show_goal_frames_against_the_source(show_goal, record_property):
    """The leaf hides the goal as the source's show_goal argument does: frames, goal image and goal frame."""
    for seed in SEEDS:
        ref, env, state = _maze_case(3, seed, {"variation": ["all"]}, show_goal=show_goal)
        assert ref is not None
        with env:
            assert (_leaf(env, SHOW_GOAL) == int(show_goal)).all()
            theirs = np.stack([source.render() for source in ref.envs])
            mse = _mse(env.render().numpy(), theirs)
            record_property(f"mse_seed{seed}", mse)
            assert mse <= 5.0
            goal = np.stack([source._goal for source in ref.envs])
            assert np.array_equal(env._cached_goal_image.numpy(), goal)
            rows = env.goal_render_state(state)
            assert rows.shape == (3, 4)
            mse = _mse(env.render(rows).numpy(), goal)
            record_property(f"goal_frame_mse_seed{seed}", mse)
            assert mse <= 5.0
            with pytest.raises((TypeError, ValueError)):
                env.set_state(rows)
            if not show_goal:
                # The goal colour does not matter when the goal is hidden.
                drawn = env.render().numpy()
                assert np.array_equal(env.render(variation={"goal.color": [1, 2, 3]}).numpy(), drawn)
        ref.close()


@pytest.mark.swm
@pytest.mark.parametrize("settings", WALL_SETTINGS + ((4, 2, 0.5, 1.5), (6, 4, 1.5, 3.0)))
def test_wall_settings_build_the_source_maze(settings, record_property):
    """The constructor arguments build the source's leaves and defaults; resets and rollouts match, or both refuse."""
    pytest.importorskip("stable_worldmodel")
    from stable_worldmodel.envs.simple_point_maze import SimplePointMazeEnv

    kwargs = dict(zip(WALL_KEYS, settings, strict=True))
    try:
        source = SimplePointMazeEnv(render_mode="rgb_array", **kwargs)
    except AssertionError:
        with pytest.raises(ValueError):
            snv.SimplePointMaze(num_envs=1, device="cpu", **kwargs)
        return
    with snv.make("SimplePointMaze", num_envs=2, device="cpu", **kwargs) as env:
        assert (env.max_walls, env.min_walls, env.wall_min_size, env.wall_max_size) == settings
        for path in _maze_leaves():
            node, mine = source.variation_space, env.variation_space
            for part in path.split("."):
                node, mine = node[part], mine[part]
            np.testing.assert_array_equal(
                np.asarray(mine.init_value, np.float32).reshape(-1),
                np.asarray(node.init_value, np.float32).reshape(-1),
                err_msg=path,
            )
            if hasattr(node, "low"):
                np.testing.assert_array_equal(
                    np.broadcast_to(mine.low, mine.shape).reshape(-1),
                    np.broadcast_to(node.low, node.shape).reshape(-1),
                )
                np.testing.assert_array_equal(
                    np.broadcast_to(mine.high, mine.shape).reshape(-1),
                    np.broadcast_to(node.high, node.shape).reshape(-1),
                )
            else:
                assert (int(mine.n), int(mine.start)) == (int(node.n), int(node.start)), path
    source.close()
    for seed in SEEDS:
        ref, env, state = _maze_case(2, seed, {"variation": ["all"]}, settings=settings)
        if ref is None:
            continue
        with env:
            _assert_state(state, ref)
            _assert_leaves(env, ref, _maze_leaves(), f"seed {seed}")
            mse = _mse(env.render().numpy(), np.stack([source.render() for source in ref.envs]))
            record_property(f"mse_seed{seed}", mse)
            assert mse <= 5.0
            for action in np.random.default_rng(seed).uniform(-0.2, 0.2, (16, 2, 2)).astype(np.float32):
                env.step(torch.as_tensor(action), frames=None)
                ref.step(action)
            _assert_state(env.get_state(), ref)
        ref.close()

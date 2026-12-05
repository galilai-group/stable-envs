"""TwoRoom against stable-worldmodel's ``swm/TwoRoom-v1``: the ``rendering.render_target`` leaf and reset sampling.

The leaves that ``options["variation"]`` names are drawn from the distributions and rules of stable-worldmodel,
and an int seed draws the values that stable-worldmodel draws with it.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_envs as snv
from stable_envs.envs.navigation import envs as SN

pytestmark = pytest.mark.unit

FLAG = "rendering.render_target"
BACKENDS = ("torch", "jax", "numba")
#: The leaves of swm/TwoRoom-v1 that its reset can sample.
SWM_LEAVES = SN._TWO_ROOM_ORDER
SEEDS = (0, 3, 9, 21)


def _leaf(env, path):
    offset, width = env._style.layout[path]
    return env.get_variation()[:, offset : offset + width].detach().cpu().numpy()


def _swm_leaf(source, path):
    node = source.variation_space
    for part in path.split("."):
        node = node[part]
    return np.asarray(node.value, np.float32).reshape(-1)


def _swm_envs(n, render_target=False):
    pytest.importorskip("stable_worldmodel")
    from stable_worldmodel.envs.two_room.env import TwoRoomEnv

    return [TwoRoomEnv(render_target=render_target) for _ in range(n)]


def _swm_reset(sources, seed, options):
    """Reset each source with ``seed + i``; the index of the first source that refuses, or None."""
    for instance, source in enumerate(sources):
        try:
            source.reset(seed=seed + instance, options=options)
        except AssertionError:
            return instance
    return None


def _swm_state(sources):
    from tests.helpers.reference.native_navigation_semantics import NativeNavigationReference

    ref = NativeNavigationReference("two_room", len(sources))
    ref.envs = sources
    return ref


def _mse(a, b):
    return float(((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2).mean())


@pytest.mark.swm
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("flag", [0, 1])
@pytest.mark.parametrize("by", ["leaf", "constructor"])
def test_render_target_frames_against_swm(seed, flag, by, record_property):
    """The flag draws the target as the leaf or the constructor argument of stable-worldmodel draws it."""
    sources = _swm_envs(3, render_target=bool(flag) and by == "constructor")
    options = {"variation_values": {FLAG: flag}} if by == "leaf" else None
    assert _swm_reset(sources, seed, options) is None
    with snv.make("TwoRoom", num_envs=3, device="cpu") as env:
        env.set_variation({FLAG: flag})
        state = env.reset(seed=seed)
        for field in ("agent/position", "target/position"):
            assert torch.equal(snv.get_field(state, field), snv.get_field(_swm_state(sources).get_state(), field))
        ours = env.render().numpy()
        theirs = np.stack([source.render() for source in sources])
        mse = _mse(ours, theirs)
        record_property("mse", mse)
        assert mse <= 1e-3
        # One step later the frames still agree, and the target stays where it was.
        rng = np.random.default_rng(seed)
        action = rng.uniform(-1, 1, (3, 2)).astype(np.float32)
        env.step(torch.as_tensor(action), frames=None)
        for source, row in zip(sources, action, strict=True):
            source.step(row)
        mse = _mse(env.render().numpy(), np.stack([source.render() for source in sources]))
        record_property("mse_step", mse)
        assert mse <= 1e-3


@pytest.mark.parametrize("backend", [None, "torch"])
def test_render_target_draws_what_two_room_target_draws(backend):
    """Rows with the flag on draw TwoRoomTarget's frames, and rows with it off draw the frames without the target."""
    kw = {} if backend is None else {"backend": backend}
    with (
        snv.make("TwoRoom", num_envs=4, device="cpu", **kw) as env,
        snv.make("TwoRoomTarget", num_envs=4, device="cpu", **kw) as target,
    ):
        state = env.reset(seed=5)
        state = env.step(torch.full((4, 2), 0.6), frames=None)["state"]
        plain = env.render(state).numpy()
        drawn = target.render(state).numpy()
        assert not np.array_equal(plain, drawn)
        env.set_variation({FLAG: [[1], [0], [1], [0]]})
        env.set_state(state)
        mixed = env.render().numpy()
        on = np.asarray([True, False, True, False])
        assert np.array_equal(mixed[on], drawn[on])
        assert np.array_equal(mixed[~on], plain[~on])
        assert np.array_equal(env.render(state).numpy(), mixed)
        env.set_variation({FLAG: 1})
        assert np.array_equal(env.render(state).numpy(), drawn)
        assert np.array_equal(env.render(state[torch.tensor([3, 1])]).numpy(), drawn[[3, 1]])
        # A step that returns frames draws the target too.
        env.set_state(state)
        frames = env.step(torch.full((4, 2), -0.4))["frames"]
        assert np.array_equal(frames[:, -1].numpy(), target.render(env.get_state()).numpy())
        with pytest.raises(ValueError, match="full State"):
            env.render(env.sample_states(4))
        env.set_variation({FLAG: 0})
        state = env.reset(seed=5)
        assert np.array_equal(env.render(state, variation={FLAG: 1}).numpy(), target.render(state).numpy())
        assert np.array_equal(env.render(state).numpy(), env.render(state, variation={FLAG: 0}).numpy())


@pytest.mark.swm
@pytest.mark.parametrize("seed", [0, 9])
def test_goal_frames_with_render_target_against_swm(seed, record_property):
    sources = _swm_envs(3, render_target=True)
    assert _swm_reset(sources, seed, None) is None
    with snv.make("TwoRoom", num_envs=3, device="cpu") as env:
        env.set_variation({FLAG: 1})
        state = env.reset(seed=seed)
        got = env.render(env.goal_render_state(state)).numpy()
        want = np.stack([source._target_img.permute(1, 2, 0).numpy() for source in sources])
        mse = _mse(got, want)
        record_property("goal_mse", mse)
        assert mse <= 1e-3


@pytest.mark.swm
@pytest.mark.parametrize("leaf", SWM_LEAVES)
def test_every_swm_leaf_samples_as_swm_samples_it(leaf):
    """One leaf named alone: the values of stable-worldmodel at every seed, or its refusal."""
    for seed in SEEDS:
        options = {"variation": [leaf]}
        sources = _swm_envs(3)
        refused = _swm_reset(sources, seed, options)
        with snv.make("TwoRoom", num_envs=3, device="cpu") as env:
            if refused is not None:
                with pytest.raises(ValueError):
                    env.reset(seed=seed, options=options)
                continue
            state = env.reset(seed=seed, options=options)
            ref = _swm_state(sources)
            for field in ("agent/position", "target/position"):
                assert torch.equal(snv.get_field(state, field), snv.get_field(ref.get_state(), field)), (leaf, seed)
            if leaf in SN._TWO_ROOM_LEAVES:
                want = np.stack([_swm_leaf(source, leaf) for source in sources])
                np.testing.assert_array_equal(_leaf(env, leaf), want, err_msg=f"{leaf} seed {seed}")


def test_every_swm_leaf_can_be_named():
    assert set(SWM_LEAVES) == SN._TWO_ROOM_LEAVES | {"agent.position", "target.position"}
    with snv.make("TwoRoom", num_envs=2, device="cpu") as env:
        assert set(env.variation_names) == SN._TWO_ROOM_LEAVES
        assert env.reset_sample_paths == env.reset_value_paths == SN._TWO_ROOM_LEAVES
        for leaf in SWM_LEAVES:
            try:
                env.reset(seed=1, options={"variation": [leaf]})
            except ValueError as e:
                assert "door" in str(e) or "wall" in str(e), e
        with pytest.raises(NotImplementedError):
            env.reset(seed=1, options={"variation": ["door.width"]})
        with pytest.raises(NotImplementedError):
            env.reset(seed=1, options={"variation": ["all", "door.size"]})


@pytest.mark.swm
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("names", [["all"], ["wall", "agent", "door"], ["door", "agent.radius"]])
def test_sampled_leaves_and_rollout_against_swm(backend, names, record_property):
    """Sampled walls, doors and agents: the reset, the frames and a rollout of stable-worldmodel."""
    options = {"variation": names}
    for seed in SEEDS:
        sources = _swm_envs(3)
        refused = _swm_reset(sources, seed, options)
        with snv.make("TwoRoom", num_envs=3, device="cpu", simulation_backend=backend) as env:
            if refused is not None:
                with pytest.raises(ValueError):
                    env.reset(seed=seed, options=options)
                continue
            state = env.reset(seed=seed, options=options)
            ref = _swm_state(sources)
            from tests.helpers.reference.semantics import compare_state

            compare_state(state, ref.get_state())
            for leaf in SN._TWO_ROOM_LEAVES:
                want = np.stack([_swm_leaf(source, leaf) for source in sources])
                np.testing.assert_array_equal(_leaf(env, leaf), want, err_msg=f"{leaf} seed {seed}")
            mse = _mse(env.render().numpy(), np.stack([source.render() for source in sources]))
            record_property(f"mse_seed{seed}", mse)
            assert mse <= 1e-3
            actions = np.random.default_rng(seed).uniform(-1, 1, (24, 3, 2)).astype(np.float32)
            for action in actions:
                ours = env.step(torch.as_tensor(action), frames=None)
                theirs = ref.step(action)
                compare_state(ours["state"], theirs["state"])
                assert torch.equal(ours["terminated"], theirs["terminated"])
                assert torch.equal(ours["observation"], theirs["observation"].to(ours["observation"].dtype))


def test_sampled_doors_always_fit_the_agent():
    """stable-worldmodel's rule: one of the first door.number doors has door.size >= 1.1 * agent.radius."""
    n = 256
    for names in (["all"], ["agent.radius", "door.number", "door.size"], ["agent.radius", "door"]):
        with snv.make("TwoRoom", num_envs=n, device="cpu") as env:
            for seed in (0, 1000):
                env.reset(seed=seed, options={"variation": names})
                size, number, radius = _leaf(env, "door.size"), _leaf(env, "door.number"), _leaf(env, "agent.radius")
                assert ((size >= 1) & (size <= 21) & (size == np.round(size))).all()
                assert set(np.unique(number)) <= {1.0, 2.0, 3.0}
                assert ((radius >= 7) & (radius <= 14)).all()
                for row in range(n):
                    assert SN._door_fits(size[row], number[row, 0], radius[row, 0]), (names, seed, row)
                if "door.position" in env._style.layout and names != ["agent.radius", "door.number", "door.size"]:
                    position = _leaf(env, "door.position")
                    assert ((position >= 0) & (position <= 223) & (position == np.round(position))).all()
            # A radius that no kept door fits raises, and the variation stays as it was.
            env.set_variation({"door.size": [8.0, 8.0, 8.0]})
            before = env.get_variation().clone()
            with pytest.raises(ValueError, match="door"):
                env.reset(seed=0, options={"variation": ["agent.radius"]})
            assert torch.equal(env.get_variation(), before)


def test_unseeded_samples_cover_the_source_support():
    with snv.make("TwoRoom", num_envs=512, device="cpu") as env:
        env.reset(options={"variation": ["all"]})
        assert set(np.unique(_leaf(env, "wall.axis"))) == {0.0, 1.0}
        thickness = _leaf(env, "wall.thickness")
        assert thickness.min() >= 7 and thickness.max() <= 41
        speed = _leaf(env, "agent.speed")
        assert speed.min() >= 1.75 and speed.max() <= 10.5
        assert set(np.unique(_leaf(env, FLAG))) == {0.0, 1.0}


@pytest.mark.parametrize("backend", BACKENDS)
def test_row_reset_draws_the_rows_of_their_own_seeds(backend):
    """A row reset with seed s equals row 0 of a full reset with seed s: State, sampled variation and steps."""
    options = {"variation": ["all"]}
    with (
        snv.make("TwoRoom", num_envs=4, device="cpu", simulation_backend=backend) as env,
        snv.make("TwoRoom", num_envs=1, device="cpu", simulation_backend=backend) as one,
    ):
        env.reset(seed=100, options=options)
        before_state, before_variation = env.get_state(), env.get_variation().clone()
        state = env.reset(seed=np.asarray([0, 7, 0, 11]), options=options, rows=[1, 3])
        variation = env.get_variation()
        for row, seed in ((1, 7), (3, 11)):
            fresh = one.reset(seed=seed, options=options)
            for field in ("agent/position", "target/position"):
                assert torch.equal(snv.get_field(state, field)[row], snv.get_field(fresh, field)[0])
            assert torch.equal(variation[row], one.get_variation()[0])
        for row in (0, 2):
            assert torch.equal(variation[row], before_variation[row])
            assert torch.equal(
                snv.get_field(state, "agent/position")[row], snv.get_field(before_state, "agent/position")[row]
            )
        # An int seed still gives row i the seed + i.
        full = env.reset(seed=7, options=options)
        assert torch.equal(
            snv.get_field(full, "agent/position")[0],
            snv.get_field(one.reset(seed=7, options=options), "agent/position")[0],
        )
        assert torch.equal(env.get_variation()[0], one.get_variation()[0])
        # Each row steps with its own walls and doors.
        env.reset(seed=np.asarray([0, 7, 0, 11]), options=options, rows=[1, 3])
        one.reset(seed=11, options=options)
        actions = np.random.default_rng(0).uniform(-1, 1, (16, 4, 2)).astype(np.float32)
        for action in actions:
            ours = env.step(torch.as_tensor(action), frames=None)["state"]
            theirs = one.step(torch.as_tensor(action[3:4]), frames=None)["state"]
            assert torch.equal(snv.get_field(ours, "agent/position")[3], snv.get_field(theirs, "agent/position")[0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_set_state_keeps_the_sampled_variation_of_each_row(backend):
    with snv.make("TwoRoom", num_envs=4, device="cpu", simulation_backend=backend) as env:
        start = env.reset(seed=3, options={"variation": ["all"]})
        variation = env.get_variation().clone()
        actions = torch.as_tensor(np.random.default_rng(1).uniform(-1, 1, (12, 4, 2)).astype(np.float32))
        first = [env.step(a, frames=None)["state"] for a in actions]
        env.set_state(start)
        assert torch.equal(env.get_variation(), variation)
        again = [env.step(a, frames=None)["state"] for a in actions]
        for a, b in zip(first, again, strict=True):
            assert torch.equal(snv.get_field(a, "agent/position"), snv.get_field(b, "agent/position"))
        env.set_state(start, rows=[2])
        assert torch.equal(env.get_variation(), variation)
        assert torch.equal(
            snv.get_field(env.get_state(), "agent/position")[2], snv.get_field(start, "agent/position")[2]
        )
        row = env.step(actions[0], frames=None)["state"]
        assert torch.equal(snv.get_field(row, "agent/position")[2], snv.get_field(first[0], "agent/position")[2])


@pytest.mark.parametrize("backend", BACKENDS)
def test_dynamics_follow_the_sampled_wall_and_doors(backend):
    """A horizontal wall with one door at x = 60: the agent at x = 60 passes, the agent at x = 160 stops."""
    values = {
        "wall.axis": 0,
        "wall.thickness": 10,
        "door.number": 1,
        "door.position": [60.0, 0.0, 0.0],
        "door.size": [20.0, 1.0, 1.0],
        "agent.radius": 7.0,
        "agent.speed": 5.0,
    }
    with snv.make("TwoRoom", num_envs=2, device="cpu", simulation_backend=backend) as env:
        env.reset(
            seed=0, options={"variation": [], "variation_values": values, "state": [[60.0, 40.0], [160.0, 40.0]]}
        )
        for _ in range(30):
            state = env.step(torch.tensor([[0.0, 1.0], [0.0, 1.0]]), frames=None)["state"]
        y = snv.get_field(state, "agent/position")[:, 1]
        assert float(y[0]) > 150.0
        assert float(y[1]) == pytest.approx(112 - 5 - 7 - 0.5)

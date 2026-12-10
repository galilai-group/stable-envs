"""The ``qpos`` and ``qvel`` reset options of the OGBench mazes: OGBench's ``set_state`` after ``reset``.

Each case resets OGBench's own maze with the same seed, runs ``set_state(qpos, qvel)``, and compares the reset and
a rollout of 200 steps: the physics bit for bit, and reward, success and termination at every step.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

pytest.importorskip("ogbench")

import stable_envs as snv
from stable_envs.envs.ogbench.simulation.maze import BODIES, OGBMazeAdapter, _make_maze, start_from
from stable_envs.envs.ogbench.simulation.maze_batch import OGBMazeBatchAdapter
from tests.helpers.reference.semantics import assert_same_state

pytestmark = pytest.mark.unit

NUM_ENVS = 3
STEPS = 200
CASES = [
    pytest.param("point", "medium", "PointMazeMediumNavigate", id="PointMazeMediumNavigate"),
    pytest.param("point", "teleport", "PointMazeTeleportNavigate", id="PointMazeTeleportNavigate"),
    pytest.param("ant", "medium", "AntMazeMediumNavigate", id="AntMazeMediumNavigate"),
]


def _source_states(loco, maze, seeds):
    """``(qpos, qvel)`` rows of OGBench mazes after a reset and 30 random steps."""
    qpos, qvel = [], []
    for seed in seeds:
        env = _make_maze(loco, maze)
        try:
            np.random.seed(seed)
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            for _ in range(30):
                env.step(rng.uniform(-1, 1, env.action_space.shape))
            qpos.append(env.data.qpos.copy())
            qvel.append(env.data.qvel.copy())
        finally:
            env.close()
    return np.stack(qpos), np.stack(qvel)


def _joined(state, fields):
    return np.concatenate([snv.get_field(state, name).numpy() for name, _ in fields], axis=1)


def _smooth(rng, instances, steps, dim):
    phase = rng.uniform(0, 2 * np.pi, (instances, 1, dim))
    t = np.arange(steps)[None, :, None]
    return np.clip(np.sin(0.05 * t + phase) + 0.3 * rng.standard_normal((instances, steps, dim)), -1, 1)


@pytest.mark.parametrize("loco,maze,name", CASES)
def test_a_reset_from_source_states_follows_ogbench_set_state(loco, maze, name):
    qpos, qvel = _source_states(loco, maze, (101, 102, 103))
    seed = 40
    with snv.make(name, num_envs=NUM_ENVS, device="cpu", seed=0) as env:
        state = env.reset(seed=seed, options={"qpos": qpos, "qvel": qvel})
        assert np.array_equal(_joined(state, BODIES[loco][0]), qpos)
        assert np.array_equal(_joined(state, BODIES[loco][1]), qvel)
        assert np.array_equal(snv.get_field(state, "output/prev_qpos").numpy(), qpos)
        assert np.array_equal(snv.get_field(state, "output/prev_qvel").numpy(), qvel)
        info = env.source_info(state)
        assert np.array_equal(info["qpos"].numpy(), qpos)
        assert np.array_equal(info["prev_qvel"].numpy(), qvel)
        actions = _smooth(np.random.default_rng(seed), NUM_ENVS, STEPS, BODIES[loco][2]).astype(np.float32)
        outputs = []
        for t in range(STEPS):
            got = env.step(torch.from_numpy(actions[:, t]), frames=None)
            outputs.append(
                (
                    _joined(got["state"], BODIES[loco][0]),
                    _joined(got["state"], BODIES[loco][1]),
                    got["reward"].numpy(),
                    got["terminated"].numpy(),
                    got["success"].numpy(),
                )
            )
        # Each OGBench maze runs alone, so NumPy's global RNG is its own, as the row's copy is in the State.
        for i in range(NUM_ENVS):
            ref = _make_maze(loco, maze)
            try:
                np.random.seed(seed + i)
                ref.reset(seed=seed + i)
                ref.set_state(qpos[i], qvel[i])
                assert np.array_equal(snv.get_field(state, "task/goal_pos")[i].numpy(), ref.model.geom("target").pos)
                for t in range(STEPS):
                    _, reward, terminated, _, step_info = ref.step(actions[i, t])
                    q, v, r, done, success = outputs[t]
                    assert np.array_equal(q[i], ref.data.qpos), (i, t)
                    assert np.array_equal(v[i], ref.data.qvel), (i, t)
                    assert float(r[i]) == reward, (i, t)
                    assert bool(done[i]) == bool(terminated), (i, t)
                    assert bool(success[i]) == bool(step_info["success"]), (i, t)
            finally:
                ref.close()


@pytest.mark.parametrize("loco,maze,name", CASES)
def test_one_row_and_partial_resets_take_the_source_state(loco, maze, name):
    qpos, qvel = _source_states(loco, maze, (7, 8, 9))
    with snv.make(name, num_envs=NUM_ENVS, device="cpu", seed=0) as env:
        state = env.reset(seed=3, options={"qpos": qpos, "qvel": qvel})
        shared = env.reset(seed=3, options={"qpos": qpos[1], "qvel": torch.from_numpy(qvel[1])})
        assert np.array_equal(_joined(shared, BODIES[loco][0]), np.broadcast_to(qpos[1], qpos.shape))
        again = env.reset(seed=3, options={"qpos": qpos, "qvel": qvel}, rows=[2])
        assert_same_state(again[2:3], state[2:3])
        assert_same_state(again[:2], shared[:2])


def test_source_state_options_are_checked():
    with snv.make("AntMazeMediumNavigate", num_envs=2, device="cpu", seed=0) as env:
        before = env.reset(seed=1)
        qpos, qvel = np.zeros(15), np.zeros(14)
        qpos[3] = 1.0
        with pytest.raises(ValueError, match="needs the reset options"):
            env.reset(options={"qpos": qpos})
        with pytest.raises(ValueError, match="15 finite numbers"):
            env.reset(options={"qpos": np.zeros(14), "qvel": qvel})
        with pytest.raises(ValueError, match="14 finite numbers"):
            env.reset(options={"qpos": qpos, "qvel": np.zeros((3, 14))})
        with pytest.raises(ValueError):
            env.reset(options={"qpos": np.full(15, np.nan), "qvel": qvel})
        assert_same_state(env.get_state(), before)


@pytest.mark.parametrize("loco,maze", [("point", "teleport"), ("ant", "medium")])
def test_every_cpu_adapter_starts_from_the_source_state(loco, maze):
    """The per-environment OGBench objects and the ``mujoco.batch`` adapter agree after the start and its steps."""
    qpos, qvel = _source_states(loco, maze, (11, 12))
    source = OGBMazeAdapter(2, seed=5, loco=loco, maze=maze)
    batch = OGBMazeBatchAdapter(2, seed=5, loco=loco, maze=maze)
    try:
        a = start_from(source, source.reset(5), loco, qpos, qvel)
        b = start_from(batch, batch.reset(5), loco, qpos, qvel)
        assert_same_state(b, a)
        actions = _smooth(np.random.default_rng(2), 2, 40, BODIES[loco][2]).astype(np.float32)
        for t in range(40):
            assert_same_state(batch.step(actions[:, t]), source.step(actions[:, t]))
    finally:
        source.close()
        batch.close()

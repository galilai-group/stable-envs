"""The cube pose leaves of ``OGBCube`` and ``OGBScene``: the cube start and target of a data-collection reset.

A placed reset is compared with OGBench's own data-collection reset of the same seed, with the same poses written
into it, over a rollout of at least 200 steps: the physics bit for bit, and reward, success and termination at
every step.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("ogbench")

from ogbench.manipspace import lie

import stable_envs as snv
from stable_envs.envs.ogbench.simulation.compatibility import CUBE_POSE, TARGET_TASKS
from stable_envs.envs.ogbench.simulation.manipulation import OGBManipulationAdapter, site_ids
from stable_envs.envs.ogbench.simulation.manipulation_process import OGBManipulationProcessAdapter
from tests.helpers.reference.ogbench_source_reset import make
from tests.helpers.reference.semantics import assert_same_state

pytestmark = pytest.mark.unit

FAMILIES = (pytest.param("Cube", id="OGBCube"), pytest.param("Scene", id="OGBScene"))
COLLECT = {"mode": "data_collection"}
STEPS = 300
NUM_ENVS = 4
# One start and one target per row, inside OGBench's sampling ranges of each family.
POSES = {
    "Cube": {
        "cube.start_position": np.array([[[0.32, -0.25]], [[0.40, 0.10]], [[0.52, 0.27]], [[0.45, -0.05]]]),
        "cube.start_yaw": np.array([[0.3], [2.0], [5.5], [4.0]]),
        "cube.goal_position": np.array([[[0.50, 0.20]], [[0.33, -0.20]], [[0.31, 0.0]], [[0.54, -0.28]]]),
        "cube.goal_yaw": np.array([[1.0], [0.7], [6.0], [3.1]]),
    },
    "Scene": {
        "cube.start_position": np.array([[[0.31, -0.06]], [[0.40, 0.10]], [[0.44, 0.17]], [[0.36, 0.02]]]),
        "cube.start_yaw": np.array([[0.3], [2.0], [5.5], [4.0]]),
        "cube.goal_position": np.array([[[0.44, 0.15]], [[0.32, -0.05]], [[0.38, 0.12]], [[0.42, -0.02]]]),
        "cube.goal_yaw": np.array([[1.0], [0.7], [6.0], [3.1]]),
    },
}


def _env(family, num_envs=NUM_ENVS, seed=21, **kwargs):
    return snv.make(f"OGB{family}", num_envs=num_envs, device="cpu", seed=seed, **kwargs)


def _field(state, name, i):
    return snv.get_field(state, name)[i].numpy()


def _quat(yaw):
    return np.asarray(lie.SO3.from_z_radians(float(yaw)).wxyz)


def _addresses(env):
    meta = env._simulator._meta
    return int(meta.model.joint("object_joint_0").qposadr[0]), int(meta._cube_target_mocap_ids[0])


def _check_poses(env, state, values, rows):
    """The cube and target of ``rows`` in the State and in ``source_info`` hold ``values`` (one entry per row)."""
    cube, mocap = _addresses(env)
    info = env.source_info(state)
    for i in rows:
        start = np.array([*values["cube.start_position"][i, 0], 0.02])
        goal = np.array([*values["cube.goal_position"][i, 0], 0.02])
        qpos = _field(state, "physics/qpos", i)
        assert np.array_equal(qpos[cube : cube + 3], start), i
        assert np.array_equal(qpos[cube + 3 : cube + 7], _quat(values["cube.start_yaw"][i, 0])), i
        assert np.array_equal(_field(state, "physics/mocap_pos", i).reshape(-1, 3)[mocap], goal), i
        quat = _field(state, "physics/mocap_quat", i).reshape(-1, 4)[mocap]
        assert np.array_equal(quat, _quat(values["cube.goal_yaw"][i, 0])), i
        assert int(_field(state, "task/target/task", i)[0]) == TARGET_TASKS.index("cube"), i
        assert np.array_equal(info["privileged/block_0_pos"][i].numpy(), start), i
        assert np.array_equal(info["privileged/target_block_pos"][i].numpy(), goal), i
        for key, leaf in (("block_0_yaw", "cube.start_yaw"), ("target_block_yaw", "cube.goal_yaw")):
            yaw = float(info[f"privileged/{key}"][i])
            assert np.isclose(np.angle(np.exp(1j * (yaw - values[leaf][i, 0]))), 0.0, atol=1e-12), (i, key)
        for path, value in values.items():
            assert np.array_equal(_field(state, "variation/current/" + path.replace(".", "/"), i), value[i]), path


class _Targets:
    """Scene's targets of another task, kept across OGBench's draw as the environment keeps them."""

    def __init__(self, ref):
        self.values = (
            ref._target_button,
            np.array(ref._target_button_states).copy(),
            ref._target_drawer_pos,
            ref._target_window_pos,
            ref.model.site("drawer_handle_center_target").pos.copy(),
            ref.model.site("window_handle_center_target").pos.copy(),
        )

    def restore(self, ref):
        button, states, drawer, window, drawer_site, window_site = self.values
        ref._target_button, ref._target_button_states = button, states
        ref._target_drawer_pos, ref._target_window_pos = drawer, window
        ref.model.site("drawer_handle_center_target").pos[:] = drawer_site
        ref.model.site("window_handle_center_target").pos[:] = window_site


def _place(ref, family, values, i):
    """Write row ``i`` of ``values`` into OGBench after its data-collection reset, then end the reset as OGBench does."""
    joint = ref.data.joint("object_joint_0")
    joint.qpos[:3] = (*values["cube.start_position"][i, 0], 0.02)
    joint.qpos[3:] = lie.SO3.from_z_radians(float(values["cube.start_yaw"][i, 0])).wxyz.tolist()
    mocap = ref._cube_target_mocap_ids[0]
    ref.data.mocap_pos[mocap] = (*values["cube.goal_position"][i, 0], 0.02)
    ref.data.mocap_quat[mocap] = lie.SO3.from_z_radians(float(values["cube.goal_yaw"][i, 0])).wxyz.tolist()
    ref.pre_step()
    mujoco.mj_forward(ref.model, ref.data)
    ref.post_step()
    ref._success = False


def _refs(family, seeds, values):
    """OGBench data-collection environments reset as the batch rows, with the poses of ``values`` written in."""
    refs, moved = [], 0
    for i, seed in enumerate(seeds):
        ref = make(family, seed, **COLLECT)
        ref.family = family
        # The environment's construction reset with the same seed comes first, as in the batch.
        ref.reset(seed=seed)
        kept = _Targets(ref) if family == "Scene" else None
        ref.reset(seed=seed)
        if family == "Scene" and ref._target_task != "cube":
            kept.restore(ref)
            ref._target_task, ref._target_block = "cube", 0
            moved += 1
        _place(ref, family, values, i)
        refs.append(ref)
    return refs, moved


def _check_row(state, ref, i):
    for name in ("qpos", "qvel", "mocap_pos", "mocap_quat", "ctrl"):
        assert np.array_equal(_field(state, f"physics/{name}", i), getattr(ref.data, name).ravel()), name
    pos, rot = site_ids(ref)
    assert np.array_equal(_field(state, "controller/site_xpos", i).reshape(-1, 3), ref.data.site_xpos[pos])
    assert np.array_equal(_field(state, "controller/site_xmat", i).reshape(-1, 9), ref.data.site_xmat[rot])
    assert np.array_equal(_field(state, "output/prev_qpos", i), ref._prev_qpos)
    assert bool(_field(state, "task/success", i)[0]) == bool(ref._success)
    assert int(_field(state, "task/target/task", i)[0]) == TARGET_TASKS.index(str(ref._target_task))
    if ref.family == "Scene":
        for name in ("cur_button_states", "target_button_states"):
            assert np.array_equal(_field(state, f"scene/{name}", i), getattr(ref, "_" + name)), name
        assert float(_field(state, "scene/target_drawer_pos", i)[0]) == ref._target_drawer_pos
        assert float(_field(state, "scene/target_window_pos", i)[0]) == ref._target_window_pos


def _oracle(ref):
    from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle

    oracle = CubeMarkovOracle(env=ref)
    oracle.reset(None, ref.compute_ob_info())
    return oracle


def _rollout(env, refs, steps=STEPS):
    """Drive each row to its target with OGBench's cube oracle; return the success count per row."""
    oracles = [_oracle(ref) for ref in refs]
    successes = np.zeros(len(refs), int)
    for _ in range(steps):
        actions = np.stack([o.select_action(None, ref.compute_ob_info()) for o, ref in zip(oracles, refs)])
        actions = actions.astype(np.float32)
        got = env.step(torch.from_numpy(actions), frames=None)
        for i, ref in enumerate(refs):
            _, reward, terminated, truncated, info = ref.step(actions[i])
            assert float(got["reward"][i]) == reward, i
            assert bool(got["success"][i]) == bool(info["success"]), i
            assert bool(got["terminated"][i]) == bool(terminated), i
            assert bool(got["truncated"][i]) == bool(truncated), i
            assert np.array_equal(_field(got["state"], "physics/qpos", i), ref.data.qpos), i
            assert np.array_equal(_field(got["state"], "physics/mocap_pos", i), ref.data.mocap_pos.ravel()), i
            successes[i] += bool(info["success"])
    return successes


def _close(env, refs):
    env.close()
    for ref in refs:
        ref.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_pose_leaves_place_the_cube_and_the_target(family):
    """Set leaves give the cube start and target in the State and in ``source_info``; OGBench agrees for 300 steps."""
    values = POSES[family]
    env = _env(family, **COLLECT)
    refs, moved = _refs(family, range(21, 21 + NUM_ENVS), values)
    try:
        state = env.reset(seed=21, options={"variation_values": values})
        _check_poses(env, state, values, range(NUM_ENVS))
        for i, ref in enumerate(refs):
            _check_row(state, ref, i)
        if family == "Scene":
            # The seed gives at least one row whose drawn target was not the cube.
            assert moved > 0
        successes = _rollout(env, refs)
        assert successes.any()
    finally:
        _close(env, refs)


@pytest.mark.parametrize("family", FAMILIES)
def test_drawn_pose_leaves_place_the_cube_and_the_target(family):
    """Leaves that ``variation`` draws hold the values the reset uses."""
    with _env(family, **COLLECT) as env:
        state = env.reset(seed=4, options={"variation": list(CUBE_POSE)})
        values = {
            path: _field_rows(state, "variation/current/" + path.replace(".", "/"), NUM_ENVS) for path in CUBE_POSE
        }
        for path, value in values.items():
            assert len({tuple(row.ravel().tolist()) for row in value}) == NUM_ENVS, path
        _check_poses(env, state, values, range(NUM_ENVS))


def _field_rows(state, name, num_envs):
    return np.stack([_field(state, name, i) for i in range(num_envs)])


@pytest.mark.parametrize("family", FAMILIES)
def test_unplaced_values_keep_the_ogbench_draws(family):
    """A reset that places one value keeps OGBench's draws of the others, and of the next resets."""
    values = POSES[family]
    with _env(family, **COLLECT) as a, _env(family, **COLLECT) as b:
        default = a.reset(seed=9)
        start = b.reset(seed=9, options={"variation_values": {"cube.start_position": values["cube.start_position"]}})
        cube, mocap = _addresses(a)
        for i in range(NUM_ENVS):
            qpos = _field(start, "physics/qpos", i)
            assert np.array_equal(qpos[cube : cube + 2], values["cube.start_position"][i, 0])
            assert np.array_equal(qpos[cube + 3 : cube + 7], _field(default, "physics/qpos", i)[cube + 3 : cube + 7])
            for name in ("physics/mocap_pos", "physics/mocap_quat", "task/target/task"):
                assert np.array_equal(_field(start, name, i), _field(default, name, i)), name
        # The generators advanced as in the default reset, so the next unseeded resets are equal.
        assert_same_state(a.reset(), b.reset())


@pytest.mark.parametrize("family", FAMILIES)
def test_set_variation_places_the_next_resets(family):
    values = POSES[family]
    with _env(family, **COLLECT) as env:
        env.set_variation({path: value for path, value in values.items()})
        state = env.reset(seed=2)
        _check_poses(env, state, values, range(NUM_ENVS))
        # The State restores the placed episode.
        with _env(family, seed=0, **COLLECT) as other:
            other.set_state(state)
            assert_same_state(other.get_state(), state)


@pytest.mark.parametrize("family", FAMILIES)
def test_worker_processes_place_the_cube(family):
    values = {path: value[:2] for path, value in POSES[family].items()}
    options = {"variation_values": values}
    local = OGBManipulationAdapter(family, 2, seed=5, config=COLLECT)
    remote = OGBManipulationProcessAdapter(family, 2, seed=5, processes=2, config=COLLECT)
    try:
        assert_same_state(remote.reset(5, options), local.reset(5, options))
    finally:
        local.close()
        remote.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_task_mode_refuses_the_pose_leaves(family):
    values = POSES[family]
    with _env(family) as env:
        before = env.reset(seed=1)
        for path in CUBE_POSE:
            with pytest.raises(ValueError, match="data_collection"):
                env.reset(seed=1, options={"variation": [path]})
            with pytest.raises(ValueError, match="task_info or qpos"):
                env.reset(seed=1, options={"variation_values": {path: values[path]}})
        assert_same_state(env.get_state(), before)
        # set_variation keeps the values, and the task still sets the cube start and goal.
        env.set_variation(values)
        placed = env.reset(seed=1)
        for name in ("physics/qpos", "physics/mocap_pos", "physics/mocap_quat"):
            assert torch.equal(snv.get_field(placed, name), snv.get_field(before, name)), name
        # The default values place nothing, so a recorded variation anchor restores.
        defaults = {path: env.variation_space._walk(path).init_value for path in CUBE_POSE}
        state = env.reset(seed=1, options={"variation_values": defaults})
        assert torch.equal(snv.get_field(state, "physics/qpos"), snv.get_field(before, "physics/qpos"))

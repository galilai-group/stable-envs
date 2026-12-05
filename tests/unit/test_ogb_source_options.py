"""OGBench's constructor arguments, per-row seeds and per-row reset options of ``OGBCube`` and ``OGBScene``.

Each case runs OGBench's own environment with the same arguments and compares the reset, then a rollout of at
least 200 steps: the physics bit for bit, and reward, success and termination at every step.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

pytest.importorskip("ogbench")

import stable_envs as snv
from stable_envs.envs.ogbench.simulation.compatibility import TARGET_TASKS
from stable_envs.envs.ogbench.simulation.manipulation import OGBManipulationAdapter, site_ids
from stable_envs.envs.ogbench.simulation.manipulation_process import OGBManipulationProcessAdapter
from tests.helpers.reference.ogbench_source_reset import make
from tests.helpers.reference.semantics import assert_same_state

pytestmark = pytest.mark.unit

# Ids name the registered class, so --env-affinity runs these tests on the worker that holds its caches.
FAMILIES = (pytest.param("Cube", id="OGBCube"), pytest.param("Scene", id="OGBScene"))
STEPS = 200


def _env(family, num_envs, seed, **kwargs):
    return snv.make(f"OGB{family}", num_envs=num_envs, device="cpu", seed=seed, **kwargs)


def _field(state, name, i):
    return snv.get_field(state, name)[i].numpy()


def _check_row(state, ref, i):
    """Row ``i`` of a State against the OGBench environment ``ref``: physics, caches and Scene buttons."""
    for name in ("qpos", "qvel", "mocap_pos", "mocap_quat", "ctrl"):
        assert np.array_equal(_field(state, f"physics/{name}", i), getattr(ref.data, name).ravel()), name
    pos, rot = site_ids(ref)
    assert np.array_equal(_field(state, "controller/site_xpos", i).reshape(-1, 3), ref.data.site_xpos[pos])
    assert np.array_equal(_field(state, "controller/site_xmat", i).reshape(-1, 9), ref.data.site_xmat[rot])
    assert np.array_equal(_field(state, "output/prev_qpos", i), ref._prev_qpos)
    assert bool(_field(state, "task/success", i)[0]) == bool(ref._success)
    if ref.family == "Scene":
        assert np.array_equal(_field(state, "scene/cur_button_states", i), ref._cur_button_states)
        assert np.array_equal(_field(state, "scene/target_button_states", i), ref._target_button_states)


def _refs(family, seeds, **kwargs):
    refs = []
    for seed in seeds:
        ref = make(family, seed, **kwargs)
        ref.family = family
        refs.append(ref)
    return refs


def _rollout(env, refs, rng, steps=STEPS, scale=0.6, policy=None):
    """Step ``env`` and the OGBench environments with the same actions; return the success count per row."""
    successes = np.zeros(len(refs), int)
    for _ in range(steps):
        if policy is None:
            actions = rng.uniform(-scale, scale, (len(refs), 5)).astype(np.float32)
        else:
            actions = np.stack([policy(i, ref) for i, ref in enumerate(refs)]).astype(np.float32)
        got = env.step(torch.from_numpy(actions))
        for i, ref in enumerate(refs):
            _, reward, terminated, truncated, info = ref.step(actions[i])
            assert float(got["reward"][i]) == reward, i
            assert bool(got["success"][i]) == bool(info["success"]), i
            assert bool(got["terminated"][i]) == bool(terminated), i
            assert bool(got["truncated"][i]) == bool(truncated), i
            assert np.array_equal(_field(got["state"], "physics/qpos", i), ref.data.qpos), i
            successes[i] += bool(info["success"])
    return successes


def _close(env, refs):
    env.close()
    for ref in refs:
        ref.close()


def _task_at_start(env, family, task_id):
    """OGBench's task ``task_id`` with the goal at the start, so that the cube reaches it at once."""
    info = env._simulator._meta.task_infos[task_id - 1]
    if family == "Cube":
        return {"task_name": "start", "init_xyzs": info["init_xyzs"].copy(), "goal_xyzs": info["init_xyzs"].copy()}
    init = {key: np.array(value) if isinstance(value, np.ndarray) else value for key, value in info["init"].items()}
    return {"task_name": "start", "init": init, "goal": {**init, "button_states": init["button_states"].copy()}}


# Per-row seeds.


@pytest.mark.parametrize("family", FAMILIES)
def test_a_row_seed_resets_the_row_as_a_fresh_reset_with_that_seed(family):
    env, fresh = _env(family, 3, 0), _env(family, 1, 0)
    try:
        env.reset(seed=1)
        before = env.step(torch.full((3, 5), 0.2))["state"]
        state = env.reset(seed=np.array([0, 40, 0]), rows=[1])
        assert_same_state(state[1:2], fresh.reset(seed=40))
        assert_same_state(state[[0, 2]], before[[0, 2]])
        # An int seed keeps row i = seed + i.
        assert_same_state(env.reset(seed=7)[2:3], fresh.reset(seed=9))
        state = env.reset(seed=np.array([5, 9, 5]))
        assert_same_state(state[0:1], state[2:3])
        assert_same_state(state[1:2], fresh.reset(seed=9))
        with pytest.raises(ValueError):
            env.reset(seed=np.array([1, -2, 3]))
    finally:
        env.close()
        fresh.close()


@pytest.mark.parametrize("family", FAMILIES)
def test_row_seeds_reach_the_worker_processes(family):
    local = OGBManipulationAdapter(family, 3, seed=17)
    remote = OGBManipulationProcessAdapter(family, 3, seed=17, processes=2)
    try:
        seeds = np.array([4, 2**40, 4])
        assert_same_state(remote.reset(seeds), local.reset(seeds))
        with pytest.raises(ValueError):
            remote.reset(np.array([1, 2]))
    finally:
        remote.close()
        local.close()


# Per-row reset options.


def _source_states(family, seeds, steps=30):
    """``(qpos, qvel, button_states)`` of OGBench environments after a short random rollout."""
    out = []
    for seed in seeds:
        ref = make(family, seed)
        ref.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            ref.step(rng.uniform(-1, 1, 5).astype(np.float32))
        buttons = np.asarray(getattr(ref, "_cur_button_states", np.zeros(0, np.int64))).copy()
        if family == "Scene":
            buttons = 1 - buttons
        out.append((ref.data.qpos.copy(), ref.data.qvel.copy(), buttons))
        ref.close()
    return out


@pytest.mark.parametrize("family", FAMILIES)
def test_a_reset_from_source_states_follows_ogbench_set_state(family):
    """``qpos``/``qvel`` (and Scene ``button_states``) per row: OGBench's ``set_state`` after the reset's task."""
    sources = _source_states(family, (31, 32))
    options = {"qpos": np.stack([s[0] for s in sources]), "qvel": np.stack([s[1] for s in sources])}
    if family == "Scene":
        options["button_states"] = np.stack([s[2] for s in sources])
    env, refs = _env(family, 2, 11), _refs(family, (11, 12))
    try:
        state = env.reset(seed=11, options=options)
        for i, ref in enumerate(refs):
            ref.reset(seed=11 + i)
            if family == "Scene":
                ref.set_state(*sources[i])
            else:
                ref.set_state(*sources[i][:2])
            ref.pre_step()
            mujoco.mj_forward(ref.model, ref.data)
            ref.post_step()
            ref._success = False
            mujoco.mj_forward(ref.model, ref.data)
            _check_row(state, ref, i)
            assert int(_field(state, "task/id", i)[0]) == ref.cur_task_id
        _rollout(env, refs, np.random.default_rng(0))
        # The State restores and the options hold for one batch row too.
        again = env.reset(seed=11, options=options, rows=[1])
        assert_same_state(again[1:2], state[1:2])
    finally:
        _close(env, refs)


@pytest.mark.parametrize("family", FAMILIES)
def test_source_state_options_are_checked(family):
    with _env(family, 2, 0) as env:
        nq, nv = env._simulator._meta.model.nq, env._simulator._meta.model.nv
        qpos = np.asarray(env._simulator._meta.data.qpos).copy()
        with pytest.raises(ValueError, match="needs the reset options"):
            env.reset(options={"qpos": qpos})
        with pytest.raises(ValueError):
            env.reset(options={"qpos": np.zeros(nq + 1), "qvel": np.zeros(nv), "button_states": np.zeros(2)})
        if family == "Cube":
            with pytest.raises(ValueError):
                env.reset(options={"qpos": qpos, "qvel": np.zeros(nv), "button_states": np.zeros(2)})
        else:
            with pytest.raises(ValueError, match="0 or 1"):
                env.reset(options={"qpos": qpos, "qvel": np.zeros(nv), "button_states": np.array([2, 0])})
        bad = qpos.copy()
        cube = int(env._simulator._meta.model.joint("object_joint_0").qposadr[0])
        bad[cube + 3 : cube + 7] = 2.0
        extra = {"button_states": np.zeros(2, np.int64)} if family == "Scene" else {}
        with pytest.raises(ValueError, match="quaternion"):
            env.reset(options={"qpos": bad, "qvel": np.zeros(nv), **extra})


@pytest.mark.parametrize("family", FAMILIES)
def test_task_info_and_task_id_per_row_follow_ogbench(family):
    env, refs = _env(family, 2, 3), _refs(family, (3, 4))
    try:
        infos = [_task_at_start(env, family, 2), env._simulator._meta.task_infos[4]]
        state = env.reset(seed=3, options={"task_info": infos})
        for i, ref in enumerate(refs):
            ref.reset(seed=3 + i, options={"task_info": infos[i]})
            _check_row(state, ref, i)
            assert int(_field(state, "task/id", i)[0]) == -1
        assert np.array_equal(env.source_info(state)["goal"][0].numpy(), refs[0]._cur_goal_ob)
        successes = _rollout(env, refs, np.random.default_rng(1), scale=0.2)
        assert successes[0] > 0
        # One dictionary whose arrays have a leading batch axis gives the same rows.
        stacked = {
            key: np.stack([info[key] for info in infos]) if isinstance(infos[0][key], np.ndarray) else infos[0][key]
            for key in infos[0]
        }
        if family == "Scene":
            stacked = {
                "task_name": "stacked",
                **{
                    phase: {key: np.stack([np.asarray(info[phase][key]) for info in infos]) for key in infos[0][phase]}
                    for phase in ("init", "goal")
                },
            }
        a = env.reset(seed=3, options={"task_info": infos})
        b = env.reset(seed=3, options={"task_info": stacked})
        for name in ("physics/qpos", "physics/mocap_pos", "task/goal_observation"):
            assert torch.equal(snv.get_field(a, name), snv.get_field(b, name)), name
        state = env.reset(seed=8, options={"task_id": [2, 4]})
        assert snv.get_field(state, "task/id")[:, 0].tolist() == [2, 4]
        for i, ref in enumerate(refs):
            ref.reset(seed=8 + i, options={"task_id": (2, 4)[i]})
            _check_row(state, ref, i)
        _rollout(env, refs, np.random.default_rng(2))
    finally:
        _close(env, refs)


# Constructor arguments.


def _oracle(env):
    from ogbench.manipspace.oracles.markov.button_markov import ButtonMarkovOracle
    from ogbench.manipspace.oracles.markov.cube_markov import CubeMarkovOracle
    from ogbench.manipspace.oracles.markov.drawer_markov import DrawerMarkovOracle
    from ogbench.manipspace.oracles.markov.window_markov import WindowMarkovOracle

    kind = {"cube": CubeMarkovOracle, "button": ButtonMarkovOracle}
    kind.update(drawer=DrawerMarkovOracle, window=WindowMarkovOracle)
    oracle = kind[str(env._target_task)](env=env)
    oracle.reset(None, env.compute_ob_info())
    return oracle


@pytest.mark.parametrize("family", FAMILIES)
def test_data_collection_mode_follows_ogbench(family):
    """``mode="data_collection"``: OGBench's random start, the target drawn at reset, and target-only success."""
    env, refs = _env(family, 3, 5, mode="data_collection"), _refs(family, (5, 6, 7), mode="data_collection")
    try:
        state = env.reset(seed=5)
        assert snv.get_field(state, "task/mode").all()
        assert (snv.get_field(state, "task/id") == -1).all()
        for i, ref in enumerate(refs):
            # The environment's construction reset with the same seed: a data-collection reset keeps the targets
            # that the draw of the reset before left.
            ref.reset(seed=5 + i)
            ref.reset(seed=5 + i)
            _check_row(state, ref, i)
            assert int(_field(state, "task/target/task", i)[0]) == TARGET_TASKS.index(str(ref._target_task))
            assert int(_field(state, "task/target/block", i)[0]) == int(ref._target_block)
        info = env.source_info(state)
        assert info["goal"].isnan().all()
        want = refs[0].compute_ob_info()
        for key, value in want.items():
            if key.startswith("privileged/target") and key != "privileged/target_task":
                assert np.array_equal(info[key][0].numpy(), np.asarray(value)), key
        assert np.array_equal(info["observation"][0].numpy(), refs[0].compute_observation())
        with pytest.raises(ValueError):
            env.goal_render_state(state)
        with pytest.raises(ValueError, match="data_collection"):
            env.reset(options={"task_id": 2})
        oracles = [_oracle(ref) for ref in refs]
        successes = _rollout(
            env,
            refs,
            None,
            steps=300,
            policy=lambda i, ref: oracles[i].select_action(None, ref.compute_ob_info()),
        )
        assert successes.any()
        # A data-collection State restores, and set_task draws a new target in this mode too.
        restored = OGBManipulationAdapter(family, 3, seed=0, config={"mode": "data_collection"})
        try:
            current = env.get_state()
            restored.set_state(current)
            assert_same_state(restored.get_state(), current)
        finally:
            restored.close()
        env.set_task([1], seed=[3])
    finally:
        _close(env, refs)
    with pytest.raises(ValueError, match="reward_task_id"):
        _env(family, 1, 0, mode="data_collection", reward_task_id=2)


CONFIGS = [
    pytest.param({"success_timing": "pre", "permute_blocks": False}, id="pre"),
    pytest.param({"success_timing": "pre", "permute_blocks": False, "reward_task_id": 2}, id="singletask"),
    pytest.param({"terminate_at_goal": False}, id="no-termination"),
    pytest.param({"use_oracle_rep": True}, id="oracle-goal"),
    pytest.param({"physics_timestep": 0.0025, "control_timestep": 0.05}, id="timestep"),
]


@pytest.mark.parametrize("config", CONFIGS)
@pytest.mark.parametrize("family", FAMILIES)
def test_constructor_arguments_follow_ogbench(family, config):
    """The batch, the per-environment OGBench objects and OGBench itself agree over a rollout."""
    config = dict(config)
    reward_task_id = config.pop("reward_task_id", None)
    env = _env(family, 2, 9, reward_task_id=reward_task_id, **config)
    refs = _refs(family, (9, 10), reward_task_id=reward_task_id, **config)
    objects = OGBManipulationAdapter(family, 2, seed=9, reward_task_id=reward_task_id, config=config)
    try:
        options = {} if reward_task_id else {"task_info": [_task_at_start(env, family, 3)] * 2}
        state = env.reset(seed=9, options=options)
        objects.reset(9, options)
        assert_same_state(state, objects.get_state())
        goal = env.source_info(state)["goal"]
        for i, ref in enumerate(refs):
            ref.reset(seed=9 + i, options={"task_info": options["task_info"][i]} if options else None)
            _check_row(state, ref, i)
            assert np.array_equal(goal[i].numpy(), ref._cur_goal_ob)
        rng = np.random.default_rng(4)
        successes, terminated = 0, False
        for _ in range(STEPS):
            actions = rng.uniform(-0.2, 0.2, (2, 5)).astype(np.float32)
            got, want = env.step(torch.from_numpy(actions)), objects.step(actions)
            assert_same_state(got["state"], want["state"])
            for key in ("reward", "success", "terminated", "truncated"):
                assert torch.equal(got[key], want[key]), key
            for i, ref in enumerate(refs):
                _, reward, done, _, info = ref.step(actions[i])
                assert float(got["reward"][i]) == reward
                assert bool(got["success"][i]) == bool(info["success"])
                assert bool(got["terminated"][i]) == bool(done)
                assert np.array_equal(_field(got["state"], "physics/qpos", i), ref.data.qpos)
            successes += int(got["success"].sum())
            terminated |= bool(got["terminated"].any())
        if not reward_task_id:
            assert successes > 0
            assert terminated == config.get("terminate_at_goal", True)
    finally:
        objects.close()
        _close(env, refs)


@pytest.mark.parametrize("family", FAMILIES)
def test_unsupported_source_options_raise(family):
    other = "double" if family == "Cube" else "single"
    with pytest.raises(NotImplementedError, match="not supported yet"):
        _env(family, 1, 0, env_type=other)
    with pytest.raises(ValueError):
        _env(family, 1, 0, mode="eval")
    with pytest.raises(ValueError):
        _env(family, 1, 0, success_timing="mid")
    with pytest.raises(ValueError, match="multiple"):
        _env(family, 1, 0, physics_timestep=0.003, control_timestep=0.05)
    with _env(family, 2, 0) as env:
        env.reset(seed=0)
        with pytest.raises(NotImplementedError, match="p_stack"):
            env.set_task([0], options={"p_stack": 0.5})

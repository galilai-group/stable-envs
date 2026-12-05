"""The OGBench maze task arguments, ``task_info``, per-row seeds, ``source_info`` and ``ob_type``.

Every check compares a maze class with the official ogbench env given the same argument, option or seed.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("ogbench")

import stable_envs as se
from stable_envs import get_field, set_field
from stable_envs.envs.ogbench import maze as MAZE
from tests.helpers.reference.ogbench_maze_semantics import OGBMazeReference
from tests.helpers.reference.semantics import _step_without_pixels, check_step_matches_reference, compare_state

pytestmark = pytest.mark.integration

#: One cell per body; the point cell has the teleport maze.
CELLS = ("PointMazeTeleportNavigate", "AntMazeMediumNavigate", "HumanoidMazeMediumNavigate")
TASK_ARGUMENTS = (
    dict(terminate_at_goal=False),
    dict(add_noise_to_goal=False, success_timing="pre"),
    dict(reward_task_id=0),
    dict(reward_task_id=4, add_noise_to_goal=False, success_timing="pre", terminate_at_goal=False),
)
STEPS = 200


def _pair(cell, batch, seed=0, **kwargs):
    cls = se.registry.REGISTRY[cell]
    env = se.make(cell, num_envs=batch, device="cpu", seed=seed, **kwargs)
    ref = OGBMazeReference(batch, seed, loco=cls.LOCO, maze=cls.MAZE, source="ogbench", env_kwargs=kwargs)
    return cls, env, ref


def _actions(seed, batch, dim, steps=STEPS):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, (batch, dim))
    t = np.arange(steps)[:, None, None]
    smooth = np.sin(0.05 * t + phase) + 0.3 * rng.standard_normal((steps, batch, dim))
    return np.clip(smooth, -1, 1).astype(np.float32)


def _at_goal(state, rows):
    """``state`` with the bodies of ``rows`` on their goal."""
    state = state.clone()
    position = get_field(state, "root/position").clone()
    position[rows, :2] = get_field(state, "task/goal_pos")[rows, :2]
    set_field(state, "root/position", position)
    return state


@pytest.mark.parametrize("arguments", TASK_ARGUMENTS, ids=lambda a: ",".join(f"{k}={v}" for k, v in a.items()))
@pytest.mark.parametrize("cell", CELLS)
def test_task_arguments_match_the_official_env(cell, arguments):
    cls, env, ref = _pair(cell, 2, **arguments)
    try:
        with env:
            compare_state(env.reset(seed=3), ref.reset(seed=3))
            check_step_matches_reference(env, ref, _actions(3, 2, cls.action_dim))
            # Reach the goal in one environment: the reward, success and termination of the arguments.
            goal = _at_goal(env.get_state(), [0])
            env.set_state(goal)
            ref.set_state(goal)
            zero = np.zeros((2, cls.action_dim), np.float32)
            steps = check_step_matches_reference(env, ref, [zero] * 3)
            assert len(steps) == 3
            got = _step_without_pixels(env, zero)
            compare_state(got, ref.step(zero))
            single = arguments.get("reward_task_id") is not None
            assert got["reward"][1].item() == (-1.0 if single else 0.0)
            terminate = arguments.get("terminate_at_goal", True)
            assert got["terminated"][1].item() is False and got["success"][1].item() == 0.0
            if got["success"][0].item():
                assert got["reward"][0].item() == (0.0 if single else 1.0)
                assert got["terminated"][0].item() is terminate
            # An unseeded reset, and a task_id option, which a single-task env ignores as OGBench does.
            compare_state(env.reset(), ref.reset())
            ref.options = {"task_id": 2}
            got = env.reset(options={"task_id": 2})
            compare_state(got, ref.reset())
            if single:
                assert (get_field(got, "task/id") == (arguments["reward_task_id"] or 1)).all()
            check_step_matches_reference(env, ref, _actions(4, 2, cls.action_dim, 20))
    finally:
        ref.close()


@pytest.mark.parametrize(
    "bad",
    [
        dict(terminate_at_goal=1),
        dict(add_noise_to_goal="yes"),
        dict(success_timing="during"),
        dict(reward_task_id=6),
        dict(reward_task_id=-1),
        dict(reward_task_id=True),
        dict(reward_task_id=1.0),
    ],
)
def test_bad_task_arguments_are_refused(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        se.make("PointMazeMediumNavigate", num_envs=1, device="cpu", **bad)


def _cells(ref, batch):
    """A start of one task and a goal of another, for each environment."""
    infos = ref.envs[0].env.task_infos
    return [
        {"init_ij": infos[i % len(infos)]["init_ij"], "goal_ij": infos[(i + 2) % len(infos)]["goal_ij"]}
        for i in range(batch)
    ]


@pytest.mark.parametrize("cell", CELLS)
def test_task_info_matches_the_official_env(cell):
    batch = 3
    cls, env, ref = _pair(cell, batch)
    try:
        with env:
            cells = _cells(ref, batch)
            ref.options = [{"task_info": c} for c in cells]
            got = env.reset(seed=7, options={"task_info": cells})
            compare_state(got, ref.reset(seed=7))
            assert (get_field(got, "task/id") == 0).all()
            check_step_matches_reference(env, ref, _actions(7, batch, cls.action_dim))
            # The mapping forms: one task for every environment, and ``(num_envs, 2)`` cells.
            ref.options = {"task_info": cells[1]}
            compare_state(env.reset(options={"task_info": {**cells[1], "task_name": "mine"}}), ref.reset())
            stacked = {key: np.array([c[key] for c in cells]) for key in ("init_ij", "goal_ij")}
            ref.options = [{"task_info": c} for c in cells]
            compare_state(env.reset(seed=8, options={"task_info": stacked}), ref.reset(seed=8))
            check_step_matches_reference(env, ref, _actions(8, batch, cls.action_dim, 20))
            # task_id takes precedence, as in OGBench.
            ref.options = {"task_id": 3, "task_info": cells[0]}
            compare_state(env.reset(seed=9, options={"task_id": 3, "task_info": cells[0]}), ref.reset(seed=9))
            before = env.get_state()
            for bad in (
                {"init_ij": (1, 1)},
                {"goal_ij": (1, 1)},
                {"init_ij": (1, 1, 1), "goal_ij": (1, 1)},
                {"init_ij": (1, np.nan), "goal_ij": (1, 1)},
                cells[:2],
                [(1, 1)] * batch,
                "task1",
            ):
                with pytest.raises(ValueError, match="task_info"):
                    env.reset(seed=9, options={"task_info": bad})
                compare_state(env.get_state(), before)
    finally:
        ref.close()


@pytest.mark.parametrize("cell", CELLS)
def test_per_row_seeds(cell):
    batch = 3
    cls, env, ref = _pair(cell, batch)
    try:
        with env:
            seeds = np.array([5, 2**32 - 1, 11])
            compare_state(env.reset(seed=seeds), ref.reset(seed=seeds))
            check_step_matches_reference(env, ref, _actions(5, batch, cls.action_dim, 20))
            compare_state(env.reset(seed=4), ref.reset(seed=4))
            # One row restarts from its own seed; the others keep their State.
            before = env.get_state()
            got = env.reset(seed=[None, 7, None], rows=[1])
            with se.make(cell, num_envs=batch, device="cpu") as fresh:
                compare_state(got[1:2], fresh.reset(seed=7)[0:1])
            compare_state(got[[0, 2]], before[[0, 2]])
            # The row seeds draw the task, and with options the variation leaves, of each row.
            options = {"variation": ["agent.color"], "task_id": [1, 2, 3]}
            got = env.reset(seed=np.array([21, 22, 23]), options=options)
            variation = env.get_variation().clone()
            with se.make(cell, num_envs=batch, device="cpu") as fresh:
                for row, seed in enumerate((21, 22, 23)):
                    want = fresh.reset(seed=seed, options={"variation": ["agent.color"], "task_id": row + 1})
                    compare_state(got[row : row + 1], want[0:1])
                    assert torch.equal(variation[row], fresh.get_variation()[0])
            before = env.get_state()
            for bad in ([0, 1], [0, 1, 2**32], [0, -1, 2], [0, 1.5, 2]):
                with pytest.raises(ValueError):
                    env.reset(seed=bad)
                compare_state(env.get_state(), before)
            with pytest.raises(ValueError):
                env.reset(seed=2**32 - 2)
            compare_state(env.get_state(), before)
    finally:
        ref.close()


def _official_info(ref, state):
    ref.set_state(state)
    rows = [w.env for w in ref.envs]
    return {
        "observation": np.stack([e.get_ob() for e in rows]),
        "xy": np.stack([e.get_xy() for e in rows]),
        "qpos": np.stack([e.data.qpos.copy() for e in rows]),
        "qvel": np.stack([e.data.qvel.copy() for e in rows]),
        "success": np.array([1.0 if e.compute_success() else 0.0 for e in rows]),
    }


@pytest.mark.parametrize("cell", CELLS)
def test_source_info_is_the_official_info_of_the_state(cell):
    batch = 3
    cls, env, ref = _pair(cell, batch)
    try:
        with env:
            states = [env.reset(seed=12)]
            for action in _actions(12, batch, cls.action_dim):
                states.append(env.step(action, states=None, frames=None)["state"])
            states.append(_at_goal(states[-1], [0, 2]))
            for state in states[:: len(states) // 8] + states[-1:]:
                info = env.source_info(state)
                assert set(info.keys()) == {"observation", "xy", "qpos", "qvel", "prev_qpos", "prev_qvel", "success"}
                assert info.batch_size == torch.Size([batch])
                for key, want in _official_info(ref, state).items():
                    assert info[key].dtype == torch.float64, key
                    np.testing.assert_array_equal(info[key].numpy(), want, err_msg=key)
            assert env.source_info(states[-1])["success"][[0, 2]].tolist() == [1.0, 1.0]
            # A step's observation is the observation of its State, away from a teleport.
            out = env.step(np.zeros((batch, cls.action_dim), np.float32), states=None, frames=None)
            torch.testing.assert_close(
                env.source_info(out["state"])["observation"], out["observation"], atol=0, rtol=0
            )
            with se.make(cell, num_envs=1, device="cpu") as other:
                torch.testing.assert_close(
                    other.source_info(states[5][1:2])["observation"],
                    env.source_info(states[5])["observation"][1:2],
                    atol=0,
                    rtol=0,
                )
            with pytest.raises(TypeError):
                env.source_info(env._pack_render_state(states[0]))
    finally:
        ref.close()


@pytest.mark.parametrize("cell", ("PointMazeTeleportNavigate", "AntMazeMediumNavigate"))
def test_prev_qpos_and_prev_qvel_follow_the_official_env(cell):
    """The State holds the official step's ``prev_qpos`` and ``prev_qvel``; ``set_state`` restores them."""
    batch = 2
    cls, env, ref = _pair(cell, batch)
    keys = ("prev_qpos", "prev_qvel")
    try:
        with env:
            state = env.reset(seed=3)
            compare_state(state, ref.reset(seed=3))
            info = env.source_info(state)
            # No step comes before a reset: the values are the qpos and qvel of the reset.
            for key in keys:
                assert torch.equal(info[key], info[key[5:]]), key
            actions = _actions(3, batch, cls.action_dim)
            states, official = [], []
            for action in actions:
                out = _step_without_pixels(env, action)
                want = ref.step(action)
                compare_state(out["state"], want["state"])
                info = env.source_info(out["state"])
                for key in keys:
                    np.testing.assert_array_equal(info[key].numpy(), want["info", key].numpy(), err_msg=key)
                    np.testing.assert_array_equal(out["info", key].numpy(), want["info", key].numpy(), err_msg=key)
                states.append(out["state"])
                official.append(want["info"].select(*keys))
            middle = STEPS // 2
            env.set_state(states[middle])
            ref.set_state(states[middle])
            compare_state(env.get_state(), states[middle])
            for t in range(middle + 1, STEPS):
                out = _step_without_pixels(env, actions[t])
                compare_state(out["state"], ref.step(actions[t])["state"])
                compare_state(out["state"], states[t])
                info = env.source_info(out["state"])
                for key in keys:
                    np.testing.assert_array_equal(info[key].numpy(), official[t][key].numpy(), err_msg=key)
    finally:
        ref.close()


def _mse(a, b):
    return float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())


#: The cells whose default scene is the pixel scene, and the default state-observation cell, in the other scene.
SCENE_CELLS = (
    "PointMazeMediumNavigate",
    "AntMazeMediumNavigate",
    "HumanoidMazeMediumNavigate",
    "PointMazeLargeNavigate",
)


@pytest.mark.parametrize("cell", SCENE_CELLS)
def test_ob_type_draws_the_official_scene(cell, record_property):
    cls = se.registry.REGISTRY[cell]
    other = "pixels" if cls.ob_type == "states" else "states"
    rng = np.random.default_rng(3)
    mse = {}
    for ob_type in (cls.ob_type, other):
        with se.make(cell, num_envs=2, device="cpu", ob_type=ob_type) as env:
            assert env.ob_type == ob_type
            nq = len(MAZE.BODY_STATE[cls.LOCO])
            assert env.state_dim == nq + (3 if ob_type == "states" else 0)
            rows = env.sample_states(16, rng)
            got = env._render(torch.as_tensor(rows)).cpu().numpy()
            ref = cls.reference_env(env.size, ob_type=ob_type)
            try:
                want = cls.reference_render(ref, rows)
            finally:
                MAZE.release_gl(ref)
            mse[ob_type] = _mse(got, want)
            state = env.reset(seed=1)
            frame = env.render(state)
            assert torch.equal(frame, env._render(env._pack_render_state(state)))
    record_property("mse", mse)
    # The default scene's measured agreement bounds the other scene's.
    assert mse[other] <= max(4 * mse[cls.ob_type], MSE_FLOOR), mse


#: Raw MSE (0-255 scale) below which two frames of a maze scene count as the same scene in ``test_ob_type``.
MSE_FLOOR = 4.0


def test_ob_type_is_checked_and_defaults_to_the_class_scene():
    with pytest.raises(ValueError, match="ob_type"):
        se.make("AntMazeMediumNavigate", num_envs=1, device="cpu", ob_type="rgb")
    assert se.registry.REGISTRY["PointMazeLargeNavigate"].ob_type == "states"
    assert {se.registry.REGISTRY[c].ob_type for c in MAZE.CELL_CLASSES if c != "PointMazeLargeNavigate"} == {"pixels"}


@pytest.mark.parametrize("name", ["PointMazeArenaNavigate", "AntMazeArenaStitch", "AntSoccerArenaNavigate"])
def test_the_arena_and_ball_mazes_are_refused_by_name(name):
    with pytest.raises(NotImplementedError, match="arena|ball"):
        se.make(name, num_envs=1, device="cpu")
    with pytest.raises(NotImplementedError, match="arena|ball"):
        getattr(se, name)
    with pytest.raises(KeyError):
        se.make("PointMazeHugeNavigate")


def test_the_worker_adapter_takes_task_options_and_row_seeds():
    from stable_envs.envs.ogbench.simulation.maze_batch import OGBMazeBatchAdapter
    from stable_envs.envs.ogbench.simulation.maze_process import OGBMazeProcessAdapter
    from tests.helpers.reference.semantics import assert_same_state

    task = dict(terminate_at_goal=False, success_timing="pre", add_noise_to_goal=False, reward_task_id=None)
    local = OGBMazeBatchAdapter(4, seed=3, loco="ant", maze="teleport", task=task)
    remote = OGBMazeProcessAdapter(4, seed=3, processes=2, loco="ant", maze="teleport", task=task)
    try:
        assert_same_state(local.get_state(), remote.get_state())
        seeds = np.array([9, 1, 2**32 - 1, 4])
        # Free cells of the teleport maze.
        cells = (
            np.array([[1, 10], [7, 1], [5, 6], [1, 1]], float),
            np.array([[7, 10], [1, 1], [7, 1], [5, 6]], float),
        )
        for kwargs in (
            dict(seed=seeds),
            dict(seed=seeds, task_ids=np.array([1, 5, 2, 4])),
            dict(seed=None, task_cells=cells),
        ):
            assert_same_state(local.reset(**kwargs), remote.reset(**kwargs))
            actions = _actions(1, 4, local.action_dim, 10)
            for action in actions:
                assert_same_state(local.step(action), remote.step(action))
    finally:
        local.close()
        remote.close()

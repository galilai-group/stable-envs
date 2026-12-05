"""Fetch goal-conditioned observations, the reset draws in the State and the episode limit, against gymnasium-robotics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

gymnasium_robotics = pytest.importorskip("gymnasium_robotics")

import gymnasium as gym  # noqa: E402

import stable_envs as snv  # noqa: E402

TASKS = ("Reach", "Push", "Slide", "PickAndPlace")
KEYS = ("observation", "achieved_goal", "desired_goal")
#: Episode limit of the comparison: four registered episodes in one.
STEPS = 200
#: PickAndPlace's ``source_info`` computes the kinematics of the last substep back from the State, so it equals the
#: source up to rounding.
REBUILT_ATOL = 1e-12


def _sources(task, count, limit=STEPS):
    gym.register_envs(gymnasium_robotics)
    return [gym.make(f"Fetch{task}-v4", max_episode_steps=limit) for _ in range(count)]


def _stack(observations, key):
    return np.stack([o[key] for o in observations])


def _check_info(info, observations, task, exact):
    for key in KEYS:
        got, want = info[key].cpu().numpy(), _stack(observations, key)
        assert got.dtype == want.dtype and got.shape == want.shape, key
        error = float(np.abs(got - want).max())
        assert error == 0 if exact or task != "PickAndPlace" else error <= REBUILT_ATOL, (key, error)
    distance = np.linalg.norm(_stack(observations, "achieved_goal") - _stack(observations, "desired_goal"), axis=-1)
    assert np.array_equal(info["is_success"].cpu().numpy(), (distance < 0.05).astype(np.float32))


@pytest.mark.parametrize("backend", ["native", "source"])
@pytest.mark.parametrize("task", TASKS)
def test_observations_match_gymnasium_robotics(task, backend):
    """Step outputs equal the source's observation dict bit for bit, and ``source_info`` of the State equals it."""
    count, seed = 3, 5
    refs = _sources(task, count)
    try:
        with snv.make(f"Fetch{task}", num_envs=count, simulation_backend=backend, max_episode_steps=STEPS) as env:
            state = env.reset(seed=seed)
            observations = [ref.reset(seed=seed + i)[0] for i, ref in enumerate(refs)]
            _check_info(env.source_info(state), observations, task, exact=True)
            rng = np.random.default_rng(seed)
            for step in range(STEPS):
                actions = rng.uniform(-1, 1, (count, 4)).astype(np.float32)
                out = env.step(actions, frames=None)
                results = [ref.step(a) for ref, a in zip(refs, actions, strict=True)]
                observations = [r[0] for r in results]
                for key in KEYS:
                    got, want = out[key].numpy(), _stack(observations, key)
                    assert got.dtype == want.dtype and np.array_equal(got, want), (step, key)
                assert np.array_equal(out["reward"].numpy(), np.array([r[1] for r in results]))
                assert np.array_equal(out["truncated"].numpy(), np.array([r[3] for r in results])), step
                _check_info(env.source_info(out["state"]), observations, task, exact=False)
            assert out["truncated"].all()
    finally:
        for ref in refs:
            ref.close()


@pytest.mark.parametrize("backend", ["native", "source"])
def test_source_info_reads_only_the_state(backend):
    """A State restored on another environment gives the same info, and the info doesn't change the environment."""
    with (
        snv.make("FetchPickAndPlace", num_envs=2, simulation_backend=backend) as env,
        snv.make("FetchPickAndPlace", num_envs=2, simulation_backend=backend, seed=9) as other,
    ):
        env.reset(seed=1)
        state = env.step(np.full((2, 3, 4), 0.4, np.float32), frames=None)["state"]
        info = env.source_info(state)
        other.reset(seed=4)
        other.set_state(state)
        again = other.source_info(other.get_state())
        for key in info.keys():
            assert torch.equal(info[key], again[key]), key
        for name in ("qpos", "qvel", "warmstart", "lifecycle/elapsed_steps"):
            assert torch.equal(snv.get_field(env.get_state(), name), snv.get_field(state, name)), name


@pytest.mark.parametrize("backend", ["native", "source"])
@pytest.mark.parametrize("task", ["Reach", "Push"])
def test_state_keeps_the_reset_draws(task, backend):
    """The object start pose and the camera offset of each reset stay in the State for the episode."""
    count, seed = 3, 21
    values = {
        "camera.angle_delta": np.array([[[1.5, -2.0]], [[0.0, 3.0]], [[-9.0, 9.5]]]),
    }
    if task != "Reach":
        values["block.start_position"] = np.array([[1.2, 0.65], [1.35, 0.85], [1.42, 0.7]])
        values["block.angle"] = np.array([[0.3], [-1.2], [2.5]])
    refs = _sources(task, count)
    try:
        with snv.make(f"Fetch{task}", num_envs=count, simulation_backend=backend) as env:
            state = env.reset(seed=seed)
            for i, ref in enumerate(refs):
                ref.reset(seed=seed + i)
            assert torch.equal(
                snv.get_field(state, "task/camera_angle_delta"), torch.zeros(count, 2, dtype=torch.float64)
            )
            if task != "Reach":
                start = np.stack([ref.unwrapped.data.qpos[15:18] for ref in refs])
                assert np.array_equal(snv.get_field(state, "task/initial_object_position").numpy(), start)
                assert not snv.get_field(state, "task/initial_object_angle").any()

            state = env.reset(seed=seed, options={"variation": [], "variation_values": values})
            drawn = {name: snv.get_field(state, name).clone() for name in _draw_fields(task)}
            assert np.array_equal(
                drawn["task/camera_angle_delta"].numpy(), values["camera.angle_delta"].reshape(count, 2)
            )
            if task != "Reach":
                position = drawn["task/initial_object_position"].numpy()
                assert np.array_equal(position[:, :2], values["block.start_position"])
                assert np.array_equal(drawn["task/initial_object_angle"].numpy(), values["block.angle"])
            out = env.step(np.random.default_rng(0).uniform(-1, 1, (count, 30, 4)).astype(np.float32), frames=None)
            for name, value in drawn.items():
                assert torch.equal(snv.get_field(out["state"], name), value), name
            env.set_state(state)
            for name, value in drawn.items():
                assert torch.equal(snv.get_field(env.get_state(), name), value), name
    finally:
        for ref in refs:
            ref.close()


def _draw_fields(task):
    return ["task/camera_angle_delta"] + (
        [] if task == "Reach" else ["task/initial_object_position", "task/initial_object_angle"]
    )


@pytest.mark.parametrize("backend", ["native", "source"])
def test_sampled_draws_follow_row_seeds(backend):
    """A row reset with its own seed keeps the draws of a fresh reset with that seed."""
    options = {"variation": ["camera.angle_delta", "block.angle", "block.start_position"]}
    seeds = np.array([4, 40, 400])
    with snv.make("FetchPush", num_envs=3, simulation_backend=backend) as env:
        env.reset(seed=0)
        state = env.reset(seed=seeds, options=options, rows=np.array([False, True, True]))
        for row in (1, 2):
            with snv.make("FetchPush", num_envs=1, simulation_backend=backend) as fresh:
                expected = fresh.reset(seed=int(seeds[row]), options=options)
                for name in _draw_fields("Push"):
                    assert torch.equal(snv.get_field(state, name)[row], snv.get_field(expected, name)[0]), (row, name)
        assert snv.get_field(state, "task/camera_angle_delta")[1:].abs().sum() > 0


@pytest.mark.parametrize("backend", ["native", "source"])
def test_max_episode_steps_truncates_as_gymnasium_make(backend):
    limit, count = 7, 2
    refs = _sources("Reach", count, limit)
    try:
        with snv.make("FetchReach", num_envs=count, simulation_backend=backend, max_episode_steps=limit) as env:
            assert env.max_episode_steps == limit
            env.reset(seed=3)
            for i, ref in enumerate(refs):
                ref.reset(seed=3 + i)
            out = env.step(np.zeros((count, limit, 4), np.float32), frames=None)
            truncated = [[ref.step(np.zeros(4, np.float32))[3] for ref in refs] for _ in range(limit)]
            assert np.array_equal(out["truncated"].numpy(), np.array(truncated).T)
            assert out["truncated"][:, -1].all() and not out["truncated"][:, :-1].any()
    finally:
        for ref in refs:
            ref.close()
    for bad in (0, -1, 2.5, True, None):
        with pytest.raises(ValueError, match="max_episode_steps"):
            snv.make("FetchReach", num_envs=1, max_episode_steps=bad)


def _cuda_problem() -> str | None:
    if not torch.cuda.is_available():
        return "CUDA required"
    from stable_envs._core.warp_cuda import warp_cuda_problem

    return warp_cuda_problem()


@pytest.mark.gpu
@pytest.mark.skipif(_cuda_problem() is not None, reason=str(_cuda_problem()))
@pytest.mark.parametrize("task", TASKS)
def test_mjwarp_observations_follow_its_state(task):
    """MuJoCo Warp's float32 observations agree with ``source_info`` of its own State, and keep the reset draws."""
    with snv.make(f"Fetch{task}", num_envs=4, device="cuda", simulation_backend="mjwarp") as env:
        state = env.reset(seed=2, options={"variation": ["camera.angle_delta"]})
        camera = snv.get_field(state, "task/camera_angle_delta").clone()
        assert camera.abs().sum() > 0
        rng = np.random.default_rng(2)
        for step in range(60):
            out = env.step(
                torch.as_tensor(rng.uniform(-1, 1, (4, 4)), device="cuda", dtype=torch.float32), frames=None
            )
            info = env.source_info(out["state"])
            for key in KEYS:
                assert out[key].dtype == torch.float64 and out[key].device.type == "cuda"
                error = float((out[key] - info[key]).abs().max())
                assert error <= 1e-4, (step, key, error)
        assert torch.equal(snv.get_field(out["state"], "task/camera_angle_delta"), camera)


@pytest.mark.parametrize("name", ["FetchPush", "FetchReachDense"])
def test_compute_reward_matches_gymnasium_robotics(name):
    """``compute_reward`` equals the source's on random goals with leading batch dimensions, for both reward types."""
    gym.register_envs(gymnasium_robotics)
    ref = gym.make(f"{name}-v4").unwrapped
    rng = np.random.default_rng(0)
    achieved = rng.uniform(1.0, 1.5, (4, 50, 3))
    # Goals near the achieved goals put about half of the distances under the threshold.
    desired = achieved + rng.normal(0.0, 0.04, achieved.shape)
    try:
        with snv.make(name, num_envs=1) as env:
            for a, g in ((achieved, desired), (achieved[0, 0], desired[0, 0])):
                want = ref.compute_reward(a, g, {})
                got = env.compute_reward(a, g, {})
                assert type(got) is type(want) and got.dtype == want.dtype and np.array_equal(got, want)
            tensor = env.compute_reward(torch.from_numpy(achieved), torch.from_numpy(desired), None)
            assert torch.equal(tensor, torch.from_numpy(ref.compute_reward(achieved, desired, {})))
            with pytest.raises(ValueError, match="same shape"):
                env.compute_reward(achieved, desired[..., :2], {})
    finally:
        ref.close()

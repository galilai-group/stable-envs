"""``PyFlytRocketLanding.source_info``, the info step outputs and ``goal_render_state`` against the source task."""

import numpy as np
import pytest
import torch

pytest.importorskip("PyFlyt")
pytest.importorskip("pybullet")
pytest.importorskip("numba")

from stable_envs import make  # noqa: E402
from stable_envs.envs.rocket.simulation.task import RocketLandingEnv  # noqa: E402
from tests.helpers.rocket_policies import OPTIONS, policy  # noqa: E402

pytestmark = pytest.mark.unit

CUDA = torch.cuda.is_available()
BACKENDS = [("numba", "cpu"), ("pybullet", "cpu")] + ([("numba_cuda", "cuda")] if CUDA else [])
FLAGS = ("out_of_bounds", "fatal_collision", "env_complete")
#: ``(policy, seed)`` and the flag that ends the source episode: a landing, a crash and a climb through the ceiling.
CASES = {("land", 0): "env_complete", ("smooth", 0): "fatal_collision", ("climb", 0): "out_of_bounds"}
#: Free flight of the Numba kernel follows PyBullet to double rounding (``test_rocket_numba_physics``).
ATOL = 1e-9
HORIZON = 1300


def _source_rollout(kind, seed, render_mode=None):
    """The source's reset observation, then the action, observation and info of each step until the episode ends.

    The PyBullet backend steps the task as it runs with a render mode: its reset saves and restores the engine around
    the goal image, which recomputes the cached link poses.
    """
    source = RocketLandingEnv(render_mode=render_mode)
    try:
        obs, info = source.reset(seed=seed, options=OPTIONS[kind])
        steps = [(None, obs.copy(), {k: info[k] for k in FLAGS})]
        for t in range(HORIZON):
            action = policy(kind, t, source)
            obs, _, terminated, truncated, info = source.step(action.copy())
            steps.append((action, obs.copy(), {k: info[k] for k in FLAGS}))
            if terminated or truncated:
                break
        return steps
    finally:
        source.close()


@pytest.mark.parametrize("backend, device", BACKENDS)
@pytest.mark.parametrize("case", list(CASES), ids=[f"{k}-{s}" for k, s in CASES])
def test_source_info_and_step_outputs_follow_the_source(case, backend, device):
    """A full episode: the flags, the observation and the step outputs of the source."""
    kind, seed = case
    exact = backend == "pybullet"
    steps = _source_rollout(kind, seed, "rgb_array" if exact else None)
    assert steps[-1][2][CASES[case]]
    with make("PyFlytRocketLanding", num_envs=1, device=device, simulation_backend=backend) as env:
        info = env.source_info(env.reset(seed=seed, options=OPTIONS[kind]))
        assert info.batch_size == torch.Size([1]) and info.device == env.device
        assert set(info.keys()) == {*FLAGS, "observation"}
        assert info["observation"].dtype == torch.float64 and info["observation"].shape == (1, 30)
        assert not any(info[k].item() for k in FLAGS)
        np.testing.assert_allclose(
            info["observation"][0].cpu().numpy(), steps[0][1], rtol=0, atol=0 if exact else ATOL
        )
        contact = False
        for action, obs, flags in steps[1:]:
            out = env.step(torch.as_tensor(action, device=device)[None], frames=None)
            info = env.source_info(out["state"])
            for key in ("out_of_bounds", "fatal_collision"):
                assert torch.equal(out[key].reshape(1), info[key]), key
            assert torch.equal(out["success"].reshape(1), info["env_complete"])
            contact |= bool(obs[-1]) or any(flags.values())
            if exact:
                np.testing.assert_array_equal(info["observation"][0].cpu().numpy(), obs)
                assert {k: info[k].item() for k in FLAGS} == flags
            elif not contact:
                # The Numba contacts are approximate; free flight is exact to rounding.
                np.testing.assert_allclose(info["observation"][0].cpu().numpy(), obs, rtol=0, atol=ATOL)
        for _ in range(3):
            # The kernel can end an episode up to 3 steps after the source.
            if any(info[k].item() for k in FLAGS):
                break
            out = env.step(torch.as_tensor(steps[-1][0], device=device)[None], frames=None)
            info = env.source_info(out["state"])
        assert {k: info[k].item() for k in FLAGS} == steps[-1][2]


@pytest.mark.parametrize("backend, device", BACKENDS)
def test_source_info_reads_the_state_alone(backend, device):
    """A restored State and a subset of rows give the same info as the State they come from."""
    with make("PyFlytRocketLanding", num_envs=3, device=device, simulation_backend=backend) as env:
        env.reset(seed=4)
        actions = torch.zeros((3, 40, 7), dtype=torch.float64, device=device)
        state = env.step(actions, frames=None)["state"]
        full = env.source_info(state)
        env.reset(seed=9)
        env.set_state(state)
        again = env.source_info(env.get_state())
        rows = torch.tensor([2, 0])
        part = env.source_info(state[rows])
        assert part.batch_size == torch.Size([2])
        for key in full.keys():
            assert torch.equal(again[key], full[key]), key
            assert torch.equal(part[key], full[key][rows.to(full.device)]), key


def test_source_info_and_goal_render_state_refuse_a_state_of_another_backend():
    with (
        make("PyFlytRocketLanding", num_envs=1) as numba,
        make("PyFlytRocketLanding", num_envs=1, simulation_backend="pybullet") as bullet,
    ):
        state = bullet.reset(seed=0)
        for method in (numba.source_info, numba.goal_render_state):
            with pytest.raises(TypeError, match="full State of simulation_backend='numba'"):
                method(state)
            with pytest.raises(TypeError, match="full State"):
                method(torch.zeros(1, 13))


@pytest.mark.parametrize("options", [None, {"variation": ["all"]}], ids=["default", "all"])
@pytest.mark.parametrize("backend", ["pybullet", "numba"])
def test_goal_frame_equals_the_source_goal_image(options, backend):
    """The task draws its goal image at reset with a render mode, and the State holds it."""
    config = {"render_mode": "rgb_array"}
    with make("PyFlytRocketLanding", num_envs=2, simulation_backend="pybullet", simulator_config=config) as env:
        state = env.reset(seed=3, options=options)
        source = state["current", "wrapper", "current_goal"].numpy()
        goal = env.goal_render_state(state)
        assert goal.batch_size == torch.Size([2])
        frames = env.render(goal, size=480, supersample=1, backend=backend).numpy()
        mse = ((frames.astype(np.float64) - source.astype(np.float64)) ** 2).mean()
        assert mse == 0.0, mse
        # Later states keep the goal frame of their episode: the flame of an ignited rocket stays off in it.
        burn = torch.tensor([0, 0, 0, 1.0, 1.0, 0, 0], dtype=torch.float64).expand(2, 5, 7)
        stepped = env.step(burn, frames=None)
        later = env.render(env.goal_render_state(stepped["state"]), size=480, supersample=1, backend=backend)
        assert stepped["state"]["render", "rgba"][:, 5].ne(state["render", "rgba"][:, 5]).any()
        assert torch.equal(later, torch.from_numpy(frames))


@pytest.mark.parametrize("backend, device", [(b, d) for b, d in BACKENDS if b != "pybullet"])
def test_goal_frames_are_the_same_on_every_numba_backend(backend, device):
    with (
        make("PyFlytRocketLanding", num_envs=2, simulation_backend="pybullet") as bullet,
        make("PyFlytRocketLanding", num_envs=2, device=device, simulation_backend=backend) as env,
    ):
        options = {"variation": ["rocket", "pad"]}
        want = bullet.goal_render_state(bullet.reset(seed=5, options=options))
        got = env.goal_render_state(env.reset(seed=5, options=options))
        for key in want.keys(True, True):
            assert torch.equal(got[key].cpu(), want[key]), key
        if device == "cpu":
            assert torch.equal(env.render(got), bullet.render(want))

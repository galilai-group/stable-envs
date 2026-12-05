"""``source_info`` of the stable-worldmodel-registered DM Control classes against the live wrappers."""

import numpy as np
import pytest
import torch

pytest.importorskip("dm_control")
pytestmark = pytest.mark.swm

import stable_envs as se  # noqa: E402
from tests.helpers.reference.dmc_semantics import EXTRA_INFO, DMCReference  # noqa: E402

CELLS = {
    "DMCAcrobotBalance": "acrobot",
    "DMCPendulumSwingup": "pendulum",
    "DMCCartpoleSwingup": "cartpole",
    "DMCReacher": "reacher",
    "DMCCheetahRun": "cheetah",
    "DMCHopperHop": "hopper",
    "DMCWalkerWalk": "walker",
    "DMCBallInCupCatch": "ball_in_cup",
    "DMCFingerTurnHard": "finger",
    "DMCManipulatorBringBall": "manipulator",
    "DMCQuadrupedWalk": "quadruped",
    "DMCHumanoidWalk": "humanoid",
}
TRACKCOM = {"DMCCheetahRun", "DMCHopperHop", "DMCWalkerWalk", "DMCHumanoidWalk", "DMCQuadrupedWalk"}
ACCELERATION = {"touch", "imu", "force_torque"}
STEPS = 200


def _exact(got, want, what):
    got, want = torch.as_tensor(got, dtype=torch.float64), torch.as_tensor(np.asarray(want), dtype=torch.float64)
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True, msg=lambda m: f"{what}: {m}")


@pytest.mark.parametrize("name", sorted(CELLS))
def test_source_info_matches_the_wrapper(name):
    """At reset and over 200 steps: dm_control's observation dict and the wrapper's info, for the same seed."""
    domain = CELLS[name]
    kwargs = {"backend": "opengl"} if name in TRACKCOM else {}
    with se.make(name, num_envs=2, device="cpu", **kwargs) as env:
        ref = DMCReference(domain, env.num_envs)
        try:
            state = env.reset(seed=11)
            ref.reset(11)
            actions = np.random.default_rng(3).uniform(-1, 1, (STEPS, env.num_envs, env.action_dim))
            for t, action in enumerate([None, *actions]):
                if action is not None:
                    state = env.step(torch.as_tensor(action), frames=None)["state"]
                    ref.step(action)
                info = env.source_info(state)
                for i, wrapper in enumerate(ref.envs):
                    physics = wrapper.env.physics
                    for key, value in wrapper.env.task.get_observation(physics).items():
                        if t and key in ACCELERATION:
                            continue
                        _exact(info[key][i], value, f"t={t} env {i} {key}")
                    upstream = wrapper.info
                    for key in ("qpos", "qvel", "score", *EXTRA_INFO.get(domain, ())):
                        _exact(info[key][i], upstream[key], f"t={t} env {i} {key}")
                    if domain in EXTRA_INFO:
                        _exact(info["success"][i], upstream["success"], f"t={t} env {i} success")
                    if domain == "reacher":
                        _exact(info["finger_position"][i], upstream["finger_pos"], f"t={t} env {i} finger_position")
        finally:
            ref.close()

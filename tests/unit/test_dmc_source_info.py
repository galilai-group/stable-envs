"""``source_info`` of the DM Control classes: dm_control's observation dict and the step info, from a State alone."""

import numpy as np
import pytest
import torch

pytest.importorskip("dm_control")

import stable_envs as se  # noqa: E402
from stable_envs._core.state_schema import get_field  # noqa: E402
from tests.helpers.reference.dmc_suite import SuiteReference  # noqa: E402

DMC = sorted(name for name in se.list_envs() if name.startswith("DMC"))
SUITE = {
    "DMCCartpoleBalance": ("cartpole", "balance"),
    "DMCFingerSpin": ("finger", "spin"),
    "DMCFingerTurnEasy": ("finger", "turn_easy"),
    "DMCPointMassEasy": ("point_mass", "easy"),
    "DMCReacherEasy": ("reacher", "easy"),
    "DMCSwimmerSwimmer6": ("swimmer", "swimmer6"),
}
TRACKCOM = {
    "DMCSwimmerSwimmer6",
    "DMCCheetahRun",
    "DMCHopperHop",
    "DMCHumanoidWalk",
    "DMCQuadrupedWalk",
    "DMCWalkerWalk",
}
#: Observation keys that read acceleration-stage sensors: dm_control's step gives the values of the last substep's
#: start, which a State does not hold.
ACCELERATION = {"touch", "imu", "force_torque"}
STEPS = 200


def _make(name, num_envs=2):
    return se.make(name, num_envs=num_envs, device="cpu", **({"backend": "opengl"} if name in TRACKCOM else {}))


def _observation_keys(env):
    probe = env._source_info
    return list(probe.env.task.get_observation(probe.env.physics))


def _actions(env, steps, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, (steps, env.num_envs, env.action_dim))


def _exact(got, want, what):
    got, want = torch.as_tensor(got, dtype=torch.float64), torch.as_tensor(want, dtype=torch.float64)
    torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True, msg=lambda m: f"{what}: {m}")


@pytest.mark.parametrize("name", DMC)
def test_source_info_matches_the_step_outputs(name):
    """Over 200 steps, the observation keys concatenate to the step's ``observation``, and the info keys match."""
    with _make(name) as env:
        state = env.reset(seed=3)
        info = env.source_info(state)
        keys = _observation_keys(env)
        assert info.batch_size == torch.Size([env.num_envs])
        _exact(info["qpos"], get_field(state, "qpos"), "reset qpos")
        _exact(info["qvel"], get_field(state, "qvel"), "reset qvel")
        _exact(info["score"], torch.zeros(env.num_envs), "reset score")
        worst = 0.0
        for t, action in enumerate(_actions(env, STEPS)):
            out = env.step(torch.as_tensor(action), frames=None)
            info = env.source_info(out["state"])
            column = 0
            for key in keys:
                value = info[key].reshape(env.num_envs, -1).to(torch.float32)
                stepped = out["observation"][:, column : column + value.shape[1]]
                column += value.shape[1]
                if key in ACCELERATION:
                    worst = max(worst, float((value - stepped).abs().max()))
                else:
                    _exact(value, stepped, f"t={t} {key}")
            assert column == out["observation"].shape[1]
            _exact(info["score"], out["score"], f"t={t} score")
            if "success" in out.keys():
                _exact(info["success"], out["success"], f"t={t} success")
            else:
                assert "success" not in info.keys()
            if "info" in out.keys():
                for key in out["info"].keys():
                    _exact(info[key], out["info"][key], f"t={t} info {key}")
        print(
            f"{name}: largest acceleration-sensor difference from the step observation over {STEPS} steps {worst:.3g}"
        )


@pytest.mark.parametrize("name", sorted(SUITE))
def test_source_info_matches_dm_control(name):
    """At reset and over 200 steps, the observation dict equals dm_control's for the same seed and actions."""
    with _make(name) as env:
        ref = SuiteReference(*SUITE[name], env.num_envs)
        try:
            state = env.reset(seed=5)
            ref.reset(5)
            for t, action in enumerate([None, *_actions(env, STEPS, seed=1)]):
                if action is not None:
                    state = env.step(torch.as_tensor(action), frames=None)["state"]
                    ref.step(action)
                info = env.source_info(state)
                for i, wrapper in enumerate(ref.envs):
                    observation = wrapper.task.get_observation(wrapper.physics)
                    for key, value in observation.items():
                        if t and key in ACCELERATION:
                            continue
                        _exact(info[key][i], np.asarray(value, np.float64), f"t={t} env {i} {key}")
                    _exact(info["qpos"][i], wrapper.physics.data.qpos, f"t={t} env {i} qpos")
                    if SUITE[name][0] == "reacher":
                        finger = wrapper.physics.named.data.geom_xpos["finger", :2]
                        _exact(info["finger_position"][i], finger, f"t={t} env {i} finger_position")
                    _exact(info["score"][i], ref.cumulative[i] / 1000.0, f"t={t} env {i} score")
        finally:
            ref.close()


#: The Reacher classes and dm_control's task with the same model; QPosMatch without a target never terminates.
REACHER = {
    "DMCReacher": ("reacher", "hard"),
    "DMCReacherEasy": ("reacher", "easy"),
    "DMCReacherQPosMatch": ("reacher", "hard"),
}


@pytest.mark.parametrize("name", sorted(REACHER))
def test_step_finger_position_matches_dm_control(name):
    """Over 200 steps, the step's ``info["finger_position"]`` equals dm_control's finger geom and ``source_info``."""
    with _make(name) as env:
        ref = SuiteReference(*REACHER[name], env.num_envs)
        try:
            env.reset(seed=11)
            ref.reset(11)
            for t, action in enumerate(_actions(env, STEPS, seed=6)):
                out = env.step(torch.as_tensor(action), frames=None)
                ref.step(action)
                got = out["info"]["finger_position"]
                assert got.dtype == torch.float64 and got.shape == (env.num_envs, 2)
                _exact(got, env.source_info(out["state"])["finger_position"], f"t={t} source_info")
                for i, wrapper in enumerate(ref.envs):
                    finger = wrapper.physics.named.data.geom_xpos["finger", :2]
                    _exact(got[i], finger, f"t={t} env {i} dm_control")
        finally:
            ref.close()


def test_source_info_reads_only_the_state():
    """A State taken earlier gives the same info after the environment moved on, and a restored State too."""
    with _make("DMCFingerTurnHard") as env:
        state = env.reset(seed=1)
        for action in _actions(env, 20):
            state = env.step(torch.as_tensor(action), frames=None)["state"]
        first = env.source_info(state)
        for action in _actions(env, 7, seed=2):
            env.step(torch.as_tensor(action), frames=None)
        later = env.source_info(state)
    with _make("DMCFingerTurnHard") as other:
        other.set_state(state)
        restored = other.source_info(other.get_state())
    for key in first.keys():
        _exact(later[key], first[key], f"later {key}")
        _exact(restored[key], first[key], f"restored {key}")


def test_source_info_follows_the_physics_variation():
    """The physics leaves of a State reach the info: ``success`` reads the ball radius of each row."""
    with _make("DMCBallInCupCatch") as env:
        state = env.reset(seed=0, options={"variation_values": {"ball.size": np.array([[0.012], [0.045]])}})
        assert get_field(state, "physics/ball/size")[:, 0].tolist() == [0.012, 0.045]
        for t, action in enumerate(_actions(env, 50, seed=4)):
            out = env.step(torch.as_tensor(action), frames=None)
            _exact(env.source_info(out["state"])["success"], out["success"], f"t={t} success")

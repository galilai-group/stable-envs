"""The ``qpos`` and ``qvel`` reset options of the DM Control classes against dm_control's ``physics.reset_context()``.

dm_control's ``reset_context`` resets the MuJoCo data, so the warm start, the time and the activations are zero, and
then forwards with actuation off. Quadruped has position actuators, which push at a zero control: a plain
``physics.forward()`` with actuation on gives other ``imu`` and ``force_torque`` values for the first observation.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("dm_control")

import stable_envs as se  # noqa: E402
from stable_envs._core.seeding import row_seed  # noqa: E402
from stable_envs._core.state_schema import get_field  # noqa: E402
from stable_envs.envs.dmcontrol.simulation.factory import make_local  # noqa: E402
from tests.helpers.reference.dmc_suite import SuiteReference  # noqa: E402

#: Classes whose ``qpos``/``qvel`` reset options the test drives, and the plain dm_control suite task of the classes
#: whose registered model is the suite's. The others compare with dm_control environments of the registered model.
START_CASES = {
    "DMCReacherEasy": ("reacher", "easy"),
    "DMCReacherQPosMatch": ("reacher", "hard"),
    "DMCQuadrupedWalk": None,
    "DMCWalkerWalk": None,
    "DMCHumanoidWalk": None,
    "DMCCheetahRun": None,
}


def _dm_control_envs(env, name):
    """dm_control environments of the class's model, in [-1, 1] actions, and a function that closes them."""
    if START_CASES[name] is not None:
        ref = SuiteReference(*START_CASES[name], env.num_envs)
        return ref.envs, ref.close
    ref = make_local(env._simulator_key(), env.num_envs, "cpu", 0)
    return ref.envs, ref.close


def _start(envs, seed, qpos, qvel):
    """dm_control's reset of each environment, then the joint values set in ``physics.reset_context()``."""
    observations = []
    for i, wrapper in enumerate(envs):
        wrapper._env.task._random = np.random.RandomState(row_seed(seed, i))
        wrapper.reset()
        physics = wrapper.physics
        with physics.reset_context():
            physics.data.qpos[:], physics.data.qvel[:] = qpos[i], qvel[i]
        observations.append(wrapper._env.task.get_observation(physics))
    return observations


@pytest.mark.parametrize("name", sorted(START_CASES))
def test_qpos_and_qvel_reset_options_start_each_row_like_dm_control(name):
    """``qpos``/``qvel`` per row start each row as dm_control's ``physics.reset_context()`` does after a reset.

    The State, the observation dict of ``source_info`` (with the acceleration sensors) and 200 steps are exact.
    """
    num_envs, seed = 3, 7
    rng = np.random.default_rng(2)
    with se.make(name, num_envs=num_envs, device="cpu") as env:
        reset = env.reset(seed=seed)
        nq, nv = get_field(reset, "qpos").shape[1], get_field(reset, "qvel").shape[1]
        qpos = get_field(reset, "qpos").numpy() + rng.uniform(-0.5, 0.5, (num_envs, nq))
        qvel = rng.uniform(-2, 2, (num_envs, nv))
        envs, close = _dm_control_envs(env, name)
        try:
            state = env.reset(seed=seed, options={"qpos": qpos, "qvel": qvel})
            observations = _start(envs, seed, qpos, qvel)
            info = env.source_info(state)
            for i, wrapper in enumerate(envs):
                data = wrapper.physics.data
                for key, value in (("qpos", data.qpos), ("qvel", data.qvel), ("warmstart", data.qacc_warmstart)):
                    assert torch.equal(get_field(state, key)[i], torch.as_tensor(value)), (key, i)
                assert get_field(state, "time")[i].item() == data.time
                for key, value in observations[i].items():
                    assert torch.equal(info[key][i], torch.as_tensor(np.asarray(value, np.float64))), (key, i)
            for t, action in enumerate(rng.uniform(-1, 1, (200, num_envs, env.action_dim))):
                out = env.step(torch.as_tensor(action), frames=None)
                for i, wrapper in enumerate(envs):
                    reward = 0.0
                    for _ in range(2):
                        step = wrapper.step(action[i])
                        reward += step.reward or 0.0
                    observation = np.concatenate([v.flatten() for v in step.observation.values()], dtype=np.float32)
                    qpos_i = torch.as_tensor(wrapper.physics.data.qpos)
                    assert torch.equal(get_field(out["state"], "qpos")[i], qpos_i), (t, i)
                    assert out["reward"][i].item() == reward, (t, i)
                    assert torch.equal(out["observation"][i], torch.as_tensor(observation)), (t, i)
            single = env.reset(seed=seed, options={"qpos": qpos[0], "qvel": qvel[0]})
            assert torch.equal(get_field(single, "qpos"), torch.as_tensor(np.tile(qpos[0], (num_envs, 1))))
            with pytest.raises(ValueError, match="go together"):
                env.reset(seed=seed, options={"qpos": qpos})
        finally:
            close()

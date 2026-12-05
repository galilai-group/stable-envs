"""DMCReacherQPosMatch against dm_control's Reacher hard with the qpos-match termination, transcribed here.

The source task (stable-worldmodel's ``ReacherQPosMatchTask``) is dm_control's Reacher whose ``get_termination``
returns 0 when every joint angle is within 0.05 rad of a target, and its wrapper stops repeating an action at
that step. The transcription below drives plain dm_control the same way.
"""

import numpy as np
import pytest
import torch

pytest.importorskip("dm_control")

import stable_envs as se  # noqa: E402
from stable_envs._core.state_schema import get_field, unfold  # noqa: E402
from tests.helpers.reference.dmc_suite import SuiteReference  # noqa: E402

THRESHOLD = 0.05
STEPS = 600  # past the 500-action time limit


class QPosReference(SuiteReference):
    """dm_control Reacher hard environments, each with its own target joint angles or None."""

    def __init__(self, num_envs, targets):
        super().__init__("reacher", "hard", num_envs)
        self.targets = targets

    def _matched(self, instance):
        target = self.targets[instance]
        qpos = self.envs[instance].physics.data.qpos
        return target is not None and bool(np.all(np.abs(qpos - target) < THRESHOLD))

    def step(self, actions):
        rewards, observations, terminated = [], [], []
        for instance, env in enumerate(self.envs):
            reward, done = 0.0, False
            for _ in range(2):
                step = env.step(np.asarray(actions[instance], np.float64))
                reward += step.reward or 0.0
                # dm_control ends the episode at the match; the next step call resets it.
                if not step.first() and self._matched(instance):
                    env._env._reset_next_step = True
                    done = True
                    break
            self.cumulative[instance] += reward
            rewards.append(reward)
            terminated.append(done)
            observations.append(np.concatenate([v.flatten() for v in step.observation.values()], dtype=np.float32))
        return (
            self.get_state(),
            torch.tensor(rewards, dtype=torch.float64),
            torch.as_tensor(np.stack(observations)),
            torch.tensor(terminated),
        )


def _compare(ours, theirs):
    ours = unfold(ours)
    for key in unfold(theirs).keys(True, True):
        assert torch.equal(ours[key].cpu(), unfold(theirs)[key].cpu()), key


def _trajectory(seed, actions):
    ref = QPosReference(3, [None] * 3)
    try:
        ref.reset(seed)
        return [ref.step(action)[0]["qpos"].numpy() for action in actions]
    finally:
        ref.close()


def test_episodes_end_where_the_source_ends_them():
    """Row 0 matches at its first step, row 1 at a configuration it reaches mid-episode, row 2 has no target."""
    seed = 21
    actions = np.random.default_rng(seed).uniform(-1, 1, (STEPS, 3, 2))
    path = _trajectory(seed, actions)
    with se.make("DMCReacherQPosMatch", num_envs=3, device="cpu") as env:
        start = get_field(env.reset(seed=seed), "qpos").numpy()
        targets = [start[0], path[60][1] + 0.01, None]
        given = np.stack([np.full(2, np.nan) if t is None else t for t in targets])
        ref = QPosReference(3, targets)
        try:
            state = env.reset(seed=seed, options={"target_qpos": given})
            assert get_field(state, "task/has_target_qpos")[:, 0].tolist() == [True, True, False]
            ref.reset(seed)
            ends = np.zeros(3, int)
            for t, action in enumerate(actions):
                out = env.step(torch.as_tensor(action), frames=None)
                expected, reward, observation, terminated = ref.step(action)
                _compare(out["state"], expected)
                assert torch.equal(out["reward"], reward), t
                assert torch.equal(out["observation"], observation), t
                assert torch.equal(out["terminated"], terminated), t
                assert torch.equal(out["success"], terminated.to(torch.float64)), t
                assert torch.equal(env.source_info(out["state"])["success"], terminated.to(torch.float64)), t
                ends += terminated.numpy()
        finally:
            ref.close()
    print(f"terminations per row over {STEPS} steps: {ends.tolist()}")
    assert ends[0] >= 1 and ends[1] >= 1 and ends[2] == 0


def test_target_options():
    with se.make("DMCReacherQPosMatch", num_envs=2, device="cpu") as env:
        state = env.reset(seed=0, options={"target_qpos": [0.5, -0.25]})
        assert get_field(state, "task/target_qpos").tolist() == [[0.5, -0.25]] * 2
        state = env.reset(seed=np.array([4, 5]), rows=[1], options={"target_qpos": [[9.0, 9.0], [0.1, 0.2]]})
        assert get_field(state, "task/target_qpos").tolist() == [[0.5, -0.25], [0.1, 0.2]]
        restored = state.clone()
        env.reset(seed=1)
        env.set_state(restored)
        assert torch.equal(get_field(env.get_state(), "task/target_qpos"), get_field(restored, "task/target_qpos"))
        state = env.reset(seed=0, options={"target_qpos": [[np.nan, np.nan], [0.1, 0.2]]})
        assert get_field(state, "task/has_target_qpos")[:, 0].tolist() == [False, True]
        for bad in ([1.0], [[1.0, 2.0]] * 3, [np.nan, 0.0], [np.inf, 0.0]):
            with pytest.raises(ValueError):
                env.reset(options={"target_qpos": bad})
    with pytest.raises(ValueError):
        se.make("DMCReacherQPosMatch", num_envs=1, device="cpu", simulation_backend="mjwarp")


@pytest.mark.parametrize(("name", "task"), [("DMCReacherEasy", "easy"), ("DMCReacherQPosMatch", "hard")])
def test_qpos_and_qvel_reset_options_start_each_row_like_dm_control(name, task):
    """``qpos``/``qvel`` per row: dm_control's reset, then the joint values written and forwarded, for 200 steps."""
    num_envs, seed = 3, 7
    rng = np.random.default_rng(2)
    qpos, qvel = rng.uniform(-np.pi, np.pi, (num_envs, 2)), rng.uniform(-1, 1, (num_envs, 2))
    ref = SuiteReference("reacher", task, num_envs)
    try:
        with se.make(name, num_envs=num_envs, device="cpu") as env:
            state = env.reset(seed=seed, options={"qpos": qpos, "qvel": qvel})
            ref.reset(seed)
            for i, wrapper in enumerate(ref.envs):
                physics = wrapper.physics
                physics.data.qpos[:], physics.data.qvel[:] = qpos[i], qvel[i]
                physics.forward()
            want = ref.get_state()
            for key in ("qpos", "qvel", "warmstart", "time"):
                assert torch.equal(get_field(state, key), want[key]), key
            for t, action in enumerate(rng.uniform(-1, 1, (200, num_envs, 2))):
                out = env.step(torch.as_tensor(action), frames=None)
                want, reward, observation = ref.step(action)
                assert torch.equal(get_field(out["state"], "qpos"), want["qpos"]), t
                assert torch.equal(out["reward"], reward), t
                assert torch.equal(out["observation"], observation), t
            single = env.reset(seed=seed, options={"qpos": qpos[0], "qvel": qvel[0]})
            assert torch.equal(get_field(single, "qpos"), torch.as_tensor(np.tile(qpos[0], (num_envs, 1))))
            with pytest.raises(ValueError, match="go together"):
                env.reset(seed=seed, options={"qpos": qpos})
    finally:
        ref.close()

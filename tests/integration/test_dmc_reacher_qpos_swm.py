"""DMCReacherQPosMatch against stable-worldmodel's Reacher wrapper with ``task="qpos_match"``."""

from functools import partial

import numpy as np
import pytest
import torch

pytest.importorskip("dm_control")
pytestmark = pytest.mark.swm

import stable_envs as se  # noqa: E402
from stable_envs._core.state_schema import get_field, unfold  # noqa: E402
from tests.helpers.reference.dmc_semantics import DMCReference  # noqa: E402

STEPS = 600


def test_qpos_match_task_matches_the_wrapper():
    """Row 0's target is its reset configuration, so it ends at its first step; row 1 has no target."""
    from stable_worldmodel.envs.dmcontrol.reacher import ReacherDMControlWrapper

    seed = 31
    wrapper = partial(ReacherDMControlWrapper, task="qpos_match")
    with se.make("DMCReacherQPosMatch", num_envs=2, device="cpu") as env:
        target = get_field(env.reset(seed=seed), "qpos")[0].numpy()
        refs = [
            DMCReference("reacher", 1, options={"target_qpos": target}, wrapper=wrapper),
            DMCReference("reacher", 1, wrapper=wrapper),
        ]
        try:
            env.reset(seed=seed, options={"target_qpos": np.stack([target, np.full(2, np.nan)])})
            for instance, ref in enumerate(refs):
                ref.reset(seed + instance)
            actions = np.random.default_rng(seed).uniform(-1, 1, (STEPS, 2, 2))
            ends = np.zeros(2, int)
            for t, action in enumerate(actions):
                out = env.step(torch.as_tensor(action), frames=None)
                expected = [ref.step(action[instance : instance + 1]) for instance, ref in enumerate(refs)]
                ours = unfold(out["state"])
                for instance, result in enumerate(expected):
                    theirs = unfold(result["state"])
                    for key in theirs.keys(True, True):
                        assert torch.equal(ours[key][instance], theirs[key][0]), (t, instance, key)
                    for key in ("reward", "terminated", "observation", "score", ("info", "finger_position")):
                        assert torch.equal(out[key][instance], result[key][0]), (t, instance, key)
                ends += out["terminated"].numpy()
        finally:
            for ref in refs:
                ref.close()
    print(f"terminations per row over {STEPS} steps: {ends.tolist()}")
    assert ends[0] >= 1 and ends[1] == 0

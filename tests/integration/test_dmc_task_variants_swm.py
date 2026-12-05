"""Each DM Control task variant runs as the pinned stable-worldmodel wrapper runs the same task, over a full episode."""

import importlib
from functools import partial

import numpy as np
import pytest
import torch

import stable_envs as se
from stable_envs import get_field

pytest.importorskip("dm_control")
pytestmark = pytest.mark.swm

from tests.helpers.reference.dmc_semantics import WRAPPERS, DMCReference  # noqa: E402
from tests.helpers.reference.dmc_tasks import VARIANTS  # noqa: E402
from tests.helpers.reference.semantics import (  # noqa: E402
    check_reset_matches_reference,
    check_step_matches_reference,
    compare_state,
)

SEED = 5


def _make(name):
    from stable_envs.envs.dmcontrol import DMControlTrackCom

    # The trackcom classes draw with MJWarp or cpu3d; their simulation does not need that renderer.
    trackcom = issubclass(se.registry.REGISTRY[name], DMControlTrackCom)
    return se.make(name, num_envs=2, device="cpu", **({"backend": "opengl"} if trackcom else {}))


def _reference(name):
    domain, task = VARIANTS[name]
    module = importlib.import_module(f"stable_worldmodel.envs.dmcontrol.{domain}")
    return DMCReference(domain, 2, wrapper=partial(getattr(module, WRAPPERS[domain] + "DMControlWrapper"), task=task))


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variant_matches_stable_worldmodel_over_an_episode(name):
    """Full State, physics leaves, reward, termination, observation, score and info at every step of an episode and
    across the reset after it."""
    ref = _reference(name)
    try:
        with _make(name) as env:
            steps = ref.step_limit // 2 + 3
            actions = np.random.default_rng(SEED).uniform(-1, 1, (steps, 2, env.action_dim))
            check_reset_matches_reference(env, ref, seed=SEED)
            check_step_matches_reference(env, ref, actions)
    finally:
        ref.close()


#: Variants whose reward stays 0 under random actions from a reset: class -> (qpos, qvel, target position).
GOAL_STATES = {
    "DMCHopperStand": (0.0, 0.0, None),
    "DMCHopperHopBackward": (0.0, -3.0, None),
    "DMCReacherEasy": (0.0, 0.0, (0.26, 0.0, 0.01)),
}


@pytest.mark.parametrize("name", sorted(GOAL_STATES))
def test_variant_rewards_a_state_at_its_goal_as_stable_worldmodel_does(name):
    """From a State at the goal (upright, moving backward, or the fingertip on the target), every step matches."""
    qpos, speed, target = GOAL_STATES[name]
    ref = _reference(name)
    try:
        with _make(name) as env:
            check_reset_matches_reference(env, ref, seed=SEED)
            state = env.get_state().clone()
            get_field(state, "qpos").fill_(qpos)
            get_field(state, "qvel").zero_()
            get_field(state, "qvel")[:, 0] = speed
            if target is not None:
                get_field(state, "task/target_pos")[:] = torch.tensor(target, dtype=torch.float64)
            env.set_state(state)
            ref.set_state(state)
            rewards = []
            for action in np.random.default_rng(SEED).uniform(-0.1, 0.1, (8, 2, env.action_dim)):
                actual = env.step(action, states=None, frames=None).exclude("valid")
                compare_state(actual, ref.step(action))
                rewards.append(actual["reward"])
            assert bool((torch.stack(rewards) > 0).any()), f"{name}: the goal State gave no reward"
    finally:
        ref.close()

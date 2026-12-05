"""The DM Control task variants reproduce their source tasks: dm_control's own tasks over a full episode, and the
stable-worldmodel goals step by step through corpora recorded from the pinned stable-worldmodel wrappers."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("dm_control")

import stable_envs as se  # noqa: E402
from stable_envs._core.state_schema import get_field, schema_of, unfold  # noqa: E402
from stable_envs.envs.dmcontrol.simulation.factory import make_batch  # noqa: E402
from stable_envs.envs.dmcontrol.simulation.goals import VARIANTS as SIMULATOR_VARIANTS  # noqa: E402
from tests.helpers.reference.dmc_suite import SuiteReference  # noqa: E402
from tests.helpers.reference.dmc_tasks import (  # noqa: E402
    CORPORA,
    DOMAIN_CLASSES,
    SUITE_MODELS,
    SUITE_TASKS,
    VARIANTS,
)
from tests.helpers.reference.oracle import assert_outputs, state_at  # noqa: E402
from tests.helpers.reference.saved import FROZEN_FLOAT64_ATOL, SWM_PIN  # noqa: E402
from tests.helpers.reference.semantics import compare_state  # noqa: E402

FIXTURES = Path(__file__).parents[1] / "fixtures/semantics/dmc_goals"
PER_TASK = ("output/reward", "output/score", "state/task/cumulative_reward")
CORPUS_CLASSES = {name: domain for domain, names in CORPORA.items() for name in names}
SEED = 3


def _make(name, num_envs=2):
    from stable_envs.envs.dmcontrol import DMControlTrackCom

    # The trackcom classes draw with MJWarp or cpu3d; their simulation does not need that renderer.
    trackcom = issubclass(se.registry.REGISTRY[name], DMControlTrackCom)
    return se.make(name, num_envs=num_envs, device="cpu", **({"backend": "opengl"} if trackcom else {}))


def _source_fields(state):
    return unfold(state).exclude("physics")


@pytest.mark.parametrize("name", SUITE_MODELS)
def test_suite_task_matches_dm_control_over_an_episode(name):
    """Every step of a full episode and the reset after it: State, reward, observation and no termination."""
    ref = SuiteReference(*SUITE_TASKS[name], 2)
    try:
        with _make(name) as env:
            steps = ref.step_limit // 2 + 3
            actions = np.random.default_rng(SEED).uniform(-1, 1, (steps, 2, env.action_dim))
            compare_state(_source_fields(env.reset(seed=SEED)), ref.reset(SEED))
            for action in actions:
                result = env.step(action, frames=None)
                expected, reward, observation = ref.step(action)
                compare_state(_source_fields(result["state"]), expected)
                assert torch.equal(result["reward"], reward)
                assert torch.equal(result["observation"], observation)
                assert not result["terminated"].any() and not result["truncated"].any()
            assert bool((ref.get_state()["lifecycle", "step_count"] < steps).all()), "the episode did not reset"
    finally:
        ref.close()


@pytest.mark.parametrize("name", ["DMCHopperStand", "DMCReacherEasy"])
def test_suite_task_rewards_a_state_at_its_goal_as_dm_control_does(name):
    """Random actions from a reset give these tasks no reward; from an upright Hopper or a fingertip on the target,
    every step matches dm_control."""
    ref = SuiteReference(*SUITE_TASKS[name], 2)
    try:
        with _make(name) as env:
            env.reset(seed=SEED)
            ref.reset(SEED)
            state = env.get_state().clone()
            get_field(state, "qpos").zero_()
            get_field(state, "qvel").zero_()
            get_field(state, "warmstart").zero_()
            get_field(state, "time").zero_()
            for wrapper in ref.envs:
                physics = wrapper.physics
                with physics.reset_context():
                    if name == "DMCReacherEasy":
                        physics.named.model.geom_pos["target"] = (0.26, 0.0, 0.01)
                    physics.data.qpos[:] = 0
                    physics.data.qvel[:] = 0
            if name == "DMCReacherEasy":
                get_field(state, "task/target_pos")[:] = torch.tensor((0.26, 0.0, 0.01), dtype=torch.float64)
            env.set_state(state)
            rewards = []
            for action in np.random.default_rng(SEED).uniform(-0.1, 0.1, (8, 2, env.action_dim)):
                result = env.step(action, frames=None)
                expected, reward, observation = ref.step(action)
                compare_state(_source_fields(result["state"]).select("qpos", "qvel"), expected.select("qpos", "qvel"))
                assert torch.equal(result["reward"], reward)
                assert torch.equal(result["observation"], observation)
                rewards.append(reward)
            assert bool((torch.stack(rewards) > 0).any()), f"{name}: the goal State gave no reward"
    finally:
        ref.close()


def _manifest():
    return json.loads((FIXTURES / "manifest.json").read_text())


@pytest.mark.parametrize("domain", sorted(CORPORA))
def test_corpus_file_matches_its_manifest(domain):
    manifest = _manifest()
    assert manifest["reference_commit"] == SWM_PIN
    entry = manifest["domains"][domain]
    assert hashlib.sha256((FIXTURES / entry["file"]).read_bytes()).hexdigest() == entry["sha256"]
    assert entry["tasks"] == {VARIANTS[name][1]: name for name in CORPORA[domain]}


@pytest.mark.parametrize("name", sorted(CORPUS_CLASSES))
def test_variant_replays_every_recorded_step_from_restored_states(name):
    domain, task = VARIANTS[name]
    entry = _manifest()["domains"][domain]
    key = se.registry.REGISTRY[name].SIMULATOR
    with np.load(FIXTURES / entry["file"], allow_pickle=False) as data:
        arrays = {k: v for k, v in data.items() if not k.startswith("task/")}
        arrays.update({k: data[f"task/{task}/{k}"] for k in PER_TASK})
        batch = arrays["actions"].shape[1]
        env = make_batch(key, batch)
        try:
            # Each step starts from the recorded State, so platform roundoff cannot compound through chaotic dynamics.
            for t, action in enumerate(arrays["actions"]):
                expected = env.schema.fold(state_at(arrays, t, batch=batch, physics=env.physics_layout), [batch])
                env.set_state(expected)
                result = env.step(action)
                compare_state(
                    unfold(result["state"]).exclude("warmstart"),
                    state_at(arrays, t + 1, batch=batch, physics=env.physics_layout).exclude("warmstart"),
                    atol=FROZEN_FLOAT64_ATOL,
                )
                assert_outputs(result, arrays, t, equal_nan=True)
        finally:
            env.close()


def test_every_variant_class_has_a_simulator_and_a_source_task():
    registered = {name: se.registry.REGISTRY[name].SIMULATOR for name in VARIANTS}
    assert sorted(registered.values()) == sorted(SIMULATOR_VARIANTS)
    for name, key in registered.items():
        cls = se.registry.REGISTRY[name]
        assert key == f"{cls.DOMAIN}-{cls.TASK}"
        assert SIMULATOR_VARIANTS[key][0] == VARIANTS[name][0] == cls.DOMAIN


@pytest.mark.parametrize("name", sorted(VARIANTS))
def test_variant_keeps_its_domain_class_action_variation_and_state_fields(name):
    domain = VARIANTS[name][0]
    with _make(name) as env, _make(DOMAIN_CLASSES[domain]) as base:
        assert env.action_spec.shape == base.action_spec.shape
        assert env.variation_space.names() == base.variation_space.names()
        assert env.physics_variation_leaves == base.physics_variation_leaves
        assert schema_of(env.get_state()).names == schema_of(base.get_state()).names
        info = se.info(name)
        if name in SUITE_TASKS:
            assert info["reference_id"] == "dm_control/{}-{}".format(*SUITE_TASKS[name])
        else:
            assert info["reference_id"] == "stable_worldmodel/{}-{}".format(*VARIANTS[name])

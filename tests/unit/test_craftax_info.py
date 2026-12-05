"""``source_info`` of the Craftax classes equals the observation and info of upstream's reset and step."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import stable_envs as se
from stable_envs import get_field

jax = pytest.importorskip("jax")
pytest.importorskip("craftax")

from tests.helpers.reference.craftax import NAMES, actions  # noqa: E402

pytestmark = pytest.mark.unit

SEED = 11
NUM_ENVS = 3
STEPS = 200


def _upstream(reference_id: str):
    """Jitted single-environment reset and step that keep upstream's info, with the wrapper key handling."""
    from craftax.craftax_env import make_craftax_env_from_name

    env = make_craftax_env_from_name(reference_id, auto_reset=False)
    params = env.default_params

    def reset(key):
        kept, used = jax.random.split(key)
        obs, state = env.reset(used, params)
        return obs, state, kept

    def step(key, state, action):
        kept, used = jax.random.split(key)
        obs, state, reward, done, info = env.step(used, state, action, params)
        return obs, state, done, info, kept

    return jax.jit(reset), jax.jit(step)


#: ``source_info`` computes the observation in a program of its own. XLA fuses its float32 arithmetic in another
#: way than upstream's step does, so a value can differ in its last bits.
OBS_ATOL = 2.5e-7


def _assert_info(got, instance: int, obs, engine, info) -> None:
    np.testing.assert_allclose(got["observation"][instance].cpu().numpy(), np.asarray(obs), rtol=0, atol=OBS_ATOL)
    np.testing.assert_array_equal(got["achievements"][instance].cpu().numpy(), np.asarray(engine.achievements))
    for key, value in info.items():
        assert got[key].dtype == torch.from_numpy(np.asarray(value)).dtype, key
        np.testing.assert_array_equal(got[key][instance].cpu().numpy(), np.asarray(value), err_msg=key)


@pytest.mark.parametrize("name", NAMES)
def test_source_info_after_reset_and_steps_equals_upstream(name):
    with se.make(name, num_envs=NUM_ENVS, device="cpu") as env, jax.default_device(jax.devices("cpu")[0]):
        reset, step = _upstream(env.reference_id)
        instances = [list(reset(jax.random.PRNGKey(SEED + i))) for i in range(NUM_ENVS)]
        got = env.source_info(env.reset(seed=SEED))
        assert got.batch_size == torch.Size([NUM_ENVS])
        info_keys = None
        for i, (obs, engine, _) in enumerate(instances):
            _assert_info(got, i, obs, engine, {})
            assert not got["achievements"][i].any()
        assert (got["discount"] == 1).all()
        sequence = actions(env, STEPS, SEED)
        ended = set()
        for t in range(STEPS):
            state = env.step(torch.as_tensor(sequence[t]), frames=None)["state"]
            got = env.source_info(state)
            for i in set(range(NUM_ENVS)) - ended:
                _, engine, key = instances[i]
                obs, engine, done, info, key = step(key, engine, int(sequence[t, i, 0]))
                instances[i] = [obs, engine, key]
                _assert_info(got, i, obs, engine, info)
                info_keys = set(info)
                if bool(done):
                    # A row that ends is compared at its last step only.
                    ended.add(i)
                    assert got["discount"][i].item() == 0.0
        assert len(ended) < NUM_ENVS
        assert set(got.keys()) == info_keys | {"observation", "achievements"}
        assert any(name.startswith("Achievements/") for name in info_keys) and "discount" in info_keys
        assert ("score" in info_keys) == ("Classic" in name)


@pytest.mark.parametrize("name", ["CraftaxClassicSymbolic", "CraftaxPixels"])
def test_source_info_at_an_episode_end_equals_upstream(name):
    """A row that dies with unlocked achievements gets upstream's achievement values and a zero discount."""
    with se.make(name, num_envs=NUM_ENVS, device="cpu") as env, jax.default_device(jax.devices("cpu")[0]):
        reset, step = _upstream(env.reference_id)
        instances = [list(reset(jax.random.PRNGKey(SEED + i))) for i in range(NUM_ENVS)]
        state = env.reset(seed=SEED)
        get_field(state, "engine/player_health")[1] = 0
        get_field(state, "engine/achievements")[1, :3] = True
        obs, engine, key = instances[1]
        instances[1][1] = engine.replace(
            player_health=engine.player_health * 0, achievements=engine.achievements.at[:3].set(True)
        )
        env.set_state(state)
        sequence = actions(env, 1, SEED)
        got = env.source_info(env.step(torch.as_tensor(sequence[0]), frames=None)["state"])
        for i in range(NUM_ENVS):
            _, engine, key = instances[i]
            obs, engine, done, info, _ = step(key, engine, int(sequence[0, i, 0]))
            assert bool(done) == (i == 1)
            _assert_info(got, i, obs, engine, info)
        values = [got[k][1].item() for k in got.keys() if k.startswith("Achievements/")]
        assert values.count(100.0) >= 3 and got["discount"][1].item() == 0.0


def test_source_info_of_rows_equals_the_rows_of_source_info():
    with se.make("CraftaxClassicSymbolic", num_envs=NUM_ENVS, device="cpu") as env:
        env.reset(seed=SEED)
        state = env.step(torch.as_tensor(actions(env, 1, SEED)[0]), frames=None)["state"]
        full, rows = env.source_info(state), torch.tensor([2, 0])
        part = env.source_info(state[rows])
        assert part.batch_size == torch.Size([2])
        for key in full.keys():
            assert torch.equal(part[key], full[key][rows]), key


def test_source_info_refuses_what_is_not_a_state():
    with se.make("CraftaxClassicSymbolic", num_envs=1, device="cpu") as env:
        with pytest.raises(TypeError, match="State TensorDict"):
            env.source_info(torch.zeros(1, 3))
        state = env.reset(seed=SEED)
        with pytest.raises(ValueError, match="no rows"):
            env.source_info(state[:0])

"""Partial resets and restores of PushT rows whose body shapes give the contact cache another slot layout."""

import numpy as np
import pytest
import torch

import stable_envs as snv
from stable_envs import get_field
from stable_envs._core.state_schema import unfold
from stable_envs.envs.pusht.simulation.batch import CONTACT_COUNTS, contact_layouts, contact_slots, relayout_contacts

HORIZON = 200
HISTORY = ("history/actions", "history/dtypes", "history/valid")
CONTACTS = ("current/jax/impulse", "current/jax/identifiers")
DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=[pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]
    ),
]
#: Per-row body shapes: the disc agent with the T block (the default), a T agent with the plus block, and a
#: square agent with the square block.
DEFAULT = None
WIDE = {"variation_values": {"agent.shape": [2, 0, 4, 0, 2], "block.shape": [7, 2, 4, 2, 7]}}
SMALL = {"variation_values": {"agent.shape": [4, 4, 4, 4, 4], "block.shape": [4, 4, 4, 4, 4]}}
PLUS = {"variation_values": {"agent.shape": [0, 0, 0, 0, 0], "block.shape": [7, 2, 2, 2, 2]}}


def _layout(state):
    pieces, circle = contact_layouts(state)
    return int(pieces.max()), bool(circle.all())


def _rows_equal(actual, expected, rows):
    """The ``rows`` of two States are equal, with the contact cache of ``expected`` moved to the layout of ``actual``.

    The action history can be wider in one State; the extra columns must be zero.
    """
    expected = relayout_contacts(expected, _layout(expected), _layout(actual))
    actual, expected = unfold(actual), unfold(expected)
    assert set(actual.keys(True, True)) == set(expected.keys(True, True))
    rows = torch.as_tensor(rows)
    for key in expected.keys(True, True):
        name = "/".join(key)
        a, e = actual.get(key)[rows.to(actual.device)], expected.get(key)[rows.to(expected.device)]
        if a.shape != e.shape:
            assert name in HISTORY, f"{name}: shape {tuple(a.shape)} != {tuple(e.shape)}"
            width = min(a.shape[1], e.shape[1])
            assert not a[:, width:].any() and not e[:, width:].any(), name
            a, e = a[:, :width], e[:, :width]
        torch.testing.assert_close(a, e, rtol=0, atol=0, equal_nan=True, msg=lambda m, name=name: f"{name}: {m}")


def _rollout(env, actions):
    return [env.step(action, states=None, frames=None)["state"] for action in actions]


def _actions(env, rng):
    return [env.action_spec.sample(env.num_envs, rng=rng) for _ in range(HORIZON)]


def test_contact_slots_cover_every_cache_size():
    sizes = {len(contact_slots(pieces, circle)) for pieces in (1, 2, 3) for circle in (False, True)}
    assert sizes == set(CONTACT_COUNTS)
    for pieces in (1, 2, 3):
        assert len(set(contact_slots(pieces, False))) == 2 * pieces**2 + 16 * pieces
        assert set(contact_slots(pieces, True)) < set(contact_slots(pieces, False))
        assert set(contact_slots(pieces, False)) <= set(contact_slots(3, False))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("backend", ["numba", "jax"])
@pytest.mark.parametrize(
    "first,second",
    [(WIDE, DEFAULT), (DEFAULT, WIDE), (PLUS, DEFAULT), (SMALL, PLUS), ({"variation": ["all"]}, DEFAULT)],
    ids=["wide-default", "default-wide", "plus-default", "small-plus", "all-default"],
)
def test_rows_reset_with_other_body_shapes_matches_full_reset(first, second, backend, device):
    rows = torch.tensor([False, True, False, True, True])
    rng = np.random.default_rng(0)
    make = dict(num_envs=5, device=device, simulation_backend=backend)
    with snv.make("PushT", **make) as env, snv.make("PushT", **make) as ref:
        env.reset(seed=3, options=first)
        for action in _actions(env, rng)[:3]:
            env.step(action, frames=None)
        before, variation = env.get_state(), env.get_variation().clone()
        state = env.reset(41, rows=rows, options=second)
        torch.testing.assert_close(env.get_variation()[~rows], variation[~rows], rtol=0, atol=0)
        _rows_equal(state, before, ~rows)
        ref.reset(seed=3, options=first)
        ref.set_state(before)
        expected = ref.reset(seed=41, options=second)
        _rows_equal(state, expected, rows)
        torch.testing.assert_close(env.get_variation()[rows], ref.get_variation()[rows], rtol=0, atol=0)
        env.set_state(state)
        _rows_equal(env.get_state(), state, torch.ones(5, dtype=torch.bool))
        actions = _actions(env, rng)
        after = _rollout(env, actions)
        for got, want in zip(after, _rollout(ref, actions), strict=True):
            _rows_equal(got, want, rows)
        ref.reset(seed=3, options=first)
        ref.set_state(before)
        for got, want in zip(after, _rollout(ref, actions), strict=True):
            _rows_equal(got, want, ~rows)
        assert any(bool(get_field(got, "current/contacts").any()) for got in after)


@pytest.mark.parametrize("backend", ["numba", "jax"])
def test_set_state_rows_from_other_body_shapes(backend):
    rows = torch.tensor([True, False, True, False, False])
    with (
        snv.make("PushT", num_envs=5, simulation_backend=backend) as env,
        snv.make("PushT", num_envs=5, simulation_backend=backend) as other,
    ):
        for kept_options, given_options in ((DEFAULT, WIDE), (WIDE, DEFAULT), (PLUS, SMALL)):
            kept = env.reset(seed=1, options=kept_options)
            given = other.reset(seed=2, options=given_options)
            assert get_field(kept, CONTACTS[0]).shape != get_field(given, CONTACTS[0]).shape
            env.set_state(given, rows=rows)
            _rows_equal(env.get_state(), given, rows)
            _rows_equal(env.get_state(), kept, ~rows)


def test_relayout_round_trips_the_contact_cache():
    with snv.make("PushT", num_envs=5) as env:
        env.reset(seed=4, options=PLUS)
        rng = np.random.default_rng(1)
        for action in _actions(env, rng)[:40]:
            state = env.step(action, frames=None)["state"]
        source = _layout(state)
        assert source == (3, True)
        wide = relayout_contacts(state, source, (3, False))
        assert get_field(wide, CONTACTS[0]).shape[1] == len(contact_slots(3, False))
        back = relayout_contacts(wide, (3, False), source)
        for name in CONTACTS:
            torch.testing.assert_close(get_field(back, name), get_field(state, name), rtol=0, atol=0)
        env.set_state(back)

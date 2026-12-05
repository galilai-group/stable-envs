"""``PushT.goal_render_state`` draws the goal image of the source reset byte for byte."""

import os

import numpy as np
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
pytest.importorskip("pymunk")
torch = pytest.importorskip("torch")
pytest.importorskip("pygame")
pytest.importorskip("cv2")

import stable_envs as snv
from stable_envs.envs.pusht.simulation import numeric

pytestmark = pytest.mark.unit


def _source_goals(env):
    return np.stack([owner.env._goal for owner in env._simulator.envs])


@pytest.mark.parametrize("name", ["PushT", "PushTDiscrete"])
@pytest.mark.parametrize(("num_envs", "seed"), [(4, 0), (4, 11), (16, 3)])
def test_goal_frames_equal_the_source_goal_images(name, num_envs, seed):
    env = snv.make(name, num_envs=num_envs, device="cpu")
    try:
        state = env.reset(seed=seed)
        want = _source_goals(env)
        np.testing.assert_array_equal(env.render(env.goal_render_state(state)).numpy(), want)
        actions = torch.full((num_envs, 5, 2), 3 if name == "PushTDiscrete" else 0.4)
        later = env.step(actions.to(env.action_spec.dtype))["state"]
        np.testing.assert_array_equal(env.render(env.goal_render_state(later)).numpy(), want)
    finally:
        env.close()


def test_a_goal_scene_with_more_segments_than_the_state_keeps_draws_from_the_reset():
    """A row whose goal segment count exceeds ``GOAL_SEGMENTS`` takes its segments from a source reset."""
    env = snv.PushT(num_envs=3, device="cpu")
    try:
        state = env.reset(seed=0)
        snv.get_field(state, "anchor/goal_scene/render_segment_count")[1] = numeric.GOAL_SEGMENTS + 1
        np.testing.assert_array_equal(env.render(env.goal_render_state(state)).numpy(), _source_goals(env))
    finally:
        env.close()


def test_rows_that_end_inside_a_sequence_keep_the_goal_of_their_reset():
    env = snv.PushT(num_envs=3, device="cpu")
    try:
        env.reset(seed=6)
        goal = snv.get_field(env.get_state(), "anchor/goal/value")[0].numpy().copy()
        # Every row starts at its goal, so it succeeds on the first action and holds for the rest of the sequence.
        state = env.reset(seed=6, options={"state": goal, "goal_state": goal})
        want = _source_goals(env)
        out = env.step(torch.zeros(3, 6, 2))
        assert out["valid"][:, 0].all() and not out["valid"][:, 1:].any()
        np.testing.assert_array_equal(env.render(env.goal_render_state(out["state"])).numpy(), want)
        for name in ("anchor/goal/value", "anchor/goal_scene/block/position"):
            assert torch.equal(snv.get_field(out["state"], name), snv.get_field(state, name)), name
    finally:
        env.close()


def test_goal_render_state_is_a_render_state_that_set_state_refuses():
    env = snv.PushT(num_envs=4, device="cpu")
    try:
        env.reset(seed=5)
        state = env.step(torch.full((4, 2), -0.3))["state"]
        before = state.clone()
        goal = env.goal_render_state(state)
        assert all(torch.equal(a, b) for a, b in zip(state.values(True, True), before.values(True, True)))
        rows = torch.tensor([3, 0])
        np.testing.assert_array_equal(
            env.render(env.goal_render_state(state[rows])).numpy(), env.render(goal).numpy()[rows.numpy()]
        )
        with pytest.raises((TypeError, ValueError)):
            env.set_state(goal)
    finally:
        env.close()


@pytest.mark.parametrize("overlap", [False, True])
def test_drawn_scene_segments_equal_the_contact_draw(overlap):
    """``drawn_scene`` skips the contact draw when the last step counted no contact; the draw then has none."""
    from stable_envs.envs.pusht.simulation.contacts import capture_contacts
    from stable_envs.envs.pusht.simulation.replay import PushTReplay

    replay = PushTReplay(config={"resolution": 32}, seed=0)
    try:
        touching = 0
        for seed in range(40):
            options = None
            if overlap:
                block = np.random.default_rng(seed).uniform(150, 350, 2)
                start = np.array([*(block + [0.0, 20.0 + seed]), *block, 0.1 * seed, 0.0, 0.0])
                options = {"state": start}
            replay.env.reset(seed=seed, options=options)
            scene = numeric.drawn_scene(replay.env)
            segments, count = capture_contacts(replay.env.space)
            assert int(scene["render_segment_count"]) == int(count)
            np.testing.assert_array_equal(scene["render_segments"], segments)
            touching += int(count) > 0
        assert touching > 0 or not overlap
    finally:
        replay.close()


def _poses(rng, count):
    return np.column_stack(
        [rng.uniform(80, 430, (count, 4)), rng.uniform(0, 2 * np.pi, count), np.zeros((count, 2))]
    ).astype(np.float64)


@pytest.mark.parametrize("name", ["PushT", "PushTDiscrete"])
@pytest.mark.parametrize("num_envs", [3, 8])
def test_per_row_start_and_goal_states_follow_the_source(name, num_envs):
    """``state`` and ``goal_state`` of shape ``(num_envs, 7)`` give each row the source reset with its own row.

    Eight environments reset in worker processes on Linux; three reset in the parent.
    """
    from stable_envs.envs.pusht.simulation.task import PushT as SourcePushT
    from stable_envs.envs.pusht.simulation.task import PushTDiscrete as SourcePushTDiscrete

    rng = np.random.default_rng(num_envs)
    starts, goals = _poses(rng, num_envs), _poses(rng, num_envs)
    source = (SourcePushTDiscrete if name == "PushTDiscrete" else SourcePushT)()
    try:
        with snv.make(name, num_envs=num_envs, device="cpu") as env:
            state = env.reset(seed=4, options={"state": starts, "goal_state": goals})
            frames = env.render(env.goal_render_state(state)).numpy()
            for i in range(num_envs):
                observation = source.reset(seed=4 + i, options={"state": starts[i], "goal_state": goals[i]})[0]
                np.testing.assert_array_equal(
                    snv.get_field(state, "current/observation")[i].numpy(), observation["state"]
                )
                np.testing.assert_array_equal(snv.get_field(state, "anchor/goal/value")[i].numpy(), goals[i])
                np.testing.assert_array_equal(frames[i], source._goal)
            # A reset of some rows takes their entries of the per-row options and keeps the other rows.
            mask = np.zeros(num_envs, bool)
            mask[1] = True
            again = env.reset(seed=np.arange(num_envs) + 20, rows=mask, options={"state": goals, "goal_state": starts})
            observation = source.reset(seed=21, options={"state": goals[1], "goal_state": starts[1]})[0]
            np.testing.assert_array_equal(snv.get_field(again, "current/observation")[1].numpy(), observation["state"])
            np.testing.assert_array_equal(snv.get_field(again, "anchor/goal/value")[1].numpy(), starts[1])
            kept = np.flatnonzero(~mask)
            for key in ("current/observation", "anchor/goal/value"):
                assert torch.equal(snv.get_field(again, key)[kept], snv.get_field(state, key)[kept]), key
            with pytest.raises(ValueError, match="seven finite"):
                env.reset(seed=0, options={"state": starts[:2]})
    finally:
        source.close()

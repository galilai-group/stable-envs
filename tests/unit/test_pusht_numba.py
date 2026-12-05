"""PushT Numba and Triton physics: backend routing, agreement with the JAX solver, and Pymunk tracking."""

from contextlib import closing

import numpy as np
import pytest
import torch

pytest.importorskip("numba")

from stable_envs import get_field
from stable_envs._core.state_schema import unfold
from stable_envs.envs.pusht.semantics import PushT  # noqa: E402
from stable_envs.envs.pusht.simulation.execution import pusht_backend  # noqa: E402
from stable_envs.envs.pusht.simulation.numba_batch import PushTNumbaAdapter  # noqa: E402
from stable_envs.envs.pusht.simulation.numba_physics import advance_batch  # noqa: E402
from stable_envs.envs.pusht.simulation.replay_batch import PushTReplayAdapter  # noqa: E402
from tests.helpers.reference.semantics import assert_same_state  # noqa: E402


def test_backend_routing():
    for device in ("cpu", "cuda"):
        assert pusht_backend(device) == "numba"
        assert pusht_backend(device, "auto") == "numba"
        assert pusht_backend(device, None) == "numba"
        assert pusht_backend(device, "jax") == "jax"
        assert pusht_backend(device, "numba") == "numba"
    assert pusht_backend("cuda", "triton") == "triton"
    with pytest.raises(ValueError, match="requires device='cuda'"):
        pusht_backend("cpu", "triton")
    with pytest.raises(ValueError, match="simulation_backend"):
        pusht_backend("cpu", "pymunk")


def test_public_env_records_its_backend():
    with PushT(num_envs=2, device="cpu", size=32) as env:
        assert env.simulation_backend == "numba" and env.execution_mode == "NATIVE_NUMBA"
        assert isinstance(env._simulator, PushTNumbaAdapter)
    if torch.cuda.is_available():
        with PushT(num_envs=2, device="cuda", size=32, simulation_backend="triton") as env:
            assert env.simulation_backend == "triton" and env.execution_mode == "NATIVE_TRITON"
        with PushT(num_envs=2, device="cuda", size=32) as env:
            assert env.simulation_backend == "numba" and env.execution_mode == "NATIVE_NUMBA"
            out = env.step(torch.full((2, 2), 0.3, device="cuda"), frames=None)
            assert out["reward"].is_cuda and get_field(out["state"], "current/observation").is_cuda


@pytest.mark.parametrize("variety", [False, True])
def test_one_step_matches_the_jax_solver(variety):
    """From the same solver state, a Numba step equals a JAX CPU step to rounding, contacts and all."""
    import jax

    from stable_envs.envs.pusht.simulation.jax_batch import enable_x64
    from stable_envs.envs.pusht.simulation.jax_physics import advance

    count = 16
    options = None
    if variety:
        options = [
            dict(variation=[], variation_values={"agent.shape": i % 8, "block.shape": i % 7 + 1}) for i in range(count)
        ]
    with closing(PushTNumbaAdapter(count, "cpu", 3, config=dict(resolution=32))) as env:
        env.reset(5, options)
        rng = np.random.default_rng(0)
        geometry = tuple(value.numpy() for value in env._geometry)
        order = env._tree_order.numpy()
        names = ("body", "bias", "impulse", "identifiers", "tree", "tree_bounds")
        contacts = 0
        for _ in range(60):
            body = env._body.numpy()
            toward = body[:, 1, :2] - body[:, 0, :2]
            toward /= np.linalg.norm(toward, axis=1, keepdims=True)
            target = body[:, 0, :2] + 60 * toward + rng.normal(0, 20, (count, 2))
            before = {name: getattr(env, "_" + name).numpy().copy() for name in names}
            with enable_x64(), jax.default_device(jax.devices("cpu")[0]):
                expected = [
                    np.asarray(v) for v in advance(*before.values(), order, geometry, target, env._circle, False, 0.0)
                ]
            counts = np.zeros((count, 2), np.int64)
            lines = np.zeros((count, 90, 8))
            advance_batch(
                *(getattr(env, "_" + name).numpy() for name in names),
                order,
                *geometry,
                target,
                False,
                0.0,
                env._circle,
                np.ones(count, np.bool_),
                counts,
                lines,
            )
            for name, want in zip(names[:3], expected, strict=False):
                np.testing.assert_allclose(getattr(env, "_" + name).numpy(), want, rtol=0, atol=1e-6, err_msg=name)
            # An identifier matters only where it keeps an impulse; elsewhere ties between equal faces may differ.
            held = expected[2] > 0
            np.testing.assert_array_equal(env._identifiers.numpy()[held], expected[3][held])
            np.testing.assert_array_equal(env._tree.numpy(), expected[4])
            np.testing.assert_allclose(env._tree_bounds.numpy(), expected[5], rtol=0, atol=1e-6)
            np.testing.assert_array_equal(counts[:, 0], expected[6])
            np.testing.assert_array_equal(counts[:, 1], expected[8])
            np.testing.assert_allclose(lines, expected[7], rtol=0, atol=1e-6)
            contacts += int(counts[:, 0].sum())
            # Continue from the JAX state so rounding does not compound.
            for name, want in zip(names, expected, strict=False):
                getattr(env, "_" + name).numpy()[:] = want
        assert contacts > 0


@pytest.mark.parametrize(
    "initial,action,steps,atol",
    [
        ([480, 100, 200, 250, 0, 0, 0], [1.0, 0.0], 200, 5e-4),
        ([100, 215, 200, 200, 0, 0, 0], [0.5, 0.0], 200, 5e-4),
        ([300, 300, 200, 250, 0, 0, 0], [1.6, -1.3], 200, 2e-2),
    ],
)
def test_relative_controls_and_contact_track_pymunk(initial, action, steps, atol):
    """The cases and bounds of the JAX solver's Pymunk tracking test."""
    options = dict(
        variation=[], state=np.array(initial, np.float64), goal_state=np.array([100, 100, 300, 250, np.pi / 4, 0, 0])
    )
    with (
        closing(PushTNumbaAdapter(1, "cpu", 0, config=dict(resolution=32))) as env,
        closing(PushTReplayAdapter(1, "cpu", 0, config=dict(resolution=32))) as ref,
    ):
        env.reset(0, options)
        ref.reset(0, options)
        for _ in range(steps):
            got = env.step(torch.tensor([action], dtype=torch.float32))
            want = ref.step(np.array([action], np.float32))
            np.testing.assert_allclose(
                get_field(got["state"], "current/observation"),
                get_field(want["state"], "current/observation"),
                atol=atol,
                rtol=0,
            )
            assert got["reward"].item() == pytest.approx(want["reward"].item(), abs=atol)
            assert got["success"].item() == want["success"].item()


@pytest.mark.parametrize("discrete", [False, True])
def test_masked_steps_checkpoints_and_cuda_tensors(discrete):
    """A masked step leaves the inactive environments alone, and a checkpoint restores without physics."""
    cases = [(PushTNumbaAdapter, "cpu")]
    if torch.cuda.is_available():
        from stable_envs.envs.pusht.simulation.triton_batch import PushTTritonAdapter

        cases += [(PushTNumbaAdapter, "cuda"), (PushTTritonAdapter, "cuda")]
    results = []
    for cls, device in cases:
        with closing(cls(3, device, 4, discrete=discrete, config=dict(resolution=32))) as env:
            env.reset(9)
            a = torch.tensor([[3, 4], [8, 9], [15, 0]] if discrete else [[0.2, -0.3], [-0.4, 0.5], [1.0, 1.0]])
            a = a.to(device)
            for _ in range(5):
                env.step(a)
            before = env.get_state()
            mask = torch.tensor([True, False, True], device=device)
            out = env.step(a, active=mask)
            for key, value in unfold(before)["current"].items(True, True):
                assert torch.equal(value[1], unfold(out["state"])["current"][key][1]), key
            checkpoint = out["state"]
            expected = env.step(a)
            env.set_state(checkpoint)
            assert_same_state(checkpoint, env.get_state())
            assert_same_state(expected, env.step(a))
            results.append(expected)
    for result in results[1:]:
        np.testing.assert_allclose(
            get_field(result["state"], "current/observation").cpu(),
            get_field(results[0]["state"], "current/observation"),
            atol=0.05,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("variety", [False, True])
def test_triton_steps_like_numba(variety):
    """The float32 Triton kernel and the float64 Numba kernel take the same steps from the same State."""
    from stable_envs.envs.pusht.simulation.triton_batch import PushTTritonAdapter

    count = 8
    options = None
    if variety:
        options = [
            dict(variation=[], variation_values={"agent.shape": i % 8, "block.shape": i % 7 + 1}) for i in range(count)
        ]
    config = dict(resolution=32)
    with (
        closing(PushTTritonAdapter(count, "cuda", 3, config=config)) as gpu,
        closing(PushTNumbaAdapter(count, "cpu", 3, config=config)) as cpu,
    ):
        gpu.reset(5, options)
        cpu.reset(5, options)
        rng = np.random.default_rng(1)
        for _ in range(20):
            # Each step starts both kernels from the Numba State, so float32 rounding does not compound.
            gpu.set_state(cpu.get_state().to("cuda"))
            action = torch.as_tensor(rng.uniform(-1, 1, (count, 2)), dtype=torch.float32)
            got, want = gpu.step(action.cuda()), cpu.step(action)
            torch.testing.assert_close(
                get_field(got["state"], "current/observation").cpu(),
                get_field(want["state"], "current/observation"),
                rtol=0,
                atol=0.05,
            )
            torch.testing.assert_close(got["reward"].cpu(), want["reward"], rtol=0, atol=0.05)


def test_cpu_frames_and_states_do_not_depend_on_the_step_thread_counts():
    def rollout(native_threads):
        before = torch.get_num_threads()
        torch.set_num_threads(4)
        try:
            with closing(PushT(num_envs=6, size=96, device="cpu")) as env:
                assert env.native_step_threads
                env.native_step_threads = native_threads
                env.reset(seed=3)
                actions = torch.linspace(-1, 1, 6 * 5 * 2).reshape(6, 5, 2)
                out = env.step(actions, frames=slice(None))
                assert torch.get_num_threads() == 4
                return out["frames"], out["states"]
        finally:
            torch.set_num_threads(before)

    frames, states = rollout(True)
    other_frames, other_states = rollout(False)
    assert torch.equal(frames, other_frames)
    assert (states == other_states).all()


def test_host_leaves_at_buffer_width_keep_their_shapes_between_steps():
    """A CUDA host step moves leaves whose shapes don't change, so the transfer plan for them is reused."""
    with closing(PushTNumbaAdapter(2, "cpu", 0, config=dict(resolution=32))) as env:
        env.reset(9)
        action = np.full((2, 2), 0.1, np.float32)
        shapes = None
        for _ in range(5):
            leaves = env.step_leaves(action, capacity=True)
            now = {key: (value.shape, value.dtype) for key, value in leaves.items()}
            assert shapes is None or now == shapes
            shapes = now
        assert env.history_width() == 5
        assert leaves["state", "history", "actions"].shape[1] >= 5
        assert not leaves["state", "history", "valid"][:, 5:].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_host_steps_reuse_the_transfer_plan():
    from stable_envs._core import tensordicts

    if not hasattr(tensordicts, "pack_to_device"):
        pytest.skip("this tree moves host steps without pack_to_device")
    with PushT(num_envs=2, device="cuda", size=32, simulation_backend="numba") as env:
        env.reset(seed=0)
        action = torch.full((2, 2), 0.1, device="cuda")
        state = env.get_state()
        for _ in range(2):
            out = env.step(action, frames=None)
        held = len(tensordicts._transfers)
        for _ in range(5):
            out = env.step(action, frames=None)
        assert len(tensordicts._transfers) == held
        width = get_field(out["state"], "history/lengths").max()
        assert get_field(out["state"], "history/actions").shape[1] == int(width) == 7
        assert get_field(out["states"], "history/actions").shape[2] == 7
        env.set_state(state)


def test_a_step_without_frames_keeps_the_key_order_of_a_step_with_frames():
    with (
        closing(PushT(num_envs=2, device="cpu", simulation_backend="numba")) as a,
        closing(PushT(num_envs=2, device="cpu", simulation_backend="numba")) as b,
    ):
        a.reset(seed=0)
        b.reset(seed=0)
        action = torch.zeros(2, 2)
        lean, framed = a.step(action, frames=None), b.step(action)
        assert list(lean["state"].keys(True, True)) == list(framed["state"].keys(True, True))
        assert list(lean["state"].keys(True, True)) == list(a.get_state().keys(True, True))


#: The source physics options of each case: diffusion_policy's ``block_cog`` and ``damping``, and absolute actions.
OPTION_CASES = {
    "block_cog": dict(block_cog=(5.0, -10.0)),
    "damping": dict(damping=0.5),
    "damping_high": dict(damping=0.9),
    "absolute": dict(relative=False),
    "all": dict(block_cog=(5.0, -10.0), damping=0.9, relative=False),
}
OPTION_ENVS = 4
#: Block positions this far from the walls keep every block shape off them, where the port follows Pymunk to rounding.
INNER = (140.0, 370.0)
OPTION_STEP_ATOL = 1e-6


def _gentle_actions(observation, relative, rng):
    """Slow pushes from the agent toward the block: offsets of at most 0.3, or targets at most 30 px away."""
    toward = observation[:, 2:4] - observation[:, :2]
    noise = rng.normal(0, 0.05, toward.shape)
    if relative:
        return np.clip(toward / 100, -0.3, 0.3) + noise
    return observation[:, :2] + np.clip(toward, -30, 30) + 100 * noise


def _option_adapter(backend, config):
    if backend == "jax":
        pytest.importorskip("jax")
        from stable_envs.envs.pusht.simulation.jax_batch import PushTJaxAdapter

        return PushTJaxAdapter(OPTION_ENVS, "cpu", 0, config=config)
    return PushTNumbaAdapter(OPTION_ENVS, "cpu", 0, config=config)


def _central_starts(rng):
    """Start states with the block near the center and the agent 60 to 90 px from it."""
    block = rng.uniform(220, 290, (OPTION_ENVS, 2))
    angle = rng.uniform(0, 2 * np.pi, OPTION_ENVS)
    heading = rng.uniform(0, 2 * np.pi, OPTION_ENVS)
    agent = block + rng.uniform(60, 90, (OPTION_ENVS, 1)) * np.stack([np.cos(heading), np.sin(heading)], 1)
    return np.column_stack([agent, block, angle, np.zeros((OPTION_ENVS, 2))])


def _inner(observation):
    block = observation[:, 2:4]
    return ((block > INNER[0]) & (block < INNER[1])).all(1)


@pytest.mark.parametrize("backend", ["numba", "jax"])
@pytest.mark.parametrize("case", sorted(OPTION_CASES))
def test_source_physics_options_track_pymunk(case, backend):
    """With ``block_cog``, ``damping`` and absolute actions, a step from a Pymunk State takes Pymunk's step.

    The Pymunk owners are the source PushT made with the same options. Eight episodes of 25 steps start with the
    block near the center, and each step starts from the source's State, so rounding does not compound. Where the
    block stays clear of the walls, the step equals the source's to rounding. At a wall, a fast block can pass into
    it, and there the port differs from Pymunk with every option, as the docs say.
    """
    options = OPTION_CASES[case]
    relative = options.get("relative", True)
    config = dict(resolution=32, **options)
    with (
        closing(_option_adapter(backend, config)) as env,
        closing(PushTReplayAdapter(OPTION_ENVS, "cpu", 0, config=config)) as ref,
    ):
        rng = np.random.default_rng(1)
        worst, clear_steps, contacts = 0.0, 0, 0
        for episode in range(8):
            goal = np.array([100, 100, 300, 250, 0.7, 0, 0])
            ref.reset(episode, dict(variation=[], state=_central_starts(rng), goal_state=goal))
            for _ in range(25):
                source = ref.get_state()
                env.set_state(source)
                before = get_field(source, "current/observation").numpy()
                # Absolute float32 actions check that their control runs in float64, as the source's does.
                actions = _gentle_actions(before, relative, rng).astype(np.float64 if relative else np.float32)
                got, want = env.step(torch.from_numpy(actions)), ref.step(actions)
                after = get_field(want["state"], "current/observation").numpy()
                clear = _inner(before) & _inner(after)
                error = np.abs(get_field(got["state"], "current/observation").numpy() - after).max(1)
                worst = max(worst, float(error[clear].max(initial=0.0)))
                clear_steps += int(clear.sum())
                contacts += int(get_field(want["state"], "current/contacts").numpy()[clear].sum())
        print(
            f"{case} {backend}: {clear_steps} steps clear of the walls, {contacts} contacts, largest error {worst:.3g}"
        )
        assert clear_steps >= 300 and contacts > 0, (clear_steps, contacts, worst)
        assert worst <= OPTION_STEP_ATOL, worst


def test_source_physics_options_reach_the_public_class():
    """The options reach the source owners, the frames and the action bounds; invalid values raise."""
    import stable_envs as snv

    options = dict(block_cog=(5.0, -10.0), damping=0.5, relative=False)
    with snv.make("PushT", num_envs=2, device="cpu", **options) as env:
        assert (env.block_cog, env.damping, env.relative) == ((5.0, -10.0), 0.5, False)
        assert (env.action_spec.low, env.action_spec.high) == (0.0, 512.0)
        state = env.reset(seed=3)
        owners = [owner.env for owner in env._simulator.envs]
        for owner in owners:
            assert tuple(owner.block.center_of_gravity) == (5.0, -10.0) and owner.space.damping == 0.5
            assert owner.relative is False
        frames = env.render(state).numpy()
        goals = env.render(env.goal_render_state(state)).numpy()
        for i, owner in enumerate(owners):
            np.testing.assert_array_equal(frames[i], owner.render())
            np.testing.assert_array_equal(goals[i], owner._goal)
        cog = get_field(state, "current/body/block/center_of_gravity").numpy()
        np.testing.assert_array_equal(cog, np.tile([5.0, -10.0], (2, 1)))
    for bad in (dict(block_cog=(1.0, 2.0, 3.0)), dict(damping=-0.1), dict(relative=1)):
        with pytest.raises(ValueError):
            snv.make("PushT", num_envs=1, device="cpu", **bad)

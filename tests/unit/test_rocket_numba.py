"""Rocket on the Numba kernel: backend routing, seeded starts, State round trips, frames and rollout fidelity."""

import numpy as np
import pytest
import torch

pytest.importorskip("PyFlyt")
pytest.importorskip("pybullet")
pytest.importorskip("numba")

from stable_envs import make  # noqa: E402
from stable_envs.envs.rocket.simulation import execution  # noqa: E402
from stable_envs.envs.rocket.simulation.numba_batch import RocketNumbaAdapter  # noqa: E402
from stable_envs.envs.rocket.simulation.task import RocketLandingEnv  # noqa: E402

CUDA = torch.cuda.is_available()
#: ``(simulation_backend, device)`` of the Numba backends this machine can run.
BACKENDS = [("numba", "cpu")] + ([("numba_cuda", "cuda")] if CUDA else [])

RESET_OPTIONS = [
    None,
    {"variation": ["environment"]},
    {"variation": ["all"]},
    {"randomize_drop": True},
    {"randoimize_drop": True, "accelerate_drop": False},
    {"randomize_drop": True, "variation": ["rocket"]},
]


def _generator_words(generator):
    state = generator.bit_generator.state
    return state["state"]["state"], state["state"]["inc"], state["has_uint32"], state["uinteger"]


def _smooth(batch, t):
    phase = np.arange(batch)[:, None] + np.arange(7)
    action = 0.3 * np.sin(t / 15.0 + phase)
    action[:, 3] = 1.0
    action[:, 4] = 0.5 + 0.4 * np.sin(t / 25.0 + phase[:, 4])
    return action


def test_routing():
    with make("PyFlytRocketLanding", num_envs=2) as env:
        assert (env.simulation_backend, env.execution_mode) == ("numba", "NATIVE_NUMBA")
        assert isinstance(env._simulator, RocketNumbaAdapter)
    with make("PyFlytRocketLanding", num_envs=2, simulation_backend="pybullet") as env:
        assert (env.simulation_backend, env.execution_mode) == ("pybullet", "DELEGATED_CPU")
        assert not isinstance(env._simulator, RocketNumbaAdapter)
    if CUDA:
        for batch in (1, 2, 8):
            with make("PyFlytRocketLanding", num_envs=batch, device="cuda") as env:
                assert (env.simulation_backend, env.execution_mode) == ("numba_cuda", "NATIVE_NUMBA_CUDA")
                assert env.get_state()["physics", "float"].device.type == "cuda"
        with make("PyFlytRocketLanding", num_envs=2, device="cuda", simulation_backend="numba") as env:
            assert (env.simulation_backend, env.execution_mode) == ("numba", "HOST_NUMBA")
            assert env.get_state()["physics", "float"].device.type == "cuda"
    with make("PyFlytRocketLanding", num_envs=2, simulation_backend="auto") as env:
        assert env.simulation_backend == "numba"
    with pytest.raises(ValueError, match="requires device='cuda'"):
        make("PyFlytRocketLanding", num_envs=1, simulation_backend="numba_cuda")
    with pytest.raises(ValueError, match="simulation_backend"):
        make("PyFlytRocketLanding", num_envs=1, simulation_backend="bullet")
    with make("PyFlytRocketLanding", num_envs=1, simulator_config={"agent_hz": 20}) as env:
        assert env.simulation_backend == "numba" and env._simulator.template.env.env_step_ratio == 6
    with pytest.raises(ValueError, match="agent_hz"):
        make("PyFlytRocketLanding", num_envs=1, simulator_config={"agent_hz": 7})


def test_auto_steps_on_the_cpu_kernel_where_numba_cuda_cannot_compile(monkeypatch):
    monkeypatch.setattr(execution, "numba_cuda_error", lambda: "RuntimeError: Missing libdevice file.")
    for requested in ("auto", None):
        with pytest.warns(RuntimeWarning, match=r"Missing libdevice file.*rocket-gpu"):
            assert execution.rocket_backend("cuda", requested) == "numba"
    assert execution.rocket_backend("cuda", "numba_cuda") == "numba_cuda"
    with pytest.raises(RuntimeError, match=r"Missing libdevice file.*rocket-gpu"):
        execution.make_rocket_adapter(4, "cuda", 0, simulation_backend="numba_cuda")


def test_a_numba_cuda_error_without_a_message_is_reported(monkeypatch):
    nvvm = pytest.importorskip("numba.cuda.cudadrv.nvvm")

    def fail():
        raise RuntimeError("")

    monkeypatch.setattr(nvvm, "NVVM", fail)
    execution.numba_cuda_error.cache_clear()
    try:
        assert execution.numba_cuda_error() == "RuntimeError: "
    finally:
        execution.numba_cuda_error.cache_clear()


@pytest.mark.parametrize("backend, device", BACKENDS)
@pytest.mark.parametrize("options", RESET_OPTIONS)
def test_a_seed_gives_the_source_start(options, backend, device):
    """The start observation, the start pose and the noise stream position equal ``RocketLandingEnv``'s."""
    seed, batch = 31, 3
    # The CUDA build may fuse multiplies and adds, which changes the last bits.
    atol = 1e-12 if device == "cpu" else 1e-9
    with make("PyFlytRocketLanding", num_envs=batch, device=device, simulation_backend=backend) as env:
        state = env.reset(seed=seed, options=options).cpu()
        for instance in range(batch):
            source = RocketLandingEnv()
            try:
                observation, _ = source.reset(seed=seed + instance, options=options)
                rocket = source.env.drones[0].Id
                position, quaternion = source.env.getBasePositionAndOrientation(rocket)
                ours = state["current", "wrapper", "state"][instance].numpy()
                np.testing.assert_allclose(ours, observation, rtol=0, atol=atol)
                np.testing.assert_allclose(
                    state["current", "physics", "body_1", "position"][instance].numpy(), position, rtol=0, atol=atol
                )
                np.testing.assert_allclose(
                    state["current", "physics", "body_1", "quaternion"][instance].numpy(),
                    quaternion,
                    rtol=0,
                    atol=atol,
                )
                assert _generator_words(env._simulator._generator(instance)) == _generator_words(source.np_random)
            finally:
                source.close()


@pytest.mark.parametrize("backend, device", BACKENDS)
def test_save_restore_continue_is_exact(backend, device):
    batch = 4
    with (
        make("PyFlytRocketLanding", num_envs=batch, seed=5, device=device, simulation_backend=backend) as env,
        make("PyFlytRocketLanding", num_envs=batch, device=device, simulation_backend=backend) as other,
    ):
        env.reset(seed=9, options={"variation": ["all"]})
        # Environments that end on different steps.
        for t in range(90):
            env.step(_smooth(batch, t), frames=None)
        saved = env.get_state()
        first = [env.step(_smooth(batch, t), states=None, frames=None)["state"] for t in range(90, 160)]
        env.set_state(saved)
        other.set_state(saved)
        for t, expected in zip(range(90, 160), first, strict=True):
            for restored in (env, other):
                out = restored.step(_smooth(batch, t), states=None, frames=None)["state"]
                for key, value in expected.items(True, True):
                    assert torch.equal(out[key], value), key


@pytest.mark.skipif(not CUDA, reason="CUDA required")
def test_cuda_states_are_one_buffer_and_stack_with_one_copy_as_the_core_does():
    from stable_envs._core.stepping import _stack_states

    batch, device = 4, "cuda"
    with make("PyFlytRocketLanding", num_envs=batch, seed=3, device=device, simulation_backend="numba_cuda") as env:
        env.reset(seed=3, options={"variation": ["all"]})
        sim = env._simulator
        states = [sim.step(torch.as_tensor(_smooth(batch, t), device=device))["state"] for t in range(3)]
        live = sim._leaves()
        for key, value in states[-1].items(True, True):
            assert value.dtype == live[key].dtype and torch.equal(value, live[key]), key
        storages = {value.untyped_storage().data_ptr() for value in states[0].values(True, True)}
        assert len(storages) == 1
        for count in (1, 3):
            got, want = sim.stack_states(states[:count]), _stack_states(states[:count])
            assert got.batch_size == want.batch_size and list(got.keys(True, True)) == list(want.keys(True, True))
            for key in want.keys(True, True):
                assert got[key].dtype == want[key].dtype and torch.equal(got[key], want[key]), key
            owned = {state[key].untyped_storage().data_ptr() for state in states for key in state.keys(True, True)}
            assert not any(got[key].untyped_storage().data_ptr() in owned for key in got.keys(True, True))
        # States that are not one buffer of this adapter take the leafwise stack.
        assert sim.stack_states([state.clone() for state in states]) is None
        actions = np.stack([_smooth(batch, t) for t in range(3, 8)], 1)
        out = env.step(torch.as_tensor(actions, device=device), frames=None)
        assert out["states"].batch_size == (batch, 5)
        for key, value in out["state"].items(True, True):
            assert torch.equal(out["states"][key][:, -1], value), key


def test_invalid_state_changes_nothing():
    with make("PyFlytRocketLanding", num_envs=2, seed=1) as env:
        before = env.get_state()
        bad = before.clone()
        bad["physics", "float"][1, 0] = float("nan")
        with pytest.raises(ValueError):
            env.set_state(bad)
        bad = before.clone()
        bad["recipe", "config"][0, 0] = 1.0
        with pytest.raises(ValueError, match="configuration"):
            env.set_state(bad)
        bad = before.clone()
        group, start, width = env._simulator._columns["rng"]
        bad["physics", group][0, start + width - 1] = 2
        with pytest.raises(ValueError, match="noise"):
            env.set_state(bad)
        after = env.get_state()
        for key, value in before.items(True, True):
            assert torch.equal(after[key], value), key


@pytest.mark.parametrize(("backend", "device"), BACKENDS)
def test_render_checks_only_the_leaves_a_frame_reads(backend, device):
    with make("PyFlytRocketLanding", num_envs=2, size=32, device=device, simulation_backend=backend, seed=2) as env:
        env.reset(seed=5)
        env.step(_smooth(2, 0), frames=None)
        state = env.get_state()
        frames = env.render(state)
        undrawn = state.clone()
        undrawn["recipe", "config"][0, 0] = 1.0
        assert torch.equal(env.render(undrawn), frames)
        with pytest.raises(ValueError, match="configuration"):
            env.set_state(undrawn)
        for key, value in [
            (("current", "physics", "body_1", "quaternion"), float("nan")),
            (("current", "diagnostic", "cached_links"), float("inf")),
        ]:
            bad = state.clone()
            bad[key][1, 0, ...] = value
            for draw in (env.render, env.to_render_state):
                with pytest.raises(ValueError, match=key[-1]):
                    draw(bad)
        bad = state.clone()
        bad["render", "rgba"][0, 1, 2] = 1.5
        for draw in (env.render, env.to_render_state):
            with pytest.raises(ValueError, match="rgba"):
                draw(bad)
        bad = state.clone()
        del bad["current", "diagnostic", "cached_links"]
        with pytest.raises(ValueError, match="cached_links"):
            env.render(bad)


def test_frames_of_a_state_equal_between_backends():
    """The renderer reads only the poses and colours, so a State with the same values draws the same frames."""
    batch = 2
    with (
        make("PyFlytRocketLanding", num_envs=batch, size=64, simulation_backend="pybullet", seed=3) as reference,
        make("PyFlytRocketLanding", num_envs=batch, size=64, seed=3) as env,
    ):
        reference.reset(seed=4, options={"variation": ["all"]})
        env.reset(seed=4, options={"variation": ["all"]})
        for t in range(40):
            reference.step(_smooth(batch, t), frames=None)
            env.step(_smooth(batch, t), frames=None)
        source, ours = reference.get_state(), env.get_state()
        for i in range(3):
            for leaf in ("position", "quaternion"):
                ours["current", "physics", f"body_{i}", leaf] = source["current", "physics", f"body_{i}", leaf]
        ours["current", "diagnostic", "cached_links"] = source["current", "diagnostic", "cached_links"][:, :1, :7]
        ours["current", "wrapper", "state"] = source["current", "wrapper", "state"]
        ours["render", "rgba"] = source["render", "rgba"]
        assert torch.equal(env.render(ours), reference.render(source))
        live = env.step(_smooth(batch, 40), frames=slice(-1, None))
        assert torch.equal(live["frames"][:, -1], env.render(env.get_state()))


def _landing(source, t):
    """A suicide burn with attitude hold, from the source's own task values."""
    z, vz = source.lin_pos[2], source.ground_lin_vel[2]
    h = z - 2.575
    target = -max(1.0, np.sqrt(2 * 6.0 * max(h, 0.0)))
    armed = h < 1.15 * vz * vz / 60.0 + 3.0 and vz < -5.0
    ignition = 1.0 if (armed or (source.ignition_state and vz < target)) and vz < target else 0.0
    roll, pitch = source.ang_pos[:2]
    gimbal = np.clip(3.0 * np.array([roll, pitch]) + source.ang_vel[:2], -1, 1)
    return np.array([0.0, 0.0, 0.0, ignition, 1.0, *gimbal])


def _late_burn(source, t):
    """Burn too late: the rocket reaches the pad or the ground too fast."""
    h, vz = source.lin_pos[2] - 2.575, source.ground_lin_vel[2]
    ignition = 1.0 if vz < -3.0 and h < 0.5 * vz * vz / 72.0 + 1.0 else 0.0
    return np.array([0.1 * np.sin(0.04 * t), 0.0, 0.0, ignition, 1.0, 0.0, 0.0])


def _smooth_policy(source, t):
    ignition = 1.0 if (80 <= t < 140 or 200 <= t < 260) else 0.0
    return np.array(
        [
            0.5 * np.sin(0.05 * t),
            0.5 * np.sin(0.07 * t + 1),
            0.3 * np.sin(0.03 * t),
            ignition,
            0.5 + 0.5 * np.sin(0.1 * t),
            0.5 * np.sin(0.2 * t),
            0.5 * np.cos(0.15 * t),
        ]
    )


#: Largest position difference (m) of a rollout from the source's, and the most agent steps by which the end of
#: an episode may differ. The kernel's free flight matches PyBullet to rounding; its contacts are approximate.
POSITION_TOLERANCE = 0.1
END_STEP_TOLERANCE = 3


@pytest.mark.parametrize(
    "policy, options",
    [
        (_landing, None),
        (_landing, {"variation": ["environment"]}),
        (_late_burn, {"variation": ["environment"]}),
        (_smooth_policy, {"variation": ["environment"]}),
    ],
)
@pytest.mark.parametrize("backend, device", BACKENDS)
def test_rollouts_keep_the_source_outcome(policy, options, backend, device):
    """Scripted rollouts of at least 300 steps on the source, replayed on the kernel: same outcome and end."""
    seeds = [0, 1, 2]
    rollouts = []
    for seed in seeds:
        source = RocketLandingEnv()
        try:
            source.reset(seed=seed, options=options)
            actions, positions, outcome = [], [], None
            for t in range(1200):
                action = policy(source, t)
                _, _, terminated, truncated, info = source.step(action.copy())
                actions.append(action)
                positions.append(np.array(source.env.getBasePositionAndOrientation(source.env.drones[0].Id)[0]))
                if terminated or truncated:
                    outcome = (bool(terminated), bool(truncated), bool(info["env_complete"]))
                    break
            assert len(actions) >= 300
            rollouts.append((np.array(actions), np.array(positions), outcome))
        finally:
            source.close()
    length = max(len(a) for a, _, _ in rollouts) + END_STEP_TOLERANCE
    actions = np.zeros((len(seeds), length, 7))
    for instance, (a, _, _) in enumerate(rollouts):
        actions[instance, : len(a)] = a
        actions[instance, len(a) :] = a[-1]
    with make("PyFlytRocketLanding", num_envs=len(seeds), seed=0, device=device, simulation_backend=backend) as env:
        # Environment ``instance`` resets with seed ``instance``, as its source rollout did.
        env.reset(seed=0, options=options)
        positions, ends, outcomes = [], [None] * len(seeds), [None] * len(seeds)
        for t in range(length):
            out = env.step(torch.as_tensor(actions[:, t], device=device), frames=None).cpu()
            positions.append(out["state"]["current", "physics", "body_1", "position"].numpy().copy())
            terminated, truncated, success = (
                out[k].reshape(len(seeds), -1)[:, -1].numpy() for k in ("terminated", "truncated", "success")
            )
            for instance in np.flatnonzero(terminated | truncated):
                if ends[instance] is None:
                    ends[instance] = t + 1
                    outcomes[instance] = (
                        bool(terminated[instance]),
                        bool(truncated[instance]),
                        bool(success[instance]),
                    )
    positions = np.stack(positions, 1)
    for instance, (a, source_positions, outcome) in enumerate(rollouts):
        assert outcomes[instance] == outcome, (instance, outcomes[instance], outcome)
        assert abs(ends[instance] - len(a)) <= END_STEP_TOLERANCE, (instance, ends[instance], len(a))
        common = min(ends[instance], len(a))
        deviation = np.abs(positions[instance, :common] - source_positions[:common]).max()
        assert deviation <= POSITION_TOLERANCE, (instance, deviation)

"""CPU frames of Fetch states against the frames that Gymnasium Robotics draws in the same states."""

import os

import numpy as np
import pytest
import torch

import stable_envs as se
from stable_envs.render._resources import retain_process_lifetime

pytestmark = pytest.mark.egl

#: Steps after the reset at which the frames are compared; 49 is the last step before truncation.
CHECKPOINTS = (0, 1, 10, 49)
#: Largest per-frame mean squared errors on the 0-255 scale. OpenGL draws the float32 render row, so a few edge
#: pixels can differ from the frames of the float64 source state.
OPENGL_MSE_MAX = 0.01
NUMBA_MSE_MAX = 0.15


@pytest.fixture(scope="module")
def software_gl() -> None:
    if os.environ.get("MUJOCO_GL") not in ("osmesa", "glfw"):
        pytest.skip("Requires an OSMesa or GLFW software-GL test environment")
    pytest.importorskip("gymnasium_robotics")
    pytest.importorskip("numba")


@pytest.mark.parametrize("scene", ["Reach", "Push", "Slide", "PickAndPlace"])
def test_frames_and_mocap_target_follow_the_source_after_reset_and_steps(scene: str, software_gl: None) -> None:
    seed, size = 7, 480
    actions = np.random.default_rng(seed).uniform(-1, 1, (2, max(CHECKPOINTS), 4)).astype(np.float32)
    with se.make(f"Fetch{scene}", num_envs=2, device="cpu", seed=seed) as env:
        first = env.reset(seed=seed)
        out = env.step(torch.from_numpy(actions), states=slice(None), frames=None)
        states = [first if t == 0 else out["states"][:, t - 1] for t in CHECKPOINTS]
        frames = {backend: [env.render(s, backend=backend).numpy() for s in states] for backend in ("opengl", "numba")}
        targets = [
            (se.get_field(s, "mocap/position").numpy(), se.get_field(s, "mocap/quaternion").numpy()) for s in states
        ]
    # Closing a Gymnasium renderer can end the OpenGL contexts of the process.
    source = retain_process_lifetime(
        se.registry.REGISTRY[f"Fetch{scene}"].reference_env(size=size), "Gymnasium Robotics source renderer"
    )
    for k, t in enumerate(CHECKPOINTS):
        for i in range(2):
            # A new replay for each checkpoint: a PickAndPlace render changes the next step of the source.
            source.reset(seed=seed + i)
            for action in actions[i, :t]:
                source.step(action.copy())
            data = source.unwrapped.data
            np.testing.assert_array_equal(targets[k][0][i], data.mocap_pos[0])
            np.testing.assert_array_equal(targets[k][1][i], data.mocap_quat[0])
            expected = np.asarray(source.render())
            for backend, bound in (("opengl", OPENGL_MSE_MAX), ("numba", NUMBA_MSE_MAX)):
                mse = float(((frames[backend][k][i].astype(np.float64) - expected) ** 2).mean())
                assert mse < bound, (backend, t, i, mse)

from __future__ import annotations

from ._cells import goal_cell, trackcom_cell
from ._continuation import DMCContinuationSemantics

VISUAL_FIDELITY: dict[str, dict] = {
    "DMCCheetahRun": {
        "mse_mean": 17.3005,
        "mse_p95": 22.9687,
        "mse_max": 25.2018,
        "measured_at": (
            "84 px, camera 0, per-frame MSE over pixels and channels on the 0-255 scale, over the 64 render "
            "rows of sample_render_rows(default_rng(20260811)), default appearance (material self rgba .7 .5 "
            ".3), NVIDIA H200 / driver 580.173.02 / MUJOCO_GL=egl, torch 2.15.0+cu132, mujoco 3.17.0 + "
            "mujoco-warp 3.17.0 + warp-lang 1.17.0, against dm_control's physics.render at camera 0"
        ),
        "reference_versions": {"mujoco": "3.17.0"},
        "measured_with": {"mujoco_warp": "3.17.0"},
    },
}

DMCCheetahRun = trackcom_cell(
    "DMCCheetahRun",
    "cheetah",
    "run",
    0,
    VISUAL_FIDELITY["DMCCheetahRun"],
    bases=(DMCContinuationSemantics,),
)

_BASES = (DMCContinuationSemantics,)
# A goal changes only the reward; the frame of a State is the one DMCCheetahRun draws.
_RUN = VISUAL_FIDELITY["DMCCheetahRun"]

DMCCheetahRunBackward = goal_cell(
    "DMCCheetahRunBackward",
    "cheetah",
    "run_backward",
    "run-backward",
    "The cheetah runs backward. The reward increases with the backward speed, up to 10 m/s.",
    _RUN,
    _BASES,
)
DMCCheetahStandFront = goal_cell(
    "DMCCheetahStandFront",
    "cheetah",
    "stand_front",
    "stand-front",
    "The cheetah stands on its front foot. The reward needs the mean height of the torso and the back foot "
    "above 1.2 m and no horizontal speed.",
    _RUN,
    _BASES,
)
DMCCheetahStandBack = goal_cell(
    "DMCCheetahStandBack",
    "cheetah",
    "stand_back",
    "stand-back",
    "The cheetah stands on its back foot. The reward needs the mean height of the torso and the front foot "
    "above 1.2 m and no horizontal speed.",
    _RUN,
    _BASES,
)
DMCCheetahJump = goal_cell(
    "DMCCheetahJump",
    "cheetah",
    "jump",
    "jump",
    "The cheetah jumps. The reward is the mean of the DMCCheetahStandFront and DMCCheetahStandBack rewards.",
    _RUN,
    _BASES,
)
DMCCheetahRunFront = goal_cell(
    "DMCCheetahRunFront",
    "cheetah",
    "run_front",
    "run-front",
    "The cheetah runs forward on its front foot. The reward needs the torso and the back foot above 1.2 m and "
    "increases with the forward speed, up to 5 m/s.",
    _RUN,
    _BASES,
)
DMCCheetahRunBack = goal_cell(
    "DMCCheetahRunBack",
    "cheetah",
    "run_back",
    "run-back",
    "The cheetah runs forward on its back foot. The reward needs the torso and the front foot above 1.2 m and "
    "increases with the forward speed, up to 5 m/s.",
    _RUN,
    _BASES,
)
DMCCheetahLieDown = goal_cell(
    "DMCCheetahLieDown",
    "cheetah",
    "lie_down",
    "lie-down",
    "The cheetah lies down. The reward needs the torso and the feet below 0.25 m.",
    _RUN,
    _BASES,
)
DMCCheetahLegsUp = goal_cell(
    "DMCCheetahLegsUp",
    "cheetah",
    "legs_up",
    "legs-up",
    "The cheetah lies on its back with its legs up. The reward needs the torso below 0.25 m and the back foot "
    "above 1.2 m.",
    _RUN,
    _BASES,
)
DMCCheetahFlip = goal_cell(
    "DMCCheetahFlip",
    "cheetah",
    "flip",
    "flip",
    "The cheetah turns forward flips. The reward increases with the forward angular momentum of the torso, up "
    "to 8, and needs forward movement.",
    _RUN,
    _BASES,
)
DMCCheetahFlipBackward = goal_cell(
    "DMCCheetahFlipBackward",
    "cheetah",
    "flip_backward",
    "flip-backward",
    "The cheetah turns backward flips. The reward increases with the backward angular momentum of the torso, up "
    "to 8, and needs backward movement.",
    _RUN,
    _BASES,
)

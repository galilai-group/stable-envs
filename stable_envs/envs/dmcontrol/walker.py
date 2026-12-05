from __future__ import annotations

from ._cells import goal_cell, trackcom_cell
from ._continuation import DMCContinuationSemantics

VISUAL_FIDELITY: dict[str, dict] = {
    "DMCWalkerWalk": {
        "mse_mean": 27.25,
        "mse_p95": 36.0283,
        "mse_max": 40.3739,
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

DMCWalkerWalk = trackcom_cell(
    "DMCWalkerWalk",
    "walker",
    "walk",
    0,
    VISUAL_FIDELITY["DMCWalkerWalk"],
    bases=(DMCContinuationSemantics,),
)

_BASES = (DMCContinuationSemantics,)
# Another task changes only the reward; the frame of a State is the one DMCWalkerWalk draws.
_WALK = VISUAL_FIDELITY["DMCWalkerWalk"]

DMCWalkerStand = trackcom_cell("DMCWalkerStand", "walker", "stand", 0, _WALK, bases=_BASES, SIMULATOR="walker-stand")
DMCWalkerRun = trackcom_cell("DMCWalkerRun", "walker", "run", 0, _WALK, bases=_BASES, SIMULATOR="walker-run")
DMCWalkerWalkBackward = goal_cell(
    "DMCWalkerWalkBackward",
    "walker",
    "walk_backward",
    "walk-backward",
    "The walker walks backward at 1 m/s and keeps its torso upright.",
    _WALK,
    _BASES,
)
DMCWalkerArabesque = goal_cell(
    "DMCWalkerArabesque",
    "walker",
    "arabesque",
    "arabesque",
    "The walker stands on its left foot with its right foot above 1 m and its torso tilted.",
    _WALK,
    _BASES,
)
DMCWalkerLieDown = goal_cell(
    "DMCWalkerLieDown",
    "walker",
    "lie_down",
    "lie_down",
    "The walker lies down. The reward needs the torso and the thighs below 0.08 m.",
    _WALK,
    _BASES,
)
DMCWalkerLegsUp = goal_cell(
    "DMCWalkerLegsUp",
    "walker",
    "legs_up",
    "legs_up",
    "The walker lies on its back with its feet above 1.1 m.",
    _WALK,
    _BASES,
)
DMCWalkerFlip = goal_cell(
    "DMCWalkerFlip",
    "walker",
    "flip",
    "flip",
    "The walker stands upside down. The reward needs the feet above 1.1 m and the thighs above 1 m.",
    _WALK,
    _BASES,
)

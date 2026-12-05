from __future__ import annotations

from ._cells import goal_cell, trackcom_cell
from ._continuation import DMCContinuationSemantics

VISUAL_FIDELITY: dict[str, dict] = {
    "DMCHopperHop": {
        "mse_mean": 11.1461,
        "mse_p95": 15.102,
        "mse_max": 16.9639,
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

DMCHopperHop = trackcom_cell(
    "DMCHopperHop",
    "hopper",
    "hop",
    0,
    VISUAL_FIDELITY["DMCHopperHop"],
    bases=(DMCContinuationSemantics,),
)

_BASES = (DMCContinuationSemantics,)
# Another task changes only the reward; the frame of a State is the one DMCHopperHop draws.
_HOP = VISUAL_FIDELITY["DMCHopperHop"]

DMCHopperStand = trackcom_cell("DMCHopperStand", "hopper", "stand", 0, _HOP, bases=_BASES, SIMULATOR="hopper-stand")
DMCHopperHopBackward = goal_cell(
    "DMCHopperHopBackward",
    "hopper",
    "hop_backward",
    "hop-backward",
    "The hopper hops backward. The reward needs an upright torso and a backward speed of 1 m/s or more.",
    _HOP,
    _BASES,
)
DMCHopperFlip = goal_cell(
    "DMCHopperFlip",
    "hopper",
    "flip",
    "flip",
    "The hopper turns forward flips. The reward increases with the forward angular momentum of the torso, up to 5.",
    _HOP,
    _BASES,
)
DMCHopperFlipBackward = goal_cell(
    "DMCHopperFlipBackward",
    "hopper",
    "flip_backward",
    "flip-backward",
    "The hopper turns backward flips. The reward increases with the backward angular momentum of the torso, up to 5.",
    _HOP,
    _BASES,
)

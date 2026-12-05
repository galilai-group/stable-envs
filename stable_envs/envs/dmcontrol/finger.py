from __future__ import annotations

from ...render import raycast3d as R3
from ._aligned import DMCAlignedSemantics
from ._cells import parity_cell


def _target_shapes(radius):
    """The registered wrapper's target alternatives at the task's radius; the sphere is the compiled model's own."""
    return {"target": ((R3.BOX, (radius,) * 3), (R3.SPHERE, (radius, 0.005, 0.005)))}


# The registered wrapper colours the spinner caps with explicit RGBA, so material.self does not colour them.
_SPINNER = {"spinner": ("cap1", "cap2")}

DMCFingerSpin = parity_cell(
    "DMCFingerSpin",
    "finger",
    "spin",
    bases=(DMCAlignedSemantics,),
    SIMULATOR="finger-spin",
    GEOM_COLORS=_SPINNER,
    SHAPE_CHOICES=_target_shapes(0.03),
    # Spin makes the target site transparent at every reset.
    undrawn_variation_leaves=frozenset({"target.shape"}),
)
DMCFingerTurnEasy = parity_cell(
    "DMCFingerTurnEasy",
    "finger",
    "turn_easy",
    bases=(DMCAlignedSemantics,),
    SIMULATOR="finger-turn_easy",
    GEOM_COLORS=_SPINNER,
    SHAPE_CHOICES=_target_shapes(0.07),
)
DMCFingerTurnHard = parity_cell(
    "DMCFingerTurnHard",
    "finger",
    "turn_hard",
    bases=(DMCAlignedSemantics,),
    GEOM_COLORS=_SPINNER,
    SHAPE_CHOICES=_target_shapes(0.03),
)

from __future__ import annotations

import numpy as np

from ._cells import parity_cell
from .reacher import DMCReacher, _ReacherSemantics
from .simulation.reacher_qpos import QPOS_THRESHOLD


class _ReacherQPosSemantics(_ReacherSemantics):
    """Reacher hard whose episode ends when both joint angles match the target that ``reset`` sets."""

    simulation_backends = ("native",)
    execution_mode = "DELEGATED_CPU"
    SIMULATOR = "reacher-qpos_match"
    extra_reset_options = (*_ReacherSemantics.extra_reset_options, "target_qpos")
    qpos_threshold = QPOS_THRESHOLD

    def _make_simulator(self):
        if self.simulation_backend not in ("auto", "native"):
            raise ValueError(
                f"{type(self).__name__} steps on native MuJoCo only; got simulation_backend={self.simulation_backend!r}"
            )
        return super()._make_simulator()

    def _target_rows(self, options):
        """The ``(num_envs, 2)`` target joint angles of the reset, NaN where a row has no target."""
        target = (options or {}).get("target_qpos")
        if target is None:
            return np.full((self.B, 2), np.nan)
        if hasattr(target, "detach"):
            target = target.detach().cpu().numpy()
        target = np.asarray(target, np.float64)
        rows = np.broadcast_to(target, (self.B, 2)) if target.shape in ((2,), (self.B, 2)) else None
        if rows is None or not all(np.isfinite(row).all() or np.isnan(row).all() for row in rows):
            raise ValueError(
                f"{type(self).__name__}.reset: target_qpos must have shape (2,) or ({self.B}, 2), with each row "
                f"finite or all NaN (no target); got {target.tolist()}"
            )
        return rows

    def _reset(self, seed=None, options=None):
        target = self._target_rows(options)
        self._simulator.instances.set_target_qpos(target)
        return super()._reset(seed, options)


DMCReacherQPosMatch = parity_cell(
    "DMCReacherQPosMatch",
    "reacher",
    "hard",
    bases=(_ReacherQPosSemantics,),
    SHAPE_CHOICES=DMCReacher.SHAPE_CHOICES,
)
DMCReacherQPosMatch.name = "dmc-reacher-qpos-match"
DMCReacherQPosMatch.__doc__ = """Reacher hard that ends an episode when the arm reaches target joint angles.

stable-worldmodel's Reacher qpos-match task. ``reset(options={"target_qpos": q})`` sets the target joint angles,
``(2,)`` for every row or ``(num_envs, 2)``, where a NaN row has no target. A reset without it leaves every row
without a target; such an episode ends only at the time limit. A step terminates a row when both joint angles are
within ``qpos_threshold`` (0.05 rad) of the target, and its ``success`` is 1 in that step. The next step of that row
starts a new episode, as dm_control does after a terminal step. Physics is native MuJoCo on every device.
"""

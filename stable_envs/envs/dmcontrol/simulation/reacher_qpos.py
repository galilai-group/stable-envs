"""Reacher whose episode ends when the joint angles match a target, as stable-worldmodel's qpos-match task."""

from __future__ import annotations

from functools import cache

import numpy as np
import torch

from . import physics as _physics
from .first_family import _REACHER_CORE, ReacherAdapter, ReacherBatch, _make_reacher
from .instances import DMCInstances

#: The largest absolute difference of each joint angle, in radians, that matches the target.
QPOS_THRESHOLD = 0.05
#: State fields of the target joint angles and of whether a reset set them.
TARGET, HAS_TARGET = ("task", "target_qpos"), ("task", "has_target_qpos")
QPOS_CORE = {**_REACHER_CORE, TARGET: (2, torch.float64), HAS_TARGET: (1, torch.bool)}
QPOS_FIELDS = {**QPOS_CORE, **_physics.state_fields("reacher-qpos_match")}


@cache
def _task_type():
    from dm_control.suite import reacher

    class QPosMatch(reacher.Reacher):
        """Reacher that terminates when every joint angle is within ``QPOS_THRESHOLD`` of ``target_qpos``.

        Without a target the episode ends only at the time limit.
        """

        def __init__(self, target_size, random=None):
            super().__init__(target_size=target_size, random=random)
            self.target_qpos = None

        def matched(self, qpos):
            return self.target_qpos is not None and bool(np.all(np.abs(qpos - self.target_qpos) < QPOS_THRESHOLD))

        def get_termination(self, physics):
            return 0.0 if self.matched(physics.data.qpos) else None

        def export_row(self, columns, i):
            has = self.target_qpos is not None
            columns[HAS_TARGET][i] = has
            columns[TARGET][i] = self.target_qpos if has else 0.0

        def restore_row(self, values, i):
            has = bool(values[HAS_TARGET][i, 0])
            self.target_qpos = np.array(values[TARGET][i], np.float64) if has else None

    return QPosMatch


def _make_reacher_qpos(seed):
    env = _make_reacher(seed)
    task = env.task
    env._env._task = _task_type()(target_size=task._target_size, random=seed)
    return env


class ReacherQPosAdapter(ReacherAdapter):
    """Reacher qpos-match environments; the State holds the target joint angles of each row."""

    def __init__(self, num_envs, device="cpu", seed=0):
        DMCInstances.__init__(self, "reacher-qpos_match", num_envs, device, seed, _make_reacher_qpos, QPOS_CORE)

    def set_target_qpos(self, target):
        """Give every environment the ``(num_envs, 2)`` target joint angles, or no target where a row is NaN."""
        for env, row in zip(self.envs, target, strict=True):
            env.task.target_qpos = None if np.isnan(row).any() else np.array(row, np.float64)

    def _info(self, env, instance):
        physics = env.physics
        success = float(env.task.matched(physics.data.qpos))
        _, finger = super()._info(env, instance)
        return success, {"qpos": physics.data.qpos.copy(), "qvel": physics.data.qvel.copy(), **finger}


class ReacherQPosBatch(ReacherBatch):
    """Reacher qpos-match batch environments; the step's ``success`` is its ``termination``."""

    def termination(self, columns):
        """Rows whose joint angles match the target that the State ``columns`` hold."""
        target, has = columns[TARGET], columns[HAS_TARGET][:, 0]
        return has & np.all(np.abs(self.qpos - target) < QPOS_THRESHOLD, axis=1)

    def info(self):
        _, finger = super().info()
        return np.zeros(len(self.qpos)), {"qpos": self.qpos, "qvel": self.qvel, **finger}


QPOS_BATCH = {"reacher-qpos_match": ReacherQPosBatch}

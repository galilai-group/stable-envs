"""The source's observation dict and info of a DMC State, computed on one host dm_control environment."""

from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict

from ...._core.physics import state_key
from ...._core.state_schema import unfold
from .factory import make_local
from .state import MODEL_FIELDS, field_arrays


class SourceInfo:
    """Restore each row of a State into one dm_control environment and read the task's observation and info.

    The environment is the simulator's own construction, so the task, the model and the registered defaults are the
    ones that the State comes from.
    """

    def __init__(self, key):
        self.adapter = make_local(key, 1, "cpu", 0)
        self.env = self.adapter.envs[0]

    def _restore(self, values, physics_rows, i):
        """Write row ``i`` into the environment and forward it as dm_control's reset does, with actuation off."""
        if physics_rows is not None:
            self.adapter.physics.configure(physics_rows[i : i + 1])
        physics = self.env.physics
        for key, (field, index) in MODEL_FIELDS.items():
            if key in values:
                getattr(physics.named.model, field)[index] = values[key][i]
        restore = getattr(self.env.task, "restore_row", None)
        if restore is not None:
            restore(values, i)
        data = physics.data
        data.qpos[:] = values["qpos"][i]
        data.qvel[:] = values["qvel"][i]
        data.time = values["time"][i].item()
        if "activation" in values:
            data.act[:] = values["activation"][i]
        data.qacc_warmstart[:] = values["warmstart"][i]
        data.ctrl[:] = 0.0
        with physics.model.disable("actuation"):
            physics.forward()

    def _physics_rows(self, tree, n):
        """The ``(n, dim)`` physics rows of the State's ``physics`` fields, or None without physics variation."""
        if self.adapter.physics is None:
            return None
        spec = self.adapter.physics.spec
        rows = np.empty((n, spec.dim))
        for leaf, offset, width in zip(spec.leaves, spec.offsets, spec.widths, strict=True):
            rows[:, offset : offset + width] = tree[state_key(leaf)].numpy().reshape(n, width)
        return rows

    def compute(self, state, device):
        """``{key: (N, *shape) tensor}`` of the observation dict, the info, ``score`` and ``success`` where defined."""
        self.adapter._check_open()
        host = state.detach().cpu()
        fields = self.adapter.fields
        values = field_arrays(self.adapter.schema, host, fields)
        n = int(host.batch_size[0])
        physics_rows = self._physics_rows(unfold(host), n)
        rows: dict[str, list] = {}
        for i in range(n):
            self._restore(values, physics_rows, i)
            out = {
                key: np.asarray(value, np.float64).copy()
                for key, value in self.env.task.get_observation(self.env.physics).items()
            }
            info = self.adapter._info(self.env, 0)
            if info is not None:
                success, extra = info
                out.update({key: np.asarray(value).copy() for key, value in extra.items()})
                out["success"] = np.asarray(success, np.float64)
            extras = getattr(self.adapter, "source_extras", None)
            if extras is not None:
                out.update(extras(self.env))
            out.setdefault("qpos", np.asarray(self.env.physics.data.qpos, np.float64).copy())
            out.setdefault("qvel", np.asarray(self.env.physics.data.qvel, np.float64).copy())
            out["score"] = np.asarray(values["task", "cumulative_reward"][i, 0] / 1000.0, np.float64)
            for key, value in out.items():
                rows.setdefault(key, []).append(value)
        tensors = {key: torch.as_tensor(np.stack(value), device=device) for key, value in rows.items()}
        return TensorDict(tensors, [n], device=device)

    def close(self):
        self.adapter.close()

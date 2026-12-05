"""Classic-control Acrobot environments in worker processes."""

from __future__ import annotations

from functools import partial

import numpy as np

from ...._core.seeding import per_row
from ...._execution.process import ProcessAdapter
from .local import ClassicControlAdapter, validate_classic_state


def _instances(domain, count, seed, task=None, max_episode_steps=None):
    adapter = ClassicControlAdapter(domain, count, task=task, max_episode_steps=max_episode_steps)
    try:
        adapter.reset(seed)
    except BaseException:
        adapter.close()
        raise
    return adapter


class AcrobotProcessAdapter(ProcessAdapter):
    """Run Acrobot CPU simulators in worker processes with shared state and task columns."""

    name = "Acrobot"

    def __init__(
        self, domain, num_envs, device="cpu", seed=0, *, processes=8, cpus=None, task=None, max_episode_steps=None
    ):
        if domain != "acrobot":
            raise ValueError("AcrobotProcessAdapter is bounded to Acrobot")
        seed = int(seed)
        np.random.SeedSequence(seed)  # rejects invalid seeds before workers spawn
        factory = partial(_instances, domain, task=task, max_episode_steps=max_episode_steps)
        super().__init__(factory, num_envs, device, seed, processes=processes, cpus=cpus)

    def validate(self, state):
        validate_classic_state(self.domain, state, batch=self.num_envs)

    def reset(self, seed=None, options=None):
        self._check_idle()
        if seed is not None and not per_row(seed):
            seed = int(seed)
            np.random.SeedSequence(seed)
        return self._reset(seed, [(options,)] * len(self._slices))

    def configure(self, values):
        self._check_idle()
        columns = {key: np.asarray(value) for key, value in values.items()}
        if any(value.shape != (self.num_envs,) for value in columns.values()):
            raise ValueError("Physical parameters must have one scalar per environment")
        self.call("configure", columns)

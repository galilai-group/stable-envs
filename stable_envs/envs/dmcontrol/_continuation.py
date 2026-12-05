from __future__ import annotations

from ._delegated import DelegatedSemantics
from .simulation.continuation import _make_env


class DMCContinuationSemantics(DelegatedSemantics):
    """Cheetah, Hopper and Walker, and their other tasks, on CPU dm_control environments."""

    @classmethod
    def _load_env(cls, seed: int):
        return _make_env(cls._simulator_key(), seed)

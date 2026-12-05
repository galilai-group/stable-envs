from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from ...._execution.protocol import SimulatorAdapter

if TYPE_CHECKING:
    import torch

    from .manipulation_batch import OGBManipulationBatchAdapter
    from .manipulation_warp import OGBManipulationWarpAdapter
    from .maze_batch import OGBMazeBatchAdapter, OGBMazeWarpAdapter

_AdapterT = TypeVar("_AdapterT", bound=SimulatorAdapter)


def maze_backend(device: str | torch.device, simulation_backend: str | None = "auto") -> str:
    """Return ``"native"`` (``mujoco.batch``) or ``"mjwarp"`` for a maze batch; see ``mujoco_backend``."""
    from ...._execution.mjbatch import mujoco_backend

    return mujoco_backend(device, simulation_backend)


def make_maze_adapter(
    num_envs: int,
    device: str | torch.device,
    seed: int,
    *,
    loco: str = "point",
    maze: str = "large",
    simulation_backend: str | None = "auto",
    task: dict | None = None,
) -> OGBMazeBatchAdapter | OGBMazeWarpAdapter:
    """Maze environments on the backend that ``maze_backend`` selects; ``task`` holds the source's task arguments."""
    if maze_backend(device, simulation_backend) == "mjwarp":
        from .maze_batch import OGBMazeWarpAdapter

        return OGBMazeWarpAdapter(num_envs, device, seed, loco=loco, maze=maze, task=task)
    from .maze_batch import OGBMazeBatchAdapter

    return OGBMazeBatchAdapter(num_envs, device, seed, loco=loco, maze=maze, task=task)


def manipulation_backend(device: str | torch.device, simulation_backend: str | None = "auto") -> str:
    """Return ``"native"`` (``mujoco.batch``) or ``"mjwarp"`` for a Cube/Scene batch; see ``mujoco_backend``."""
    from ...._execution.mjbatch import mujoco_backend

    return mujoco_backend(device, simulation_backend)


def make_manipulation_adapter(
    family: str,
    num_envs: int,
    device: str | torch.device,
    seed: int | None,
    reward_task_id: int | None,
    simulation_backend: str | None = "auto",
    config: dict | None = None,
) -> OGBManipulationBatchAdapter | OGBManipulationWarpAdapter:
    """Cube/Scene environments on the backend that ``manipulation_backend`` selects: MuJoCo Warp or ``mujoco.batch``.

    ``config`` holds OGBench constructor arguments that differ from OGBench's defaults; see ``SOURCE_DEFAULTS``.
    """
    backend = manipulation_backend(device, simulation_backend)
    extra = {} if not config else {"config": config}
    if backend == "mjwarp":
        from .manipulation_warp import OGBManipulationWarpAdapter

        return OGBManipulationWarpAdapter(family, num_envs, device, seed, reward_task_id, **extra)
    from .manipulation_batch import OGBManipulationBatchAdapter

    return OGBManipulationBatchAdapter(family, num_envs, device, seed, reward_task_id, **extra)

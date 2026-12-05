"""OGBench Maze environments in worker processes."""

from __future__ import annotations

from functools import partial

from ...._execution.process import ProcessAdapter
from .maze import OGBMazeAdapter, reset_seeds


def _instances(loco, maze, task, count, seed):
    return OGBMazeAdapter(count, seed=seed, loco=loco, maze=maze, task=task)


class OGBMazeProcessAdapter(ProcessAdapter):
    """Run OGBench Maze simulators and their isolated RNGs in worker processes."""

    name = "OGBMaze"

    def __init__(
        self, num_envs, device="cpu", seed=0, *, processes=8, cpus=None, loco="point", maze="large", task=None
    ):
        factory = partial(_instances, loco, maze, task)
        super().__init__(factory, num_envs, device, int(seed), processes=processes, cpus=cpus)

    def reset(self, seed=None, task_ids=None, task_cells=None):
        """Reset every worker; the arguments are those of ``OGBMazeAdapter.reset``."""
        self._check_idle()
        reset_seeds(seed, self.num_envs)
        args = None
        if task_ids is not None or task_cells is not None:
            args = [
                (
                    None if task_ids is None else task_ids[rows],
                    None if task_cells is None else tuple(cells[rows] for cells in task_cells),
                )
                for rows in self._slices
            ]
        return self._reset(seed, args)

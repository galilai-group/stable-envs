"""The ``task_id`` and maze ``task_info`` reset options of the OGBench classes."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np


def task_ids(value, batch: int | None, num_tasks: int) -> np.ndarray:
    """Check a ``task_id`` reset option and return one task per environment as an int64 array.

    Args:
        value: One task in ``1..num_tasks``, or a sequence with one task per environment.
        batch: The number of environments; None accepts only one task and returns it as a ``(1,)`` array.
        num_tasks: The number of evaluation tasks.

    Raises:
        ValueError: If a task is not a Python or NumPy integer (bools are refused) in ``1..num_tasks``, or a
            sequence does not have ``batch`` entries.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()
    sequence = isinstance(value, (list, tuple, np.ndarray))
    items = list(value) if sequence else [value]
    if (
        (sequence and (batch is None or len(items) != batch))
        or not items
        or any(
            isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)) or not 1 <= item <= num_tasks
            for item in items
        )
    ):
        many = "" if batch is None else f", or a sequence of {batch} such ints"
        raise ValueError(f"task_id must be an int in 1..{num_tasks}{many}; got {value!r}")
    return np.asarray(items * (batch or 1) if not sequence else items, np.int64)


def maze_task_cells(value, batch: int) -> tuple[np.ndarray, np.ndarray]:
    """Check a maze ``task_info`` reset option and return the start and the goal cells, ``(batch, 2)`` float64 each.

    Args:
        value: A mapping with the ``"init_ij"`` and ``"goal_ij"`` cells of OGBench's ``task_info``, each one
            ``(i, j)`` pair for every environment or ``(batch, 2)`` pairs, one per environment; or a sequence of
            ``batch`` such mappings. Other keys, such as ``"task_name"``, are ignored, as OGBench ignores them.
        batch: The number of environments.

    Raises:
        ValueError: If a cell is missing, not finite, or does not have one of the shapes above.
    """
    rows = [value] if isinstance(value, Mapping) else list(value) if isinstance(value, (list, tuple)) else None
    if rows is None or not rows or len(rows) not in (1, batch) or not all(isinstance(r, Mapping) for r in rows):
        raise ValueError(
            f"task_info must be a mapping with 'init_ij' and 'goal_ij', or a sequence of {batch} such mappings; "
            f"got {value!r}"
        )
    cells = []
    for key in ("init_ij", "goal_ij"):
        parts = []
        for row in rows:
            if key not in row:
                raise ValueError(f"task_info needs {key!r}; got the keys {sorted(row)}")
            part = np.asarray(row[key], np.float64)
            width = len(rows) == 1 and part.shape == (batch, 2)
            if part.shape != (2,) and not width:
                raise ValueError(f"task_info[{key!r}] must be one (i, j) cell or ({batch}, 2) cells; got {part.shape}")
            parts.append(np.broadcast_to(part, (batch, 2)) if len(rows) == 1 else part)
        out = parts[0] if len(rows) == 1 else np.stack(parts)
        if not np.isfinite(out).all():
            raise ValueError(f"task_info[{key!r}] must be finite")
        cells.append(np.array(out, np.float64))
    return cells[0], cells[1]

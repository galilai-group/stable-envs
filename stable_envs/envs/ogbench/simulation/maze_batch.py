"""OGBench maze simulations stepped together: ``mujoco.batch`` on every device, MuJoCo Warp on CUDA by request."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
from numba import njit

from ...._core.state_layout import StateLayout
from ...._core.tensordicts import build_tensordict
from ...._execution.mjbatch import NativeBatch, WarpBatch, native_threads
from ...._execution.protocol import SimulatorAdapter
from .maze import (
    _REST_CLEARANCE,
    BODIES,
    PHYSICS,
    _make_maze,
    _rest_walls,
    decode_state,
    group_path,
    maze_schema,
    numpy_dtype,
    reset_seeds,
    tree,
)
from .pcg import uint128_bytes

INFO_KEYS = ("xy", "prev_qpos", "prev_qvel", "qpos", "qvel")
#: ``HumanoidEnv.get_ob`` limb bodies (left hand, left foot, right hand, right foot) relative to the torso.
_LIMBS = (16, 10, 13, 7)
#: Teleport destinations drawn ahead per environment on CUDA; the host refills them at least this often.
TELEPORT_DRAWS = 32
#: MuJoCo Warp constraint rows per environment and contacts per environment, by body: four times the most that
#: native MuJoCo made in 400 steps of uniform random actions on 512 environments (8 and 3, 24 and 5, 64 and 17).
WARP_BUFFERS = {"point": (32, 12), "ant": (96, 20), "humanoid": (256, 68)}
#: Integrator of the MuJoCo Warp step where it differs from the source's. The point's step moves the position by
#: the action and sets the velocity to zero, and no force acts on it except a wall contact. Away from walls, Euler
#: and RK4 give the same positions, and RK4 costs four forward passes per substep.
WARP_INTEGRATORS = {"point": int(mujoco.mjtIntegrator.mjINT_EULER)}


class MazeTask:
    """The source maze's static task description, read from one OGBench env with the task arguments ``options``."""

    def __init__(self, loco: str, maze: str, options=None):
        env = _make_maze(loco, maze, options)
        try:
            self.loco, self.maze = loco, maze
            self.model = env.model
            self.frame_skip = int(env.frame_skip)
            self.init_qpos = env.init_qpos.copy()
            self.init_qvel = env.init_qvel.copy()
            self.qpos0 = env.model.qpos0.copy()
            self.num_tasks = int(env.num_tasks)
            self.tasks = [(info["init_ij"], info["goal_ij"]) for info in env.task_infos]
            self.maze_unit, self.offset = env._maze_unit, (env._offset_x, env._offset_y)
            self.noise, self.goal_tol = env._noise, env._goal_tol
            self.success_timing, self.terminate_at_goal = env._success_timing, bool(env._terminate_at_goal)
            self.reward_task_id, self.add_noise_to_goal = env._reward_task_id, env._add_noise_to_goal
            self.target_z = float(env.model.geom("target").pos[2])
            self.teleport = env._teleport_info
            self.jnt_range = env.model.jnt_range.copy()
        finally:
            # The model outlives the env; only the renderer is released.
            env.close()

    def ij_to_xy(self, ij):
        """``MazeEnv.ij_to_xy`` of ``(n, 2)`` cells, as ``(n, 2)`` positions."""
        return np.stack([ij[:, 1] * self.maze_unit - self.offset[0], ij[:, 0] * self.maze_unit - self.offset[1]], 1)

    def add_noise(self, xy, mt, ids):
        """``MazeEnv.add_noise`` for environments ``ids``, drawing from their legacy streams."""
        random_x = mt.uniform(ids, -self.noise, self.noise) * self.maze_unit / 4
        random_y = mt.uniform(ids, -self.noise, self.noise) * self.maze_unit / 4
        return np.stack([xy[:, 0] + random_x, xy[:, 1] + random_y], 1)


def norm_within(diff, limit):
    """``np.linalg.norm(diff[i]) <= limit`` per row, with the source's norm wherever rounding could flip it."""
    margin = 1e-9 * max(1.0, limit)
    out = np.empty(len(diff), bool)
    if not _norm_within(np.ascontiguousarray(diff, np.float64), float(limit), margin, out):
        return out
    dist = np.sqrt(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1])
    for i in np.flatnonzero(np.abs(dist - limit) <= margin):
        dist[i] = np.linalg.norm(diff[i])
    return dist <= limit


@njit(cache=True)
def _norm_within(diff, limit, margin, out):
    """``sqrt(x * x + y * y) <= limit`` per row into ``out``; True when a row is within ``margin`` of the limit."""
    near = False
    for i in range(len(diff)):
        dist = math.sqrt(diff[i, 0] * diff[i, 0] + diff[i, 1] * diff[i, 1])
        near |= abs(dist - limit) <= margin
        out[i] = dist <= limit
    return near


@njit(cache=True)
def _init_genrand(seeds, key):
    """MT19937's ``init_genrand`` of each 32-bit seed into its row of ``key``."""
    for row in range(len(seeds)):
        value = seeds[row]
        for pos in range(key.shape[1]):
            key[row, pos] = value
            value = (np.uint64(1812433253) * (value ^ (value >> np.uint64(30))) + np.uint64(pos + 1)) & np.uint64(
                0xFFFFFFFF
            )


class LegacyMT:
    """NumPy's legacy ``RandomState`` (MT19937) streams of many environments, drawn together.

    ``seed``, ``randint`` and ``uniform`` give the values and the stream positions of the same
    ``np.random.RandomState`` calls on each environment, bit for bit. The Gaussian cache is kept as it is.
    """

    N, M = 624, 397

    def __init__(self, num_envs: int):
        self.key = np.zeros((num_envs, self.N), np.uint32)
        self.pos = np.full(num_envs, self.N, np.int64)
        self.has_gauss = np.zeros(num_envs, bool)
        self.gauss = np.zeros(num_envs)

    def seed(self, ids, seeds):
        """``RandomState(seed)`` for each environment of ``ids``: MT19937's ``init_genrand``."""
        key = np.empty((len(ids), self.N), np.uint32)
        _init_genrand(np.asarray(seeds, np.uint64) & np.uint64(0xFFFFFFFF), key)
        self.key[ids] = key
        self.pos[ids] = self.N
        self.has_gauss[ids] = False
        self.gauss[ids] = 0.0

    @staticmethod
    def _mix(key, lo, hi, nxt):
        y = (key[:, lo:hi] & np.uint32(0x80000000)) | (nxt & np.uint32(0x7FFFFFFF))
        return (y >> np.uint32(1)) ^ np.where(y & np.uint32(1), np.uint32(0x9908B0DF), np.uint32(0))

    def _twist(self, rows):
        """MT19937's ``mt19937_gen`` for environments ``rows``."""
        N, M = self.N, self.M
        old = self.key[rows]
        new = old.copy()
        new[:, : N - M] = old[:, M:] ^ self._mix(old, 0, N - M, old[:, 1 : N - M + 1])
        new[:, N - M : 2 * (N - M)] = new[:, : N - M] ^ self._mix(
            old, N - M, 2 * (N - M), old[:, N - M + 1 : 2 * (N - M) + 1]
        )
        new[:, 2 * (N - M) : N - 1] = new[:, N - M : M - 1] ^ self._mix(
            old, 2 * (N - M), N - 1, old[:, 2 * (N - M) + 1 :]
        )
        new[:, N - 1 :] = new[:, M - 1 : M] ^ self._mix(old, N - 1, N, new[:, :1])
        self.key[rows] = new
        self.pos[rows] = 0

    def next32(self, rows):
        """One tempered 32-bit output for each environment of ``rows`` (distinct environments)."""
        rows = np.asarray(rows, np.int64)
        spent = rows[self.pos[rows] >= self.N]
        if spent.size:
            self._twist(spent)
        y = self.key[rows, self.pos[rows]]
        self.pos[rows] += 1
        y ^= y >> np.uint32(11)
        y ^= (y << np.uint32(7)) & np.uint32(0x9D2C5680)
        y ^= (y << np.uint32(15)) & np.uint32(0xEFC60000)
        y ^= y >> np.uint32(18)
        return y

    def uniform(self, rows, low, high):
        """``RandomState.uniform(low, high)`` for each environment of ``rows``."""
        a = (self.next32(rows) >> np.uint32(5)).astype(np.float64)
        b = (self.next32(rows) >> np.uint32(6)).astype(np.float64)
        return low + (high - low) * ((a * 67108864.0 + b) / 9007199254740992.0)

    def randint(self, rows, low, high):
        """``RandomState.randint(low, high)`` for each environment of ``rows``: masked rejection sampling."""
        rows = np.asarray(rows, np.int64)
        span = high - 1 - low
        out = np.zeros(len(rows), np.int64)
        if span == 0:
            return out + low
        mask = np.uint32((1 << int(span).bit_length()) - 1)
        pending = np.arange(len(rows))
        while pending.size:
            value = self.next32(rows[pending]) & mask
            ok = value <= span
            out[pending[ok]] = value[ok]
            pending = pending[~ok]
        return out + low


class MazeRandom:
    """Each environment's OGBench RNGs: the env's PCG64 ``np_random`` and its own copy of NumPy's global MT19937.

    The State columns follow the generators and change only at reset, restore and teleport.
    """

    def __init__(self, num_envs: int):
        self.num_envs = num_envs
        self.pcg = [np.random.Generator(np.random.PCG64(0)) for _ in range(num_envs)]
        self.mt = LegacyMT(num_envs)
        self.columns = {
            name: np.zeros((num_envs, *where.shape), dtype=numpy_dtype(where.dtype))
            for name, where in maze_schema("point").slices.items()
            if name.startswith("rng/")
        }

    def seed(self, ids, seeds):
        """Seed environments ``ids`` with ``seeds``, one per environment, as the source's ``reset(seed=...)``."""
        for i, seed in zip(ids, seeds, strict=True):
            self.pcg[i] = np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed))))
        self.mt.seed(ids, np.asarray(seeds, np.int64))

    def sync(self, ids):
        """Write the generators of environments ``ids`` into the State columns."""
        c = self.columns
        for i in ids:
            pcg = self.pcg[i].bit_generator.state
            c["rng/env_state"][i] = uint128_bytes(pcg["state"]["state"])
            c["rng/env_inc"][i] = uint128_bytes(pcg["state"]["inc"])
            c["rng/env_has_uint32"][i] = pcg["has_uint32"]
            c["rng/env_uinteger"][i] = pcg["uinteger"]
        self.sync_legacy(ids)

    def sync_legacy(self, ids):
        c, mt = self.columns, self.mt
        c["rng/global_keys"][ids] = mt.key[ids]
        c["rng/global_position"][ids, 0] = mt.pos[ids]
        c["rng/global_has_gauss"][ids, 0] = mt.has_gauss[ids]
        c["rng/global_cached_gaussian"][ids, 0] = mt.gauss[ids]

    def load(self, decoded):
        """Install generators decoded from State by ``decode_state``."""
        mt = self.mt
        for i, (_, pcg, legacy) in enumerate(decoded):
            self.pcg[i].bit_generator.state = pcg
            _, mt.key[i], mt.pos[i], mt.has_gauss[i], mt.gauss[i] = legacy
        self.sync(range(self.num_envs))


class MazeReset:
    """OGBench ``MazeEnv.reset`` for many environments, sampled from each environment's own RNGs.

    The settling steps between the two inner resets draw from the action space's own unseeded RNG and are
    discarded by the second reset, so they do not change the reset State and are not run. Humanoid starts
    are rejection-sampled with a position-stage forward of ``rb``, a ``mujoco.batch`` of the environments.
    """

    def __init__(self, task: MazeTask, num_envs: int, rb=None):
        self.task, self.num_envs, self.rb = task, num_envs, rb
        m = task.model
        self.nq, self.nv = m.nq, m.nv
        # A bound output is copied out only by calls after it is bound.
        self._ncon = rb.bind("ncon") if task.loco == "humanoid" else None

    def _reset_model(self, ids, rand: MazeRandom, qpos, qvel):
        t = self.task
        if t.loco in ("point", "ant"):
            for i in ids:
                pcg = rand.pcg[i]
                qpos[i] = t.init_qpos + pcg.uniform(low=-0.1, high=0.1, size=self.nq)
                qvel[i] = t.init_qvel + 0.1 * pcg.standard_normal(self.nv)
            return
        pending = np.asarray(ids, np.int64)
        lo, hi = t.jnt_range[1:, 0], t.jnt_range[1:, 1]
        while pending.size:
            for i in pending:
                pcg = rand.pcg[i]
                quat = pcg.uniform(size=4)
                quat /= np.linalg.norm(quat)
                qpos[i, 3:7] = quat
                qvel[i] = 0.1 * pcg.standard_normal(self.nv)
                # One draw per joint in joint order, as the source's loop of scalar draws.
                qpos[i, 7:] = pcg.uniform(lo, hi)
            rb = self.rb
            rb.reset(pending, stage=mujoco.mjtStage.mjSTAGE_NONE)
            rb.qpos[pending] = qpos[pending]
            rb.qvel[pending] = qvel[pending]
            rb.forward(pending, stage=mujoco.mjtStage.mjSTAGE_POS)
            pending = pending[self._ncon[pending].reshape(-1) > 0]

    def sample(self, ids, rand: MazeRandom, seeded: bool, task_ids=None, task_cells=None):
        """Return ``(qpos, qvel, goal_pos, task_id)`` rows for environments ``ids`` and advance their RNGs.

        ``task_ids`` (one per environment of ``ids``) are the evaluation tasks, as the source's ``task_id`` option.
        ``task_cells``, the start and the goal cells (``(len(ids), 2)`` each), are the source's ``task_info`` option;
        their environments get task id 0. With neither, the reset draws the task. As in the source, a
        ``reward_task_id`` overrides both, and ``task_ids`` overrides ``task_cells``.
        """
        t = self.task
        n = len(ids)
        goal = np.zeros((n, 3))
        goal[:, 2] = t.target_z
        task_id = np.zeros((n, 1), np.int64)
        init = np.zeros((n, 2))
        mt = rand.mt
        given = t.reward_task_id is None and task_ids is None and task_cells is not None
        if t.reward_task_id is not None:
            task_id[:] = t.reward_task_id
        elif task_ids is not None:
            task_id[:, 0] = task_ids
        elif not given:
            task_id[:, 0] = mt.randint(ids, 1, t.num_tasks + 1)
        if given:
            init_ij, goal_ij = (np.asarray(cells, np.float64) for cells in task_cells)
        else:
            ij = np.array(t.tasks, np.float64)[task_id[:, 0] - 1]
            init_ij, goal_ij = ij[:, 0], ij[:, 1]
        init[:] = t.add_noise(t.ij_to_xy(init_ij), mt, ids)
        goal_xy = t.ij_to_xy(goal_ij)
        if t.add_noise_to_goal:
            goal_xy = t.add_noise(goal_xy, mt, ids)
        goal[:, :2] = goal_xy
        qpos = np.tile(t.qpos0, (self.num_envs, 1))
        qvel = np.zeros((self.num_envs, self.nv))
        # A seeded inner reset reseeds before each of the two draws, so they repeat each other.
        for _ in range(1 if seeded else 2):
            qpos[ids] = t.qpos0
            self._reset_model(ids, rand, qpos, qvel)
        qpos, qvel = qpos[ids], qvel[ids]
        qpos[:, :2] = init
        return qpos, qvel, goal, task_id


class MazeOutputs:
    """``MazeEnv.step`` task outputs for every environment from the step's qpos and qvel."""

    def __init__(self, task: MazeTask):
        self.task = task
        tp = task.teleport
        if tp is not None:
            self.teleport_in = np.array([[x, y] for x, y in tp["teleport_in_xys"]], np.float64)
            self.teleport_out = np.array([np.array(xy) for xy in tp["teleport_out_xys"]])
            self.teleport_reach = tp["teleport_radius"] * 1.5

    def success(self, xy, goal):
        return norm_within(xy - goal, self.task.goal_tol)

    def finish(self, success):
        t = self.task
        reward = np.where(success, 1.0, 0.0)
        if t.reward_task_id is not None:
            reward = reward - 1.0
        return {
            "reward": reward,
            "terminated": success & t.terminate_at_goal,
            "truncated": np.zeros(len(success), bool),
            "success": np.where(success, 1.0, 0.0),
        }

    def teleports(self, xy, ids, rand: MazeRandom):
        """Return ``(environments, destinations)`` that the source teleports after this step, drawing their RNGs."""
        if self.task.teleport is None or not len(ids):
            return np.zeros(0, np.int64), np.zeros((0, 2))
        diff = (xy[:, None] - self.teleport_in).reshape(-1, 2)
        near = norm_within(diff, self.teleport_reach).reshape(len(xy), -1).any(1)
        instances = np.asarray(ids)[near[ids]]
        if not instances.size:
            return instances, np.zeros((0, 2))
        return instances, self.teleport_out[rand.mt.randint(instances, 0, len(self.teleport_out))]


def humanoid_observation(qpos, qvel, xpos, xmat, sensordata):
    """``HumanoidEnv.get_ob`` for every environment, in the source's operation order (NumPy or Torch rows)."""
    torso_frame = xmat[:, 1].reshape(-1, 3, 3)
    torso_pos = xpos[:, 1]
    # A stacked matmul rounds as the source's per-environment ``ndarray.dot``; einsum sums in another order.
    positions = [((xpos[:, idx] - torso_pos)[:, None] @ torso_frame)[:, 0] for idx in _LIMBS]
    cat = np.concatenate if isinstance(qpos, np.ndarray) else torch.cat
    return cat(
        [qpos[:, :2], qpos[:, 7:], xpos[:, 2, 2:3], *positions, xmat[:, 1, [6, 7, 8]], sensordata[:, 0:3], qvel],
        1,
    )


class RestGrid:
    """``_resting_instances``'s wall clearance test against only the walls near each ball.

    The walls are bucketed by grid cell. A cell's bucket holds every wall whose box, grown by the clearance
    distance, meets the cell in the plane, so the walls left out of a ball's test are farther than the
    clearance and the result is the test against every wall.
    """

    CELL = 1.0

    def __init__(self, lo, hi, radius, offset):
        self.lo, self.hi, self.radius, self.offset = lo, hi, radius, offset
        self.limit = (radius + _REST_CLEARANCE) ** 2
        reach = radius + _REST_CLEARANCE + 1e-6
        self.origin = lo[:, :2].min(0) - reach - self.CELL
        top = hi[:, :2].max(0) + reach + self.CELL
        self.shape = np.ceil((top - self.origin) / self.CELL).astype(np.int64)
        cells = [[] for _ in range(int(self.shape.prod()))]
        first = np.floor((lo[:, :2] - reach - self.origin) / self.CELL).astype(np.int64)
        last = np.floor((hi[:, :2] + reach - self.origin) / self.CELL).astype(np.int64)
        for wall, ((i0, j0), (i1, j1)) in enumerate(zip(first, last, strict=True)):
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    cells[i * self.shape[1] + j].append(wall)
        width = max(1, max(len(c) for c in cells))
        # A padding wall far from every ball.
        far = len(lo)
        self.table = np.array([c + [far] * (width - len(c)) for c in cells], np.int64)
        self.lo_pad = np.concatenate([lo, np.full((1, 3), 1e30)])
        self.hi_pad = np.concatenate([hi, np.full((1, 3), 1e30)])

    def resting(self, xy):
        out = np.empty(len(xy), bool)
        _resting(
            np.ascontiguousarray(xy, np.float64),
            self.offset,
            self.origin,
            self.CELL,
            self.shape,
            self.table,
            self.lo,
            self.hi,
            self.lo_pad,
            self.hi_pad,
            self.limit,
            out,
        )
        return out


@njit(cache=True)
def _clearance(c0, c1, c2, lo, hi, walls):
    """The smallest squared distance from the point to the boxes ``walls``, summed per axis as NumPy sums."""
    best = np.inf
    for w in walls:
        d0 = min(max(c0, lo[w, 0]), hi[w, 0]) - c0
        d1 = min(max(c1, lo[w, 1]), hi[w, 1]) - c1
        d2 = min(max(c2, lo[w, 2]), hi[w, 2]) - c2
        best = min(best, d0 * d0 + d1 * d1 + d2 * d2)
    return best


@njit(cache=True)
def _resting(xy, offset, origin, cell, shape, table, lo, hi, lo_pad, hi_pad, limit, out):
    """``RestGrid.resting`` of every ball: its cell's walls inside the grid, every wall outside it."""
    every = np.arange(len(lo))
    for i in range(len(xy)):
        c0, c1, c2 = xy[i, 0] + offset[0], xy[i, 1] + offset[1], 0.0 + offset[2]
        g0 = math.floor((c0 - origin[0]) / cell)
        g1 = math.floor((c1 - origin[1]) / cell)
        if 0 <= g0 < shape[0] and 0 <= g1 < shape[1]:
            best = _clearance(c0, c1, c2, lo_pad, hi_pad, table[int(g0) * shape[1] + int(g1)])
        else:
            best = _clearance(c0, c1, c2, lo, hi, every)
        out[i] = best > limit


class _MazeInstances(SimulatorAdapter):
    """Host task bookkeeping shared by the batched maze adapters."""

    def _setup(self, num_envs, device, loco, maze, task):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.loco, self.maze = loco, maze
        self.schema = maze_schema(loco)
        self._qpos, self._qvel, self.action_dim = BODIES[loco]
        self.task = task if isinstance(task, MazeTask) else MazeTask(loco, maze, task)
        self._random = MazeRandom(self.num_envs)
        self._outputs = MazeOutputs(self.task)
        self._closed = False

    def _check_open(self):
        if self._closed:
            raise RuntimeError(f"{type(self).__name__} is closed")

    def _sample_reset(self, seed, task_ids=None, task_cells=None):
        ids = np.arange(self.num_envs)
        seeds = reset_seeds(seed, self.num_envs)
        if seeds is not None:
            self._random.seed(ids, seeds)
        sample = self._sampler.sample(ids, self._random, seeds is not None, task_ids, task_cells)
        self._random.sync(ids)
        return sample

    def _split(self, qpos, qvel):
        out = {}
        for fields, values in ((self._qpos, qpos), (self._qvel, qvel)):
            start = 0
            for key, width in fields:
                out[key] = values[:, start : start + width]
                start += width
        return out

    def _join(self, v, fields):
        return np.concatenate([v[name] for name, _ in fields], 1)

    def validate(self, state):
        self._check_open()
        return decode_state(state, self.num_envs, self.schema, self.task.num_tasks)

    def check_step(self, actions, active):
        actions = actions.detach().cpu().numpy() if torch.is_tensor(actions) else np.asarray(actions)
        if actions.shape != (self.num_envs, self.action_dim) or not np.isfinite(actions).all():
            raise ValueError(f"OGBMaze action must have finite shape (num_envs, {self.action_dim})")
        if active is not None:
            active = active.detach().cpu().numpy() if torch.is_tensor(active) else np.asarray(active)
            if active.shape != (self.num_envs,) or active.dtype != np.bool_:
                raise ValueError("active must be a bool vector with shape [num_envs]")
        return actions, active


class OGBMazeBatchAdapter(_MazeInstances):
    """OGBench maze environments stepped together in one float64 ``mujoco.batch`` (``NativeBatch``).

    Physics, observations, task outputs, resets and RNG streams equal the source's bit for bit. ``device``
    selects output placement. The State is the format of ``OGBMazeAdapter``. ``task`` is a ``MazeTask`` or the
    source's task arguments (see ``TASK_DEFAULTS``).
    """

    execution_mode = "DELEGATED_CPU"

    def __init__(self, num_envs, device="cpu", seed=0, *, loco="point", maze="large", task=None):
        self._setup(num_envs, device, loco, maze, task)
        outputs = ("xpos", "xmat", "sensordata", "ncon") if loco == "humanoid" else ()
        self.sim = NativeBatch(self.task.model, self.num_envs, "cpu", frame_skip=self.task.frame_skip, outputs=outputs)
        # The task steps a subset of environments, and the humanoid observation needs the velocity stage after the step,
        # as ``HumanoidEnv`` runs ``mj_step1``: these use the batch directly.
        self.b = self.sim.b
        # Live arrays over the batch's rows, looked up once.
        self._live = SimpleNamespace(
            **{f: getattr(self.b, f) for f in ("qpos", "qvel", "time", "qacc_warmstart", "ctrl")}
        )
        self._sampler = MazeReset(self.task, self.num_envs, self.b)
        self._kinematic = loco == "humanoid"
        if self._kinematic:
            self._xpos, self._xmat, self._sensordata = (self.sim.numpy(f) for f in ("xpos", "xmat", "sensordata"))
        self._rest = _rest_walls(self.task.model) if loco == "point" else None
        self._rest_grid = None if self._rest is None else RestGrid(*self._rest)
        self._goal = np.zeros((self.num_envs, 3))
        self._task_id = np.zeros((self.num_envs, 1), np.int64)
        # The source's ``prev_qpos`` and ``prev_qvel``: before the last step of each environment, or at its reset.
        self._prev_qpos = np.zeros_like(self._live.qpos)
        self._prev_qvel = np.zeros_like(self._live.qvel)
        self._all = np.arange(self.num_envs)
        self._last = None
        self._layouts: dict[str, StateLayout] = {}
        # The packed task and RNG groups, which change only at reset, restore and teleport.
        self._host_groups = None
        self.reset(seed=seed)

    def reset(self, seed=None, task_ids=None, task_cells=None):
        self._check_open()
        qpos, qvel, goal, task_id = self._sample_reset(seed, task_ids, task_cells)
        self.sim.reset()
        self.sim.set_physics({"qpos": qpos, "qvel": qvel})
        self._goal[:], self._task_id[:] = goal, task_id
        self._prev_qpos[:], self._prev_qvel[:] = self._live.qpos, self._live.qvel
        self._last = self._host_groups = None
        return self.get_state()

    def _state_columns(self):
        """The State groups by key path: the physics group a new array, the other groups shared until they change."""
        b = self._live
        if self._host_groups is None:
            host = {"task/goal_pos": self._goal, "task/id": self._task_id, **self._random.columns}
            self._host_groups = self.schema.pack(host, [key for key in self.schema.groups if key != PHYSICS])
        # The physics group holds qpos, qvel, the time, the warm start, prev_qpos and prev_qvel, in this order
        # (``maze_schema``).
        physics = np.concatenate(
            (b.qpos, b.qvel, b.time[:, None], b.qacc_warmstart, self._prev_qpos, self._prev_qvel), 1
        )
        groups = {PHYSICS: physics, **self._host_groups}
        return {group_path(key): groups[key] for key in self.schema.groups}

    def _export(self, values, name, owned=()):
        """A TensorDict that owns copies of ``values``, on the env device; ``owned`` values are new arrays already.

        On CPU each leaf is copied on its own, which costs less than packing at these sizes. On an accelerator the
        values are packed into one buffer per dtype and move in one copy.
        """
        if self.device.type == "cpu":
            tree: dict = {}
            for key, value in values.items():
                *path, leaf = (key,) if isinstance(key, str) else key
                node = tree
                for part in path:
                    node = node.setdefault(part, {})
                node[leaf] = torch.from_numpy(value if key in owned else np.array(value))
            return build_tensordict(tree, [self.num_envs], self.device)
        layout = self._layouts.get(name)
        if layout is None:
            dtype = lambda value: torch.from_numpy(np.asarray(value)[:0]).dtype  # noqa: E731
            leaves = [(key, np.shape(value)[1:], dtype(value)) for key, value in values.items()]
            layout = self._layouts[name] = StateLayout(leaves, self.num_envs)
        # The export copies every value, so the result does not change with later steps.
        return layout.export(values, self.device)

    def get_state(self):
        self._check_open()
        columns = self._state_columns()
        return self._export(columns, "state", owned=(group_path(PHYSICS),))

    def set_state(self, state):
        v, decoded = self.validate(state)
        self.sim.set_physics(
            {
                "qpos": self._join(v, self._qpos),
                "qvel": self._join(v, self._qvel),
                "time": v["simulator/time"][:, 0],
                "qacc_warmstart": v["simulator/warmstart"],
            }
        )
        self._goal[:] = v["task/goal_pos"]
        self._task_id[:] = v["task/id"]
        self._prev_qpos[:], self._prev_qvel[:] = v["output/prev_qpos"], v["output/prev_qvel"]
        self._random.load(decoded)
        self._last = self._host_groups = None

    def _advance(self, actions, ids):
        b, task = self._live, self.task
        # Every environment steps in most calls; a slice selects them without index copies.
        rows = slice(None) if ids is self._all else ids
        if self.loco == "point":
            target = b.qpos + 0.2 * actions
            b.qpos[rows] = target[rows]
            b.qvel[rows] = 0.0
            if self._rest is not None:
                # Point environments whose step leaves the ball where it is (see ``_resting_instances``).
                resting = self._rest_grid.resting(target[rows])
                if resting.any():
                    idle, ids = ids[resting], ids[~resting]
                    h = task.model.opt.timestep
                    time = b.time[idle]
                    for _ in range(task.frame_skip):
                        time = time + h
                    b.time[idle] = time
                    b.qacc_warmstart[idle] = 0.0
        else:
            b.ctrl[rows] = actions[rows]
        if ids.size:
            stage = mujoco.mjtStage.mjSTAGE_VEL if self._kinematic else mujoco.mjtStage.mjSTAGE_NONE
            self.b.step(None if ids is self._all else ids, task.frame_skip, stage=stage)

    def step(self, actions, *, active=None, capture_state=True):
        self._check_open()
        actions, active = self.check_step(actions, active)
        leaves = self._leaves(self._transition(actions, active), capture_state)
        owned = {("state", *group_path(PHYSICS))} if capture_state else ()
        return self._export(leaves, "step+state" if capture_state else "step", owned)

    def step_leaves(self, actions, *, state=True):
        """Advance every environment one step; the outputs and, with ``state``, the State as host arrays by key path.

        The arrays may be shared with later steps: the caller copies them before the next call.
        """
        self._check_open()
        actions, _ = self.check_step(actions, None)
        return self._leaves(self._transition(actions, None), state)

    def _leaves(self, values, state):
        """The step's outputs, its info and, with ``state``, the State groups, by key path."""
        leaves = {(key,): values[key] for key in values if key not in INFO_KEYS}
        leaves.update({("info", key): values[key] for key in INFO_KEYS})
        if state:
            leaves.update({("state", *key): value for key, value in self._state_columns().items()})
        return leaves

    def _transition(self, actions, active):
        """Advance the ``active`` environments (all for None) and return the step's outputs as new host arrays."""
        if active is not None and self._last is None:
            raise RuntimeError("An active mask needs a previous step")
        ids = self._all if active is None else np.flatnonzero(active)
        b, out = self._live, self._outputs
        prev_qpos, prev_qvel = b.qpos.copy(), b.qvel.copy()
        goal = self._goal[:, :2]
        if self.task.success_timing == "pre":
            success = out.success(prev_qpos[:, :2], goal)
        self._advance(actions, ids)
        rows = slice(None) if ids is self._all else ids
        self._prev_qpos[rows], self._prev_qvel[rows] = prev_qpos[rows], prev_qvel[rows]
        qpos, qvel = b.qpos.copy(), b.qvel.copy()
        if self.task.success_timing == "post":
            success = out.success(qpos[:, :2], goal)
        if self.loco == "point":
            observation = qpos
        elif self.loco == "ant":
            observation = np.concatenate([qpos, qvel], axis=1)
        else:
            observation = humanoid_observation(qpos, qvel, self._xpos, self._xmat, self._sensordata)
        values = {
            **out.finish(success),
            "observation": observation,
            "xy": qpos[:, :2],
            "prev_qpos": prev_qpos,
            "prev_qvel": prev_qvel,
            "qpos": qpos,
            "qvel": qvel,
        }
        instances, dest = out.teleports(qpos[:, :2], ids, self._random)
        if instances.size:
            b.qpos[instances, :2] = dest
            self._random.sync_legacy(instances)
            self._host_groups = None
        if active is not None:
            idle = ~active
            values = {
                key: np.where(idle.reshape(-1, *[1] * (v.ndim - 1)), self._last[key], v) for key, v in values.items()
            }
        self._last = values
        return values

    def close(self):
        if not self._closed:
            self._closed = True
            self.sim.close()
            self.b = self._live = self._xpos = self._xmat = self._sensordata = None


class OGBMazeWarpAdapter(_MazeInstances):
    """OGBench maze environments as MuJoCo Warp worlds on CUDA (``WarpBatch``): float32 physics.

    Task outputs follow the source's step on the device. Resets sample the source's start and goal from each
    environment's own RNGs on the host. Teleport destinations are drawn ahead from each environment's RNG, so the step needs
    no host draw; the host advances the RNGs by the draws used when it returns State, and refills the draws
    every ``TELEPORT_DRAWS`` steps. These are the only host synchronizations of a step.
    """

    execution_mode = "MJWARP"

    def __init__(self, num_envs, device="cuda", seed=0, *, loco="point", maze="large", task=None, **warp_options):
        self._setup(num_envs, device, loco, maze, task)
        task = self.task
        njmax, ncon = WARP_BUFFERS[loco]
        options = {"integrator": WARP_INTEGRATORS[loco]} if loco in WARP_INTEGRATORS else {}
        options.update(warp_options.pop("model_options", None) or {})
        warp_options = {"njmax": njmax, "naconmax": ncon * self.num_envs, "model_options": options, **warp_options}
        self.sim = WarpBatch(task.model, self.num_envs, self.device, frame_skip=task.frame_skip, **warp_options)
        rb = None
        if loco == "humanoid":
            from mujoco.batch import Batch

            rb = Batch(task.model, self.num_envs, nthread=native_threads(self.num_envs))
            self._step1 = self.sim.capture(lambda: self.sim._mjw.step1(self.sim._m, self.sim._d))
        self._sampler = MazeReset(task, self.num_envs, rb)
        f64 = dict(device=self.device, dtype=torch.float64)
        self._goal = torch.zeros(self.num_envs, 3, **f64)
        self._task_id = torch.zeros(self.num_envs, 1, device=self.device, dtype=torch.int64)
        self._tol = float(task.goal_tol)
        self._qpos_v, self._qvel_v = self.sim.data("qpos"), self.sim.data("qvel")
        # The source's ``prev_qpos`` and ``prev_qvel``: before the last step of each environment, or at its reset.
        self._prev_qpos = torch.zeros(self._qpos_v.shape, **f64)
        self._prev_qvel = torch.zeros(self._qvel_v.shape, **f64)
        self._teleport = task.teleport is not None
        if self._teleport:
            out = self._outputs
            self._tp_in = torch.as_tensor(np.stack(out.teleport_in), **f64)
            self._tp_out = torch.as_tensor(np.stack(out.teleport_out), device=self.device, dtype=self._qpos_v.dtype)
            self._draws = torch.zeros(self.num_envs, TELEPORT_DRAWS, device=self.device, dtype=torch.int64)
            # Draws each environment's steps took from its row of ``_draws``; the host has applied ``_applied`` of them.
            self._used = torch.zeros(self.num_envs, device=self.device, dtype=torch.int64)
            self._applied = np.zeros(self.num_envs, np.int64)
            self._steps_since_refill = 0
        self._rng_columns = {}
        self._state_layout = self._group_layout()
        self._field_columns = [(w.group, w.start, w.stop) for w in self.schema.slices.values()]
        self._last = None
        self.reset(seed=seed)

    def _upload_rng(self, ids=None):
        cols = self._random.columns
        if ids is None or not self._rng_columns:
            self._rng_columns = {key: torch.from_numpy(value.copy()).to(self.device) for key, value in cols.items()}
            if self._teleport:
                self._refill(np.arange(self.num_envs))
        elif len(ids):
            index = torch.as_tensor(ids, device=self.device)
            for key, value in cols.items():
                self._rng_columns[key][index] = torch.from_numpy(value[ids]).to(self.device)

    def _refill(self, ids):
        """Draw the next teleport destinations of environments ``ids`` from copies of their RNGs."""
        ids = np.asarray(ids, np.int64)
        if not ids.size:
            return
        mt = self._random.mt
        probe = LegacyMT(len(ids))
        probe.key[:], probe.pos[:] = mt.key[ids], mt.pos[ids]
        rows = np.arange(len(ids))
        count = len(self._outputs.teleport_out)
        draws = np.stack([probe.randint(rows, 0, count) for _ in range(TELEPORT_DRAWS)], 1)
        index = torch.as_tensor(ids, device=self.device)
        self._draws[index] = torch.from_numpy(draws).to(self.device)
        self._used[index] = 0
        self._applied[ids] = 0

    def _settle_teleports(self, refill=False):
        """Advance each environment's RNG by the teleport draws its steps took; with ``refill``, draw ahead again."""
        used = self._used.cpu().numpy()
        delta = used - self._applied
        count = len(self._outputs.teleport_out)
        for k in range(1, int(delta.max(initial=0)) + 1):
            self._random.mt.randint(np.flatnonzero(delta >= k), 0, count)
        self._applied[:] = used
        ids = np.flatnonzero(delta)
        self._random.sync_legacy(ids)
        self._upload_rng(ids)
        if refill:
            self._refill(np.flatnonzero(used))
            self._steps_since_refill = 0

    def reset(self, seed=None, task_ids=None, task_cells=None):
        self._check_open()
        qpos, qvel, goal, task_id = self._sample_reset(seed, task_ids, task_cells)
        self.sim.reset()
        self.sim.set_physics({"qpos": qpos, "qvel": qvel})
        self._goal.copy_(torch.from_numpy(goal))
        self._task_id.copy_(torch.from_numpy(task_id))
        self._prev_qpos.copy_(self._qpos_v)
        self._prev_qvel.copy_(self._qvel_v)
        self._upload_rng()
        self._last = None
        return self.get_state()

    def get_state(self):
        self._check_open()
        if self._teleport:
            self._settle_teleports()
        d = self.sim.data
        columns = {
            **self._split(self._qpos_v, self._qvel_v),
            "simulator/time": d("time")[:, None],
            "simulator/warmstart": d("qacc_warmstart"),
            "output/prev_qpos": self._prev_qpos,
            "output/prev_qvel": self._prev_qvel,
            "task/goal_pos": self._goal,
            "task/id": self._task_id,
            **self._rng_columns,
        }
        buffer = torch.empty(self._state_layout[1], dtype=torch.uint8, device=self.device)
        groups = self._state_views(buffer)
        torch._foreach_copy_(
            [groups[key][:, start:stop] for key, start, stop in self._field_columns],
            [columns[name] for name in self.schema.slices],
        )
        return build_tensordict(tree(groups), [self.num_envs], self.device)

    def _group_layout(self):
        """Each State group's element offset in one byte buffer, and the buffer size; groups start at 8-byte bounds."""
        layout, offset = [], 0
        for key, group in self.schema.groups.items():
            layout.append((key, group.dtype, group.size, offset // group.dtype.itemsize))
            offset += -(-self.num_envs * group.size * group.dtype.itemsize // 8) * 8
        return layout, offset

    def _state_views(self, buffer, steps=None):
        """Views of every State group in one State buffer, or in ``steps`` State buffers stacked in time."""
        layout, nbytes = self._state_layout
        n, flats, out = self.num_envs, {}, {}
        for key, dtype, width, start in layout:
            flat = flats.get(dtype)
            if flat is None:
                flat = flats[dtype] = buffer.view(dtype)
            if steps is None:
                out[key] = flat.as_strided((n, width), (width, 1), start)
            else:
                out[key] = flat.as_strided((n, steps, width), (width, nbytes // dtype.itemsize, 1), start)
        return out

    def stack_states(self, states):
        """Stack States of this adapter along a new time axis with one copy; None for other States."""
        layout, nbytes = self._state_layout
        buffers = []
        for state in states:
            storage = state[group_path(layout[0][0])].untyped_storage()
            if storage.nbytes() != nbytes or storage.device.type != self.device.type:
                return None
            buffers.append(torch.empty(0, dtype=torch.uint8, device=self.device).set_(storage))
        views = self._state_views(torch.stack(buffers), len(buffers))
        return build_tensordict(tree(views), [self.num_envs, len(buffers)], self.device)

    def set_state(self, state):
        v, decoded = self.validate(state)
        self.sim.set_physics(
            {
                "qpos": torch.from_numpy(self._join(v, self._qpos)),
                "qvel": torch.from_numpy(self._join(v, self._qvel)),
                "time": torch.from_numpy(v["simulator/time"][:, 0]),
                "qacc_warmstart": torch.from_numpy(v["simulator/warmstart"]),
            }
        )
        self._goal.copy_(torch.from_numpy(v["task/goal_pos"]))
        self._task_id.copy_(torch.from_numpy(v["task/id"]))
        self._prev_qpos.copy_(torch.from_numpy(v["output/prev_qpos"]))
        self._prev_qvel.copy_(torch.from_numpy(v["output/prev_qvel"]))
        self._random.load(decoded)
        self._upload_rng()
        self._last = None

    def check_step(self, actions, active):
        if not torch.is_tensor(actions):
            return super().check_step(actions, active)
        if actions.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"OGBMaze action must have finite shape (num_envs, {self.action_dim})")
        if active is not None and (active.shape != (self.num_envs,) or active.dtype != torch.bool):
            raise ValueError("active must be a bool vector with shape [num_envs]")
        return actions, active

    def _success(self, xy):
        diff = xy - self._goal[:, :2]
        return torch.sqrt(diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1]) <= self._tol

    def step(self, actions, *, active=None, capture_state=True):
        self._check_open()
        actions, active = self.check_step(actions, active)
        if active is not None and self._last is None:
            raise RuntimeError("An active mask needs a previous step")
        sim = self.sim
        a = torch.as_tensor(actions, device=self.device)
        if active is not None:
            active = torch.as_tensor(active, device=self.device)
            saved = {name: sim.data(name).clone() for name in sim.fields}
        qpos_v, qvel_v = self._qpos_v, self._qvel_v
        prev_qpos, prev_qvel = qpos_v.to(torch.float64), qvel_v.to(torch.float64)
        if self.task.success_timing == "pre":
            success = self._success(prev_qpos[:, :2])
        if self.loco == "point":
            qpos_v.add_(0.2 * a.to(qpos_v.dtype))
            qvel_v.zero_()
            sim.step()
        else:
            sim.step(ctrl=a)
        if self.loco == "humanoid":
            sim._launch(self._step1)
        if active is not None:
            idle = ~active
            for name, value in saved.items():
                live = sim.data(name)
                live.copy_(torch.where(idle.view(-1, *[1] * (live.dim() - 1)), value, live))
        qpos, qvel = qpos_v.to(torch.float64), qvel_v.to(torch.float64)
        if self.task.success_timing == "post":
            success = self._success(qpos[:, :2])
        if self.loco == "point":
            observation = qpos
        elif self.loco == "ant":
            observation = torch.cat([qpos, qvel], 1)
        else:
            d = sim.data
            observation = humanoid_observation(
                qpos,
                qvel,
                d("xpos").to(torch.float64),
                d("xmat").reshape(self.num_envs, -1, 9).to(torch.float64),
                d("sensordata").to(torch.float64),
            )
        reward = success.to(torch.float64)
        values = {
            "reward": reward - 1.0 if self.task.reward_task_id is not None else reward,
            "terminated": success & self.task.terminate_at_goal,
            "truncated": torch.zeros_like(success),
            "success": success.to(torch.float64),
            "observation": observation,
            "xy": qpos[:, :2],
            "prev_qpos": prev_qpos,
            "prev_qvel": prev_qvel,
            "qpos": qpos,
            "qvel": qvel,
        }
        if self._teleport:
            self._teleport_instances(qpos[:, :2], active)
        if active is None:
            self._prev_qpos.copy_(prev_qpos)
            self._prev_qvel.copy_(prev_qvel)
        else:
            torch.where(active[:, None], prev_qpos, self._prev_qpos, out=self._prev_qpos)
            torch.where(active[:, None], prev_qvel, self._prev_qvel, out=self._prev_qvel)
        if active is not None:
            idle = ~active
            values = {
                key: torch.where(idle.view(-1, *[1] * (v.dim() - 1)), self._last[key], v) for key, v in values.items()
            }
        self._last = values
        # Leaves of one step share no storage with each other or with the next masked step.
        tensors = {key: v.clone() for key, v in values.items() if key not in INFO_KEYS}
        tensors["info"] = {key: values[key].clone() for key in INFO_KEYS}
        if capture_state:
            tensors["state"] = self.get_state()
        return build_tensordict(tensors, [self.num_envs], self.device)

    def _teleport_instances(self, xy, active):
        """Move environments within reach of an inbound teleport to their next drawn outbound teleport."""
        diff = xy[:, None] - self._tp_in
        near = (
            torch.sqrt(diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]) <= self._outputs.teleport_reach
        ).any(1)
        if active is not None:
            near &= active
        draw = self._draws.gather(1, self._used.clamp(max=TELEPORT_DRAWS - 1)[:, None])[:, 0]
        qpos = self._qpos_v
        qpos[:, :2] = torch.where(near[:, None], self._tp_out[draw], qpos[:, :2])
        self._used += near
        self._steps_since_refill += 1
        if self._steps_since_refill >= TELEPORT_DRAWS:
            self._settle_teleports(refill=True)

    def close(self):
        if not self._closed:
            self._closed = True
            self.sim.close()
            self._step1 = self._last = None

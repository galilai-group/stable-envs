from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
import torch
from tensordict import TensorDict

from .... import tuning
from ...._core.cpus import cpu_limit
from ...._core.seeding import row_seed
from ...._core.state_schema import Field, StateSchema
from ...._core.tensordicts import build_tensordict
from ...._execution.process import BROADCAST, PER_INSTANCE
from ...._execution.protocol import SimulatorAdapter

#: State groups: ``physics`` changes on every step, ``task`` on reset and restore, ``host`` holds the step counter
#: and the RNG words.
PHYSICS, TASK, HOST = "fetch_state/physics/float64", "fetch_state/task/float64", "fetch_state/host/int64"


#: State fields that hold the values each reset drew: the object start pose and the camera offset.
OBJECT_START_FIELDS = ("task/initial_object_position", "task/initial_object_angle")
CAMERA_FIELD = "task/camera_angle_delta"


@cache
def fetch_schema(nq: int, nv: int, has_object: bool) -> StateSchema:
    """The State layout of a Fetch model with ``nq`` positions and ``nv`` velocities, with or without an object."""
    f64, i64 = torch.float64, torch.int64
    start = [Field(OBJECT_START_FIELDS[0], (3,), f64, TASK), Field(OBJECT_START_FIELDS[1], (1,), f64, TASK)]
    return StateSchema(
        "Fetch",
        [
            Field("qpos", (nq,), f64, PHYSICS),
            Field("qvel", (nv,), f64, PHYSICS),
            Field("time", (1,), f64, PHYSICS),
            Field("warmstart", (nv,), f64, PHYSICS),
            Field("controller/position", (3,), f64, PHYSICS),
            Field("controller/quaternion", (4,), f64, PHYSICS),
            Field("mocap/position", (3,), f64, PHYSICS),
            Field("mocap/quaternion", (4,), f64, PHYSICS),
            Field("task/initial_gripper_xpos", (3,), f64, TASK),
            Field("goal", (3,), f64, TASK),
            *(start if has_object else ()),
            Field(CAMERA_FIELD, (2,), f64, TASK),
            Field("lifecycle/elapsed_steps", (1,), i64, HOST),
            Field("rng/state_words", (4,), i64, HOST),
            Field("rng/increment_words", (4,), i64, HOST),
            Field("rng/has_uint32", (1,), i64, HOST),
            Field("rng/uinteger", (1,), i64, HOST),
        ],
    )


def nest(groups: dict, batch: int, device) -> TensorDict:
    """A State from ``{group key: (batch, size) tensor}``."""
    tree: dict = {}
    for key, value in groups.items():
        *path, leaf = key.split("/")
        node = tree
        for part in path:
            node = node.setdefault(part, {})
        node[leaf] = value
    return build_tensordict(tree, [batch], device)


#: Source leaves that apply visual variations, and so detach the table, floor and object materials.
VISUAL_LEAVES = frozenset(
    {
        "table.color",
        "object.color",
        "background.color",
        "light.intensity",
        "camera.angle_delta",
        "rendering.transparent_arm",
    }
)
#: Style leaf -> (source leaf that colors it, materials of its geoms).
_VISUAL_GROUPS = {
    "table.color": ("table.color", {"table_mat"}),
    "floor.color": ("background.color", {"floor_mat"}),
    "object.color": ("object.color", {"block_mat", "puck_mat"}),
}


def _words(integer):
    return [(int(integer) >> (32 * i)) & 0xFFFFFFFF for i in range(4)]


def _integer(words):
    return sum(int(word) << (32 * i) for i, word in enumerate(words))


def episode_draws(values):
    """The object angle and the camera offset of one environment's reset options; zero for a leaf they don't name."""
    angle = float(np.asarray(values["block.angle"]).reshape(-1)[0]) if "block.angle" in values else 0.0
    camera = values.get("camera.angle_delta")
    return angle, np.zeros(2) if camera is None else np.asarray(camera, np.float64).reshape(2)


def task_outputs(observations, rewards, terminated, truncated, success):
    """The step outputs of gymnasium-robotics' step results, one environment per row."""
    return {
        "reward": rewards,
        "terminated": terminated,
        "truncated": truncated,
        "success": success,
        **{key: np.stack([o[key] for o in observations]) for key in ("observation", "achieved_goal", "desired_goal")},
    }


def host_actions(actions, num_envs):
    """Return ``actions`` as a host array, rejecting any shape other than ``(num_envs, 4)``."""
    if torch.is_tensor(actions):
        actions = actions.detach().cpu().numpy()
    actions = np.asarray(actions)
    if actions.shape != (num_envs, 4):
        raise ValueError("Fetch action must have shape (num_envs,4)")
    return actions


def host_active(active, num_envs):
    """Return ``active`` as a host bool mask or None, rejecting any shape other than ``(num_envs,)``."""
    if torch.is_tensor(active):
        active = active.detach().cpu().numpy()
    active = None if active is None else np.asarray(active, dtype=bool)
    if active is not None and active.shape != (num_envs,):
        raise ValueError("Fetch active mask must have shape (num_envs,)")
    return active


def episode_limits(limits, num_envs):
    """Return ``limits`` as an array, rejecting anything but one positive integer per environment."""
    limits = np.asarray(limits)
    if limits.shape != (num_envs,) or limits.dtype.kind not in "iu" or np.any(limits < 1):
        raise ValueError("Expected positive integer episode limits, one per environment")
    return limits


class FetchAdapter(SimulatorAdapter):
    """CPU Fetch simulators with a time limit (50 steps by default) and optional environment threads.

    ``device`` selects returned tensor placement. State preserves controller caches
    and warmstart in addition to poses, goals, lifecycle and RNG.
    """

    execution_mode = "DELEGATED_CPU"
    process_methods = {
        "configure_object_mass": PER_INSTANCE,
        "reset_visual_colors": PER_INSTANCE,
        "_set_episode_limits": PER_INSTANCE,
        "object_mass": BROADCAST,
    }
    process_attributes = ("schema", "has_object")
    action_dim = 4

    def __init__(self, num_envs, device="cpu", seed=0, task="PickAndPlace", reward_type="sparse"):
        import gymnasium as gym
        import mujoco

        from .observations import TASK_CLASSES

        cls = TASK_CLASSES[task]

        self.num_envs, self.device = int(num_envs), torch.device(device)
        self._mujoco = mujoco
        self.envs = [gym.wrappers.TimeLimit(cls(reward_type=reward_type), 50) for _ in range(self.num_envs)]
        model = self.envs[0].unwrapped.model
        self.has_object = bool(self.envs[0].unwrapped.has_object)
        self.schema = fetch_schema(model.nq, model.nv, self.has_object)
        self._object_start = np.zeros((self.num_envs, 3))
        self._object_angle = np.zeros((self.num_envs, 1))
        self._camera = np.zeros((self.num_envs, 2))
        self._gripper = [
            mujoco.mj_name2id(e.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, "robot0:gripper_link") for e in self.envs
        ]
        self._object = [mujoco.mj_name2id(e.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, "object0") for e in self.envs]
        self._mass = np.array(
            [e.unwrapped.model.body_mass[i] if i >= 0 else 0.0 for e, i in zip(self.envs, self._object)]
        )
        self._anchor = [e.unwrapped.initial_gripper_xpos.copy() for e in self.envs]
        self._closed = False
        self._executor = None
        self._workers = 1
        self.reset(seed=seed)
        # Bound threads by scheduler affinity and keep small batches serial.
        available = cpu_limit()
        where = dict(path="fetch-sim", size=0, batch=self.num_envs)
        if self.num_envs >= tuning.get("worker_min_envs", **where) and available > 1:
            self._set_workers(min(tuning.get("fetch_threads", **where), available, self.num_envs))

    def _set_workers(self, workers):
        """Assign disjoint simulator environments to each thread; wait for existing work first."""
        self._check_open()
        if type(workers) is not int or not 1 <= workers <= self.num_envs:
            raise ValueError("workers must be an integer between 1 and num_envs")
        if self._executor is not None:
            self._executor.shutdown(wait=True)
        self._workers = workers
        self._executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def _advance_shard(self, instances, actions):
        return [(instance, self.envs[instance].step(actions[instance])) for instance in instances]

    def _check_open(self):
        if self._closed:
            raise RuntimeError("FetchAdapter is closed")

    def configure_object_mass(self, values):
        self._check_open()
        self._mass = np.asarray(values, np.float64).reshape(self.num_envs).copy()
        # Apply mass only after the next source reset.

    @property
    def object_mass(self) -> np.ndarray:
        """Return an owned copy of the configured mass for each environment."""
        self._check_open()
        return self._mass.copy()

    def reference_model(self):
        self._check_open()
        return self.envs[0].unwrapped.model

    def _set_episode_limits(self, limits):
        self._check_open()
        limits = episode_limits(limits, self.num_envs)
        for env, limit in zip(self.envs, limits):
            env._max_episode_steps = int(limit)

    def reset_visual_colors(self, values):
        """Restore the registered materials.

        Then detach the table, floor and object materials when any source visual leaf is selected.
        """
        self._check_open()
        if not hasattr(self, "_visual_geoms"):
            self._visual_geoms = []
            self._visual_registered = []
            for env in self.envs:
                model = env.unwrapped.model
                groups = {}
                for name, (_, materials) in _VISUAL_GROUPS.items():
                    groups[name] = [
                        g
                        for g in range(model.ngeom)
                        if model.geom_matid[g] >= 0 and model.material(int(model.geom_matid[g])).name in materials
                    ]
                geoms = [g for group in groups.values() for g in group]
                self._visual_geoms.append(groups)
                self._visual_registered.append((geoms, model.geom_matid[geoms].copy(), model.geom_rgba[geoms].copy()))
        result = []
        for env, groups, registered, selected in zip(self.envs, self._visual_geoms, self._visual_registered, values):
            colors = {}
            model = env.unwrapped.model
            geoms, matid, rgba = registered
            model.geom_matid[geoms] = matid
            model.geom_rgba[geoms] = rgba
            if VISUAL_LEAVES & selected.keys():
                for name, geoms in groups.items():
                    if geoms:
                        model.geom_matid[geoms] = -1
                        source = _VISUAL_GROUPS[name][0]
                        if source in selected:
                            model.geom_rgba[geoms, :3] = selected[source]
                        colors[name] = model.geom_rgba[geoms[0], :3].copy()
            result.append(colors)
        return result

    def reset(self, seed: int | None = None, variations=None) -> TensorDict:
        self._check_open()
        for instance, e in enumerate(self.envs):
            values = {} if variations is None else variations[instance]
            u = e.unwrapped
            # An episode that does not name the start returns to the registered anchor.
            u.initial_gripper_xpos[:] = self._anchor[instance]
            if "agent.start_position" in values:
                u.initial_gripper_xpos[:2] = values["agent.start_position"]
            e.reset(seed=row_seed(seed, instance))
            changed = False
            if "block.start_position" in values:
                u.data.qpos[15:17] = values["block.start_position"]
                changed = True
            angle, self._camera[instance] = episode_draws(values)
            if "block.angle" in values:
                u.data.qpos[18:22] = [np.cos(angle / 2), 0, 0, np.sin(angle / 2)]
                changed = True
            if self.has_object:
                self._object_start[instance] = u.data.qpos[15:18]
                self._object_angle[instance] = angle
            if "goal.start_position" in values:
                u.goal = np.asarray(values["goal.start_position"], np.float64).copy()
                changed = True
            if "block.mass" in values:
                self._mass[instance] = float(np.asarray(values["block.mass"]).reshape(-1)[0])
            # Reset must run with the previous mass before installing the new value.
            if self.has_object:
                e.unwrapped.model.body_mass[self._object[instance]] = self._mass[instance]
            if changed:
                self._mujoco.mj_forward(u.model, u.data)
        self._last_outputs = [
            (
                e.unwrapped._get_obs(),
                np.float32(0) if e.unwrapped.reward_type == "sparse" else np.float64(0),
                False,
                False,
                {"is_success": np.float32(0)},
            )
            for e in self.envs
        ]
        return self.get_state()

    def get_state(self) -> TensorDict:
        self._check_open()
        # Owned column arrays: one tensor conversion/transfer per group, not per environment.
        slices = self.schema.slices
        columns = {
            name: np.empty((self.num_envs, *where.shape), np.float64 if where.dtype == torch.float64 else np.int64)
            for name, where in slices.items()
        }
        for instance, (e, i) in enumerate(zip(self.envs, self._gripper)):
            u = e.unwrapped
            r = u.np_random.bit_generator.state
            if r["bit_generator"] != "PCG64":
                raise ValueError("Fetch requires PCG64 RNG")
            values = {
                "qpos": u.data.qpos.copy(),
                "qvel": u.data.qvel.copy(),
                "time": [u.data.time],
                "task/initial_gripper_xpos": u.initial_gripper_xpos.copy(),
                "warmstart": u.data.qacc_warmstart.copy(),
                "controller/position": u.data.xpos[i].copy(),
                "controller/quaternion": u.data.xquat[i].copy(),
                "mocap/position": u.data.mocap_pos[0].copy(),
                "mocap/quaternion": u.data.mocap_quat[0].copy(),
                "goal": u.goal.copy(),
                "task/initial_object_position": self._object_start[instance],
                "task/initial_object_angle": self._object_angle[instance],
                "task/camera_angle_delta": self._camera[instance],
                "lifecycle/elapsed_steps": [e._elapsed_steps],
                "rng/state_words": _words(r["state"]["state"]),
                "rng/increment_words": _words(r["state"]["inc"]),
                "rng/has_uint32": [r["has_uint32"]],
                "rng/uinteger": [r["uinteger"]],
            }
            for name in slices:
                columns[name][instance] = values[name]
        groups = {key: torch.from_numpy(value).to(self.device) for key, value in self.schema.pack(columns).items()}
        return nest(groups, self.num_envs, self.device)

    def _validate_state(self, state):
        self._check_open()
        if not isinstance(state, TensorDict) or state.batch_size != torch.Size([self.num_envs]):
            raise TypeError("Fetch requires full TensorDict State with batch [num_envs]")
        self.schema.validate(state, finite=True)
        v = self.schema.views(state)
        for key in ("rng/state_words", "rng/increment_words", "rng/uinteger"):
            if ((v[key] < 0) | (v[key] > 0xFFFFFFFF)).any():
                raise ValueError(f"Invalid PCG64 field {key}")
        if ((v["rng/has_uint32"] < 0) | (v["rng/has_uint32"] > 1)).any():
            raise ValueError("Invalid PCG64 has_uint32")
        if (v["lifecycle/elapsed_steps"] < 0).any():
            raise ValueError("Negative elapsed_steps")

    def validate(self, state: TensorDict) -> None:
        self._validate_state(state)

    def set_state(self, state: TensorDict) -> None:
        self._validate_state(state)
        v = self.schema.views(state.cpu(), numpy=True)
        for instance, (e, i) in enumerate(zip(self.envs, self._gripper)):
            u = e.unwrapped
            u.data.qpos[:] = v["qpos"][instance]
            u.data.qvel[:] = v["qvel"][instance]
            u.goal = v["goal"][instance].copy()
            u.data.time = float(v["time"][instance, 0])
            u.initial_gripper_xpos[:] = v["task/initial_gripper_xpos"][instance]
            if self.has_object:
                self._object_start[instance] = v["task/initial_object_position"][instance]
                self._object_angle[instance] = v["task/initial_object_angle"][instance]
            self._camera[instance] = v["task/camera_angle_delta"][instance]
            # Each step sets the mocap target again before it steps; the frames draw the restored target.
            u.data.mocap_pos[0] = v["mocap/position"][instance]
            u.data.mocap_quat[0] = v["mocap/quaternion"][instance]
            # Applied-force arrays remain zero under this registration's API.
            u.data.qfrc_applied[:] = 0
            u.data.xfrc_applied[:] = 0
            self._mujoco.mj_forward(u.model, u.data)
            u.data.qacc_warmstart[:] = v["warmstart"][instance]
            u.data.xpos[i] = v["controller/position"][instance]
            u.data.xquat[i] = v["controller/quaternion"][instance]
            e._elapsed_steps = int(v["lifecycle/elapsed_steps"][instance, 0])
            u.np_random.bit_generator.state = {
                "bit_generator": "PCG64",
                "state": {
                    "state": _integer(v["rng/state_words"][instance].tolist()),
                    "inc": _integer(v["rng/increment_words"][instance].tolist()),
                },
                "has_uint32": int(v["rng/has_uint32"][instance, 0]),
                "uinteger": int(v["rng/uinteger"][instance, 0]),
            }

    def check_step(self, actions, active):
        return host_actions(actions, self.num_envs), host_active(active, self.num_envs)

    def step(self, actions: torch.Tensor | np.ndarray, *, active=None, capture_state=True) -> TensorDict:
        out = self.advance(actions, active=active)
        if capture_state:
            out["state"] = self.get_state()
        return out

    def advance(self, actions: torch.Tensor | np.ndarray, *, active=None) -> TensorDict:
        """Advance active environments without capturing state; retain inactive environment outputs."""
        self._check_open()
        active = host_active(active, self.num_envs)
        actions = host_actions(actions, self.num_envs)
        # Preserve public dtype: upstream multiplication before concatenation is observable.
        instances = np.arange(self.num_envs) if active is None else np.flatnonzero(active)
        if self._executor is None:
            updates = self._advance_shard(instances, actions)
        else:
            futures = [
                self._executor.submit(self._advance_shard, shard, actions)
                for shard in np.array_split(instances, self._workers)
                if len(shard)
            ]
            updates = []
            # Drain all workers even on failure, so no simulator keeps mutating after return.
            errors = []
            for future in futures:
                try:
                    updates.extend(future.result())
                except Exception as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        outputs = list(self._last_outputs) if active is not None else [None] * self.num_envs
        for instance, output in updates:
            outputs[instance] = output
        self._last_outputs = outputs
        columns = task_outputs(
            [x[0] for x in outputs],
            np.array([x[1] for x in outputs]),
            np.array([x[2] for x in outputs]),
            np.array([x[3] for x in outputs]),
            np.array([x[4]["is_success"] for x in outputs]),
        )
        return TensorDict(
            {key: torch.as_tensor(value, device=self.device) for key, value in columns.items()},
            [self.num_envs],
            device=self.device,
        )

    def close(self) -> None:
        if not self._closed:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None
            for e in self.envs:
                e.close()
            self._closed = True

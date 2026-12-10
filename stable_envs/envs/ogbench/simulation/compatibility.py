from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from importlib.metadata import version

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium.utils import seeding
from ogbench.manipspace import lie, mjcf_utils
from ogbench.manipspace.envs.cube_env import CubeEnv
from ogbench.manipspace.envs.manipspace_env import ManipSpaceEnv
from ogbench.manipspace.envs.scene_env import SceneEnv

from ....spaces import Box, Dict
from .tasks import task_ids

MODEL_VALUES = (
    "cube.size",
    "agent.color",
    "agent.opacity",
    "floor.color",
    "camera.angle_delta",
    "light.intensity",
    "target.opacity",
)

#: The cube start and target poses that OGBench's data-collection reset draws from ``np_random``.
CUBE_POSE = ("cube.start_position", "cube.start_yaw", "cube.goal_position", "cube.goal_yaw")
CUBE_GOAL = ("cube.goal_position", "cube.goal_yaw")
ARM_START = "agent.ee_start_position"

#: OGBench's data-collection target tasks; the State keeps the index of ``_target_task``.
TARGET_TASKS = ("cube", "button", "drawer", "window")

# set_variation applies these to the running episode. The rest are reset-only, and
# agent.color waits for the source's own compile rule.
IMMEDIATE = ("cube.size", "floor.color", "camera.angle_delta", "light.intensity", "cube.color", "lock_color")
COMPILED = ("cube.size", "floor.color", "camera.angle_delta", "light.intensity")
# Every MjModel array a compile derives from COMPILED; tex_data only for the grid texture.
COMPILED_FIELDS = (
    "body_inertia",
    "body_invweight0",
    "body_mass",
    "body_subtreemass",
    "bvh_aabb",
    "cam_mat0",
    "cam_poscom0",
    "cam_quat",
    "dof_M0",
    "dof_invweight0",
    "dof_length",
    "geom_aabb",
    "geom_rbound",
    "geom_size",
    "light_diffuse",
    "light_poscom0",
    "tex_data",
)
# OGBench pixel tasks hide the goal cube (visualize_info=False).
TARGET_ALPHA = 0.0
# The goal cube alpha of OGBench's visualize_info=True, the stable-worldmodel OGBCube-v0 default; target.opacity 1 draws it.
VISIBLE_TARGET_ALPHA = 0.2
# Material alphas OGBench's pixel tasks apply (ob_type="pixels", pixel_transparent_arm=True). The
# agent.opacity leaf moves each alpha linearly from this value (0) to 1, the opaque arm of OGBench's
# state tasks and of stable-worldmodel's OGBCube-v0 (1).
PIXEL_ALPHAS = {
    "ur5e/robotiq/metal": 0.1,
    "ur5e/robotiq/silicone": 0.1,
    "ur5e/robotiq/gray": 0.1,
    "ur5e/robotiq/black": 0.1,
    "ur5e/robotiq/pad_gray": 0.5,
    "ur5e/black": 0.1,
    "ur5e/jointgray": 0.1,
    "ur5e/linkgray": 0.1,
    "ur5e/lightblue": 0.1,
}
# MjModel arrays written per environment after compilation; environments sharing a model swap them in.
INSTANCE_FIELDS = ("geom_rgba", "mat_rgba", "site_pos", "dof_damping", "actuator_gainprm", "actuator_biasprm")

#: The constructor arguments of OGBench's ``ManipSpaceEnv``, ``CubeEnv`` and ``SceneEnv`` that Cube/Scene take, with
#: OGBench's defaults.
SOURCE_DEFAULTS = {
    "mode": "task",
    "terminate_at_goal": True,
    "success_timing": "post",
    "permute_blocks": True,
    "use_oracle_rep": False,
    "physics_timestep": 0.002,
    "control_timestep": 0.05,
}
#: Reset options that take one value for the batch or one value per environment.
ROW_OPTIONS = ("task_id", "task_info", "qpos", "qvel", "button_states")
SOURCE_STATE = ("qpos", "qvel", "button_states")


def source_config(config=None):
    """``SOURCE_DEFAULTS`` with the entries of ``config``, checked as OGBench checks them."""
    config = dict(config or {})
    unknown = set(config) - set(SOURCE_DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown Cube/Scene source options {sorted(unknown)}")
    result = {**SOURCE_DEFAULTS, **config}
    if result["mode"] not in ("task", "data_collection"):
        raise ValueError(f"mode must be 'task' or 'data_collection', got {result['mode']!r}")
    if result["success_timing"] not in ("pre", "post"):
        raise ValueError(f"success_timing must be 'pre' or 'post', got {result['success_timing']!r}")
    for key in ("terminate_at_goal", "permute_blocks", "use_oracle_rep"):
        if not isinstance(result[key], (bool, np.bool_)):
            raise ValueError(f"{key} must be a bool, got {result[key]!r}")
        result[key] = bool(result[key])
    for key in ("physics_timestep", "control_timestep"):
        value = result[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{key} must be a positive number, got {value!r}")
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive number, got {value!r}")
        result[key] = float(value)
    steps = result["control_timestep"] / result["physics_timestep"]
    if abs(steps - round(steps)) > 1e-6 or round(steps) < 1:
        raise ValueError(
            f"control_timestep {result['control_timestep']} must be a positive integer multiple of "
            f"physics_timestep {result['physics_timestep']}"
        )
    return result


def changed_config(config):
    """The entries of a ``source_config`` result that differ from OGBench's defaults, in key order."""
    return {key: value for key, value in sorted(config.items()) if value != SOURCE_DEFAULTS[key]}


def arm_alpha(pixel_alpha, opacity):
    """The arm material alpha for ``agent.opacity``: the pixel-task alpha at 0, opaque at 1."""
    return pixel_alpha + opacity * (1.0 - pixel_alpha)


def target_alpha(env):
    """The goal cube alpha for ``env``'s ``target.opacity``: hidden at 0, OGBench's visualize_info=True at 1."""
    return TARGET_ALPHA + float(env.variation_space["target"]["opacity"].value[0]) * VISIBLE_TARGET_ALPHA


def legacy_seed(seed):
    """The ``np.random.seed`` argument for ``seed``; a seed wider than 32 bits passes as its 32-bit words."""
    if seed < 2**32:
        return seed
    return [(seed >> shift) & 0xFFFFFFFF for shift in range(0, seed.bit_length(), 32)]


def nodes(tree, prefix="variation"):
    yield prefix, tree
    if isinstance(tree, gym.spaces.Dict):
        for name, child in tree.spaces.items():
            yield from nodes(child, prefix + "/" + name)


def variation_tree(env):
    def box(low, high, shape, initial):
        return Box(low, high, shape=shape, dtype=np.float64, init_value=initial)

    cube = {
        "color": box(0.0, 1.0, (1, 3), env._cube_colors[:1, :3]),
        # OGBench compiles exactly 0.02, not float32(0.02).
        "size": box(0.01, 0.03, (1,), np.full(1, 0.02)),
        "start_position": box(
            env._object_sampling_bounds[0:1],
            env._object_sampling_bounds[1:2],
            (1, 2),
            [[0.3, 0.0]] if env.family == "Cube" else [np.mean(env._object_sampling_bounds, axis=0)],
        ),
        "start_yaw": box(0.0, 2 * np.pi, (1,), [0.0]),
        "goal_position": box(
            env._target_sampling_bounds[0:1],
            env._target_sampling_bounds[1:2],
            (1, 2),
            [[0.3, 0.0]] if env.family == "Cube" else [np.mean(env._object_sampling_bounds, axis=0)],
        ),
        "goal_yaw": box(0.0, 2 * np.pi, (1,), [0.0]),
    }
    angle = 10.0 if env.family == "Cube" else 5.0
    result = {
        "cube": Dict(cube),
        "agent": Dict(
            {
                "color": box(0.0, 1.0, (3,), env._colors["purple"][:3]),
                "ee_start_position": box(
                    env._arm_sampling_bounds[0],
                    env._arm_sampling_bounds[1],
                    (3,),
                    np.mean(env._arm_sampling_bounds, axis=0),
                ),
                "opacity": box(0.0, 1.0, (1,), [0.0]),
            }
        ),
        "floor": Dict({"color": box(0.0, 1.0, (2, 3), [[0.08, 0.11, 0.16], [0.15, 0.18, 0.25]])}),
        "camera": Dict({"angle_delta": box(-angle, angle, (1, 2), [[0.0, 0.0]])}),
        # MuJoCo's default directional diffuse, which OGBench leaves unset.
        "light": Dict({"intensity": box(0.0, 1.0, (1,), [0.7])}),
    }
    if env.family == "Scene":
        result["lock_color"] = box(0.0, 1.0, (2, 3), [env._colors["red"][:3]] * 2)
    result["target"] = Dict({"opacity": box(0.0, 1.0, (1,), [0.0])})
    return Dict(result)


class _SharedModel:
    __slots__ = ("model", "key", "pristine", "active", "users")

    def __init__(self, model, key):
        self.model, self.key, self.active, self.users = model, key, None, 0
        self.pristine = {name: getattr(model, name).copy() for name in INSTANCE_FIELDS}

    def activate(self, instance):
        if self.active is not None:
            for name, value in self.active._instance_fields.items():
                np.copyto(value, getattr(self.model, name))
        for name, value in instance._instance_fields.items():
            getattr(self.model, name)[...] = value
        self.active = instance


class _SharedTree:
    def __init__(self, root, attributes):
        self.root, self.attributes, self.active = root, attributes, None
        self.slots = [(root.find("texture", "grid"), "rgb1"), (root.find("texture", "grid"), "rgb2")]
        self.slots += [(root.find("material", name), "rgba") for name in PIXEL_ALPHAS]
        for body in ("object_0", "object_target_0"):
            self.slots += [(geom, "size") for geom in root.find("body", body).find_all("geom")]
        self.slots += [(root.find("camera", "front_pixels"), "xyaxes"), (root.find("light", "global"), "diffuse")]
        self.pristine = self.read()

    def read(self):
        return [None if (v := getattr(element, attr)) is None else np.array(v) for element, attr in self.slots]

    def activate(self, instance):
        if self.active is not instance:
            if self.active is not None:
                self.active._tree_values = self.read()
            for (element, attr), value in zip(self.slots, instance._tree_values):
                setattr(element, attr, None if value is None else value.copy())
            self.active = instance
        return self.root


class InstancePool:
    """Compiled models, MJCF tree and IK solver shared by the environments of one adapter.

    Environments whose MJCF compiles to the same XML share one MjModel; a variation write
    to compiled arrays moves the environment to a copy keyed by the written values. Each
    environment keeps its own INSTANCE_FIELDS and MJCF variation attributes, swapped in when
    it next touches the shared object. Environments of one pool must not run concurrently.
    """

    def __init__(self):
        self.ik = None
        self.tree = None
        self.models = {}

    def join(self, instance, key, compile_model):
        shared = getattr(instance, "_shared", None)
        if shared is not None and shared.key == key:
            # The environment keeps its model; a lone environment would otherwise recompile it at every reset.
            if shared.active is instance:
                shared.active = None
            instance._instance_fields = {name: value.copy() for name, value in shared.pristine.items()}
            return
        self.leave(instance)
        shared = self.models.get(key)
        if shared is None:
            shared = self.models[key] = _SharedModel(compile_model(), key)
        shared.users += 1
        instance._shared = shared
        instance._instance_fields = {name: value.copy() for name, value in shared.pristine.items()}

    def derive(self, instance, values):
        """Move ``instance`` to its model with compiled arrays for ``values``; True if that model is new."""
        current = instance._shared
        key = (current.key if isinstance(current.key, str) else current.key[0], values)
        if key == current.key:
            return False
        shared = self.models.get(key)
        fresh = shared is None
        if fresh:
            shared = self.models[key] = _SharedModel(copy.copy(current.model), key)
        instance_fields = instance._instance_fields
        if current.active is instance:
            for name, value in instance_fields.items():
                np.copyto(value, getattr(current.model, name))
        self.leave(instance)
        shared.users += 1
        instance._shared, instance._instance_fields = shared, instance_fields
        return fresh

    def leave(self, instance):
        shared, instance._shared = instance._shared, None
        if shared is not None:
            if shared.active is instance:
                shared.active = None
            shared.users -= 1
            if not shared.users:
                del self.models[shared.key]

    def release(self, instance):
        self.leave(instance)
        if self.tree is not None and self.tree.active is instance:
            self.tree.active = None


class Compatibility:
    """Registered reset, variation and output rules over OGBench 1.2.1.

    Physics, task construction, controller, IK and reset remain upstream. OGBench
    draws the task from NumPy's global RNG; each environment keeps its own copy, seeded as
    ``np.random.seed(seed)`` at each seeded reset. The arm starts at
    ``agent.ee_start_position`` instead of OGBench's sampled position only when the
    reset options name that leaf or its anchor is not the registered default.

    ``config`` holds OGBench's constructor arguments (see ``SOURCE_DEFAULTS``). OGBench builds the object in task
    mode, so that its tasks exist; ``mode="data_collection"`` makes each reset one of OGBench's data-collection mode.

    In data-collection mode, each ``CUBE_POSE`` leaf that the reset options name, or whose anchor is not the
    registered default, replaces OGBench's draw of that value; the other values come from ``np_random``, as in
    OGBench. In task mode the task sets the cube start and goal: the reset options cannot name these leaves, and
    the reset does not read the anchors that ``set_variation`` sets.
    Cube's reset without the ``variation`` option draws the leaves that are not set, and these draws place nothing.
    """

    _pool = None
    _shared = None
    _placed = frozenset()

    def __init__(self, *, seed=0, reward_task_id=None, pool=None, config=None):
        if version("ogbench") != "1.2.1":
            raise RuntimeError(
                f"Cube/Scene CPU semantics require unmodified ogbench==1.2.1, found {version('ogbench')}: "
                "pip install 'stable-envs[ogbench-manipulation]'"
            )
        if reward_task_id is not None and (type(reward_task_id) is not int or reward_task_id not in range(6)):
            raise ValueError("reward_task_id must be None or an integer in 0..5")
        config = source_config(config)
        if config["mode"] == "data_collection" and reward_task_id is not None:
            raise ValueError("reward_task_id selects a task; mode='data_collection' has no task")
        self._config = config
        self._reset_mode = config["mode"]
        self._action_box = None
        self._pool = pool
        self._arm_pinned = False
        self._seed_owned(seed)
        super().__init__(
            env_type="single" if self.family == "Cube" else "scene",
            ob_type="states",
            height=224,
            width=224,
            visualize_info=False,
            reward_task_id=reward_task_id,
            permute_blocks=config["permute_blocks"],
            terminate_at_goal=config["terminate_at_goal"],
            success_timing=config["success_timing"],
            use_oracle_rep=config["use_oracle_rep"],
            physics_timestep=config["physics_timestep"],
            control_timestep=config["control_timestep"],
        )
        gym.Env.reset(self, seed=self._construction_seed)
        self.variation_space = variation_tree(self)
        self.variation_space.seed(0)
        self._pose_defaults = {k: self.variation_space._walk(k).init_value.copy() for k in CUBE_POSE}
        self.action_space  # Own the genuine Box before any checker/property-triggered reset.
        self.supported_variations = set(self.variation_space.names())
        self._camera_basis = None
        self._size_float32 = False
        if pool is not None:
            if pool.ik is None:
                pool.ik = self._ik
            self._ik = pool.ik

    @property
    def _model(self):
        shared = self._shared
        if shared is None:
            return self.__dict__.get("_own_model")
        if shared.active is not self:
            shared.activate(self)
        return shared.model

    @_model.setter
    def _model(self, value):
        self.__dict__["_own_model"] = value

    @property
    def _mjcf_model(self):
        if self._pool is None:
            return self.__dict__.get("_own_mjcf_model")
        return None if self.__dict__.get("_tree_values") is None else self._pool.tree.activate(self)

    @_mjcf_model.setter
    def _mjcf_model(self, value):
        if self._pool is None:
            self.__dict__["_own_mjcf_model"] = value
        elif value is None:
            self._tree_values = None
        elif value is not self._pool.tree.root:
            raise ValueError("Pooled environments use their pool's MJCF tree")

    def build_mjcf_model(self):
        pool = self._pool
        if pool is None:
            return super().build_mjcf_model()
        if pool.tree is None:
            before = dict(vars(self))
            root = super().build_mjcf_model()
            pool.tree = _SharedTree(
                root, {k: v for k, v in vars(self).items() if k not in before or before[k] is not v}
            )
        else:
            self.__dict__.update(pool.tree.attributes)
        if pool.tree.active is self:
            pool.tree.active = None
        self._tree_values = pool.tree.pristine
        return pool.tree.activate(self)

    def close(self):
        if self._pool is not None:
            self._pool.release(self)
        super().close()

    def _seed_owned(self, seed):
        root = np.random.SeedSequence(seed)
        action, variation = root.spawn(2)
        self._construction_seed = int(root.entropy)
        self._action_seed = int(action.generate_state(1, dtype=np.uint64)[0])
        self.variation_parent = np.random.default_rng(variation)
        self.task_rng = np.random.RandomState(legacy_seed(self._construction_seed))
        if self._action_box is not None:
            self._action_box.seed(self._action_seed)

    @property
    def action_space(self):
        if self._action_box is None:
            self._action_box = ManipSpaceEnv.action_space.fget(self)
            self._action_box.seed(self._action_seed)
        return self._action_box

    def validate_options(self, options, configuring=False):
        if options is not None and not isinstance(options, dict):
            raise TypeError("Reset options must be a dictionary")
        options = copy.deepcopy(options or {})
        if self._reset_mode == "data_collection" and {"task_id", "task_info"} & options.keys():
            raise ValueError("mode='data_collection' draws its own target; task_id and task_info need mode='task'")
        if "task_id" in options:
            options["task_id"] = int(task_ids(options["task_id"], None, self.num_tasks)[0])
        if "task_info" in options:
            self.validate_task(options["task_info"])
        self._validate_source_state(options)
        selected = options.get("variation", CUBE_POSE if self.family == "Cube" else ())
        if not isinstance(selected, (list, tuple)) or any(k not in self.supported_variations for k in selected):
            raise ValueError("Unsupported registered Variation sample")
        values = options.get("variation_values", {})
        if not isinstance(values, dict) or set(values) - self.supported_variations:
            raise ValueError("Unsupported registered Variation value")
        for key, value in values.items():
            node = self.variation_space._walk(key)
            value = np.asarray(value, dtype=np.float64)
            if value.shape != node.shape or not np.isfinite(value).all() or not node.contains(value):
                raise ValueError(f"Invalid Variation {key}")
        if not configuring:
            self._check_cube_pose(options.get("variation", ()), values)
        return options

    def _check_cube_pose(self, selected, values):
        """Refuse a cube pose leaf in task-mode reset options, where the task sets the cube start and goal.

        ``set_variation`` takes these leaves in both modes; a task-mode reset does not read them.
        """
        if self._reset_mode == "data_collection":
            return
        named = [key for key in CUBE_POSE if key in selected]
        named += [
            key
            for key in CUBE_POSE
            if key in values and not np.array_equal(np.asarray(values[key], np.float64), self._pose_defaults[key])
        ]
        if named:
            raise ValueError(
                f"{sorted(set(named))} place the cube only with mode='data_collection', where OGBench draws the cube "
                "start and target. In task mode the task sets them: use the reset options task_info or qpos"
            )

    def _validate_source_state(self, options):
        """Check the ``qpos``, ``qvel`` and Scene ``button_states`` options, the arguments of OGBench's ``set_state``."""
        given = [key for key in SOURCE_STATE if key in options]
        if not given:
            return
        need = ("qpos", "qvel", "button_states") if self.family == "Scene" else ("qpos", "qvel")
        if "button_states" in given and self.family != "Scene":
            raise ValueError("Cube has no buttons; the button_states reset option is Scene's")
        if set(given) != set(need):
            raise ValueError(f"Starting from a source state needs the reset options {list(need)}, got {given}")
        sizes = {"qpos": self.model.nq, "qvel": self.model.nv, "button_states": getattr(self, "_num_buttons", 0)}
        for key in need:
            value = np.asarray(options[key])
            if value.shape != (sizes[key],) or value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError(
                    f"The {key} reset option must be {sizes[key]} finite numbers, got shape {value.shape}"
                )
            options[key] = value.astype(np.int64 if key == "button_states" else np.float64)
        if self.family == "Scene" and not np.isin(options["button_states"], (0, 1)).all():
            raise ValueError("The button_states reset option holds 0 or 1 per button")
        cube = int(self.model.joint("object_joint_0").qposadr[0])
        if not np.isclose(np.linalg.norm(options["qpos"][cube + 3 : cube + 7]), 1.0, atol=1e-6, rtol=0):
            raise ValueError("The qpos reset option must hold a unit cube quaternion")

    def instance_options(self, options, batch):
        """Validated options per environment.

        A ``variation_values`` entry and the ``ROW_OPTIONS`` may hold one value per environment: ``task_id`` as
        ``batch`` integers, ``task_info`` as ``batch`` dictionaries or one dictionary whose arrays have a leading
        ``batch`` axis, and ``qpos``, ``qvel`` and ``button_states`` as ``(batch, size)`` arrays.
        """
        if options is not None and not isinstance(options, dict):
            raise TypeError("Reset options must be a dictionary")
        options = options or {}
        values = options.get("variation_values")
        tasks = task_ids(options["task_id"], batch, self.num_tasks) if "task_id" in options else None
        rows = [key for key in ROW_OPTIONS if key in options and key != "task_id"]
        if not isinstance(values, dict) and tasks is None and not rows:
            return [self.validate_options(options)] * batch
        instances = []
        for instance in range(batch):
            row = dict(options)
            if isinstance(values, dict):
                row["variation_values"] = {
                    key: self._instance_value(key, value, instance, batch) for key, value in values.items()
                }
            if tasks is not None:
                row["task_id"] = int(tasks[instance])
            for key in rows:
                row[key] = self._row_option(key, options[key], instance, batch)
            instances.append(self.validate_options(row))
        return instances

    def _row_option(self, key, value, instance, batch):
        """Environment ``instance``'s entry of the reset option ``key``, which holds one value or one per environment."""
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        if key == "task_info":
            if isinstance(value, (list, tuple)):
                if len(value) != batch:
                    raise ValueError(f"task_info needs one dictionary or one per environment ({batch})")
                return value[instance]
            return self._task_row(value, self.task_infos[0], instance, batch)
        sizes = {"qpos": self.model.nq, "qvel": self.model.nv, "button_states": getattr(self, "_num_buttons", 0)}
        value = np.asarray(value)
        if value.ndim == 2 and value.shape == (batch, sizes[key]):
            return value[instance]
        return value

    def _task_row(self, value, template, instance, batch):
        if isinstance(template, dict):
            if not isinstance(value, dict):
                return value
            return {
                key: self._task_row(item, template.get(key), instance, batch) if key in template else item
                for key, item in value.items()
            }
        if template is None or isinstance(template, str):
            return value
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        shape = np.shape(template)
        if np.shape(value) == (batch, *shape) and np.shape(value) != shape:
            row = np.asarray(value)[instance]
            return row if shape else row.item()
        return value

    def _instance_value(self, key, value, instance, batch):
        if key not in self.supported_variations:
            return value
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        shape = self.variation_space._walk(key).shape
        if np.shape(value) == (batch, *shape) and np.shape(value) != shape:
            return value[instance]
        return value

    def configure_variation(self, values):
        """Install reset defaults; IMMEDIATE leaves also apply to the running episode."""
        changed = set()
        for key, value in values.items():
            node = self.variation_space._walk(key)
            current = node.value.copy()
            node.set_init_value(value)
            if key in IMMEDIATE:
                node.set_value(value)
                if not np.array_equal(node.value, current):
                    changed.add(key)
            else:
                node.set_value(current)
        if changed & set(COMPILED):
            target = dict(self._model_values)
            target.update({k: self.variation_space._walk(k).value for k in changed & set(COMPILED)})
            fields, compiled = compiled_fields(self.family, target)
            if self._pool is None or self._pool.derive(self, values_key(target)):
                for name, value in fields.items():
                    if name == "tex_data":
                        start = int(self.model.tex_adr[self.model.texture("grid").id])
                        self.model.tex_data[start : start + len(value)] = value
                    else:
                        getattr(self.model, name)[:] = value
            self._model_values = copy.deepcopy(compiled)
        if "cube.color" in changed:
            self._cube_colors_from_variation()
        if "lock_color" in changed:
            self._lock_colors()

    def validate_task(self, task):
        expected = self.task_infos[0]

        def check(value, template):
            if isinstance(template, dict):
                if not isinstance(value, dict) or set(value) != set(template):
                    raise ValueError("Invalid custom task keys")
                for key in template:
                    check(value[key], template[key])
            elif isinstance(template, str):
                if not isinstance(value, str):
                    raise ValueError("Invalid task name")
            else:
                if isinstance(template, np.ndarray) and not isinstance(value, np.ndarray):
                    raise ValueError("Custom task array fields require NumPy arrays, as upstream does")
                value = np.asarray(value)
                if (
                    value.shape != np.asarray(template).shape
                    or value.dtype.kind not in "iuf"
                    or not np.isfinite(value).all()
                ):
                    raise ValueError("Invalid task numeric payload")

        check(task, expected)
        if self.family == "Scene":
            for phase in ("init", "goal"):
                p = task[phase]
                if (
                    not np.isin(p["button_states"], [0, 1]).all()
                    or not -0.16 <= p["drawer_pos"] <= 0
                    or not 0 <= p["window_pos"] <= 0.2
                ):
                    raise ValueError("Invalid Scene task range")

    def reset(self, *, seed=None, options=None):
        options = self.validate_options(options)
        if seed is not None:
            self._seed_owned(seed)
            gym.Env.reset(self, seed=seed)
        collecting = self._reset_mode == "data_collection"
        if self._reward_task_id is None and not collecting and not {"task_id", "task_info"} & options.keys():
            options["task_id"] = int(self.task_rng.randint(1, self.num_tasks + 1))
        tree = self.variation_space
        tree.seed(int(self.variation_parent.integers(0, 2**63, dtype=np.int64)))
        tree.reset()
        default = np.mean(self._arm_sampling_bounds, axis=0)
        named = set(options.get("variation", ())) | set(options.get("variation_values", {}))
        self._arm_pinned = ARM_START in named or not np.array_equal(tree._walk(ARM_START).init_value, default)
        anchored = {k for k in CUBE_POSE if not np.array_equal(tree._walk(k).init_value, self._pose_defaults[k])}
        self._placed = frozenset(k for k in CUBE_POSE if collecting and (k in named or k in anchored))
        # Cube's reset without the variation option draws the cube pose leaves that set_variation did not set; such
        # draws do not place the cube.
        unset = tuple(k for k in CUBE_POSE if k not in anchored) if self.family == "Cube" else ()
        selected = set(options.get("variation", unset))
        # stable-worldmodel visits requested leaves in the tree's sorted order, not request order.
        tree.update([name for name in tree.names() if name in selected])
        explicit_size = options.get("variation_values", {}).get("cube.size")
        # NumPy 2 weak Python scalars keep the source float32 size vector in float32;
        # typed float64 samples/overrides promote it.
        self._size_float32 = explicit_size is not None and (
            not isinstance(explicit_size, np.ndarray) or explicit_size.dtype == np.float32
        )
        tree.set_value(options.get("variation_values", {}))
        # A reset starts an episode in the constructor's mode; ``set_task`` moves a task-mode episode to
        # data-collection targets. A data-collection reset keeps the targets that its draw leaves, as OGBench does.
        self._mode = self._reset_mode
        if not collecting:
            self._target_task, self._target_block = "cube", 0
            if self.family == "Scene":
                self._target_button = 0
        if collecting:
            # OGBench's data-collection mode has no task: the State holds task ID -1 and a zero task payload.
            self.cur_task_id = None
            self.cur_task_info = _zero_task(self.task_infos[0])
        result = super().reset(seed=seed, options=options)
        if "qpos" in options:
            self._start_from(options)
            result = self.compute_observation(), self.get_reset_info()
        return result

    def _start_from(self, options):
        """OGBench's ``set_state`` with the reset options, then the end of OGBench's ``initialize_episode`` and reset.

        The task, goal and targets of the reset stay. ``pre_step``, ``mj_forward`` and ``post_step`` recompute the
        cached sites, the previous position and, for Scene, the locks; success is False, as after every reset.
        """
        if self.family == "Scene":
            self.set_state(options["qpos"], options["qvel"], options["button_states"])
        else:
            self.set_state(options["qpos"], options["qvel"])
        self.pre_step()
        mujoco.mj_forward(self._model, self._data)
        self.post_step()
        self._success = False
        mujoco.mj_forward(self._model, self._data)

    def set_task(self, seed=None):
        """Draw a new target as OGBench's data-collection mode does; the episode then scores that target only.

        With ``seed`` None the draw comes from the environment's own ``np_random``, as in OGBench. With a seed it
        comes from a generator that Gymnasium seeds with it, and ``np_random`` does not change.
        """
        self._mode = "data_collection"
        if seed is None:
            self.set_new_target(return_info=False)
            return
        kept = self._np_random, self._np_random_seed
        self._np_random, self._np_random_seed = seeding.np_random(int(seed))
        try:
            self.set_new_target(return_info=False)
        finally:
            self._np_random, self._np_random_seed = kept

    def initialize_arm(self):
        """OGBench's sampled arm start; a pinned start consumes only the source yaw draw."""
        if not self._arm_pinned:
            return super().initialize_arm()
        eff_pos = self.variation_space["agent"]["ee_start_position"].value
        cur_ori = self._effector_down_rotation
        yaw = self.np_random.uniform(-np.pi, np.pi)
        rotz = lie.SO3.from_z_radians(yaw)
        eff_ori = rotz @ cur_ori
        T_wp = lie.SE3.from_rotation_and_translation(eff_ori, eff_pos)
        T_wa = T_wp @ self._T_pa
        qpos_init = self._ik.solve(pos=T_wa.translation(), quat=T_wa.rotation().wxyz, curr_qpos=self._home_qpos)
        self._data.qpos[self._arm_joint_ids] = qpos_init
        mujoco.mj_forward(self._model, self._data)

    def initialize_episode(self):
        if not hasattr(self, "_prev_qpos"):
            self._prev_qpos = self.data.qpos.copy()
            self._prev_qvel = self.data.qvel.copy()
        self._observed_scene = None
        placing = self._mode == "data_collection" and self._placed
        targets = self._other_targets() if placing and self.family == "Scene" else None
        result = super().initialize_episode()
        if placing:
            self._place_cube(targets)
        if self._mode == "data_collection":
            # OGBench's data-collection mode takes no goal observation. The State keeps zeros and the start scene.
            self.goal_scene = self.scene_now()
            goal = self.compute_oracle_observation() if self._use_oracle_rep else self.compute_observation()
            self._cur_goal_ob = np.zeros_like(goal)
            return result
        # In task mode the last observation of initialize_episode is the goal observation, taken where OGBench
        # draws its goal image.
        if self._observed_scene is None:
            raise RuntimeError("OGBench task mode computed no goal observation")
        self.goal_scene = self._observed_scene
        return result

    def _other_targets(self):
        """Scene's button, drawer and window targets, which a draw of another target task can change."""
        sites = [
            self.model.site(name).pos.copy() for name in ("drawer_handle_center_target", "window_handle_center_target")
        ]
        return (
            self._target_button,
            np.array(self._target_button_states).copy(),
            self._target_drawer_pos,
            self._target_window_pos,
            sites,
        )

    def _place_cube(self, targets):
        """Put the cube start and target at the placed ``CUBE_POSE`` leaves, after OGBench's data-collection draws.

        A target leaf that is not placed keeps OGBench's draw when OGBench drew a cube target on the table. When
        Scene's draw gave another target (a button, the drawer, the window, or the cube in the drawer), the target
        becomes the cube, both target values come from the leaves, and the other targets stay as before the draw.
        Then ``pre_step``, ``mj_forward`` and ``post_step`` run again, as at the end of OGBench's reset.
        """
        cube = self.variation_space["cube"]
        joint = self._data.joint("object_joint_0")
        if "cube.start_position" in self._placed:
            joint.qpos[:3] = (*cube["start_position"].value[0], 0.02)
        if "cube.start_yaw" in self._placed:
            joint.qpos[3:] = lie.SO3.from_z_radians(float(cube["start_yaw"].value[0])).wxyz.tolist()
        goal = set(CUBE_GOAL) & self._placed
        if goal:
            mocap = self._cube_target_mocap_ids[0]
            drawn = self._target_task == "cube" and self._data.mocap_pos[mocap][2] == 0.02
            if self.family == "Scene" and self._target_task != "cube":
                button, button_states, drawer, window, sites = targets
                self._target_button, self._target_button_states = button, button_states
                self._target_drawer_pos, self._target_window_pos = drawer, window
                for name, pos in zip(("drawer_handle_center_target", "window_handle_center_target"), sites):
                    self.model.site(name).pos[:] = pos
                self._target_task, self._target_block = "cube", 0
            if "cube.goal_position" in goal or not drawn:
                self._data.mocap_pos[mocap] = (*cube["goal_position"].value[0], 0.02)
            if "cube.goal_yaw" in goal or not drawn:
                self._data.mocap_quat[mocap] = lie.SO3.from_z_radians(float(cube["goal_yaw"].value[0])).wxyz.tolist()
        self.pre_step()
        mujoco.mj_forward(self._model, self._data)
        self.post_step()
        self._success = False

    def compute_observation(self):
        self._observed_scene = self.scene_now()
        return super().compute_observation()

    def scene_now(self):
        """``{name: array}`` of the drawn scene: ``qpos``, ``mocap_pos``, ``mocap_quat`` and Scene's ``button_states``."""
        scene = {name: getattr(self._data, name).ravel().copy() for name in ("qpos", "mocap_pos", "mocap_quat")}
        if self.family == "Scene":
            scene["button_states"] = np.asarray(self._cur_button_states, np.int64).copy()
        return scene

    def _cube_colors_from_variation(self):
        color = self.variation_space["cube"]["color"].value[0]
        for gid in self._cube_geom_ids_list[0]:
            self.model.geom_rgba[gid] = [*color, 1.0]
        for gid in self._cube_target_geom_ids_list[0]:
            self.model.geom_rgba[gid, :3] = color

    def post_step(self):
        super().post_step()
        self._cube_colors_from_variation()

    def transition(self, action):
        """``step`` without the observation and info dictionaries; returns reward, terminated, truncated, success.

        The pre-step snapshot keeps the previous position and velocity and, for Scene, the button positions
        that ``post_step`` reads. The physics, state and returned values are those of ``step``.
        """
        if self._reset_next_step or self._success_timing not in ("pre", "post"):
            _, reward, terminated, truncated, info = self.step(action)
            return reward, terminated, truncated, info["success"]
        if self._success_timing == "pre":
            success, terminated, reward = self._success, self.terminate_episode(), self.compute_reward()
        self.set_control(np.array(action))
        if self.family == "Scene":
            self._prev_button_states = self._cur_button_states.copy()
        self._prev_qpos = self._data.qpos.copy()
        self._prev_qvel = self._data.qvel.copy()
        if self.family == "Scene":
            self._prev_ob_info = {
                f"privileged/button_{i}_pos": self._data.joint(f"buttonbox_joint_{i}").qpos.copy()
                for i in range(self._num_buttons)
            }
        mujoco.mj_step(self._model, self._data, nstep=self._n_steps)
        mujoco.mj_rnePostConstraint(self._model, self._data)
        self.post_step()
        if self._success_timing == "post":
            success, terminated, reward = self._success, self.terminate_episode(), self.compute_reward()
        return reward, terminated, self.truncate_episode(), success

    def get_reset_info(self):
        info = super().get_reset_info()
        info.pop("goal", None)
        info.pop("goal_rendered", None)
        return self._output_info(info)

    def get_step_info(self):
        return self._output_info(super().get_step_info())

    def _output_info(self, info):
        info.update(env_name=self.family, target=self._cur_goal_ob, success=self._success)
        return info

    def modify_mjcf_model(self, model):
        model = super().modify_mjcf_model(model)
        v = self.variation_space
        changes = []

        def assign(element, attr, value, equal_means_dirty=False):
            old = getattr(element, attr)
            same = old is not None and np.allclose(old, value)
            changes.append(same if equal_means_dirty else not same)
            setattr(element, attr, value)

        opacity = float(v["agent"]["opacity"].value[0])
        for name, alpha in PIXEL_ALPHAS.items():
            material = model.find("material", name)
            assign(material, "rgba", [*material.rgba[:3], arm_alpha(alpha, opacity)])
        for i, attr in enumerate(("rgb1", "rgb2")):
            assign(model.find("texture", "grid"), attr, v["floor"]["color"].value[i])
        for name in ("black", "pad_gray"):
            material = model.find("material", "ur5e/robotiq/" + name)
            color = material.rgba.copy()
            color[:3] = v["agent"]["color"].value
            assign(material, "rgba", color, equal_means_dirty=True)
        cube_size = v["cube"]["size"].value[0]
        if self._size_float32:
            cube_size = np.float32(cube_size)
        for name in ("object_0", "object_target_0"):
            for geom in model.find("body", name).find_all("geom"):
                assign(geom, "size", cube_size * np.ones(3, np.float32))
        camera = model.find("camera", "front_pixels")
        if self._camera_basis is None:
            self._camera_basis = camera.xyaxes.copy()
        yaw, pitch = np.deg2rad(v["camera"]["angle_delta"].value[0])
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        rotation = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        camera.xyaxes = np.concatenate([rotation @ self._camera_basis[:3], rotation @ self._camera_basis[3:]])
        changes.append(not np.allclose(camera.xyaxes, self._camera_basis))
        assign(model.find("light", "global"), "diffuse", v["light"]["intensity"].value[0] * np.ones(3, np.float32))
        if any(changes):
            self.mark_dirty()
        self._mjcf_values = {k: self.variation_space._walk(k).value.copy() for k in MODEL_VALUES}
        self._mjcf_values["cube.size"] = np.array([model.find("body", "object_0").find_all("geom")[0].size[0]])
        return model

    def compile_model_and_data(self):
        if self._pool is None:
            super().compile_model_and_data()
        else:
            self._compile_shared()
        self._model_values = copy.deepcopy(self._mjcf_values)

    def _compile_shared(self):
        root = self._mjcf_model
        getattr(root.visual, "global").offwidth = self._render_width
        getattr(root.visual, "global").offheight = self._render_height
        # The MJCF is a function of MODEL_VALUES and the render size, so the key skips XML
        # serialization, which costs more than the rest of a reset.
        key = "|".join(
            [self.family, str(self._render_width), str(self._render_height)]
            + [
                np.asarray(self._mjcf_values[k]).dtype.str + np.asarray(self._mjcf_values[k]).tobytes().hex()
                for k in MODEL_VALUES
            ]
        )
        self._pool.join(
            self,
            key,
            lambda: mujoco.MjModel.from_xml_string(xml=mjcf_utils.to_string(root), assets=mjcf_utils.get_assets(root)),
        )
        self._data = mujoco.MjData(self._model)
        self._model.opt.timestep = self._physics_timestep
        mujoco.mj_resetData(self._model, self._data)
        mujoco.mj_forward(self._model, self._data)
        if self._renderer is not None:
            self._renderer.close()
            self._initialize_renderer()
        self.post_compilation()
        self._dirty = False


class CompatibleCube(Compatibility, CubeEnv):
    family = "Cube"


class CompatibleScene(Compatibility, SceneEnv):
    family = "Scene"

    def _apply_button_states(self):
        super()._apply_button_states()
        self._lock_colors()

    def _lock_colors(self):
        for i, state in enumerate(self._cur_button_states):
            color = self.variation_space["lock_color"].value[i] if state == 0 else self._colors["white"][:3]
            for gid in self._button_geom_ids_list[i]:
                self.model.geom_rgba[gid] = [*color, 1.0]
            self.model.material(("drawer_handle", "window_handle")[i]).rgba[:] = [*color, 1.0]


def _zero_task(template):
    """A task payload with the keys and shapes of ``template`` and zero numbers."""
    if isinstance(template, dict):
        return {key: _zero_task(value) for key, value in template.items()}
    if isinstance(template, str):
        return "none"
    if isinstance(template, np.ndarray):
        return np.zeros_like(template)
    return type(template)(0)


_FAMILIES = {"Cube": CompatibleCube, "Scene": CompatibleScene}
_COMPILE_LOCK = threading.Lock()
_SCRATCH: dict = {}
_COMPILED_CACHE: OrderedDict = OrderedDict()
_COMPILED_CACHE_MAX = 64


def values_key(values):
    return tuple(np.asarray(values[k], np.float64).tobytes() for k in MODEL_VALUES)


#: MODEL_VALUES that only colour materials and geoms: no COMPILED_FIELDS array depends on them.
COLOUR_VALUES = ("agent.color", "agent.opacity", "target.opacity")


def compiled_key(values):
    """The key of the COMPILED_FIELDS arrays of ``values``: environments that differ only in COLOUR_VALUES share it."""
    return tuple(np.asarray(values[k], np.float64).tobytes() for k in MODEL_VALUES if k not in COLOUR_VALUES)


def compiled_fields(family, values):
    """Model arrays and compiled values of one MODEL_VALUES configuration, cached per distinct value."""
    key = (family, *values_key(values))
    with _COMPILE_LOCK:
        hit = _COMPILED_CACHE.get(key)
        if hit is not None:
            _COMPILED_CACHE.move_to_end(key)
            return hit
        env = _SCRATCH.get(family)
        if env is None:
            env = _SCRATCH[family] = _FAMILIES[family](seed=0)
        for k in MODEL_VALUES:
            env.variation_space._walk(k)._value = np.array(values[k], np.float64)
        env._mjcf_model = env.modify_mjcf_model(env.build_mjcf_model())
        env.compile_model_and_data()
        m = env.model
        grid = m.texture("grid").id
        start = int(m.tex_adr[grid])
        size = int(m.tex_height[grid] * m.tex_width[grid] * m.tex_nchannel[grid])
        fields = {name: np.array(getattr(m, name), copy=True) for name in COMPILED_FIELDS if name != "tex_data"}
        fields["tex_data"] = np.array(m.tex_data[start : start + size], copy=True)
        hit = _COMPILED_CACHE[key] = (fields, copy.deepcopy(env._model_values))
        if len(_COMPILED_CACHE) > _COMPILED_CACHE_MAX:
            _COMPILED_CACHE.popitem(last=False)
        return hit

from __future__ import annotations

import math

import numpy as np
import torch
from tensordict import TensorDict

from ..._core.seeding import row_seed
from ..._core.state_schema import get_field
from ..._core.style import StyleTensor
from ..._core.warp_cuda import require_warp_cuda
from ..._execution.protocol import StepPipeline, host_step, step_pipeline
from ...env import Env, _instance_value
from ...spaces import Box, Dict, Discrete
from .simulation.adapter import PHYSICS, VISUAL_LEAVES
from .simulation.execution import fetch_backend, make_fetch_adapter
from .simulation.execution import make_fetch_adapter as FetchAdapter

#: State fields of a compact render row, in column order: the poses, the goal and the mocap target.
RENDER_FIELDS = ("qpos", "goal", "mocap/position", "mocap/quaternion")

#: Render backend names; ``auto`` draws with MJWarp on CUDA and with ``numba``, or ``opengl`` without Numba, on CPU.
RENDER_BACKENDS = ("auto", "numba", "opengl")


def _check_render_backend(backend):
    if backend not in RENDER_BACKENDS:
        raise ValueError(f"Fetch render backend must be one of {RENDER_BACKENDS}; got {backend!r}")


class FetchSemantics:
    """Compose Fetch CPU simulation with lazily constructed render backends.

    Public State includes controller, lifecycle and RNG fields; the qpos/goal
    projection is for rendering only and cannot restore the simulator.
    """

    execution_mode = "DELEGATED_CPU"
    action_dim = 4
    action_dtype = torch.float32
    action_low, action_high = -1.0, 1.0
    cpu_render_support = "SUPPORTED_NUMBA"

    @property
    def dynamics_variation_leaves(self):
        return frozenset({"block.mass"}) & set(self.variation_names)

    _reset_keys = {
        "agent.start_position",
        "block.start_position",
        "block.angle",
        "block.mass",
        "goal.start_position",
        "object.color",
        "background.color",
        "light.intensity",
        "camera.angle_delta",
        "rendering.transparent_arm",
    }
    simulation_backends = ("native", "mjwarp", "source")
    state_solver_caches = ("warmstart",)

    def __init__(
        self,
        num_envs=1,
        size=None,
        supersample=None,
        device="cpu",
        backend="auto",
        seed=0,
        *,
        simulation_backend="auto",
        max_episode_steps=50,
    ):
        """``simulation_backend`` selects the physics; see ``fetch_backend``.

        ``"auto"`` steps on the CPU batch, bit-exact with gymnasium-robotics, on every device. On CUDA, one copy moves
        its results to the device. ``"mjwarp"`` steps on MuJoCo Warp. ``max_episode_steps`` is the step at which an
        episode is truncated, as ``gymnasium.make(..., max_episode_steps=...)`` sets it; the registered value is 50.
        """
        if type(max_episode_steps) is not int or max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be a positive int, got {max_episode_steps!r}")
        _check_render_backend(backend)
        device = Env.resolve_device(device)
        reward_type = "dense" if "Dense" in self.REF_ID else "sparse"
        self.simulation_backend = fetch_backend(device, simulation_backend)
        if self.simulation_backend == "source":
            self._simulator = FetchAdapter(num_envs, device, seed, self.SCENE, reward_type)
        else:
            self._simulator = make_fetch_adapter(
                num_envs, device, seed, self.SCENE, reward_type, simulation_backend=self.simulation_backend
            )
        self.max_episode_steps = max_episode_steps
        if max_episode_steps != 50:
            self._simulator._set_episode_limits(np.full(num_envs, max_episode_steps))
        self._task = None
        self.execution_mode = self._simulator.execution_mode
        # The batched backends return new output tensors on every step.
        self._step_outputs_owned = self.simulation_backend != "source"
        self._has_object = self._simulator.has_object
        self._nq = self._simulator.schema.slices["qpos"].shape[0]
        self._reset_keys = set(type(self)._reset_keys)
        if not self._has_object:
            self._reset_keys -= {"block.mass", "block.angle", "block.start_position", "object.color"}
        self._reset_keys.add("table.color")
        self._registered_mass = self._simulator.object_mass
        self._colors_detached = False
        from .envs import GOAL_NAMES, MOCAP_NAMES, OBJECT_JOINT, ROBOT_JOINTS

        self.state_names = (*ROBOT_JOINTS, *(OBJECT_JOINT if self._has_object else ()), *GOAL_NAMES, *MOCAP_NAMES)
        self.state_dim = len(self.state_names)  # Private renderer width, not full State width.
        widths = [math.prod(self._simulator.schema.slices[name].shape) for name in RENDER_FIELDS]
        # Column of each drawn State field in a compact render row.
        self._render_offsets = dict(zip(RENDER_FIELDS, np.cumsum([0, *widths[:-1]]).tolist()))
        self._render_widths = dict(zip(RENDER_FIELDS, widths))
        Env.__init__(
            self,
            num_envs=num_envs,
            size=size,
            supersample=1 if supersample is None else supersample,
            device=device,
            backend=backend,
            seed=seed,
        )

    def make_variation_space(self):
        # Read defaults from the owned simulator without allocating a render context.
        from ...render.nvdiff import effective_rgba
        from .envs import BLUE, sky_color

        m = self._simulator.reference_model()
        floor = effective_rgba(m, m.geom("floor0").id)[:3]
        table = next(
            effective_rgba(m, g)[:3]
            for g in range(m.ngeom)
            if m.geom_matid[g] >= 0 and m.material(int(m.geom_matid[g])).name == "table_mat"
        )
        arm = next(
            effective_rgba(m, g)[:3] for g in range(m.ngeom) if np.allclose(effective_rgba(m, g)[:3], BLUE, atol=2e-3)
        )
        colors = dict(floor=floor, table=table, arm=arm, goal=m.site_rgba[m.site("target0").id, :3])
        if self._has_object:
            colors["object"] = effective_rgba(m, m.geom("object0").id)[:3]
        result = {
            k: Dict({"color": Box(low=0.0, high=1.0, shape=(3,), init_value=v.tolist())}) for k, v in colors.items()
        }
        result["light"] = Dict({"diffuse": Box(low=0.0, high=2.0, shape=(1,), init_value=[1.0])})
        result["camera"] = Dict(
            {
                k: Box(low=lo, high=hi, shape=(1,), init_value=[v])
                for k, lo, hi, v in [
                    ("distance_scale", 0.6, 1.6, 1.0),
                    ("azimuth_delta", -25.0, 25.0, 0.0),
                    ("elevation_delta", -20.0, 20.0, 0.0),
                ]
            }
        )
        result["sky"] = Dict({"color": Box(low=0.0, high=1.0, shape=(3,), init_value=sky_color(m).tolist())})
        result["rendering"] = Dict({"transparent_arm": Discrete(2, init_value=0)})
        if self._has_object:
            result["block"] = Dict(
                {"mass": Box(low=0.01, high=50.0, shape=(1,), init_value=self._simulator.object_mass[:1].tolist())}
            )
        return Dict(result)

    @property
    def _schema(self):
        return self._simulator.schema

    def _layout(self):
        return tuple(
            (
                tuple(name.split("/")),
                math.prod(where.shape),
                self._render_offsets.get(name),
            )
            for name, where in self._schema.slices.items()
        )

    def _layout_dtypes(self):
        return {tuple(name.split("/")): where.dtype for name, where in self._schema.slices.items()}

    def _pack_render_state(self, state):
        if state.get(tuple(PHYSICS.split("/")), None) is None:
            drawn = [get_field(state, name) for name in RENDER_FIELDS]
        else:
            views = self._schema.views(state, list(RENDER_FIELDS))
            drawn = [views[name] for name in RENDER_FIELDS]
        return torch.cat(drawn, dim=-1).to(device=self.device, dtype=torch.float32)

    def _unpack_render_state(self, rows):
        rows = torch.as_tensor(rows, device=self.device).reshape(-1, self.state_dim)
        offsets = self._render_offsets
        tree: dict = {}
        for name in RENDER_FIELDS:
            *path, leaf = name.split("/")
            node = tree
            for part in path:
                node = node.setdefault(part, {})
            node[leaf] = rows[:, offsets[name] : offsets[name] + self._render_widths[name]].clone()
        return TensorDict(tree, [len(rows)], device=self.device)

    def _validate_state(self, state, *, batch=None):
        if not isinstance(state, TensorDict):
            raise TypeError("Expected full State (TensorDict); compact RenderState rows cannot restore dynamics")
        if len(state.batch_size) != 1 or (batch is not None and state.batch_size != torch.Size([batch])):
            raise ValueError(f"Expected State batch [{batch or 'N'}], got {list(state.batch_size)}")
        self._schema.validate(state, finite=True)

    def _validate_render_state(self, state):
        if not isinstance(state, TensorDict) or len(state.batch_size) != 1:
            raise ValueError(f"Expected State batch [N], got {list(getattr(state, 'batch_size', []))}")
        self._schema.validate(state)
        drawn = self._schema.views(state, list(RENDER_FIELDS))
        if not bool(torch.stack([torch.isfinite(v).all() for v in drawn.values()]).all()):
            bad = next(name for name, v in drawn.items() if not torch.isfinite(v).all())
            raise ValueError(f"State field {bad} contains non-finite values")

    @property
    def state_spec(self):
        return self._schema.spec(self.device)

    #: Every simulation backend seeds row ``i`` from its own seed.
    row_seeds = True

    def _reset(self, seed=None, options=None):
        options = options or {}
        sampled = options.get("variation", [])
        explicit = options.get("variation_values", {})
        if (set(sampled) | set(explicit)) - self._reset_keys:
            raise ValueError("Unsupported Fetch reset Variation")
        # Variation reset uses its own Gymnasium space tree and reseeds even for seed=None, as
        # stable-worldmodel's Fetch wrapper does. It never consumes simulator PCG64.
        leaves = _source_sampling_tree(self._has_object)
        values = []
        for instance in range(self.B):
            v = {}
            if sampled:
                spaces = _source_sampling_tree(self._has_object)
                spaces.seed(row_seed(seed, instance))
                for key in sampled:
                    v[key] = _leaf(spaces, key).sample()
            for key, value in explicit.items():
                shape = _leaf(leaves, key).shape or ()
                v[key] = _instance_value(value, instance, self.B, int(np.prod(shape))).reshape(shape)
            values.append(v)
        self._restore_variation()
        self._reset_appearance(values)
        state = self._simulator.reset(seed, values)
        if self._has_object and any("block.mass" in v for v in values):
            off = next(off for name, off, _ in self.variation_space.flat_layout() if name == "block.mass")
            style = self._style.values.clone()
            style[:, off] = torch.as_tensor(self._simulator.object_mass, device=self.device, dtype=torch.float32)
            self._style = StyleTensor(style, self.variation_space.flat_layout())
        if any(values):
            self._variation_is_default = False
        return state

    def _reset_appearance(self, values):
        """Copy this episode's appearance into the installed Variation.

        Any source visual leaf detaches the table, floor and object materials, revealing
        their geom colors (grey 0.5 instead of the material colors). ``background.color``
        colors the floor and fills the sky; ``light.intensity`` is absolute where
        ``light.diffuse`` scales the registered light. ``camera.angle_delta`` moves the model's fixed cameras in
        the source, and the source draws with its free camera, so the value only detaches the materials; the State
        keeps it. The next reset restores the registered materials first.
        """
        selected = any(VISUAL_LEAVES & v.keys() for v in values)
        if not (selected or self._colors_detached):
            return
        colors = self._simulator.reset_visual_colors(values)
        self._colors_detached = selected
        light0 = float(self._simulator.reference_model().light_diffuse[0, 0])
        style = self._style.values.clone()
        layout = {name: (off, width) for name, off, width in self.variation_space.flat_layout()}
        for instance, (chosen, value) in enumerate(zip(colors, values)):
            chosen = dict(chosen)
            if "background.color" in value:
                chosen["sky.color"] = value["background.color"]
            if "light.intensity" in value:
                chosen["light.diffuse"] = np.asarray(value["light.intensity"], np.float64).reshape(-1)[:1] / light0
            if "rendering.transparent_arm" in value:
                chosen["rendering.transparent_arm"] = [
                    int(np.asarray(value["rendering.transparent_arm"]).reshape(-1)[0])
                ]
            for name, v in chosen.items():
                off, width = layout[name]
                style[instance, off : off + width] = torch.as_tensor(
                    np.asarray(v, np.float64).reshape(-1), device=self.device, dtype=style.dtype
                )
        self._style = StyleTensor(style, self.variation_space.flat_layout())

    def get_state(self):
        self._check_open("get_state")
        return self._simulator.get_state()

    def _set_state(self, state):
        self._simulator.set_state(state)

    def _step(self, actions, *, active=None):
        self._check_open("step")
        return self._simulator.step(actions, active=active)

    def _host_step(self, actions, move):
        """One step on the host batch: ``move`` puts its arrays on the env's device in one copy; None elsewhere."""
        self._check_open("step")
        moved = host_step(self._simulator, actions, move)
        return None if moved is None else moved[0]

    def _advance_without_snapshot(self, actions, *, active=None):
        """Advance without State capture for sequences needing only a final checkpoint."""
        return self._simulator.advance(actions, active=active)

    def _stack_states(self, values):
        if len(values) == 1 and self.simulation_backend != "source":
            # The batched backends' get_state returns new tensors, so one step needs no stacking copy.
            return values[0].unsqueeze(1)
        from ..._core.stepping import _stack_states

        return _stack_states(values)

    def _step_pipeline(self) -> StepPipeline | None:
        # Process owners can advance independently of the parent's renderer.
        # Local/threaded owners retain the synchronous reference path.
        return step_pipeline(self._simulator)

    def _configure_variation(self, exact=None):
        super()._configure_variation(exact)
        if not self._has_object:
            return
        off = next(off for name, off, _ in self.variation_space.flat_layout() if name == "block.mass")
        encoded = self.get_style()[:, off].cpu().numpy()
        registered = self._registered_mass
        mass = np.where(encoded == registered.astype(np.float32), registered, encoded.astype(np.float64))
        self._simulator.configure_object_mass(mass)

    def render_semantic(self, states):
        """Segmentation and planar depth of compact render rows, from the shared MuJoCo rasterizer.

        Returns ``(B, size, size, 2)`` ``(objid, objtype)`` pairs in the model of ``reference_env`` (-1 for
        background) and ``(B, size, size)`` depth along the optical axis, top row first.
        """
        from . import mujoco_raster

        return mujoco_raster.semantic(self, states)

    def _render(self, *args, **kwargs):
        backend = kwargs.pop("backend", self.backend)
        _check_render_backend(backend)
        if backend == "auto" and self.device.type != "cuda":
            from ...render import cpu_raster

            backend = "numba" if cpu_raster.available() else "opengl"
        if backend == "numba":
            from ...render import cpu_raster

            if not cpu_raster.available():
                raise ValueError("backend='numba' needs numba, which does not import here")
            from . import raster

            return raster.render(self, *args, **kwargs)
        if backend == "opengl":
            from . import opengl

            return opengl.render(self, *args, **kwargs)
        if self.device.type != "cuda":
            raise NotImplementedError("CPU_BACKEND_MISSING: Fetch full mesh rendering requires CUDA/MJWarp")
        if not hasattr(self, "_b"):
            from .envs import _build_bundle, _require_gpu_renderer

            _require_gpu_renderer()
            self._b = _build_bundle(self.SCENE)
            self._check_plate_is_constant()
        wp = require_warp_cuda("Fetch GPU rendering")
        with wp.ScopedDevice(str(self.device)):
            return super()._render(*args, **kwargs)

    def _source_task(self):
        from .simulation.batch import FetchTask
        from .simulation.observations import ObservationLayout

        if self._task is None:
            task = FetchTask(self.SCENE, "dense" if "Dense" in self.REF_ID else "sparse")
            self._task = (task, ObservationLayout(task.model, task.has_object, task.n_substeps))
        return self._task

    def compute_reward(self, achieved_goal, desired_goal, info=None):
        """Return gymnasium-robotics' reward for ``achieved_goal`` and ``desired_goal``, as ``compute_reward`` gives it.

        The goals are arrays of equal shape whose last dimension holds the 3 goal coordinates; the leading dimensions
        are batch dimensions. ``d`` is the Euclidean distance between the two goals. The sparse tasks give
        ``-(d > threshold)`` in float32 and the dense tasks give ``-d``, with the task's ``distance_threshold`` (0.05).
        ``info`` is not read; the argument is there for the source's signature, so goal relabelling (HER) can call
        the method. NumPy inputs give a NumPy array; tensors give a tensor on their device.
        """
        self._check_open("compute_reward")
        task, _ = self._source_task()
        if achieved_goal.shape != desired_goal.shape:
            raise ValueError(
                f"achieved_goal and desired_goal must have the same shape; got {tuple(achieved_goal.shape)} "
                f"and {tuple(desired_goal.shape)}"
            )
        device = next((g.device for g in (achieved_goal, desired_goal) if isinstance(g, torch.Tensor)), None)
        if device is not None:
            # NumPy's norm on the host, so a tensor gets the source's value bit for bit.
            achieved_goal, desired_goal = (
                g.detach().cpu().numpy() if isinstance(g, torch.Tensor) else g for g in (achieved_goal, desired_goal)
            )
        d = np.linalg.norm(np.asarray(achieved_goal) - np.asarray(desired_goal), axis=-1)
        reward = -(d > task.distance_threshold).astype(np.float32) if task.reward_type == "sparse" else -d
        return reward if device is None else torch.as_tensor(np.asarray(reward), device=device)

    def source_info(self, state):
        """Return gymnasium-robotics' goal-conditioned observation and info for each batch row of ``state``.

        The keys are those of the source's observation dict: ``"observation"`` (10 values for Reach, 25 for the
        tasks with an object, in float64), ``"achieved_goal"`` and ``"desired_goal"``. ``"is_success"`` is the key of
        the source's step info, which the source gives only from ``step``. The values are those of the source after
        the reset or the step that gave ``state``, which ``step`` also returns as outputs.

        The source reads the kinematics of the last ``mj_forward``. For Reach, Push and Slide, which run it after each
        step, and for every State of a reset, the result equals the source bit for bit. PickAndPlace reads them at the
        start of the last substep, so for its stepped rows the positions of that substep are computed back from the
        State's positions, which equals the source up to rounding (about 1e-15). A ``block.mass`` other than the
        registered mass also changes the velocities only by rounding.
        """
        from .simulation.observations import state_observations

        self._check_open("source_info")
        self._validate_state(state)
        task, layout = self._source_task()
        v = self._schema.views(state.detach().cpu(), ["qpos", "qvel", "goal", "lifecycle/elapsed_steps"], numpy=True)
        observation, achieved = state_observations(
            layout, v["qpos"], v["qvel"], v["lifecycle/elapsed_steps"][:, 0], forwarded=task.block_gripper
        )
        goal = np.array(v["goal"])
        success = (np.linalg.norm(achieved - goal, axis=-1) < task.distance_threshold).astype(np.float32)
        values = {"observation": observation, "achieved_goal": achieved, "desired_goal": goal, "is_success": success}
        return TensorDict(
            {key: torch.from_numpy(value).to(self.device) for key, value in values.items()},
            [len(goal)],
            device=self.device,
        )

    def _close(self):
        self._simulator.close()
        if getattr(self, "_task", None) is not None:
            self._task[0].close()
        super()._close()


def _leaf(tree, path):
    for part in path.split("."):
        tree = tree[part]
    return tree


def _source_sampling_tree(has_object=True):
    """Build the source Gymnasium seeding tree, including unexposed leaves."""
    import gymnasium as gym

    def box(lo, hi, shape):
        return gym.spaces.Box(lo, hi, shape=shape, dtype=np.float64)

    tree = gym.spaces.Dict(
        {
            "table": gym.spaces.Dict({"color": box(0.0, 1.0, (3,))}),
            "object": gym.spaces.Dict({"color": box(0.0, 1.0, (3,))}),
            "background": gym.spaces.Dict({"color": box(0.0, 1.0, (3,))}),
            "light": gym.spaces.Dict({"intensity": box(0.0, 1.0, (1,))}),
            "camera": gym.spaces.Dict({"angle_delta": box(-10.0, 10.0, (1, 2))}),
            "agent": gym.spaces.Dict(
                {"start_position": gym.spaces.Box(np.array([1.25, 0.6]), np.array([1.45, 0.9]), dtype=np.float64)}
            ),
            "goal": gym.spaces.Dict(
                {
                    "start_position": gym.spaces.Box(
                        np.array([1.15, 0.6, 0.4247]), np.array([1.45, 0.9, 0.4247]), dtype=np.float64
                    )
                }
            ),
            "rendering": gym.spaces.Dict({"transparent_arm": gym.spaces.Discrete(2)}),
            "block": gym.spaces.Dict(
                {
                    "start_position": gym.spaces.Box(np.array([1.15, 0.6]), np.array([1.45, 0.9]), dtype=np.float64),
                    "angle": box(-np.pi, np.pi, (1,)),
                    "mass": box(0.01, 50.0, (1,)),
                }
            ),
        }
    )

    if not has_object:
        del tree.spaces["block"]
    return tree

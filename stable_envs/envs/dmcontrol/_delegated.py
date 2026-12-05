from __future__ import annotations

import zlib
from collections.abc import Mapping
from functools import cached_property

import numpy as np
import torch
from tensordict import TensorDict

from ..._core.physics import state_key
from ..._core.state_schema import StateSchema, get_field, schema_of, set_field
from ..._core.style import StyleTensor
from ..._execution.protocol import StepPipeline, host_step, step_pipeline
from ...env import check_drawn_fields
from ...spaces import Box, Dict
from ...specs import CompositeSpec
from .simulation.execution import dmc_backend, make_dmc_adapter
from .simulation.factory import ACTION_DIMS, FIELDS, RENDER_KEYS
from .simulation.physics import LEAVES
from .simulation.state import field_name, state_schema


class DelegatedSemantics:
    """Select native DMC or CUDA Warp physics; ``backend`` still selects rendering.

    The physics variation leaves of the simulator are reset-time leaves and travel in state."""

    #: Physics implementations that ``simulation_backend`` accepts besides ``"auto"``.
    simulation_backends: tuple[str, ...] = ("native", "mjwarp")
    state_solver_caches = ("warmstart",)
    action_dtype = torch.float64
    extra_reset_options = ("qpos", "qvel")
    action_low, action_high = -1.0, 1.0
    execution_mode = "AUTO_NATIVE_MJWARP"
    #: The simulator key; the domain when empty.
    SIMULATOR = ""

    @classmethod
    def _simulator_key(cls) -> str:
        return cls.SIMULATOR or cls.DOMAIN

    @property
    def action_dim(self):
        return ACTION_DIMS[self._simulator_key()]

    @property
    def _physics_paths(self) -> frozenset[str]:
        return frozenset(leaf.path for leaf in LEAVES.get(self._simulator_key(), ()))

    def __init__(self, *args, simulation_backend="auto", **kwargs):
        """Select physics at construction.

        ``"auto"`` uses native physics on every device. On CUDA, one copy moves its results to the device.
        ``"native"``, ``"mjwarp"`` and (Reacher) ``"mjx"`` select explicitly.
        """
        self.simulation_backend = simulation_backend
        super().__init__(*args, **kwargs)
        self._simulator = self._make_simulator()
        self.execution_mode = {"native": "DELEGATED_CPU", "mjx": "JAX_MJX", "mjwarp": "MUJOCO_WARP"}[
            self.simulation_backend
        ]

    def _make_simulator(self):
        self.simulation_backend = dmc_backend(self._simulator_key(), self.device, self.simulation_backend)
        return make_dmc_adapter(
            self._simulator_key(),
            self.B,
            self.device,
            self._seed,
            simulation_backend=self.simulation_backend,
        )

    @property
    def _resume_fields(self):
        return FIELDS[self._simulator_key()]

    @property
    def _state_schema(self) -> StateSchema:
        """The layout of the State: its named fields, folded into one float64, one int64 and one bool group."""
        return state_schema(self._simulator_key(), self._resume_fields)

    @property
    def state_spec(self) -> CompositeSpec:
        """Specs of the State's group leaves, without the batch axis."""
        return self._state_schema.spec(self.device)

    def _validate_state(self, state, *, batch=None):
        if not isinstance(state, TensorDict):
            raise TypeError("Expected full State (TensorDict); compact RenderState rows cannot restore dynamics")
        if len(state.batch_size) != 1 or (batch is not None and state.batch_size != torch.Size([batch])):
            raise ValueError(f"Expected State batch [{batch or 'N'}], got {list(state.batch_size)}")
        self._state_schema.validate(state, finite=True)

    def _validate_render_state(self, state):
        fields = self._drawn_fields()
        if isinstance(state, TensorDict) and schema_of(state) is not None:
            # The drawn fields of a folded State, so that a missing or broken field the frame doesn't read passes.
            drawn: dict = {}
            for key, _ in fields:
                try:
                    value = get_field(state, field_name(key))
                except KeyError:
                    raise ValueError(f"State is missing {field_name(key)}, which the renderer draws") from None
                node = drawn
                for part in key[:-1]:
                    node = node.setdefault(part, {})
                node[key[-1]] = value
            state = TensorDict(drawn, state.batch_size, device=state.device)
        check_drawn_fields(state, fields)

    def make_variation_space(self):
        space = dict(super().make_variation_space().items())
        groups: dict[str, dict] = {}
        for leaf in LEAVES.get(self._simulator_key(), ()):
            group, name = leaf.path.split(".")
            groups.setdefault(group, {})[name] = Box(
                low=leaf.low, high=leaf.high, shape=(1,), init_value=[leaf.default]
            )
        for group, leaves in groups.items():
            space[group] = Dict({**(dict(space[group].items()) if group in space else {}), **leaves})
        return Dict(space)

    @property
    def reset_value_paths(self):
        """Every variation leaf: reset sets the physics and the appearance of each row."""
        return frozenset(path for path, _, _ in self.variation_space.flat_layout())

    @property
    def reset_sample_paths(self):
        return self.reset_value_paths

    def _reset_request(self, options):
        """Resolve variation names: ``"all"`` names every leaf, and a group name, such as ``"agent"``, its leaves."""
        names = (options or {}).get("variation")
        if isinstance(names, (list, tuple)):
            order = [path for path, _, _ in self.variation_space.flat_layout()]
            groups = {path.split(".")[0] for path in order}
            chosen = set(names)
            if "all" in chosen:
                leaves = tuple(order)
            else:
                leaves = tuple(path for path in order if path in chosen or path.split(".")[0] in chosen)
            leaves += tuple(sorted(chosen - set(order) - groups - {"all"}, key=str))
            options = {**options, "variation": leaves}
        return super()._reset_request(options)

    def _sample_variation_leaf(self, path: str, seed) -> np.ndarray:
        """Sample ``path`` for each row from a stream of the row's seed and the path.

        Each leaf has its own stream, so the leaves that one reset samples are independent.
        """
        if seed is None:
            return super()._sample_variation_leaf(path, seed)
        node = self.variation_space._walk(path)
        tag = zlib.crc32(path.encode())
        rows = []
        for instance in range(self.B):
            rng = np.random.default_rng((*self._variation_entropy(seed, instance), tag))
            if hasattr(node, "low"):
                rows.append(node.batch_sample(1, rng).reshape(-1))
            else:
                rows.append(np.asarray([rng.integers(0, int(node.n))]) + int(getattr(node, "start", 0)))
        return np.stack(rows)

    def _fields(self):
        return {key if isinstance(key, tuple) else (key,): spec for key, spec in self._resume_fields.items()}

    def _render_keys(self):
        return (("qpos",), *RENDER_KEYS.get(self._simulator_key(), ()))

    def _layout(self):
        fields, offsets, offset = self._fields(), {}, 0
        for key in self._render_keys():
            offsets[key] = offset
            offset += fields[key][0]
        return tuple((key, width, offsets.get(key)) for key, (width, _) in fields.items())

    def _layout_dtypes(self):
        return {key: dtype for key, (_, dtype) in self._fields().items()}

    def _render_spans(self):
        """``(field name, start, stop)``: the State columns of each part of the compact render row, in order."""
        fields = self._fields()
        return tuple((field_name(key), 0, fields[key][0]) for key in self._render_keys())

    @cached_property
    def _render_runs(self):
        """The float64 group path and size, and the ``(start, stop)`` group columns that make the render row."""
        schema, runs = self._state_schema, []
        for name, start, stop in self._render_spans():
            where = schema.slices[name]
            start, stop = where.start + start, where.start + stop
            if runs and runs[-1][1] == start:
                runs[-1][1] = stop
            else:
                runs.append([start, stop])
        group = schema.groups[where.group]
        return group.path, group.size, tuple(map(tuple, runs))

    def _pack_render_state(self, state):
        if not isinstance(state, TensorDict):
            raise TypeError(f"Expected full {self.DOMAIN} State")
        path, size, runs = self._render_runs
        group = state.get(path, None)
        if torch.is_tensor(group) and group.shape[-1] == size:
            parts = [group[:, start:stop] for start, stop in runs]
        else:
            # A render projection holds one leaf per field.
            parts = [get_field(state, name)[:, start:stop] for name, start, stop in self._render_spans()]
        rows = parts[0] if len(parts) == 1 else torch.cat(parts, 1)
        return rows.to(self.device, torch.float32)

    def _unpack_render_state(self, rows):
        rows = torch.as_tensor(rows, device=self.device).reshape(-1, self.state_dim)
        fields, values, offset = self._fields(), {}, 0
        for key in self._render_keys():
            width = fields[key][0]
            node = values
            for part in key[:-1]:
                node = node.setdefault(part, {})
            node[key[-1]] = rows[:, offset : offset + width].clone()
            offset += width
        return TensorDict(values, [len(rows)], device=self.device)

    def _render_fields(self):
        """The State leaves ``_pack_render_state`` reads."""
        return self._render_keys()

    def _drawn_fields(self):
        """The packed leaves and the physics leaves that move pixels, as ``(key, width)``."""
        fields = self._fields()
        keys = (*self._render_fields(), *(state_key(p) for p in sorted(self.FRAME_PHYSICS)))
        return tuple((key, fields[key][0]) for key in keys)

    def _render_state_input(self, state, **kwargs):
        """Draw a State with its own physics values for the leaves that move pixels.

        A ``variation`` dict that names such a leaf overrides the State's value for this call. Compiled variation
        rows, as ``get_variation`` returns them, give the other leaves, and the State gives the physics leaves.
        """
        state = self.get_state() if state is None else state
        leaves = [] if "style" in kwargs else sorted(self.FRAME_PHYSICS)
        variation = kwargs.pop("variation", None) if leaves else None
        named, compiled = (dict(variation), None) if isinstance(variation, Mapping) else ({}, variation)
        drawn = [p for p in leaves if p not in named]
        self._validate_render_state(state)
        if drawn:
            values = torch.cat([get_field(state, field_name(state_key(p))) for p in drawn], 1)
            values = values.to(device=self.device, dtype=torch.float32)
            if compiled is None:
                rows = self._style.values.shape[0]
                current = torch.cat([self._style[p].reshape(rows, -1) for p in drawn], 1)
                # The live style already draws a State this env produced; skip the per-call override.
                if values.shape == current.shape and torch.equal(values, current):
                    drawn = []
            named.update({p: values[:, i : i + 1] for i, p in enumerate(drawn)})
        if leaves:
            kwargs["variation"] = named or None
            if compiled is not None:
                kwargs["style"] = compiled.values if isinstance(compiled, StyleTensor) else compiled
        return self._render_checked(self._pack_render_state(state), **kwargs)

    #: Every simulation backend seeds row ``i`` from its own seed.
    row_seeds = True
    #: dm_control seeds a ``np.random.RandomState``, which takes seeds below ``2**32``.
    row_seed_limit = 2**32

    def _reset(self, seed=None, options=None):
        self.draw_reset_values(seed, options)
        state = self._simulator.reset(seed)
        if options and {"qpos", "qvel"} & options.keys():
            state = self._start_from(state, options)
        return state

    def _start_from(self, state, options):
        """Give the reset State the joint positions and velocities of ``options["qpos"]`` and ``options["qvel"]``.

        As a dm_control caller that writes ``physics.data.qpos`` and ``qvel`` in ``physics.reset_context()`` after the
        reset, the episode then starts from these values: the warm start, the time and the activations are zero, and
        the task's episode draws stay those of the reset. Each option is one row for every environment or one row per
        environment.
        """
        if not {"qpos", "qvel"} <= options.keys():
            raise ValueError(f"{type(self).__name__}.reset: the qpos and qvel options go together")
        state = state.clone()
        for key in ("qpos", "qvel"):
            field = get_field(state, key)
            value = options[key]
            value = np.asarray(value.detach().cpu() if torch.is_tensor(value) else value, np.float64)
            width = field.shape[1]
            if value.shape not in ((width,), (self.B, width)) or not np.isfinite(value).all():
                raise ValueError(
                    f"{type(self).__name__}.reset: {key} must be {width} finite numbers or ({self.B}, {width}), "
                    f"got shape {value.shape}"
                )
            rows = torch.as_tensor(
                np.array(np.broadcast_to(value, (self.B, width))), dtype=field.dtype, device=field.device
            )
            set_field(state, key, rows)
        # reset_context resets the MuJoCo data before the caller writes the joint values.
        for key in ("warmstart", "time", "activation"):
            if key in self._resume_fields:
                set_field(state, key, torch.zeros_like(get_field(state, key)))
        self._simulator.set_state(state)
        return self._simulator.get_state()

    def get_state(self):
        self._check_open("get_state")
        return self._simulator.get_state()

    def _set_state(self, state):
        self._simulator.set_state(state)
        self._adopt_physics_state(state)

    @property
    def _step_outputs_owned(self) -> bool:
        return getattr(self._simulator, "outputs_owned", False)

    def _step_pipeline(self) -> StepPipeline | None:
        return step_pipeline(self._simulator)

    def _step(self, actions):
        self._check_open("step")
        return self._simulator.step(actions)

    def _advance_without_snapshot(self, actions, *, active=None):
        self._check_open("step")
        return self._simulator.step(actions, active=active, capture_state=False)

    def _steps_on_host(self) -> bool:
        """Whether a step of several actions runs on the host simulator and moves its result once."""
        return self.device.type != "cpu" and getattr(self._simulator, "step_host", None) is not None

    def _host_advance(self, actions, *, active=None, capture_state=True):
        self._check_open("step")
        return self._simulator.step_host(actions, active=active, capture_state=capture_state)

    def _end_host_steps(self):
        pass

    def _host_state_leaves(self):
        """The live host arrays of the State by key path under ``"state"``; the caller copies them."""
        return self._simulator.state_leaves()

    def _host_step(self, actions, move):
        """One step on a host simulator: ``move`` puts its arrays on the device in one copy."""
        self._check_open("step")
        moved = host_step(self._simulator, actions, move)
        return None if moved is None else moved[0]

    def source_info(self, state):
        """Return dm_control's observation dict and the info of each batch row of ``state``.

        The keys are those of the task's ``get_observation``, such as ``"position"`` and ``"velocity"``, and of the
        info of a step: ``qpos``, ``qvel`` and ``score``, the summed reward over 1000, and ``success`` with the task's
        other info keys where the step gives them. A key of both dicts has the same value in both. The values come
        from the State's positions, velocities, episode model entries and physics variation, forwarded as
        dm_control's reset forwards them. The acceleration sensors (``touch``, ``imu`` and ``force_torque``) are
        those of that forward pass: after a step, dm_control gives the values of the start of the last physics
        substep, which the ``observation`` output of ``step`` has. The Reacher classes also give
        ``finger_position``, the x and y of the finger geom, from which dm_control computes ``to_target``; the step
        gives it in ``info``.
        """
        self._check_open("source_info")
        self._validate_state(state)
        probe = self.__dict__.get("_source_info")
        if probe is None:
            from .simulation.info import SourceInfo

            probe = self.__dict__["_source_info"] = SourceInfo(self._simulator_key())
        return probe.compute(state, self.device)

    def _close(self):
        if hasattr(self, "_simulator"):
            self._simulator.close()
        probe = self.__dict__.pop("_source_info", None)
        if probe is not None:
            probe.close()
        super()._close()

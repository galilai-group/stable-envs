from __future__ import annotations

import zlib

import numpy as np
import torch
from tensordict import TensorDict

from ..._core.style import StyleTensor
from ..._execution.protocol import StepPipeline, step_pipeline
from ...spaces import Box, Dict, RGBBox
from ...specs import Spec
from .simulation.batched import MAX_EPISODE_STEPS
from .simulation.local import (
    _PHYSICS_SPACES,
    CLASSIC_FIELDS,
    STATES,
    TASK_OPTIONS,
    physics_field,
    validate_classic_state,
)

_EXECUTION_MODES = {"gym": "DELEGATED_CPU", "numpy": "NATIVE_NUMPY", "numba": "NATIVE_NUMBA", "torch": "NATIVE_TORCH"}


class ClassicControlSemantics:
    """Pair the exact renderer with batched or Gymnasium steps."""

    #: ``__init__`` sets the mode of the selected step backend.
    execution_mode = "AUTO_BATCHED"
    #: Every simulator returns new output tensors on each step.
    _step_outputs_owned = True
    #: Physics implementations that ``simulation_backend`` accepts besides ``"auto"``.
    simulation_backends: tuple[str, ...] = ("gym", "numpy", "torch")
    #: Gymnasium's reset bounds options.
    extra_reset_options = ("low", "high")
    row_seeds = True

    def __init__(self, *args, simulation_backend: str | None = "auto", max_episode_steps: int | None = None, **kwargs):
        """Select the step backend and the time limit.

        ``"auto"`` selects Torch on CUDA, at every batch size: the State stays on the GPU. On the CPU, CartPole and
        MountainCar step with the compiled step. The other classes step one Gymnasium environment per batch row for
        small batches and in NumPy for large ones, which give the same values.

        ``"gym"`` steps one Gymnasium environment per batch row. ``"numpy"`` or ``"torch"`` selects a batched
        backend on any device. NumPy steps equal Gymnasium steps, and Torch steps agree with them to rounding.
        Gymnasium resets every backend, so a seed gives the same initial states on each.

        ``max_episode_steps`` is the time limit that ``gymnasium.make`` adds: an episode is truncated after this
        many steps. None keeps the limit of the registered Gymnasium id, for example 500 for ``CartPole-v1``.
        """
        if max_episode_steps is None:
            max_episode_steps = MAX_EPISODE_STEPS[self.CLASSIC_DOMAIN]
        if isinstance(max_episode_steps, bool) or int(max_episode_steps) != max_episode_steps or max_episode_steps < 1:
            raise ValueError(f"max_episode_steps must be a positive integer, got {max_episode_steps!r}")
        self.max_episode_steps = int(max_episode_steps)
        super().__init__(*args, **kwargs)
        self._group = (self.CLASSIC_DOMAIN, "float64")
        sim = [self._schema.slices[name].start for name in self.sim_state_names]
        if sim != list(range(len(sim))):
            raise TypeError(f"{type(self).__name__}: the simulation variables must be the first float64 columns")
        self._drawn = tuple(self.sim_state_names[i] for i in self.render_from_sim)
        from .simulation.batched import classic_backend
        from .simulation.execution import make_step_adapter

        self.simulation_backend = classic_backend(self.CLASSIC_DOMAIN, self.device, self.B, simulation_backend)
        self.execution_mode = _EXECUTION_MODES[self.simulation_backend]
        sink = (self._sim, self._render_state, self.sim_state_names, self.render_from_sim)
        self._simulator = make_step_adapter(
            self.CLASSIC_DOMAIN,
            self.simulation_backend,
            self.B,
            self.device,
            self._seed,
            sink,
            self.gymnasium_options,
            self.max_episode_steps,
        )
        self._configure_simulator()
        self.reset(seed=self._seed)

    @property
    def _schema(self):
        return STATES[self.CLASSIC_DOMAIN]

    @property
    def gymnasium_options(self) -> dict:
        """The options that the Gymnasium environment takes in its constructor, as this environment holds them."""
        return {name: getattr(self, name) for name in TASK_OPTIONS[self.CLASSIC_DOMAIN]}

    def _physics_options(self) -> dict[str, float]:
        """The constructor options that set the default of a physics leaf, such as Pendulum's ``g``."""
        options = self.gymnasium_options
        return {name: float(options[name]) for name in _PHYSICS_SPACES[self.CLASSIC_DOMAIN] if name in options}

    def _with_physics_variation(self, base):
        given = self._physics_options()
        physics = {}
        for name, (low, high, default) in _PHYSICS_SPACES[self.CLASSIC_DOMAIN].items():
            value = given.get(name, default)
            physics[name] = Box(
                low=min(low, value), high=max(high, value), shape=(1,), dtype=np.float32, init_value=[value]
            )
        return Dict({**dict(base.items()), "physics": Dict(physics)})

    @property
    def dynamics_variation_leaves(self):
        return frozenset(f"physics.{name}" for name in _PHYSICS_SPACES[self.CLASSIC_DOMAIN])

    @property
    def appearance_variation_leaves(self) -> frozenset[str]:
        """The colour leaves: every ``RGBBox`` of the variation space."""
        return frozenset(
            path
            for path, _, _ in self.variation_space.flat_layout()
            if isinstance(self.variation_space._walk(path), RGBBox)
        )

    @property
    def reset_value_paths(self):
        return self.dynamics_variation_leaves | self.appearance_variation_leaves

    @property
    def reset_sample_paths(self):
        return self.dynamics_variation_leaves | self.appearance_variation_leaves

    def _reset_request(self, options):
        """Resolve variation names: ``"all"`` names every leaf that reset samples.

        A group name, such as ``"cart"`` or ``"physics"``, names the leaves of that group that reset samples.
        """
        names = (options or {}).get("variation")
        if isinstance(names, (list, tuple)):
            sampleable = self.reset_sample_paths
            order = [path for path, _, _ in self.variation_space.flat_layout() if path in sampleable]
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

        Each leaf has its own stream, so leaves that one reset samples are independent.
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

    @property
    def physics_variation_leaves(self):
        return tuple(f"physics.{name}" for name in _PHYSICS_SPACES[self.CLASSIC_DOMAIN])

    def _configure_simulator(self, exact=None):
        """Give the simulator the float64 physics of the installed variation.

        The leaves are float32. A column that still holds the float32 of the constructor option, the registered value
        or the last installed value keeps that float64 value. ``exact`` holds the float64 values a reset gives in
        ``variation_values``; they replace the column.
        """
        layout = {name: (off, width) for name, off, width in self.variation_space.flat_layout()}
        style = self.get_variation()
        given = self._physics_options()
        installed = getattr(self, "_physics_installed", None)
        values = {}
        for name, (_, _, default) in _PHYSICS_SPACES[self.CLASSIC_DOMAIN].items():
            path = f"physics.{name}"
            column = style[:, layout[path][0]].detach().cpu().numpy()
            nominal = given.get(name, default)
            value = np.where(column == np.float32(nominal), nominal, column.astype(np.float64))
            if isinstance(installed, dict) and name in installed:
                value = np.where(column == installed[name].astype(np.float32), installed[name], value)
            if exact is not None and path in exact:
                value = np.broadcast_to(np.asarray(exact[path], np.float64).reshape(-1), (self.B,)).copy()
            values[name] = value
        self._physics_installed = values
        self._simulator.configure(values)

    def _adopt_physics_state(self, state):
        """Show a restored state's physics in the variation for this episode; defaults stay."""
        values = self._style.values.clone()
        offsets = {path: off for path, off, _ in self.variation_space.flat_layout()}
        for name in _PHYSICS_SPACES[self.CLASSIC_DOMAIN]:
            leaf = f"physics.{name}"
            column = self._schema.get(state, physics_field(name))
            values[:, offsets[leaf]] = column.reshape(-1).to(values.device, values.dtype)
        self._style = StyleTensor(values, self.variation_space.flat_layout())
        self._variation_is_default = False

    def _configure_variation(self, exact=None):
        super()._configure_variation(exact)
        if hasattr(self, "_simulator"):
            self._configure_simulator(exact)

    def _layout(self):
        offsets = {self.sim_state_names[index]: packed for packed, index in enumerate(self.render_from_sim)}
        return tuple(
            (tuple(name.split("/")), width, offsets.get(name))
            for name, (width, _) in CLASSIC_FIELDS[self.CLASSIC_DOMAIN].items()
        )

    def _layout_dtypes(self):
        return {tuple(name.split("/")): dtype for name, (_, dtype) in CLASSIC_FIELDS[self.CLASSIC_DOMAIN].items()}

    def _validate_state(self, state, *, batch=None):
        validate_classic_state(self.CLASSIC_DOMAIN, state, batch=batch)

    def _validate_render_state(self, state):
        """Check the structure of ``state`` and that the fields the renderer draws are finite."""
        if not isinstance(state, TensorDict):
            raise TypeError("Expected full State (TensorDict); compact RenderState rows cannot restore dynamics")
        if len(state.batch_size) != 1:
            raise ValueError(f"Expected State batch [N], got {list(state.batch_size)}")
        self._schema.validate(state)
        drawn = [(name, self._schema.get(state, name)) for name in self._drawn]
        if not bool(torch.stack([torch.isfinite(value).all() for _, value in drawn]).all()):
            for name, value in drawn:
                if not torch.isfinite(value).all():
                    raise ValueError(f"State field {name} contains non-finite values")

    def _pack_render_state(self, state):
        if not isinstance(state, TensorDict):
            return super()._pack_render_state(state)
        group = state.get(self._group, None)
        if not torch.is_tensor(group):
            # A render projection (``_unpack_render_state``) holds the drawn fields, not the group.
            return super()._pack_render_state(state)
        return group[..., list(self.render_from_sim)].to(self.device, torch.float32)

    @property
    def state_spec(self):
        return self._schema.spec(self.device)

    @property
    def action_spec(self):
        if self.CLASSIC_DOMAIN == "cartpole":
            return Spec(shape=(1,), dtype=torch.int64, low=0, high=1, discrete_n=2, device=self.device)
        if self.CLASSIC_DOMAIN in {"acrobot", "mountain_car"}:
            return Spec(shape=(1,), dtype=torch.int64, low=0, high=2, discrete_n=3, device=self.device)
        bound = 2.0 if self.CLASSIC_DOMAIN == "pendulum" else 1.0
        return Spec(shape=(1,), dtype=torch.float32, low=-bound, high=bound, device=self.device)

    def _sync_authoritative_state(self, state):
        self._rows_stale = False
        sim = state.get(self._group)[:, : len(self.sim_state_names)].to(self.device, torch.float64)
        super().set_sim_state(sim)

    def _sync_stale_rows(self):
        """Copy the simulator's State into the simulation and render rows when a step left them behind."""
        if self.__dict__.get("_rows_stale"):
            self._sync_authoritative_state(self._simulator.get_state())

    def _get_render_state(self):
        self._sync_stale_rows()
        return super()._get_render_state()

    def _set_render_state(self, states, variation=None, style=None):
        self._rows_stale = False
        return super()._set_render_state(states, variation=variation, style=style)

    def _sim_columns(self, drawn):
        self._sync_stale_rows()
        return super()._sim_columns(drawn)

    def _render(self, states=None, *args, **kwargs):
        if states is None:
            self._sync_stale_rows()
        return super()._render(states, *args, **kwargs)

    def sim_state(self):
        raise NotImplementedError(f"{type(self).__name__}.sim_state is unavailable; use get_state()")

    def set_sim_state(self, value):
        raise NotImplementedError(
            f"{type(self).__name__}.set_sim_state cannot restore lifecycle/RNG; use set_state(full_state)"
        )

    def _reset(self, seed=None, options=None):
        self.draw_reset_values(seed, options)
        state = self._simulator.reset(seed=seed, options=options)
        self._sync_authoritative_state(state)
        return state

    def get_state(self):
        self._check_open("get_state")
        return self._simulator.get_state()

    def _set_state(self, state):
        self._simulator.set_state(state)
        self._sync_authoritative_state(state)
        self._adopt_physics_state(state)

    def _step_pipeline(self) -> StepPipeline | None:
        return step_pipeline(self._simulator)

    def _stack_states(self, states):
        """Stack the States of a step sequence; the GPU simulator stacks its own States with one copy."""
        from ..._core.stepping import _stack_states

        stack = getattr(self._simulator, "stack_states", None)
        stacked = None if stack is None else stack(states)
        return _stack_states(states) if stacked is None else stacked

    def _step(self, actions, *, active=None, capture_state=True):
        self._check_open("step")
        result = self._simulator.step(actions, active=active, capture_state=capture_state)
        # The rows follow the simulator only when they are read.
        if not getattr(self._simulator, "writes_render_state", False):
            self._rows_stale = True
        return result

    def _host_step(self, actions, move):
        """One action without frames: the result from the simulator's arrays in one pass, or None.

        A CPU simulator gives host arrays that ``move`` copies into the result. The CUDA simulator replays its step as
        one CUDA graph and builds the result from one copy of the graph's buffer.
        """
        self._check_open("step")
        simulator = self._simulator
        if self.device.type == "cpu":
            leaves = getattr(simulator, "host_leaves", None)
            got = None if leaves is None else leaves(actions, move.needs_state)
            if got is None:
                return None
            self._rows_stale = True
            return move(got)[0]
        result = getattr(simulator, "step_result", None)
        if result is None:
            return None
        return result(actions, move.sequence, move.state_indices, move.final_state)

    def _advance_without_snapshot(self, actions, *, active=None):
        # The CUDA simulator copies its whole State with the outputs either way; a later snapshot costs more.
        capture = getattr(self._simulator, "writes_render_state", False)
        return self._step(actions, active=active, capture_state=capture)

    def _close(self):
        if hasattr(self, "_simulator"):
            self._simulator.close()

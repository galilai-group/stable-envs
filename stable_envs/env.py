"""The ``Env`` base class: batched simulators with restorable state and state-driven rendering."""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from tensordict import TensorDict

from ._core import dynamics as _dynamics
from ._core.config import get_config as _get_config
from ._core.config import log as _log
from ._core.seeding import per_row, row_seed, row_seed_list
from ._core.style import StyleTensor
from ._core.tensordicts import splice_rows
from .spaces import Dict as VariationDict
from .specs import CompositeSpec, Spec

if TYPE_CHECKING:
    from .render.scene import Scene2D

#: Full simulator state is a TensorDict with entity-grouped keys and batch size [num_envs].
State = TensorDict

#: Step results always contain final state; task outputs exist only where the family defines them.
StepResult = TensorDict

#: Variation accepts leaf overrides or a flat/batched compiled configuration row.
VariationLike = Mapping[str, Any] | torch.Tensor | np.ndarray

_MAX_LISTED = 8


@functools.cache
def _log_auto_cpu() -> None:
    _log("INFO", "No CUDA device is available, so device='auto' chose the CPU. Pass device='cuda' to require a GPU.")


def require_contiguous_out(owner: str, out) -> None:
    """Raise ValueError unless ``out`` is None or a contiguous uint8 buffer.

    Args:
        owner: The caller named in the error message, such as ``"CartPole.render"``.
        out: The buffer to check, or None.
    """
    if out is None:
        return
    if torch.is_tensor(out):
        ok = out.is_contiguous()
    else:  # NumPy reshape may copy a strided destination.
        flags = getattr(out, "flags", None)
        ok = flags is None or bool(flags["C_CONTIGUOUS"])
    dtype = getattr(out, "dtype", None)
    if dtype is not None and dtype not in (torch.uint8, np.dtype(np.uint8)):
        raise ValueError(f"{owner}: `out` must be uint8, got {dtype}.")
    if ok:
        return
    raise ValueError(
        f"{owner}: `out` must be contiguous; the renderer writes through a flat view of it. "
        f"`buf[:, t]` of a (B, T, H, W, 3) buffer is strided: assign instead "
        f"(`buf[:, t] = env.render(states)`), or render into `buf[t]` of a (T, B, H, W, 3) buffer."
    )


def _guard_render_out(fn):
    """Validate output buffers and compact input rows before a subclass renders."""

    @functools.wraps(fn)
    def render(self, *args, **kw):
        out = kw.get("out", args[5] if len(args) > 5 else None)
        if out is not None:
            require_contiguous_out(f"{type(self).__name__}.render", out)
        if args:
            args = (render_states_arg(self, args[0]), *args[1:])
        else:
            kw["states"] = render_states_arg(self, kw.get("states"))
        return fn(self, *args, **kw)

    render._se_out_guarded = True
    return render


def _as_state_tensor(owner: str, states) -> torch.Tensor:
    """Convert array-like input to a tensor, keeping the dtype that validation inspects."""
    if isinstance(states, Mapping):
        raise TypeError(
            f"{owner}: got a {type(states).__name__}, not an array of states. A TrajectoryDataset "
            f"batch is a dict: pass batch['states'], which is (B, window, state_dim)."
        )
    if torch.is_tensor(states):
        return states
    if (
        isinstance(states, (list, tuple))
        and len(states)
        and all(torch.is_tensor(x) or isinstance(x, np.ndarray) for x in states)
    ):
        parts = [torch.as_tensor(x if torch.is_tensor(x) else np.asarray(x)) for x in states]
        # TensorDataset loaders wrap a batch in a one-element list; only longer lists are stacked.
        return parts[0] if len(parts) == 1 else torch.stack(parts)
    try:
        return torch.as_tensor(states)
    except Exception as e:  # noqa: BLE001 — re-raised with the fix
        raise TypeError(
            f"{owner}: could not read {type(states).__name__} as an array of states ({e}). Pass a "
            f"(batch, state_dim) float array: a torch tensor, a numpy array, or anything "
            f"torch.as_tensor accepts."
        ) from e


def _nonfinite_report(s: torch.Tensor, names: tuple[str, ...]) -> str | None:
    """Describe nonfinite rows and named columns, or return None when all values are finite."""
    if s.device.type == "cpu" and s.dtype in (torch.float32, torch.float64) and np.isfinite(s.detach().numpy()).all():
        return None
    bad = ~torch.isfinite(s)
    if not bool(bad.any()):
        return None
    rows = torch.nonzero(bad.any(1), as_tuple=False).flatten().tolist()
    cols = torch.nonzero(bad.any(0), as_tuple=False).flatten().tolist()
    named = [f"{names[c]} (column {c})" if c < len(names) else f"column {c}" for c in cols[:_MAX_LISTED]]
    kinds = []
    if bool(torch.isnan(s).any()):
        kinds.append("NaN")
    if bool(torch.isinf(s).any()):
        kinds.append("inf")
    more_r = f" and {len(rows) - _MAX_LISTED} more" if len(rows) > _MAX_LISTED else ""
    more_c = f" and {len(cols) - _MAX_LISTED} more" if len(cols) > _MAX_LISTED else ""
    return (
        f"{len(rows)} of {s.shape[0]} state(s) hold {'/'.join(kinds)}: "
        f"row(s) {rows[:_MAX_LISTED]}{more_r}, in {', '.join(named)}{more_c}"
    )


def _keyed(fields) -> dict:
    return {tuple(k) if isinstance(k, (tuple, list)) else (k,): v for k, v in (fields or {}).items()}


def _as_field(value, dtype: torch.dtype) -> torch.Tensor:
    """Read a tensor as is; convert other array-likes straight to ``dtype`` so no precision is lost."""
    return value if torch.is_tensor(value) else torch.as_tensor(value, dtype=dtype)


def check_drawn_fields(state, fields, dtypes: Mapping | None = None) -> None:
    """Check the ``(key, width)`` fields of a full State that a renderer reads.

    Check presence, shape, finite values and, for keys in ``dtypes``, the dtype. The finite-value
    check of all fields uses one host synchronization; the per-field pass only names the culprit.
    """
    if not isinstance(state, TensorDict):
        raise TypeError("Expected full State (TensorDict); compact RenderState rows cannot restore dynamics")
    if len(state.batch_size) != 1:
        raise ValueError(f"Expected State batch [N], got {list(state.batch_size)}")
    values = []
    for key, width in fields:
        value = state.get(key, None)
        if not torch.is_tensor(value):
            raise ValueError(f"State is missing {'.'.join(key)}, which the renderer draws")
        if value.shape != (*state.batch_size, width):
            raise ValueError(f"State field {'.'.join(key)} has invalid shape {tuple(value.shape)}")
        if dtypes is not None and key in dtypes and value.dtype != dtypes[key]:
            raise ValueError(f"State field {'.'.join(key)} has dtype {value.dtype}; expected {dtypes[key]}")
        values.append((key, value))
    if values and not bool(torch.stack([torch.isfinite(v).all() for _, v in values]).all()):
        for key, value in values:
            if not torch.isfinite(value).all():
                raise ValueError(f"State field {'.'.join(key)} contains non-finite values")


def render_states_arg(env, states) -> torch.Tensor:
    """Resolve private renderer input to live rows or a validated compact projection.

    CUDA tensors skip the nonfinite scan to avoid a host synchronization. Array inputs are scanned
    before transfer; full state inputs use the layout projection. Rows that ``Env.render`` checked
    for this call pass through unchanged.

    Args:
        env: The environment that renders.
        states: Compact rows, a full state, or None for the live state.
    """
    env._check_open("render")
    if states is not None and states is env._checked_rows:
        return states
    if states is None:
        return env._get_render_state()
    if isinstance(states, TensorDict):
        return env._pack_render_state(states)
    scan = not (torch.is_tensor(states) and states.device.type == "cuda")
    return check_states(env, states, f"{type(env).__name__}.render", leading=True, scan=scan)


def _split_appearance(variation: VariationLike | None, style):
    """Separate mapping overrides from compiled appearance rows; reject conflicting rows."""
    if variation is not None and not isinstance(variation, Mapping):
        if style is not None:
            raise TypeError("pass appearance as variation= (dict or row), not both a row and style=")
        return None, variation
    return variation, style


def _names_phrase(names: tuple[str, ...], limit: int = 8) -> str:
    if not names:
        return ""
    shown = ", ".join(names[:limit]) + (", ..." if len(names) > limit else "")
    return f" ({shown})"


def check_states(
    env, states, owner: str | None = None, leading: bool = False, scan: bool = True, move: bool = True
) -> torch.Tensor:
    """Validate compact renderer rows and return them as float32 with the input's shape.

    Args:
        env: Environment whose ``state_dim`` and ``state_names`` describe a row.
        states: ``(B, state_dim)`` rows, or a flat array of whole rows.
        owner: Name used in error messages (``"<Class>.set_state"`` if None).
        leading: Accept extra leading axes.
        scan: Refuse NaN and infinite values.
        move: Move the result to ``env.device``.

    Raises:
        TypeError: If ``states`` is a mapping or can't be read as an array.
        ValueError: If ``states`` has the wrong shape, looks like image pixels, is empty, or holds
            non-finite values while ``scan`` is set.
    """
    owner = owner or f"{type(env).__name__}.set_state"
    D = int(env.state_dim)
    names = tuple(getattr(env, "state_names", ()) or ())
    raw = _as_state_tensor(owner, states)
    shape = tuple(raw.shape)
    dt = str(raw.dtype).replace("torch.", "")

    if raw.ndim == 0:
        raise ValueError(
            f"{owner}: got a scalar. A state is {D} number(s)"
            f"{_names_phrase(names)}, and a batch of them is (batch, {D})."
        )

    # Identify images before rank validation, including uint8 images whose width matches state_dim.
    if raw.ndim >= 3 and (raw.dtype == torch.uint8 or (shape[-1] in (1, 3, 4) and shape[-1] != D)):
        cast = (
            " If these really are states stored as uint8, say so: states.astype('float32')."
            if raw.dtype == torch.uint8
            else ""
        )
        raise ValueError(
            f"{owner}: expected states shaped (batch, {D}); got apparent FRAMES "
            f"with shape {shape} and dtype {dt}. Supply state coordinates"
            f"{_names_phrase(names, 6)}, not image pixels.{cast}"
        )

    if raw.ndim > 2 and not leading:
        raise ValueError(
            f"{owner}: states are 2-D (batch, {D}); got {raw.ndim} axes: {shape}. "
            f"For a state corpus with time or trajectory axes, explicitly reshape to (-1, {D}) "
            "and construct an environment with that batch size. Image pixels are not State."
        )

    if raw.ndim >= 2 and shape[-1] != D:
        raise ValueError(
            f"{owner}: {type(env).__name__} expects state_dim {D}, got {shape[-1]} "
            f"(shape {shape}, dtype {dt}). Each state has {D} coordinates"
            f"{_names_phrase(names, 12)}. Check env.state_names / env.describe()."
        )

    if raw.ndim == 1 and raw.numel() % D:
        raise ValueError(
            f"{owner}: a flat input must be a whole number of {D}-wide states, and {raw.numel()} is "
            f"not a multiple of {D} (input shape {shape}, dtype {dt}). One state is {D} number(s)"
            f"{_names_phrase(names, 12)}; a batch is (batch, {D})."
        )

    if raw.numel() == 0:
        raise ValueError(
            f"{owner}: no states to render (input shape {shape}); check the sampler or the slice that produced them."
        )

    if scan:
        bad = _nonfinite_report(raw.reshape(-1, D), names)
        if bad:
            raise ValueError(
                f"{owner}: {bad}. Renderers draw non-finite states without error, so they are "
                f"refused; check the step that produced these states."
            )
    raw = raw.detach() if torch.is_tensor(raw) else raw
    return raw.to(device=env.device, dtype=torch.float32) if move else raw.to(dtype=torch.float32)


#: A ``visual_fidelity`` record states how the agreement with the source was measured.
REQUIRED_VISUAL_FIDELITY = ("measured_at",)

#: Per-frame MSE against the source over pixels and channels on the 0-255 scale: the mean, the 95th
#: percentile and the worst frame of one seeded draw.
VISUAL_FIDELITY_MSE = ("mse_mean", "mse_p95", "mse_max")

#: Source dependency versions bind reference evidence; mismatches block its acceptance.
#: Candidate implementation versions belong in measured_with instead.
REFERENCE_VERSIONS_KEY = "reference_versions"

#: Candidate package versions record measurement provenance without pinning acceptance to them.
MEASURED_WITH_KEY = "measured_with"


def reference_versions_of(cls) -> dict[str, str]:
    """Return the declared source package versions, or an empty dict."""
    out = dict(getattr(cls, REFERENCE_VERSIONS_KEY, {}) or {})
    out.update((getattr(cls, "visual_fidelity", {}) or {}).get(REFERENCE_VERSIONS_KEY) or {})
    return out


def _check_reference_versions_shape(cls, where: str, rv) -> None:
    if rv is None:
        return
    if not isinstance(rv, dict) or not rv:
        raise ValueError(
            f"{cls.__name__}: {where} must be a non-empty dict of package -> exact version string, "
            f"got {rv!r}. An empty or non-dict value declares nothing; leave the field out instead."
        )
    for k, v in rv.items():
        if not (isinstance(k, str) and k and isinstance(v, str) and v.strip()):
            raise ValueError(
                f"{cls.__name__}: {where}[{k!r}] = {v!r}; every entry is a package name mapped to the "
                f"exact version string the declaration was measured against (e.g. 'mujoco': "
                f"'3.11.0'), so the certifier can compare it with what the measuring interpreter "
                f"recorded."
            )


def _row_mask(env, rows, where: str) -> torch.Tensor:
    """The ``(num_envs,)`` CPU bool mask of ``rows``, a bool mask or a sequence of row indices."""
    if torch.is_tensor(rows):
        rows = rows.detach().cpu().numpy()
    rows = np.asarray(rows)
    if rows.dtype == np.bool_:
        if rows.shape != (env.B,):
            raise ValueError(f"{where}: a rows mask needs shape ({env.B},), got {rows.shape}")
        return torch.from_numpy(rows.copy())
    if rows.ndim != 1 or (rows.size and not np.issubdtype(rows.dtype, np.integer)):
        raise ValueError(f"{where}: rows must be a ({env.B},) bool mask or a sequence of row indices")
    if rows.size and (rows.min() < 0 or rows.max() >= env.B):
        raise ValueError(f"{where}: row indices must be in [0, {env.B}), got {rows.tolist()}")
    mask = torch.zeros(env.B, dtype=torch.bool)
    mask[torch.from_numpy(rows.astype(np.int64))] = True
    return mask


def _row_seeds(env, seed, where: str) -> list[int | None]:
    """The checked per-row seeds: ``num_envs`` entries, each None or an int in ``[0, env.row_seed_limit)``."""
    entries = seed.tolist() if isinstance(seed, (np.ndarray, torch.Tensor)) else list(seed)
    if len(entries) != env.B:
        raise ValueError(f"{where}: seed needs one entry per row ({env.B}), got {len(entries)}")
    for entry in entries:
        if entry is not None and (
            isinstance(entry, (bool, np.bool_))
            or not isinstance(entry, (int, np.integer))
            or not 0 <= entry < env.row_seed_limit
        ):
            raise ValueError(f"{where}: a row seed must be None or an int in [0, {env.row_seed_limit}), got {entry!r}")
    return [None if entry is None else int(entry) for entry in entries]


#: Entropy words that tag a sampled variation leaf of a ``row_seeds`` class.
_VARIATION_TAG = (0x76617269, 0x6174696F)


def _check_seed_form(seed, where: str) -> None:
    """Refuse a seed that is neither None, an int, nor a sequence of per-row seeds."""
    if isinstance(seed, (bool, np.bool_, float, np.floating)) or (
        isinstance(seed, (np.ndarray, torch.Tensor)) and seed.ndim != 1
    ):
        raise ValueError(f"{where}: seed must be None, an int or one seed for each row, got {seed!r}")


@dataclass(frozen=True)
class ResetLeaf:
    """A state value ``reset`` samples, takes from ``variation_values``, or leaves at ``default``.

    ``sampled`` leaves are drawn when the options name no ``"variation"`` list.
    """

    path: str
    default: tuple[float, ...]
    sampled: bool = True
    sampleable: bool = True
    dtype: str = "float32"


def _instance_value(value, instance: int, batch: int, width: int) -> np.ndarray:
    v = np.asarray(value)
    if v.size == width:
        return v.reshape(width).copy()
    if v.size == batch * width:
        return v.reshape(batch, width)[instance].copy()
    raise ValueError(
        f"expected {width} value(s) shared by the batch or ({batch}, {width}) per environment, got {v.shape}"
    )


class Env:
    """Base class for a batch of simulators with restorable state and state-driven rendering.

    One instance runs ``num_envs`` environments, one per batch row, and the tensors it returns
    live on ``device``. Use it as a context manager, or call ``close``, to release workers and
    GPU buffers.
    """

    name: str = ""
    family: str = ""
    domain: str = ""
    #: Width and labels of the private compact renderer projection.
    state_dim: int = 0
    state_names: tuple[str, ...] = ()
    requires_cuda: bool = False
    default_size: int = 96
    #: The only ``size`` the class draws, which is the size the source library draws; None draws any size.
    native_size: int | None = None
    #: ``/``-joined State key prefixes of solver caches, such as contact warm starts, that each simulation backend
    #: writes its own way: they seed the next solve and are not part of the comparable physical state.
    state_solver_caches: tuple[str, ...] = ()
    #: ``(saved, loaded)`` simulation backend pairs whose States don't resume within tolerance on the other backend.
    #: ``set_state`` doesn't refuse them yet (issue #63); the cross-backend State check expects them to fail.
    state_backend_mismatches: frozenset[tuple[str, str]] = frozenset()
    #: Most rows that ``FrameLoader`` draws in one ``render`` call: a batch size at which the family's render rate
    #: no longer grows. Free device memory can lower it.
    render_ahead_rows: int = 1024
    reference_id: str | None = None
    #: Variation leaves that change dynamics and must be excluded from appearance-only checks.
    dynamics_variation_leaves: frozenset[str] = frozenset()
    #: Variation leaves the source declares but never draws; appearance checks skip them too.
    undrawn_variation_leaves: frozenset[str] = frozenset()
    #: Measured agreement with the upstream renderer and its measurement setup; empty when not measured.
    visual_fidelity: dict[str, Any] = {}
    #: Where and why frames differ from the upstream renderer when ``visual_fidelity`` is declared.
    visual_note: str = ""
    #: Source package versions the comparison with the source used; ``visual_fidelity`` can also carry them.
    reference_versions: dict[str, str] = {}

    #: Entries are (key_path, width, render_offset[, public_dtype]); None offsets denote hidden fields.
    #: Hidden fields must be supplied by the simulator, not reconstructed from compact rows.
    state_layout: tuple[tuple, ...] = ()

    reset_leaves: tuple[ResetLeaf, ...] = ()
    #: Returns a fresh distribution tree for ``reset_leaves``; reset seeds it with ``seed + instance``.
    reset_tree_factory = None
    #: Variation leaves ``reset`` accepts in ``options["variation_values"]`` for that episode.
    reset_value_paths: frozenset[str] = frozenset()
    #: Variation leaves ``reset`` samples per environment when named in ``options["variation"]``.
    reset_sample_paths: frozenset[str] = frozenset()
    #: Keys ``reset`` accepts in ``options`` beside ``"variation"`` and ``"variation_values"``.
    extra_reset_options: tuple[str, ...] = ()
    #: Whether ``_reset`` takes one seed for each row, a ``(num_envs,)`` int64 array, and seeds row ``i`` with
    #: ``seed[i]``; an int seed then gives row ``i`` the seed ``seed + i``.
    row_seeds: bool = False
    #: The bound (exclusive) of one row seed of a ``row_seeds`` class.
    row_seed_limit: int = 2**63
    #: ``/``-joined State key paths whose second axis grows with the episode, such as an action history. A copy of
    #: some rows zero-pads these leaves to the wider of the two States.
    state_history_leaves: tuple[str, ...] = ()
    #: ``{device type: BackendPair("cpu", <device renderer>, min_rows)}`` of a class with a CPU and a GPU renderer, with a
    #: ``"cpu"`` entry: on a device whose two renderers differ, a batch of fewer than ``min_rows`` frames draws with the CPU
    #: renderer and moves to the device in one copy. None draws every batch with the renderer of the device.
    render_backends: Mapping[str, Any] | None = None
    #: The rows ``render`` checked for the call in progress; ``_render`` does not check them again.
    _checked_rows: torch.Tensor | None = None

    def __init__(
        self,
        num_envs: int = 1,
        size: int | None = None,
        supersample: int = 1,
        device: str | None = None,
        backend: str = "auto",
        seed: int = 0,
    ):
        """Create a batch of ``num_envs`` environments.

        Families add their own keywords, such as ``simulation_backend``.

        Args:
            num_envs: Batch size ``B``.
            size: Frame height and width in pixels (``default_size`` if None). Some families draw a
                fixed frame, so ``frame_spec`` has the exact shape.
            supersample: Samples per pixel along each axis.
            device: Output device (the global ``default_device`` if None); ``"auto"`` picks CUDA when
                available. Where physics runs depends on the family.
            backend: Renderer backend; ``"auto"`` lets the family choose.
            seed: Seed of the environment's sampler.

        Raises:
            ValueError: If the class requires CUDA and ``device`` is not a CUDA device.
        """
        from . import tuning

        tuning.refresh()
        device = self.resolve_device(device)
        if self.requires_cuda and not str(device).startswith("cuda"):
            raise ValueError(
                f"{type(self).__name__} requires CUDA; got device={device!r}. "
                "This environment has no CPU backend and will not fall back silently."
            )
        self.B = int(num_envs)
        self.size = int(size or self.default_size)
        self.ss = int(supersample)
        self.device = torch.device(device)
        self.backend = backend
        self.rng = np.random.default_rng(seed)
        self.variation_space: VariationDict = self.make_variation_space()
        self._render_state = torch.zeros(self.B, self.state_dim, device=self.device, dtype=torch.float32)
        # Track valid rows separately while keeping renderer buffer addresses stable.
        self._live_rows = self.B
        self._style = StyleTensor.from_space(self.variation_space, self.B, device=self.device)
        self._default_style = self._style
        self._default_physics = None
        self._variation_is_default = True
        # Explicit close controls resource lifetime; no finalizer is required.
        self._closed = False
        self._seed = int(seed)
        _log(
            "DEBUG",
            f"Built {type(self).__name__}: num_envs={self.B}, size={self.size}, device={self.device}, "
            f"backend={self.backend!r}.",
        )

    @staticmethod
    def resolve_device(device: str | None) -> str:
        """Resolve None to the global default device and ``"auto"`` to ``"cuda"`` or ``"cpu"``.

        Args:
            device: A device string, ``"auto"``, or None for the global ``default_device``.

        Returns:
            The device string to use, such as ``"cpu"`` or ``"cuda:0"``.
        """
        if device is None:
            device = _get_config()["default_device"] or "auto"
        device = str(device)
        if device == "auto":
            resolved = "cuda" if torch.cuda.is_available() else "cpu"
            _log("DEBUG", f"Resolved device 'auto' to {resolved!r}.")
            if resolved == "cpu":
                _log_auto_cpu()
            return resolved
        return device

    @property
    def class_name(self) -> str:
        """Python class name, which is also the registry key."""
        return type(self).__name__

    @property
    def id(self) -> str:
        """Stable environment slug, distinct from its Python class name."""
        return self.name or type(self).__name__

    @property
    def render_state_dim(self) -> int:
        """Width of the private float32 renderer projection, which may omit simulator fields."""
        return int(self.state_dim)

    @property
    def render_state_names(self) -> tuple[str, ...]:
        """Column labels of the private renderer projection."""
        return tuple(self.state_names)

    def __init_subclass__(cls, **kw):
        """Wrap each new ``_render`` override with shared input and output-buffer validation."""
        super().__init_subclass__(**kw)
        fn = cls.__dict__.get("_render")
        if fn is not None and not getattr(fn, "_se_out_guarded", False):
            cls._render = _guard_render_out(fn)

    def make_variation_space(self) -> VariationDict:
        """Return the family's ``spaces.Dict`` of variation leaves; the constructor calls this hook once."""
        raise NotImplementedError

    def scene(self, states: torch.Tensor, variation: VariationLike | None = None, style=None) -> Scene2D:
        """Build a ``Scene2D`` from ``(B, render_state_dim)`` compact rows.

        Primitive renderers implement this hook; other backends override ``_render``.

        Args:
            states: Compact float32 rows.
            variation: Leaf overrides or a compiled variation row for this call.
            style: Internal form of a compiled row; pass ``variation`` instead.
        """
        raise NotImplementedError(f"{type(self).__name__} does not build a Scene2D; it must override render() instead")

    def sample_states(self, batch: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample ``(batch, state_dim)`` compact renderer rows as a NumPy array.

        The rows feed renderer tests and benchmarks. They aren't full state, so ``set_state`` rejects them.

        Args:
            batch: Number of rows.
            rng: NumPy generator (the environment's own if None).
        """
        raise NotImplementedError

    def _require_state(self, operation: str) -> None:
        self._check_open(operation)
        if not self.has_dynamics:
            _dynamics.no_dynamics(self, operation)

    def _validate_state(self, state: State, *, batch: int | None = None) -> None:
        if not isinstance(state, TensorDict):
            raise TypeError("Expected full State (TensorDict); compact RenderState rows cannot restore dynamics")
        if len(state.batch_size) != 1 or (batch is not None and state.batch_size != torch.Size([batch])):
            raise ValueError(f"Expected State batch [{batch or 'N'}], got {list(state.batch_size)}")
        present = {(k,) if isinstance(k, str) else tuple(k) for k in state.keys(include_nested=True, leaves_only=True)}
        values = []
        for key, width, _, _ in self._state_plan():
            if key not in present:
                raise ValueError(f"Full State is missing {'.'.join(key)}; a render projection is not restorable")
            value = state[key]
            if value.shape != (*state.batch_size, width):
                raise ValueError(f"State field {'.'.join(key)} has invalid shape {tuple(value.shape)}")
            values.append((key, value))
        # One host synchronization for the whole state; the per-field pass only names the culprit.
        if values and not bool(torch.stack([torch.isfinite(v).all() for _, v in values]).all()):
            for key, value in values:
                if not torch.isfinite(value).all():
                    raise ValueError(f"State field {'.'.join(key)} contains non-finite values")

    def _drawn_fields(self) -> tuple[tuple[tuple[str, ...], int], ...]:
        """Return ``(key, width)`` for each State field the renderer reads.

        The default is every field with a render offset. A family whose renderer also reads a
        hidden field adds it here.
        """
        return tuple((key, width) for key, width, off, _ in self._state_plan() if off is not None)

    def _validate_render_state(self, state: State) -> None:
        """Check the State fields that ``render`` reads, with at most one host synchronization.

        ``set_state`` checks the fields that only restore dynamics. A family that overrides
        ``_validate_state`` and not this method keeps its full check here, because that check
        can contain range checks on drawn fields.
        """
        if type(self)._validate_state is not Env._validate_state:
            self._validate_state(state)
            return
        check_drawn_fields(state, self._drawn_fields())

    def set_state(self, state: State, *, rows=None) -> None:
        """Restore a full state with ``num_envs`` rows under the current variation.

        The state is copied in, so later changes to ``state`` don't reach the environment. With ``rows``, only the
        selected rows of ``state`` are copied in: a selected row then equals that row after ``set_state(state)``,
        and the other rows keep their state bit for bit, up to the zero padding of ``state_history_leaves`` and the
        slots of a solver cache that the family sizes for its rows (see ``_splice_states``). A selection of no row
        changes nothing.

        Args:
            state: A full state from ``get_state``, ``reset`` or ``step``, with batch size ``(num_envs,)``.
            rows: None for every row, or a ``(num_envs,)`` bool mask or a sequence of row indices.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If the environment has no dynamics.
            TypeError: If ``state`` is not a TensorDict, such as compact renderer rows.
            ValueError: If the batch size is not ``(num_envs,)``, a field is missing, misshaped or non-finite, or
                ``rows`` doesn't match ``num_envs``.
        """
        self._check_open("set_state")
        if rows is not None:
            where = f"{type(self).__name__}.set_state"
            mask = _row_mask(self, rows, where)
            if not bool(mask.all()):
                if not isinstance(state, TensorDict):
                    raise TypeError(
                        f"{where}: expected full State (TensorDict); compact RenderState rows cannot restore dynamics"
                    )
                if state.batch_size != torch.Size([self.B]):
                    raise ValueError(f"{where}: expected State batch [{self.B}], got {list(state.batch_size)}")
                live = self.get_state()
                given, kept = set(state.keys(True, True)), set(live.keys(True, True))
                if given != kept:
                    names = sorted("/".join((k,) if isinstance(k, str) else k) for k in given ^ kept)
                    raise ValueError(f"{where}: the State fields differ from the live State: {names}")
                if not bool(mask.any()):
                    return
                state = self._splice_states(mask, state, live)
        self._set_state(state)

    def _splice_states(self, rows: torch.Tensor, fresh: State, kept: State) -> State:
        """A State with the batch ``rows`` (a bool mask) of ``fresh`` and the other rows of ``kept``.

        A family overrides this hook when the width of a State field depends on the rows, such as a contact cache
        sized for the body shapes of the batch.
        """
        return splice_rows(rows, fresh, kept, self.state_history_leaves)

    def _set_state(self, state: State) -> None:
        """Restore every row from a full state; a family overrides this hook, not ``set_state``."""
        self._require_state("set_state")
        self._validate_state(state, batch=self.B)
        self._restore_state(state)
        self._live_rows = self.B

    def _restore_state(self, state: State) -> None:
        if any(offset is None for _, _, offset in self._layout()):
            raise NotImplementedError(f"{type(self).__name__} must restore its hidden simulator fields")
        self._set_render_state(self._pack_render_state(state))

    @property
    def state(self) -> State:
        """Independent full state snapshot, the same as ``get_state()``."""
        return self.get_state()

    def set_task(self, rows, seed=None, options=None) -> State:
        """Give ``rows`` a new task mid-episode, drawn as the upstream library draws it, and return the State.

        Each selected row draws on its own, so the result of a row does not depend on the other rows. The other
        rows do not change.

        Args:
            rows: A ``(num_envs,)`` bool mask or a sequence of row indices.
            seed: None, or one entry per selected row in the order of ``rows`` (ascending for a mask): None draws
                from the row's own generator, as the upstream library does, and an integer draws from a generator
                seeded with it.
            options: Task options of the family, for every selected row.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If the class has no task to change.
            ValueError: If ``rows``, ``seed`` or ``options`` is invalid.
        """
        self._check_open("set_task")
        raise NotImplementedError(f"{type(self).__name__}.set_task: this class has no task that set_task changes.")

    def goal_render_state(self, state: State):
        """Return the goal frame of each batch row of ``state`` in a form that ``render`` draws.

        The goal frame is the scene with its bodies at the goal, as the upstream library draws its goal image.
        The result is a RenderState or compact rows: ``render`` draws it, and ``set_state`` refuses it. The method
        does not change ``state`` or the environment.

        Args:
            state: A full state from ``get_state``, ``reset`` or ``step``, with batch size ``(N,)``.

        Returns:
            A RenderState with batch size ``(N,)``, or ``(N, state_dim)`` compact rows.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If the class has no goal configuration.
            TypeError: If ``state`` is not a full state of the class.
        """
        self._check_open("goal_render_state")
        raise NotImplementedError(
            f"{type(self).__name__}.goal_render_state: this class has no goal configuration that a state can draw."
        )

    def source_info(self, state: State) -> TensorDict:
        """Return the info dict that the upstream library gives for each batch row of ``state``.

        The keys are the upstream keys, such as ``"proprio/joint_pos"``. An upstream value of shape ``S`` is a
        ``(N, *S)`` tensor on ``device``. The method reads only ``state``: it does not change the environment.
        ``snv.info(name)`` is a different function: it returns the registry metadata of a class.

        Args:
            state: A full state from ``get_state``, ``reset`` or ``step``, with batch size ``(N,)``.

        Returns:
            A TensorDict with batch size ``(N,)``.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If the class does not compute the upstream info from a state.
            TypeError: If ``state`` is not a TensorDict State of the class.
            ValueError: If a field of ``state`` is missing, misshaped or non-finite.
        """
        self._check_open("source_info")
        raise NotImplementedError(
            f"{type(self).__name__}.source_info: this class does not compute the upstream info from a state. "
            "Read state fields with snv.get_field, or the task outputs of step."
        )

    def render(self, x=None, **kwargs) -> torch.Tensor:
        """Draw uint8 RGB frames without advancing the simulation.

        A full state draws with its own appearance. Compact rows draw with the current variation,
        or with ``variation=`` for this call only. A form that the family cannot draw raises an
        error that names the forms it accepts.

        Args:
            x: None for the frames of the live environments; a full state from ``get_state``,
                ``reset`` or ``step``, with batch size ``(N,)``; compact rows ``(N, state_dim)``, NumPy
                or Torch, as ``sample_states`` returns them; or a RenderState from ``to_render_state``,
                for families that have it.
            **kwargs: Renderer options. Most families accept ``size``, ``supersample``, ``variation``
                and ``out``, a contiguous ``(N, H, W, 3)`` uint8 buffer to fill.

        Returns:
            ``(N, H, W, 3)`` uint8 frames on ``device``; ``(H, W)`` follows ``frame_spec`` unless
            ``size`` is passed.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If ``x`` is None and the environment has no dynamics.
            TypeError: If the family cannot draw the form of ``x``.
            ValueError: If a state field or row is missing, misshaped or non-finite, or ``out`` is
                not a contiguous uint8 buffer.
        """
        self._check_open("render")
        if x is None or isinstance(x, TensorDict):
            return self._render_state_input(x, **kwargs)
        return self._render_checked(self._check_render_rows(x), **kwargs)

    def _render_state_input(self, state: State | None, **kwargs) -> torch.Tensor:
        """Draw a full State, or the live State when ``state`` is None."""
        state = self.get_state() if state is None else state
        self._validate_render_state(state)
        return self._render_checked(self._pack_render_state(state), **kwargs)

    def _render_checked(self, rows: torch.Tensor, **kwargs) -> torch.Tensor:
        """Draw rows that are already checked, so that ``_render`` does not scan them again."""
        self._checked_rows = rows
        try:
            return self._render(rows, **kwargs)
        finally:
            self._checked_rows = None

    def _rows_unsupported(self) -> str | None:
        """Why ``render`` refuses compact rows, or None when the family draws them."""
        if int(self.state_dim) == 0:
            return f"{type(self).__name__} has no compact rows (state_dim is 0)"
        return None

    def _render_forms(self) -> str:
        forms = ["None for the live frames", "a full State from get_state()"]
        if callable(getattr(self, "to_render_state", None)):
            forms.append("a RenderState from to_render_state()")
        if self._rows_unsupported() is None:
            forms.append(f"(B, {int(self.state_dim)}) rows as sample_states() returns them")
        return ", ".join(forms[:-1]) + " or " + forms[-1]

    def _check_render_rows(self, rows) -> torch.Tensor:
        """Check the shape, dtype, device and finite values of compact rows once."""
        reason = self._rows_unsupported()
        if reason is not None:
            raise TypeError(
                f"{type(self).__name__}.render: got {type(rows).__name__}; {reason}. "
                f"render accepts {self._render_forms()}."
            )
        owner = f"{type(self).__name__}.render"
        shape = rows.shape if isinstance(rows, (torch.Tensor, np.ndarray)) else None
        if self.device.type != "cpu" and shape and shape[-1] == self.state_dim > 0:
            if self._renders_on_host(math.prod(shape) // int(self.state_dim)):
                # The CPU renderer reads the rows on the host: they stay there, and the scan runs on the host.
                host = rows.cpu() if torch.is_tensor(rows) else rows
                return check_states(self, host, owner, leading=True, move=False)
        return check_states(self, rows, owner, leading=True)

    def _renders_on_host(self, rows: int) -> bool:
        """Whether ``rows`` frames on this device draw with the CPU renderer of the class."""
        return False

    def _get_render_state(self) -> torch.Tensor:
        """Return a view of live compact rows, excluding unused buffer capacity."""
        return self._render_state if self._live_rows == self.B else self._render_state[: self._live_rows]

    def _set_render_state(self, states, variation: VariationLike | None = None, style=None) -> Env:
        """Load compact rows for renderer tests; this does not restore full simulator state."""
        s = check_states(self, states, f"{type(self).__name__}.set_state").reshape(-1, self.state_dim)
        n = int(s.shape[0])
        if n > self.B:
            raise ValueError(
                f"{type(self).__name__}.set_state: this env holds {self.B} environment(s) and got {n} "
                f"states. A batch may be SHORTER than the env, but not longer. Build the env at this "
                f"batch, make({type(self).__name__!r}, num_envs={n}), or call env.render(states), "
                f"which takes any batch."
            )
        self._render_state[:n].copy_(s)
        self._live_rows = n
        var_dict, style_row = _split_appearance(variation, style)
        if style_row is not None:
            self.set_variation(style_row)
        elif var_dict:
            self.set_variation(var_dict)
        return self

    @torch.no_grad()
    def _render(
        self,
        states=None,
        size: int | None = None,
        supersample: int | None = None,
        variation: VariationLike | None = None,
        style=None,
        out=None,
    ) -> torch.Tensor:
        """Render ``(..., render_state_dim)`` rows to ``(..., H, W, 3)`` uint8 frames.

        ``variation`` accepts leaf overrides or a flat/batched compiled row. ``style``
        is the internal name for the compiled appearance; public callers use variation.
        """
        require_contiguous_out(f"{type(self).__name__}.render", out)
        # The base implementation validates directly; subclass overrides use the wrapper.
        s = render_states_arg(self, states)
        lead = tuple(s.shape[:-1])
        s = s.reshape(-1, self.state_dim)
        variation, style = _split_appearance(variation, style)
        sc = self.scene(s, variation, style)
        # Load the optional backend only when primitive rendering is requested.
        from . import tuning
        from .render.raster2d import render as render_scene

        tuning.on_render("raster2d", size or self.size, s.shape[0], self)

        img = render_scene(
            sc, size or self.size, supersample if supersample is not None else self.ss, backend=self.backend, out=out
        )
        return img.view(*lead, *img.shape[1:]) if lead else img

    @property
    def variation_dim(self) -> int:
        """Number of columns in a compiled variation row."""
        return self.variation_space.flat_dim

    @property
    def variation_names(self) -> list[str]:
        """Dotted leaf paths in compiled-row order; a vector leaf spans several columns."""
        return [p for p, _, _ in self.variation_space.flat_layout()]

    def default_variation(self) -> np.ndarray:
        """Return the declared default variation as a ``(variation_dim,)`` float32 NumPy row."""
        return self.variation_space.pack()

    def get_variation(self) -> torch.Tensor:
        """Return the installed variation, one float32 row per environment.

        This is the live buffer, so clone it before you change it.
        """
        return self._style.values

    def set_variation(self, variation: VariationLike | None = None, **overrides) -> torch.Tensor:
        """Install a variation and return it as ``get_variation`` does.

        Later ``reset`` calls restore it for every leaf their options don't name.

        Args:
            variation: A ``{dotted leaf path: value}`` dict, a compiled ``(variation_dim,)`` row for
                every environment or ``(num_envs, variation_dim)`` rows, or None for the defaults.
            **overrides: More ``{leaf path: value}`` entries, applied last.

        Returns:
            The installed ``(num_envs, variation_dim)`` float32 rows.

        Raises:
            KeyError: If a leaf path is unknown.
            ValueError: If a row or value has the wrong width or number of rows.
        """
        if isinstance(variation, dict):
            overrides = {**variation, **overrides}
            variation = None
        style = StyleTensor.from_space(
            self.variation_space, self._live_rows, device=self.device, values=variation, overrides=overrides or None
        )
        self._install_variation(style)
        self._default_style = self._style
        self._default_physics = getattr(self, "_physics_installed", None)
        self._variation_is_default = True
        return self._style.values

    def _install_variation(self, style: StyleTensor, exact: Mapping[str, Any] | None = None) -> None:
        self._style = style
        self._configure_variation(exact)

    def _put_back_variation(self, style: StyleTensor, is_default: bool) -> None:
        """Install a variation kept before a reset that raised, with its default flag."""
        self._install_variation(style)
        self._variation_is_default = is_default

    def _configure_variation(self, exact: Mapping[str, Any] | None = None) -> None:
        """Push the installed variation into the simulator; ``exact`` holds float64 physics values."""
        self._configure_physics(exact)

    def _restore_variation(self, overrides: Mapping[str, Any] | None = None) -> None:
        """Install the defaults, with ``overrides`` for this episode only."""
        if not overrides and self._variation_is_default:
            return
        style = self._default_style.for_batch(self.B, owner=f"{type(self).__name__}.reset")
        if overrides:
            style = StyleTensor.from_space(
                self.variation_space, self.B, device=self.device, values=style.values, overrides=dict(overrides)
            )
        exact = {path: overrides[path] for path in self.physics_variation_leaves if overrides and path in overrides}
        self._physics_installed = self._default_physics
        self._install_variation(style, exact or None)
        self._variation_is_default = not overrides

    def sample_variation(
        self, batch: int | None = None, paths=None, rng: np.random.Generator | None = None
    ) -> np.ndarray:
        """Sample ``(batch, variation_dim)`` float32 variation rows without installing them.

        Box leaves are uniform between their bounds and Discrete leaves uniform over ``start`` to ``start + n - 1``.

        Args:
            batch: Number of rows (``num_envs`` if None).
            paths: Dotted leaf paths to sample (all if None); other leaves keep their defaults.
            rng: NumPy generator (the environment's own if None).

        Returns:
            A ``(batch, variation_dim)`` float32 array; pass it to ``set_variation`` or ``render``.

        Raises:
            KeyError: If ``paths`` names an unknown leaf.
        """
        rng = rng or self.rng
        B = int(batch or self.B)
        if paths is not None:
            known = [p for p, _, _ in self.variation_space.flat_layout()]
            unknown = [p for p in paths if p not in known]
            if unknown:
                raise KeyError(
                    f"{type(self).__name__}.sample_variation: unknown variation path(s) {unknown}. "
                    f"Known paths: {known}"
                )
        out = np.tile(self.default_variation(), (B, 1))
        for path, off, w in self.variation_space.flat_layout():
            if paths is not None and path not in paths:
                continue
            node = self.variation_space
            for part in path.split("."):
                node = node[part]
            if hasattr(node, "low"):
                lo = np.broadcast_to(node.low, node.shape).astype(np.float64).reshape(-1)
                hi = np.broadcast_to(node.high, node.shape).astype(np.float64).reshape(-1)
                out[:, off : off + w] = rng.uniform(lo, hi, size=(B, w))
            elif hasattr(node, "n"):
                start = int(getattr(node, "start", 0))
                out[:, off : off + w] = rng.integers(start, start + int(node.n), size=(B, w))
        return out.astype(np.float32)

    @property
    def style_dim(self) -> int:
        """Internal appearance width; public callers use ``variation_dim``."""
        return self.variation_dim

    @property
    def style_names(self) -> list[str]:
        """Internal appearance paths; public callers use ``variation_names``."""
        return self.variation_names

    def default_style(self) -> np.ndarray:
        """Internal alias for default appearance; prefer ``default_variation``."""
        return self.default_variation()

    def get_style(self) -> torch.Tensor:
        """Internal appearance tensor; prefer ``get_variation``."""
        return self.get_variation()

    def set_style(self, style=None, **overrides) -> torch.Tensor:
        """Internal appearance setter; prefer ``set_variation``."""
        return self.set_variation(style, **overrides)

    def sample_style(self, batch: int | None = None, paths=None, rng: np.random.Generator | None = None) -> np.ndarray:
        """Internal appearance sampler; prefer ``sample_variation``."""
        return self.sample_variation(batch=batch, paths=paths, rng=rng)

    def resolve_style(
        self, style=None, variation: VariationLike | None = None, batch: int | None = None
    ) -> StyleTensor:
        """Compile appearance for a renderer batch.

        Shared appearance broadcasts; per-row appearance must match the batch size.
        Mapping overrides apply to the stored appearance without collapsing its rows.

        Args:
            style: Internal form of ``variation``; pass one or the other.
            variation: Leaf overrides or compiled rows (the installed variation if both are None).
            batch: Number of renderer rows (``num_envs`` if None).
        """
        B = int(self.B if batch is None else batch)
        variation, style = _split_appearance(variation, style)
        if isinstance(style, StyleTensor) and not variation:
            return style.for_batch(B, owner=f"{type(self).__name__}.render")
        if style is None:
            current = self._style.for_batch(B, owner=f"{type(self).__name__}.render")
            if not variation:
                return current
            style = current.values
        return StyleTensor.from_space(self.variation_space, B, device=self.device, values=style, overrides=variation)

    def variation_values(self) -> dict:
        """Return the values the variation space holds, as a nested dict.

        These are the defaults the family declares for each leaf, and only an edit of ``variation_space`` itself
        changes them. The variation that frames are drawn with is per environment; read it with ``get_variation``.
        """
        return self.variation_space.value

    def _reset_value_ok(self, path: str, value, instance: int) -> bool:
        """Return whether a sampled reset value is acceptable for ``instance``; rejected draws are resampled."""
        del path, value, instance
        return True

    @property
    def reset_option_keys(self) -> tuple[str, ...]:
        """Keys ``reset`` accepts in ``options``; any other key raises ValueError before the reset changes anything."""
        return ("variation", "variation_values", *self.extra_reset_options)

    def _check_reset_options(self, options: Mapping | None) -> None:
        if not options:
            return
        unknown = set(options) - set(self.reset_option_keys)
        if unknown:
            raise ValueError(
                f"{type(self).__name__}.reset does not accept the options {sorted(unknown, key=str)}; "
                f"it accepts {list(self.reset_option_keys)}"
            )

    def _reset_request(self, options: Mapping | None) -> tuple[tuple[str, ...], dict]:
        self._check_reset_options(options)
        options = dict(options or {})
        default = tuple(leaf.path for leaf in self.reset_leaves if leaf.sampled)
        sampled = options.get("variation", default)
        if not isinstance(sampled, (list, tuple)):
            raise ValueError("variation option must be a Sequence containing variations names")
        values = dict(options.get("variation_values", {}))
        sampleable = {leaf.path for leaf in self.reset_leaves if leaf.sampleable} | set(self.reset_sample_paths)
        unsupported = set(sampled) - sampleable
        if unsupported:
            raise NotImplementedError(
                f"{type(self).__name__}.reset does not certify sampled variation leaves {sorted(unsupported)}"
            )
        unsupported = set(values) - {leaf.path for leaf in self.reset_leaves} - set(self.reset_value_paths)
        if unsupported:
            raise NotImplementedError(
                f"{type(self).__name__}.reset does not certify variation_values {sorted(unsupported)}"
            )
        return tuple(sampled), values

    def _draw_reset_instance(self, tree, instance: int, sampled, values) -> dict[str, np.ndarray]:
        from ._core.reset_tree import sample as sample_space

        out = {}
        for leaf in self.reset_leaves:
            value = np.asarray(leaf.default, leaf.dtype)
            if leaf.path in sampled:
                node = tree
                for part in leaf.path.split("."):
                    node = node[part]
                for _ in range(1000):
                    candidate = sample_space(node)
                    if self._reset_value_ok(leaf.path, candidate, instance):
                        value = candidate
                        break
                else:
                    raise RuntimeError(f"{leaf.path} rejection sampling did not converge")
            if leaf.path in values:
                value = _instance_value(values[leaf.path], instance, self.B, len(leaf.default)).astype(leaf.dtype)
            out[leaf.path] = value
        return out

    def _variation_entropy(self, seed, instance: int) -> tuple[int, ...]:
        if self.row_seeds:
            # Keyed on the row seed alone. The two tag words make the entropy longer than any seed below 2**64, so
            # the stream differs from ``np.random.default_rng(row_seed)``, which the simulators use.
            return (row_seed(seed, instance), *_VARIATION_TAG)
        return (int(seed), instance)

    def _sample_variation_leaf(self, path: str, seed) -> np.ndarray:
        node = self.variation_space
        for part in path.split("."):
            node = node[part]
        rows = []
        for instance in range(self.B):
            rng = self.rng if seed is None else np.random.default_rng(self._variation_entropy(seed, instance))
            if hasattr(node, "low"):
                rows.append(node.batch_sample(1, rng).reshape(-1))
            else:
                rows.append(np.asarray([rng.integers(0, int(node.n))]) + int(getattr(node, "start", 0)))
        return np.stack(rows)

    def _sample_variation_leaves(self, paths, seed) -> dict[str, np.ndarray]:
        """Sample the named variation leaves for a reset: ``{path: (num_envs, ...) array}``.

        A family whose leaves depend on each other overrides this hook.
        """
        return {path: self._sample_variation_leaf(path, seed) for path in paths}

    def draw_reset_values(self, seed=None, options: Mapping | None = None) -> dict[str, np.ndarray]:
        """Resolve the ``variation`` and ``variation_values`` reset options into ``{path: (num_envs, ...)}`` arrays.

        Every ``reset`` calls this. Leaves the options don't name return to their defaults (the
        registered values, or the last ``set_variation``); named leaves are sampled or set for this episode.

        Args:
            seed: Seed of this reset: None, one int (row ``i`` derives its seed from it and ``i``), or one int
                for each row.
            options: ``"variation"``, the dotted paths to sample (the family's default reset leaves if
                absent), and ``"variation_values"``, ``{dotted path: value}`` for the batch or per row.

        Returns:
            ``{dotted path: (num_envs, ...) array}`` for every reset leaf.

        Raises:
            ValueError: If ``options`` has a key outside ``reset_option_keys``, ``options["variation"]`` is not a
                list or tuple, or a value has the wrong shape.
            NotImplementedError: If ``options`` names a leaf the family can't set at reset.
        """
        sampled, values = self._reset_request(options)
        reset_paths = {leaf.path for leaf in self.reset_leaves}
        variation = self._sample_variation_leaves([path for path in sampled if path not in reset_paths], seed)
        for path, value in values.items():
            if path not in reset_paths:
                variation[path] = value
        self._restore_variation(variation)
        out = {path: np.asarray(value) for path, value in variation.items()}
        if not self.reset_leaves:
            return out
        from ._core.reset_tree import PathSeeder

        instances = []
        # Seeding replaces the generators that the environment reads, so one tree serves every environment and every reset.
        seeder = self.__dict__.get("_reset_seeder")
        if seeder is None:
            seeder = PathSeeder(self.reset_tree_factory(), [leaf.path for leaf in self.reset_leaves])
            self.__dict__["_reset_seeder"] = seeder
        tree = seeder.tree
        seeds = row_seed_list(seed, self.B)
        for instance in range(self.B):
            seeder.seed(seeds[instance])
            instances.append(self._draw_reset_instance(tree, instance, sampled, values))
        for path in instances[0]:
            out[path] = np.stack([row[path] for row in instances])
        return out

    @property
    def physics_variation_leaves(self) -> tuple[str, ...]:
        """Variation leaves the simulator reads as physics parameters; empty without a physics layout."""
        layout = self._physics_layout()
        return () if layout is None else tuple(layout.leaves)

    def _physics_layout(self):
        return getattr(getattr(self, "_simulator", None), "physics_layout", None)

    def _physics_rows(self, exact: Mapping[str, Any] | None = None) -> np.ndarray:
        """Float64 rows for the current variation.

        Style columns are float32, so a column that still encodes the installed or
        registered value keeps that float64 value; ``exact`` entries replace it.
        """
        layout = self._physics_layout()
        style = self.get_variation().detach().cpu().numpy()
        cols = {p: (o, w) for p, o, w in self.variation_space.flat_layout()}
        installed = getattr(self, "_physics_installed", None)
        rows = np.tile(np.asarray(layout.nominal, np.float64), (self.B, 1))
        for leaf, off, width in zip(layout.leaves, layout.offsets, layout.widths, strict=True):
            o, w = cols[leaf]
            encoded = style[:, o : o + w]
            nominal = np.broadcast_to(rows[:, off : off + width], encoded.shape)
            value = np.where(encoded == nominal.astype(np.float32), nominal, encoded.astype(np.float64))
            if installed is not None:
                kept = installed[:, off : off + width]
                value = np.where(encoded == kept.astype(np.float32), kept, value)
            if exact is not None and leaf in exact:
                value = np.broadcast_to(np.asarray(exact[leaf], np.float64).reshape(-1, width), (self.B, width)).copy()
            rows[:, off : off + width] = value
        return rows

    def _configure_physics(self, exact: Mapping[str, Any] | None = None) -> None:
        if self._physics_layout() is None:
            return
        rows = self._physics_rows(exact)
        self._simulator.configure_physics(rows)
        self._physics_installed = rows

    def _adopt_physics_state(self, state: TensorDict) -> None:
        layout = self._physics_layout()
        if layout is None:
            return
        from ._core.physics import state_key
        from ._core.state_schema import get_field

        values = self._style.values.clone()
        cols = {p: (o, w) for p, o, w in self.variation_space.flat_layout()}
        rows = np.empty((self.B, int(sum(layout.widths))))
        leaves = [
            get_field(state, "/".join(state_key(leaf))).detach().reshape(self.B, width).to(torch.float64)
            for leaf, width in zip(layout.leaves, layout.widths, strict=True)
        ]
        # One host copy serves every leaf.
        host = torch.cat(leaves, dim=1).cpu().numpy()
        start = 0
        for leaf, off, width, v in zip(layout.leaves, layout.offsets, layout.widths, leaves, strict=True):
            rows[:, off : off + width] = host[:, start : start + width]
            start += width
            o, _ = cols[leaf]
            values[:, o : o + width] = v.to(device=values.device, dtype=values.dtype)
        self._style = StyleTensor(values, self.variation_space.flat_layout())
        self._physics_installed = rows
        self._variation_is_default = False

    def describe(self) -> dict[str, Any]:
        """Return a JSON-friendly dict of the environment's specs and its comparison with the upstream library.

        ``state_fields`` maps each ``/``-joined state key to its shape and dtype. ``simulation_backend`` and
        ``execution_mode`` name the physics this instance selected; with ``simulation_backend="auto"`` they can
        differ between machines. ``visual_fidelity``, ``visual_note`` and ``reference_versions`` appear only
        when the class declares them.
        """
        d = {
            "class_name": type(self).__name__,
            "id": self.id,
            "family": self.family,
            "domain": self.domain,
            "render_state_dim": int(self.render_state_dim),
            "render_state_names": list(self.render_state_names),
            "state_fields": {
                "/".join(key): {"shape": list(spec.shape), "dtype": str(spec.dtype).removeprefix("torch.")}
                for key, spec in self.state_spec.items(nested=True)
            },
            "size": self.size,
            "variation_dim": int(self.variation_dim),
            "variation_names": list(self.variation_names),
            "reference_id": self.reference_id,
            "variations": self.variation_space.names(),
            "simulation_backend": getattr(self, "simulation_backend", None),
            "execution_mode": getattr(self, "execution_mode", None),
        }
        if self.visual_fidelity:
            d["visual_fidelity"] = dict(self.visual_fidelity)
            d["visual_note"] = self.visual_note
        rv = reference_versions_of(type(self))
        if rv:
            d[REFERENCE_VERSIONS_KEY] = rv
        return d

    @property
    def num_envs(self) -> int:
        """Number of environments in the batch, ``B``."""
        return self.B

    def __len__(self) -> int:
        return self.B

    @property
    def closed(self) -> bool:
        """Whether ``close`` has been called."""
        return self._closed

    def _layout(self) -> tuple[tuple[tuple[str, ...], int, int | None], ...]:
        """Resolve ``(key_path, width, render_offset)`` entries for this instance.

        An empty declaration uses a single state field spanning the compact row.
        An offset of None denotes a simulator field absent from the renderer projection.
        """
        if self.state_layout:
            return tuple(
                (
                    tuple(e[0]) if isinstance(e[0], (tuple, list)) else (e[0],),
                    int(e[1]),
                    None if e[2] is None else int(e[2]),
                )
                for e in self.state_layout
            )
        return ((("state",), int(self.state_dim), 0),)

    def _layout_dtypes(self) -> dict[tuple[str, ...], torch.dtype]:
        """Return explicitly declared public dtypes by state key path."""
        out = {}
        for e in self.state_layout or ():
            if len(e) >= 4 and e[3] is not None:
                key = tuple(e[0]) if isinstance(e[0], (tuple, list)) else (e[0],)
                out[key] = e[3] if isinstance(e[3], torch.dtype) else getattr(torch, str(e[3]))
        return out

    def _check_layout(self) -> tuple[tuple[tuple[str, ...], int, int | None], ...]:
        lay = self._layout()
        covered = sum(w for _, w, o in lay if o is not None)
        if covered != int(self.state_dim):
            raise ValueError(
                f"{type(self).__name__}.state_layout covers {covered} of the {self.state_dim} "
                f"column(s) of the packed row. Every packed column belongs to exactly one field so "
                f"pack/unpack round-trip; a State field the row does not carry declares offset None."
            )
        return lay

    def _pack_render_state(self, state: TensorDict) -> torch.Tensor:
        """Project state to float32 renderer rows, omitting fields without render offsets."""
        if not isinstance(state, TensorDict):
            return check_states(self, state, f"{type(self).__name__}.pack", leading=True)
        lay = self._check_layout()
        n = int(state.batch_size[0]) if state.batch_size else 1
        out = torch.zeros(n, int(self.state_dim), device=self.device, dtype=torch.float32)
        for key, w, off in lay:
            if off is None:
                continue
            try:
                v = state[key]
            except KeyError as e:
                raise KeyError(
                    f"{type(self).__name__}.pack: the state is missing {'.'.join(key)}. This env's "
                    f"state keys are {['.'.join(k) for k, _, _ in lay]}."
                ) from e
            out[:, off : off + w] = torch.as_tensor(v, device=self.device, dtype=torch.float32).reshape(n, w)
        return out

    def _unpack_render_state(self, rows) -> TensorDict:
        """Copy fields represented in compact rows into a TensorDict.

        Hidden simulator fields remain absent; this cannot reconstruct full state.
        """
        lay = self._check_layout()
        dtypes = self._layout_dtypes()
        r = check_states(self, rows, f"{type(self).__name__}.unpack").reshape(-1, int(self.state_dim))
        n = int(r.shape[0])
        out: dict = {}
        for key, w, off in lay:
            if off is None:
                continue
            dt = dtypes.get(key, torch.float32)
            # Force a copy even at the same dtype so later buffer writes cannot mutate the snapshot.
            v = r[:, off : off + w].to(dt, copy=True)
            node = out
            for part in key[:-1]:
                node = node.setdefault(part, {})
            node[key[-1]] = v
        return TensorDict(out, batch_size=[n], device=self.device)

    def _hidden_state(self) -> dict[tuple[str, ...], torch.Tensor]:
        """Supply live simulator fields whose layout entries have no render offset.

        Values may be views of live buffers; ``get_state`` copies each one exactly once.
        """
        return {}

    def _live_state(self) -> dict[tuple[str, ...], torch.Tensor]:
        """Supply drawn fields at simulator precision before the float32 projection; views are fine."""
        return {}

    def _state_plan(self) -> tuple[tuple[tuple[str, ...], int, int | None, torch.dtype], ...]:
        """Return ``(key, width, render_offset, dtype)`` layout entries.

        The entries are cached while ``state_layout`` and ``state_dim`` are unchanged, unless
        a subclass computes its layout in ``_layout`` or ``_layout_dtypes``.
        """
        cls = type(self)
        static = cls._layout is Env._layout and cls._layout_dtypes is Env._layout_dtypes
        cached = self.__dict__.get("_state_plan_cache")
        if static and cached is not None and cached[0] is self.state_layout and cached[1] == self.state_dim:
            return cached[2]
        dtypes = self._layout_dtypes()
        plan = tuple((key, w, off, dtypes.get(key, torch.float32)) for key, w, off in self._layout())
        if static:
            self.__dict__["_state_plan_cache"] = (self.state_layout, self.state_dim, plan)
        return plan

    def get_state(self) -> State:
        """Return an independent copy of the full simulator state, laid out as ``state_spec``.

        It includes hidden fields an agent shouldn't see, so it isn't an observation.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If the environment has no dynamics.
            ValueError: If a rendered field of the live state holds NaN or infinite values.
        """
        self._require_state("get_state")
        plan = self._state_plan()
        if sum(w for _, w, off, _ in plan if off is not None) != int(self.state_dim):
            self._check_layout()
        rows = self._get_render_state()
        if not bool(torch.isfinite(rows).all()):
            check_states(self, rows, f"{type(self).__name__}.unpack")
        n = int(rows.shape[0])
        hidden = _keyed(self._hidden_state())
        live = _keyed(self._live_state())
        tree: dict = {}
        missing = []
        # Drawn fields come first, then hidden ones, each in layout order.
        for key, w, off, dt in sorted(plan, key=lambda entry: entry[2] is None):
            if off is None:
                if key not in hidden:
                    missing.append(".".join(key))
                    continue
                value = _as_field(hidden[key], dt).reshape(-1, w)[:n]
            elif key in live:
                value = _as_field(live[key], dt).reshape(-1, w)[:n]
            else:
                value = rows[:, off : off + w]
            node = tree
            for part in key[:-1]:
                node = node.setdefault(part, {})
            # The one copy that makes the snapshot independent of every live buffer.
            node[key[-1]] = value.to(device=self.device, dtype=dt, copy=True)
        if missing:
            raise NotImplementedError(
                f"{type(self).__name__}.state: {missing} is declared in state_layout with offset "
                f"None and {type(self).__name__}._hidden_state() does not return it. Reporting it as "
                f"ZEROS would make restored States step differently. "
                f"Return {{{missing[0]!r}: <the live tensor>}} from _hidden_state()."
            )
        return TensorDict(tree, batch_size=[n], device=self.device)

    def _step_result(self, state: TensorDict, **extras) -> TensorDict:
        """Build a result with state and only the task outputs supplied by the family."""
        td = {"state": state}
        for k, v in extras.items():
            if v is None:
                continue
            td[k] = torch.as_tensor(v, device=self.device).reshape(int(state.batch_size[0]))
        return StepResult(td, batch_size=[int(state.batch_size[0])], device=self.device)

    def state_names_of(self, key) -> list[str]:
        """Return the renderer column names of a state key or key path (empty for hidden fields).

        Args:
            key: A top-level state key or a key path such as ``("agent", "position")``.

        Raises:
            KeyError: If ``key`` is not a state field.
        """
        key = tuple(key) if isinstance(key, (tuple, list)) else (key,)
        for k, w, off in self._layout():
            if k == key:
                return (
                    []
                    if off is None
                    else [
                        self.state_names[i] if i < len(self.state_names) else f"column {i}"
                        for i in range(off, off + w)
                    ]
                )
        raise KeyError(f"{type(self).__name__}: no state key {'.'.join(key)}")

    @property
    def state_spec(self) -> CompositeSpec:
        """Specs of the state fields, without the batch axis.

        A ``(num_envs, 2)`` field has a spec of shape ``(2,)``.
        """
        bounds = dict(getattr(self, "state_bounds", {}) or {})
        out: dict = {}
        for key, w, _ in self._layout():
            lo, hi = bounds.get(key, (None, None))
            names = tuple(self.state_names_of(key)) if len(key) and w == len(self.state_names_of(key)) else ()
            spec = Spec(
                shape=(w,),
                low=lo,
                high=hi,
                dtype=self._layout_dtypes().get(key, torch.float32),
                device=self.device,
                names=names,
            )
            node = out
            for part in key[:-1]:
                node = node.setdefault(part, {})
            node[key[-1]] = spec
        return CompositeSpec(out, device=self.device)

    @property
    def action_spec(self) -> Spec:
        """Spec of one environment's action.

        ``step`` takes ``(B, *shape)`` or ``(B, T, *shape)`` actions. Raises NotImplementedError when
        the environment declares no action.
        """
        dim = getattr(self, "action_dim", None)
        if dim is None:
            _dynamics.no_dynamics(self, "action_spec")
        return Spec(
            shape=(int(dim),),
            dtype=getattr(self, "action_dtype", torch.float32),
            low=getattr(self, "action_low", None),
            high=getattr(self, "action_high", None),
            device=self.device,
        )

    @property
    def frame_spec(self) -> Spec:
        """Spec of one ``(H, W, 3)`` uint8 RGB frame."""
        h, w = getattr(self, "frame_shape", (self.size, self.size))
        return Spec(shape=(int(h), int(w), 3), dtype=torch.uint8, low=0, high=255, device=self.device)

    @property
    def variation_spec(self) -> Spec:
        """Spec of a compiled variation row, with one name per column such as ``"agent.color[0]"``."""
        lo, hi, names = [], [], []
        for path, off, w in self.variation_space.flat_layout():
            # Vector leaves need one label per compiled column.
            names.extend([path] if w == 1 else [f"{path}[{i}]" for i in range(w)])
            node = self.variation_space
            for part in path.split("."):
                node = node[part]
            if hasattr(node, "low"):
                lo.extend(np.broadcast_to(node.low, node.shape).astype(np.float64).reshape(-1))
                hi.extend(np.broadcast_to(node.high, node.shape).astype(np.float64).reshape(-1))
            elif hasattr(node, "n"):
                lo.extend([0.0] * w)
                hi.extend([float(node.n) - 1.0] * w)
            else:
                lo.extend([-np.inf] * w)
                hi.extend([np.inf] * w)
        return Spec(
            shape=(int(self.variation_dim),),
            low=np.asarray(lo, np.float64),
            high=np.asarray(hi, np.float64),
            device=self.device,
            names=tuple(names),
        )

    def _reseed(self, seed: int | None) -> None:
        """Restart the state sampler from an explicit seed; ``None`` keeps the current stream."""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
            self._seed = int(seed)

    def reset(self, seed=None, options: Mapping | None = None, *, rows=None) -> TensorDict:
        """Start a new episode in every batch row, or in the rows that ``rows`` selects, and return the full state.

        An int seed ``s`` gives row ``i`` the seed ``s + i``. A class with ``row_seeds`` also takes one seed for each
        row: a row with an int seed starts the episode that this seed starts in one full reset, and a row with None
        continues its random stream, as ``reset(seed=None)`` does.

        With ``rows``, the other rows keep their State and variation bit for bit, up to the zero padding of
        ``state_history_leaves`` and the slots of a solver cache that the family sizes for its rows. The reset resets the full batch, once for the rows without a seed and once for the
        others, and copies the selected rows into the kept State and variation. It also reseeds the random streams
        of the other rows that the State doesn't hold. If a reset raises, the State and variation stay as they were.

        Args:
            seed: None, an int, or, for a class with ``row_seeds``, one int or None for each row. An int restarts
                the sampler, so the same seed gives the same state. With None, seeding follows the upstream library.
            options: Reset options: ``"variation"`` and ``"variation_values"`` (see ``draw_reset_values``), and
                the keys of ``reset_option_keys`` that the family adds. Per-row ``variation_values`` have one row
                for each of the ``num_envs`` rows, also with ``rows``; the rows that ``rows`` doesn't select are
                ignored.
            rows: None for every row, or a ``(num_envs,)`` bool mask or a sequence of row indices. A selection of
                no row changes nothing.

        Returns:
            The State of every row.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If the environment has no dynamics, or gets one seed for each row without
                ``row_seeds``.
            ValueError: If ``options`` has a key outside ``reset_option_keys``, or ``seed`` or ``rows`` doesn't
                have one of the forms above.
        """
        self._check_open("reset")
        self._check_reset_options(options)
        if rows is None and (seed is None or type(seed) is int):
            return self._reset(seed, options)
        where = f"{type(self).__name__}.reset"
        _check_seed_form(seed, where)
        if per_row(seed) and not self.row_seeds:
            raise NotImplementedError(f"{where}: per-row seeds need row_seeds; pass an int seed")
        if rows is None and not per_row(seed):
            return self._reset(seed, options)
        mask = torch.ones(self.B, dtype=torch.bool) if rows is None else _row_mask(self, rows, where)
        if per_row(seed):
            seeds = _row_seeds(self, seed, where)
            unseeded = mask & torch.tensor([s is None for s in seeds])
            seeded = mask & ~unseeded
            # The rows without a seed reset first, so that they continue the streams that no seeded reset replaced.
            groups = [(unseeded, None)] if bool(unseeded.any()) else []
            if bool(seeded.any()):
                groups.append((seeded, np.asarray([0 if s is None else s for s in seeds], np.int64)))
        else:
            groups = [(mask, seed)] if bool(mask.any()) else []
        if not groups:
            return self.get_state()
        if len(groups) == 1 and bool(groups[0][0].all()):
            return self._reset(groups[0][1], options)
        before = self.get_state()
        state, variation = before, self.get_variation().clone()
        kept_variation, kept_default = variation.clone(), self._variation_is_default
        try:
            for n, (pick, group_seed) in enumerate(groups):
                if n:
                    # A reset can read the State it replaces, such as the last action that PushT draws.
                    self._set_state(before)
                state = self._splice_states(pick, self._reset(group_seed, options), state)
                current = self.get_variation()
                variation = torch.where(pick.to(current.device)[:, None], current, variation.to(current.device))
        except BaseException:
            self._put_back_variation(
                StyleTensor.from_space(self.variation_space, self.B, device=self.device, values=kept_variation),
                kept_default,
            )
            self._set_state(before)
            raise
        if not torch.equal(self.get_variation(), variation):
            self._install_variation(
                StyleTensor.from_space(self.variation_space, self.B, device=self.device, values=variation)
            )
            default = self._default_style.for_batch(self.B, owner=where).values
            self._variation_is_default = torch.equal(variation.to(default.device), default)
        self._set_state(state)
        return self.get_state()

    def _reset(self, seed: int | None = None, options: Mapping | None = None) -> TensorDict:
        """Start a new episode in every row; a family overrides this hook, not ``reset``."""
        self._require_state("reset")
        self._reseed(seed)
        self.draw_reset_values(seed, options)
        self._set_render_state(self.sample_states(self.B, self.rng))
        return self.state

    def step(
        self, actions, *, states=slice(None), frames=slice(-1, None), state: bool = True, rows=None
    ) -> TensorDict:
        """Advance one action or a sequence of actions per environment.

        An environment that finishes mid-sequence holds its last state, and its later task outputs are zero.
        ``rows`` selects the rows to step: the other rows keep their state exactly, as rows that finished do, and
        the rows it selects step exactly as in a step of every row.

        Args:
            actions: ``(B, *action_shape)`` for one step or ``(B, T, *action_shape)`` for ``T`` steps.
                Discrete ``(1,)`` actions also accept ``(B,)``.
            states: Slice over the steps that selects which states to return, or None.
            frames: Slice over the steps that selects which frames to render, or None.
            state: Return the final state; False skips building it, and ``get_state()`` builds it on demand.
            rows: None for every row, or a ``(B,)`` bool mask or a sequence of row indices. The actions of the
                other rows are ignored, their ``valid`` entries are false and their task outputs are zero. A
                selection of no row holds every row. A step with ``rows`` runs the step loop, not a family's fused
                sequence step, so a long sequence can cost more than without ``rows``.

        Returns:
            A TensorDict with batch size ``(B,)``: ``state`` (the final state, unless ``state=False``), the family's task
                outputs such as ``reward`` (``(B, T, ...)`` for a sequence), the ``(B, T)`` ``valid``
                mask, and the selected ``(B, S)`` ``states`` and ``(B, F, H, W, 3)`` uint8 ``frames``
                with their ``state_valid`` and ``frame_valid`` masks.

        Raises:
            RuntimeError: If the environment is closed.
            NotImplementedError: If the environment has no dynamics.
            ValueError: If ``actions`` has the wrong shape, ``frames`` is set without RGB output, or ``rows`` doesn't
                match ``B``.
            TypeError: If ``states`` or ``frames`` is neither a slice nor None, or ``state`` is not a bool.
        """
        from ._core.stepping import step

        mask = None if rows is None else _row_mask(self, rows, f"{type(self).__name__}.step")
        return step(self, actions, states=states, frames=frames, state=state, rows=mask)

    def _step(self, actions) -> TensorDict:
        """Advance one transition per environment without rendering or sequence dispatch."""
        _dynamics.no_dynamics(self, "step")

    @property
    def has_dynamics(self) -> bool:
        """Whether this environment implements ``step``; render-only environments do not."""
        return _dynamics.has_dynamics(self)

    def _check_open(self, what: str) -> None:
        if self._closed:
            raise RuntimeError(
                f"{type(self).__name__}.{what}: this environment is closed. "
                "Create a new environment before using its released resources."
            )

    def close(self) -> None:
        """Release worker processes and GPU buffers; repeated calls do nothing.

        Leaving a ``with`` block calls this. Afterward, ``reset``, ``step``, ``get_state``,
        ``set_state`` and ``render`` raise RuntimeError.
        """
        if self._closed:
            return
        self._closed = True
        closer = getattr(self, "_close", None)
        if callable(closer):
            closer()
        if "_host_twin" in self.__dict__:
            from ._execution import host_render

            host_render.close(self)

    def __enter__(self) -> Env:
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False


# Supply the base step method for override detection without introducing a reverse import.
Env._se_dynamics_base = Env

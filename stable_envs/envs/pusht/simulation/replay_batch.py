"""Batches of PushT replay owners on CPU."""

from __future__ import annotations

import copy

import numpy as np
import torch
from tensordict import TensorDict

from ...._core.seeding import row_seed
from ...._core.space_nodes import nodes
from ...._core.state_schema import get_field
from ...._core.tensordicts import build_tensordict
from ...._execution.process import BROADCAST, PER_INSTANCE
from ...._execution.protocol import SimulatorAdapter
from .contacts import contact_segments
from .numeric import BODY_ROW, body_fields, body_row, latest_fields
from .replay import ACTION_DTYPES, JAX_STATE_ERROR, PushTReplay, validate_seed


def _leaves(space):
    return {p.strip("/").replace("/", "."): n for p, n in nodes(space) if not hasattr(n, "spaces")}


#: Reset options of one source state: seven values for every environment, or ``(num_envs, 7)`` with one row each.
ROW_OPTIONS = ("state", "goal_state")


def has_row_options(options, num_envs):
    """Whether ``options`` gives a ``ROW_OPTIONS`` entry with one row per environment."""
    return any(np.shape(_host(options[key])) == (num_envs, 7) for key in ROW_OPTIONS if key in (options or {}))


def _host(value):
    return value.detach().cpu().numpy() if torch.is_tensor(value) else value


def instance_options(space, options, num_envs, instance):
    """Select environment ``instance`` of each ``variation_values`` entry shaped ``(num_envs, *leaf.shape)``.

    A ``state`` or ``goal_state`` option shaped ``(num_envs, 7)`` gives each environment its own row.
    """
    if has_row_options(options, num_envs):
        options = dict(options)
        for key in ROW_OPTIONS:
            value = np.asarray(_host(options[key])) if key in options else None
            if value is not None and value.shape == (num_envs, 7):
                options[key] = value[instance].copy()
    values = (options or {}).get("variation_values")
    if not isinstance(values, dict):
        return options
    selected = {}
    for key, value in values.items():
        node = space
        for part in str(key).split("."):
            node = getattr(node, "spaces", {}).get(part)
        array = np.asarray(value) if node is not None and not hasattr(node, "spaces") else None
        if array is not None and array.shape == (num_envs, *node.shape):
            value = array[instance].copy() if node.shape else array[instance]
        selected[key] = value
    return {**options, "variation_values": selected}


def resolve_variation(space, overrides, num_envs, flat_keys=frozenset()):
    """Return each environment's checked ``{leaf: value}`` overrides; a value shaped ``(num_envs, *leaf)`` is per environment.

    ``flat_keys`` names values that come from flat variation rows and must convert exactly to the leaf dtype.
    """
    leaves = _leaves(space)
    instances = []
    for instance in range(num_envs):
        values = {}
        for key, raw in overrides.items():
            if key not in leaves:
                raise ValueError(f"Unknown PushT Variation: {key}")
            node = leaves[key]
            value = np.asarray(raw.detach().cpu() if torch.is_tensor(raw) else raw)
            if value.shape == (num_envs, *node.shape):
                value = value[instance]
            if value.shape != node.shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid PushT Variation shape/value: {key}")
            # Keep Python scalar versus NumPy scalar/array representation;
            # source reset arithmetic and checkpoint equality depend on it.
            converted = copy.deepcopy(raw) if type(raw) in (int, float, bool) else value.copy()
            if key in flat_keys:
                dtype = np.dtype(node.dtype)
                converted = value.astype(dtype)
                if dtype.kind in "iub" and not np.array_equal(converted, value):
                    raise ValueError(f"Nonintegral PushT Variation: {key}")
                if hasattr(node, "n"):
                    converted = int(converted)
            if not node.contains(converted):
                raise ValueError(f"Invalid PushT Variation range/dtype: {key}")
            values[key] = converted
        instances.append(values)
    return instances


def reject_jax_state(state):
    version = None
    if isinstance(state, TensorDict):
        try:
            version = get_field(state, "recipe/version")
        except KeyError:
            pass
    if isinstance(state, TensorDict) and (
        (torch.is_tensor(version) and bool((version == 3).any()))
        or any(key[:2] in (("anchor", "jax"), ("current", "jax")) for key in state.keys(True, True))
    ):
        raise ValueError(JAX_STATE_ERROR)


def state_columns(state, template, num_envs):
    """Check state keys, dtypes and batch against one environment's ``template`` row; return host columns."""
    if not isinstance(state, TensorDict) or state.batch_size != torch.Size([num_envs]):
        raise ValueError("PushT full State requires batch [num_envs]")
    if set(state.keys(True, True)) != {tuple(key.split("/")) for key in template}:
        raise ValueError("PushT full State keys differ")
    # Transfer each whole field once, then take owned environment copies on the host.
    fields = {}
    for key, sample in template.items():
        value = state[tuple(key.split("/"))]
        if value.dtype != torch.from_numpy(sample).dtype or value.shape[0] != num_envs:
            raise ValueError(f"Invalid PushT State dtype/batch: {key}")
        fields[key] = value.detach().cpu().numpy()
    return fields


def validate_actions(actions, discrete):
    """Apply ``PushTReplay.validate_action`` to every row of a ``[num_envs, 2]`` array at once."""
    if actions.dtype not in (ACTION_DTYPES[2:] if discrete else ACTION_DTYPES[:2]):
        raise ValueError("PushT action requires two float32/float64 values or two int32/int64 discrete indices")
    if not np.isfinite(actions).all():
        raise ValueError("PushT action must be finite")
    if discrete and (np.any(actions < 0) or np.any(actions >= 16)):
        raise ValueError("PushT discrete indices must be in [0, 16)")


class PushTReplayAdapter(SimulatorAdapter):
    """Batch CPU PushT owners with CPU/CUDA state storage.

    Stage every environment before installing a reset or restored state. Export pads
    histories to the longest environment with zero, invalid entries; padding adds no
    episode time limit. Fields that only reset, restore or a variation change
    can change are kept as batch columns and copied on export.
    """

    process_methods = {"install_variation": PER_INSTANCE, "variation_rows": BROADCAST}
    action_dim = 2

    def __init__(self, batch, device="cpu", seed=0, *, discrete=False, config=None):
        if type(batch) is not int or batch < 1:
            raise ValueError("PushT batch must be a positive integer")
        validate_seed(seed)
        self.num_envs, self.device = batch, torch.device(device)
        self.discrete = bool(discrete)
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("PushT supports CPU physics with CPU/CUDA State storage")
        self.envs = []
        self._columns, self._sources = {}, [None] * batch
        self._prepared = None
        try:
            for instance in range(batch):
                self.envs.append(
                    PushTReplay(discrete=discrete, config=config, seed=None if seed is None else int(seed) + instance)
                )
            self._keys = list(self.envs[0].get_state())
        except BaseException:
            self.close()
            raise

    def _static_columns(self):
        """Return the batch columns of every environment's ``static_fields``, updating the environments that changed."""
        sources = [(env, env.version) for env in self.envs]
        stale = [
            instance for instance, (old, new) in enumerate(zip(self._sources, sources, strict=True)) if old != new
        ]
        if len(stale) == self.num_envs:
            rows = [env.static_fields() for env in self.envs]
            self._columns = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
        else:
            for instance in stale:
                for key, value in self.envs[instance].static_fields().items():
                    self._columns[key][instance] = value
        self._sources = sources
        return self._columns

    @property
    def template(self):
        """An environment whose configuration, variation space and state fields describe the batch."""
        return self.envs[0]

    def _current_columns(self):
        """Return the ``current`` columns that a step changes."""
        envs, count = self.envs, self.num_envs
        bodies = np.empty((count, BODY_ROW), np.float64)
        segments = np.zeros((count, 90, 8), np.float64)
        segment_counts = np.empty(count, np.int64)
        contacts = np.empty(count, np.int64)
        latest = []
        for instance, env in enumerate(envs):
            bodies[instance] = body_row(env.env)
            found = contact_segments(env.env.space, env._contacts)
            segment_counts[instance] = len(found)
            if found:
                segments[instance, : len(found)] = found
            contacts[instance] = env.env.n_contact_points
            latest.append(latest_fields(env.env))
        values = {"current/" + k: v for k, v in body_fields(bodies).items()}
        values["current/contacts"] = contacts
        values["current/render_segments"] = segments
        values["current/render_segment_count"] = segment_counts
        values.update(("current/" + k, np.stack([row[k] for row in latest])) for k in latest[0])
        return values

    def process_step_state(self):
        """Return ``{key tuple: host array}`` for the state leaves in the process buffers that a step changes."""
        values = self._current_columns()
        values["history/lengths"] = np.array([env.length for env in self.envs], np.int64)
        return {tuple(key.split("/")): value for key, value in values.items()}

    @property
    def process_static_leaves(self):
        return [tuple(key.split("/")) for key in self._static_columns()]

    def get_state(self):
        envs, count = self.envs, self.num_envs
        lengths = np.array([env.length for env in envs], np.int64)
        width = int(lengths.max())
        actions = np.zeros((count, width, 2), np.float64)
        codes = np.zeros((count, width), np.uint8)
        for instance, env in enumerate(envs):
            length = env.length
            actions[instance, :length] = env._actions[:length]
            codes[instance, :length] = env._codes[:length]
        values = {
            "history/actions": actions,
            "history/dtypes": codes,
            "history/lengths": lengths,
            "history/valid": np.arange(width) < lengths[:, None],
        }
        values.update(self._current_columns())
        # Host columns are copied so that the state owns them; a CUDA transfer already copies.
        cuda = self.device.type == "cuda"
        for key, value in self._static_columns().items():
            values[key] = value if cuda else value.copy()
        tree = {}
        for key in self._keys:
            *parents, leaf = key.split("/")
            branch = tree
            for part in parents:
                branch = branch.setdefault(part, {})
            branch[leaf] = torch.as_tensor(values[key], device=self.device)
        return build_tensordict(tree, [count], self.device)

    def validate(self, state):
        reject_jax_state(state)
        fields = state_columns(state, self.envs[0].get_state(), self.num_envs)
        rows = [
            {key: np.asarray(value[instance]).copy() for key, value in fields.items()}
            for instance in range(self.num_envs)
        ]
        for env, row in zip(self.envs, rows, strict=True):
            env.validate(row)
        return rows

    def _swap(self, staged):
        previous, self.envs = self.envs, staged
        for env in previous:
            env.close()

    def prepare_restore(self, state):
        """Replay every environment of ``state`` into new owners; the live environments do not change."""
        if self._prepared is not None:
            raise RuntimeError("A PushT restore is already prepared")
        rows = self.validate(state)
        staged = []
        try:
            for env, row in zip(self.envs, rows, strict=True):
                staged.append(env.reconstruct(row))
        except BaseException:
            for env in staged:
                env.close()
            raise
        self._prepared = staged

    def commit_restore(self):
        if self._prepared is None:
            raise RuntimeError("No PushT restore is prepared")
        staged, self._prepared = self._prepared, None
        self._swap(staged)

    def discard_restore(self):
        staged, self._prepared = self._prepared, None
        for env in staged or ():
            env.close()

    def set_state(self, state):
        self.prepare_restore(state)
        self.commit_restore()

    def reset(self, seed=None, options=None):
        """Reset every environment; ``options`` may also be a list with one options mapping per environment."""
        validate_seed(seed)
        space = self.envs[0].env.variation_space
        instances = (
            options
            if isinstance(options, list)
            else [instance_options(space, options, self.num_envs, instance) for instance in range(self.num_envs)]
        )
        staged = []
        try:
            for instance, env in enumerate(self.envs):
                staged.append(env.reset_candidate(row_seed(seed, instance), instances[instance]))
        except BaseException:
            for env in staged:
                env.close()
            raise
        self._swap(staged)
        return self.get_state()

    def install_variation(self, instances, immediate=frozenset()):
        """Set each environment's checked ``resolve_variation`` values as reset values.

        Leaves in ``immediate`` also change the running episode.
        """
        staged = []
        for replay, values in zip(self.envs, instances, strict=True):
            space = copy.deepcopy(replay.env.variation_space)
            leaves = _leaves(space)
            for key, converted in values.items():
                node = leaves[key]
                node.set_init_value(converted, reset_value=False)
                if key in immediate:
                    node.set_value(copy.deepcopy(converted))
            staged.append(space)
        for replay, space in zip(self.envs, staged, strict=True):
            replay.env.variation_space = space
            replay.env.goal_pose = np.concatenate([space["goal"]["position"].value, [space["goal"]["angle"].value]])
        self.variation_changed()

    def variation_rows(self, attribute, keys):
        """Return each environment's variation leaves ``keys`` as one flat row of ``attribute`` values."""
        rows = []
        for replay in self.envs:
            leaves = _leaves(replay.env.variation_space)
            rows.append(np.concatenate([np.asarray(getattr(leaves[k], attribute)).reshape(-1) for k in keys]))
        return np.stack(rows)

    def check_step(self, actions, active):
        if torch.is_tensor(actions):
            actions = actions.detach().cpu().numpy()
        if not isinstance(actions, np.ndarray) or actions.shape != (self.num_envs, 2):
            raise ValueError("PushT actions require shape [num_envs, 2]")
        validate_actions(actions, self.template.discrete)
        if torch.is_tensor(active):
            active = active.detach().cpu().numpy()
        if active is not None and (
            not isinstance(active, np.ndarray) or active.dtype != np.bool_ or active.shape != (self.num_envs,)
        ):
            raise ValueError("PushT active mask requires bool [num_envs]")
        return actions, active

    def probe_actions(self):
        return np.zeros((1, 2), np.int64 if self.template.discrete else np.float64)

    def step(self, actions, *, active=None, capture_state=True):
        if torch.is_tensor(actions):
            actions = actions.detach().cpu().numpy()
        if not isinstance(actions, np.ndarray) or actions.shape != (self.num_envs, 2):
            raise ValueError("PushT actions require shape [num_envs, 2]")
        validate_actions(actions, self.envs[0].discrete)
        if active is None:
            active = np.ones(self.num_envs, np.bool_)
        elif torch.is_tensor(active):
            active = active.detach().cpu().numpy()
        if not isinstance(active, np.ndarray) or active.dtype != np.bool_ or active.shape != (self.num_envs,):
            raise ValueError("PushT active mask requires bool [num_envs]")
        outputs = [
            env.advance(action) if enabled else env.evaluate()
            for env, action, enabled in zip(self.envs, actions, active, strict=True)
        ]
        return TensorDict(
            dict(
                **(dict(state=self.get_state()) if capture_state else {}),
                reward=torch.tensor([v[0] for v in outputs], dtype=torch.float64, device=self.device),
                success=torch.tensor([v[1] for v in outputs], dtype=torch.bool, device=self.device),
                terminated=torch.tensor([v[1] for v in outputs], dtype=torch.bool, device=self.device),
                truncated=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            ),
            [self.num_envs],
            device=self.device,
        )

    @property
    def frame_shape(self):
        resolution = self.template.config["resolution"]
        return (resolution, resolution, 3)

    def render_fields(self):
        """Return host state columns of the running environments for drawing; the fixed columns are not copied."""
        fields = dict(self._static_columns())
        fields.update(self._current_columns())
        return fields

    def render_live(self):
        """Draw every environment's running scene at the configured resolution, as ``render`` draws its state."""
        return np.stack([env.env.render() for env in self.envs])

    def variation_changed(self):
        """Drop cached variation fields after the environments' variation spaces change."""
        for env in self.envs:
            env.changed()

    def close(self):
        self.discard_restore()
        for env in self.envs:
            env.close()
        self.envs = []

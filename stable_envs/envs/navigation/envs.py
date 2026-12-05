from __future__ import annotations

import colorsys
import functools
import math

import numpy as np
import torch
from gymnasium import spaces as gym_spaces
from tensordict import TensorDict

from ... import tuning
from ..._core.graph_step import GraphStep
from ..._core.reset_tree import PathSeeder
from ..._core.reset_tree import sample as sample_space
from ..._core.seeding import per_row, row_seed_list
from ..._core.state_schema import Field, StateSchema
from ..._core.style import StyleTensor
from ..._core.tensordicts import build_tensordict, leaf_tree, pack_to_device, to_device
from ..._execution import host_render
from ..._execution.backends import BackendPair
from ...env import Env, ResetLeaf, _instance_value, check_drawn_fields, check_states
from ...registry import register
from ...render import _resources as _RES
from ...render.scene import Scene2D, SceneBuilder
from ...spaces import Box, Dict, Discrete, RGBBox
from ...specs import CompositeSpec, Spec
from . import navdot
from .maze_goal import GoalPainter, goal_frames

IMG = 224
# Playfield inset, distinct from the border stroke width.
BORDER = 14
BORDER_T = 4
WALL_CENTER = 112
MAX_DOOR = 3
# Extra door clearance used by the reference collision test.
DOOR_MARGIN = 1.75
WALL_PUSHBACK = 0.5
GRID_N = 2  # PiecewiseEnv's default grid_n
N_ZONES = GRID_N * GRID_N

AGENT_C = (255, 0, 0)
TARGET_C = (0, 255, 0)
WALL_C = (0, 0, 0)
DOOR_C = (255, 255, 255)
BG_C = (255, 255, 255)
BORDER_C = (0, 0, 0)
AGENT_R = 7.0
TARGET_R = 7.0
AGENT_SPEED = 5.0
WALL_THICKNESS = 10
WALL_AXIS = 1  # 1 = vertical wall, 0 = horizontal
N_DOORS = 1
DOOR_POS = (49.0, 49.0, 49.0)
DOOR_SIZE = (14.0, 14.0, 14.0)
POS_LO = float(BORDER)
POS_HI = float(IMG - BORDER - 1)


def _zone_colors(zones: int) -> tuple[tuple[int, int, int], ...]:
    """The source's default zone tints: evenly spaced pastel hues, scaled by 255 and truncated to integers."""
    out = []
    for i in range(zones):
        r, g, b = colorsys.hsv_to_rgb(i / zones, 0.25, 1.0)
        out.append((int(r * 255), int(g * 255), int(b * 255)))
    return tuple(out)


def _zone_biases(zones: int) -> tuple[tuple[float, ...], ...]:
    """The source's default zone biases: float32 vectors of length 2 at evenly spaced angles."""
    angles = [2.0 * math.pi * i / zones for i in range(zones)]
    return tuple(tuple(float(np.float32(v)) for v in (2.0 * math.cos(a), 2.0 * math.sin(a))) for a in angles)


ZONE_C = _zone_colors(N_ZONES)
# Per-zone motion bias; these vectors affect dynamics rather than rendering.
ZONE_BIAS = _zone_biases(N_ZONES)


def _grids(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return pixel-center coordinate grids ``(H, W)`` with matrix indexing."""
    a = torch.arange(IMG, dtype=torch.float32, device=device)
    gy, gx = torch.meshgrid(a, a, indexing="ij")
    return gy, gx


def _border_mask(device) -> torch.Tensor:
    """Return the mask for four-pixel border strokes at rows/columns 10–13 and 210–213."""
    m = torch.zeros(IMG, IMG, dtype=torch.bool, device=device)
    b, t = BORDER, BORDER_T
    m[:, b - t : b] = True
    m[:, IMG - b : IMG - b + t] = True
    m[b - t : b, :] = True
    m[IMG - b : IMG - b + t, :] = True
    return m


def _zone_map(device, grid_n: int = GRID_N) -> torch.Tensor:
    """Return Piecewise zone indices ``(H, W)``, with -1 outside the playfield."""
    z = torch.full((IMG, IMG), -1, dtype=torch.long, device=device)
    play = IMG - 2 * BORDER
    for row in range(grid_n):
        for col in range(grid_n):
            y0 = BORDER + int(row * play / grid_n)
            y1 = BORDER + int((row + 1) * play / grid_n)
            x0 = BORDER + int(col * play / grid_n)
            x1 = BORDER + int((col + 1) * play / grid_n)
            z[y0:y1, x0:x1] = row * grid_n + col
    return z


def _bias_field_rgba(biases, grid_n: int = GRID_N) -> np.ndarray:
    """Draw the per-zone bias arrows as uint8 RGBA ``(H, W, 4)`` with Matplotlib Agg.

    The reference rasterizes a quiver plot, so the arrows are reproduced by the same
    rasterizer rather than approximated by primitives.
    """
    try:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ImportError("Piecewise rendering.render_bias_field requires matplotlib") from exc

    samples = 3
    play = IMG - 2 * BORDER
    xs, ys, us, vs = [], [], [], []
    for row in range(grid_n):
        for col in range(grid_n):
            bx, by = (float(v) for v in biases[row * grid_n + col])
            y_lo, y_hi = BORDER + row * play / grid_n, BORDER + (row + 1) * play / grid_n
            x_lo, x_hi = BORDER + col * play / grid_n, BORDER + (col + 1) * play / grid_n
            for si in range(samples):
                for sj in range(samples):
                    xs.append(x_lo + (sj + 0.5) * (x_hi - x_lo) / samples)
                    ys.append(y_lo + (si + 0.5) * (y_hi - y_lo) / samples)
                    us.append(bx)
                    vs.append(by)
    dpi = 100
    fig = Figure(figsize=(IMG / dpi, IMG / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, IMG)
    ax.set_ylim(IMG, 0)
    ax.axis("off")
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    scale = 5.0 * math.sqrt(2) / (play / grid_n * 0.15)
    ax.quiver(
        xs,
        ys,
        us,
        vs,
        color="#111111",
        alpha=0.85,
        scale=scale,
        scale_units="xy",
        angles="xy",
        width=0.006,
        headwidth=4,
        headlength=4,
        headaxislength=3.5,
        minlength=0.5,
    )
    canvas.draw()
    buf, (w, h) = canvas.print_to_buffer()
    rgba = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4).copy()
    fig.clear()
    return rgba


#: State of TwoRoom, TwoRoomTarget and Piecewise: the agent and target positions.
TARGET_STATE = StateSchema(
    "Navigation",
    [
        Field("agent/position", (2,), torch.float32, "navigation/float32"),
        Field("target/position", (2,), torch.float32, "navigation/float32"),
    ],
)
#: State of PiecewiseZones: the agent position.
AGENT_STATE = StateSchema("Navigation", [Field("agent/position", (2,), torch.float32, "navigation/float32")])
#: State of SimplePointMaze.
MAZE_STATE = StateSchema(
    "SimplePointMaze",
    [
        Field("agent/position", (2,), torch.float64, "simple_point_maze/float64"),
        Field("goal/position", (2,), torch.float32, "simple_point_maze/float32"),
        Field("task/cached_goal_agent_position", (2,), torch.float32, "simple_point_maze/float32"),
        Field("task/state_is_float64", (1,), torch.bool, "simple_point_maze/bool"),
    ],
)
#: The one group of TARGET_STATE, which the Numba task step fills.
(_TARGET_GROUP,) = TARGET_STATE.groups.values()


def _leaf(state, path: tuple[str, ...]):
    """The value of ``state`` at ``path``, or None; reads the nodes of a TensorDict without its key handling."""
    node = state
    try:
        for part in path:
            node = node._tensordict[part]
    except (AttributeError, KeyError):
        return state.get(path, None)
    return node


def _nest(leaves: dict) -> dict:
    """The nested dict of ``{key path: value}``."""
    tree: dict = {}
    for key, value in leaves.items():
        node = tree
        for part in key[:-1]:
            node = node.setdefault(part, {})
        node[key[-1]] = value
    return tree


_WALL_RESET_PATHS = ("wall.axis", "wall.thickness", "agent.radius")
#: The sampling order of the source TwoRoom. A leaf's sampling rule reads only leaves before it.
_TWO_ROOM_ORDER = (
    "background.color",
    "wall.color",
    "wall.border_color",
    "wall.thickness",
    "wall.axis",
    "agent.color",
    "agent.radius",
    "agent.position",
    "agent.speed",
    "door.color",
    "door.number",
    "door.size",
    "door.position",
    "task.min_steps",
    "target.color",
    "target.radius",
    "target.position",
    "rendering.render_target",
)
_TWO_ROOM_LEAVES = frozenset(_TWO_ROOM_ORDER) - {"agent.position", "target.position"}
_DOOR_FIT_PATHS = frozenset({"door.number", "door.size", "agent.radius"})
_FLAG = "rendering.render_target"


def _door_fits(sizes, number, radius) -> bool:
    """The door rule of the source: one of the first ``number`` doors has a half-extent of at least 1.1 radii."""
    radius = float(np.asarray(radius).reshape(-1)[0])
    number = int(np.asarray(number).reshape(-1)[0])
    return any(float(size) >= 1.1 * radius for size in np.asarray(sizes).reshape(-1)[:number])


def _piecewise_order(zones: int) -> tuple[str, ...]:
    """The sampling order of the source Piecewise with ``zones`` zones."""
    return (
        "background.color",
        "border.color",
        "agent.color",
        "agent.radius",
        "agent.position",
        "agent.speed",
        "task.min_steps",
        "target.color",
        "target.radius",
        "target.position",
        "rendering.render_bias_field",
        "rendering.render_target",
        "rendering.render_zones",
        *(f"zones.bias_{i}" for i in range(zones)),
        *(f"zones.color_{i}" for i in range(zones)),
    )


#: The sampling order of the source SimplePointMaze. Its agent and goal groups draw their leaves in key order.
_MAZE_ORDER = (
    "agent.color",
    "agent.position",
    "agent.radius",
    "agent.speed",
    "goal.color",
    "goal.position",
    "goal.radius",
    "walls.number",
    "walls.color",
    "walls.shape",
    "walls.positions",
    "background.color",
)


class _Refused(Exception):
    """A draw or a final check that breaks a rule of the source; the source raises then too."""


class _SourceSampler:
    """Draw variation leaves as the source's variation space draws them.

    Each leaf has its own generator, seeded from the row seed as the source seeds its space. The named leaves draw in
    the source's order. A leaf with a rule draws again until its value keeps the rule. A named group draws its leaves,
    and draws all of them again until every leaf of the group keeps its rule; ``["all"]`` does so for every group.

    Args:
        tree: A Gymnasium Dict with the distributions and the key order of the source's variation space.
        order: The leaf paths to draw, in the source's order; the leaves of a group are next to each other.
        rule: ``rule(path, value, held)``, whether ``value`` of leaf ``path`` keeps its rule with the ``held`` values.
        reads: ``{path: leaves}`` of the leaves that have a rule, and the leaves that each rule reads.
    """

    def __init__(self, tree, order, rule=None, reads=None):
        self.order = tuple(order)
        self.groups: dict[str, list[str]] = {}
        for path in self.order:
            self.groups.setdefault(path.split(".")[0], []).append(path)
        self.rule = rule
        self.reads = dict(reads or {})
        self.seeder = PathSeeder(tree, self.order)
        self.nodes = {}
        for path in self.order:
            node = tree
            for part in path.split("."):
                node = node[part]
            self.nodes[path] = node

    def width(self, path) -> int:
        return int(np.prod(self.nodes[path].shape))

    def held(self, values) -> dict:
        """``{path: value}`` with each value in the dtype and shape of the source's leaf."""
        out = {}
        for path, value in values.items():
            node = self.nodes[path]
            if isinstance(node, gym_spaces.Discrete):
                out[path] = np.int64(np.asarray(value).reshape(-1)[0])
            else:
                out[path] = np.asarray(value).astype(node.dtype).reshape(node.shape)
        return out

    def _keeps(self, path, value, held) -> bool:
        return path not in self.reads or bool(self.rule(path, value, held))

    def leaf(self, path, held, keep: bool = True):
        """Draw ``path`` until its value keeps its rule; ``keep`` stores the value in ``held``."""
        node = self.nodes[path]
        for _ in range(1000):
            value = np.asarray(sample_space(node))
            if self._keeps(path, value, held):
                if keep:
                    held[path] = value
                return value
        raise _Refused(f"{path} found no value that keeps its rule in 1000 draws")

    def group(self, items, held) -> None:
        """Draw ``items``, group names or leaves, until every leaf under them keeps its rule."""
        leaves = [path for item in items for path in self.groups.get(item, [item])]
        for _ in range(1000):
            for item in items:
                if item in self.groups:
                    self.group(self.groups[item], held)
                else:
                    self.leaf(item, held)
            if all(self._keeps(path, held[path], held) for path in leaves):
                return
        raise _Refused(f"{', '.join(items)} found no values that keep their rules in 1000 draws")

    def draw(self, seed, held, names) -> set:
        """Seed the leaves with ``seed`` and draw ``names`` into ``held``; return the leaves drawn."""
        self.seeder.seed(seed)
        names = set(names)
        if names == {"all"}:
            self.group(list(self.groups), held)
            return set(self.order)
        drawn: set = set()
        for group, leaves in self.groups.items():
            if group in names:
                self.group(leaves, held)
                drawn.update(leaves)
            for path in leaves:
                if path in names:
                    self.leaf(path, held)
                    drawn.add(path)
        return drawn

    def check(self, held, changed) -> None:
        """Refuse when a rule that reads a ``changed`` leaf does not hold."""
        changed = set(changed)
        for path, reads in self.reads.items():
            if path in held and reads & changed and not self.rule(path, held[path], held):
                raise _Refused(f"the values break the rule of {path}")


class _SourceVariation:
    """Reset sampling of every source leaf, as the source samples it.

    ``reset(options={"variation": names})`` takes leaf paths, group names such as ``"agent"``, or ``["all"]``. The
    leaves draw from the distributions of the source, in its order and with its rules, and an int seed draws the
    values that the source draws with that seed. ``variation_values`` sets every leaf.
    """

    #: Whether the sampler also draws the reset leaves; otherwise ``Env.draw_reset_values`` draws them.
    _draws_reset_leaves = False
    #: ``{path: leaves}`` of the leaves with a rule, and the leaves that the rule reads.
    _rule_reads: dict = {}
    #: ``{path: text}`` that states the rule of each leaf in a refusal.
    _rule_text: dict = {}
    #: The ``options["variation"]`` names of the reset in progress.
    _variation_names = None

    row_seeds = True

    def _source_rule(self, path, value, held) -> bool:
        return True

    def _source_paths(self) -> tuple[str, ...]:
        """The source order of the leaves that this class has."""
        cached = self.__dict__.get("_source_paths_cache")
        if cached is None:
            have = set(self._style.layout) | {leaf.path for leaf in self.reset_leaves}
            cached = self.__dict__["_source_paths_cache"] = tuple(p for p in self._source_order() if p in have)
        return cached

    @property
    def reset_sample_paths(self) -> frozenset[str]:
        return frozenset(p for p in self._source_paths() if p in self._style.layout)

    @property
    def reset_value_paths(self) -> frozenset[str]:
        return frozenset(self._style.layout)

    def _sampler(self) -> _SourceSampler:
        sampler = self.__dict__.get("_source_sampler")
        if sampler is None:
            skip = () if self._draws_reset_leaves else {leaf.path for leaf in self.reset_leaves}
            order = [p for p in self._source_paths() if p not in skip]
            reads = {path: frozenset(leaves) for path, leaves in self._rule_reads.items() if path in order}
            sampler = _SourceSampler(self.reset_tree_factory(), order, self._source_rule, reads)
            self.__dict__["_source_sampler"] = sampler
        return sampler

    def _reset_request(self, options):
        """Resolve variation names: ``["all"]`` names every leaf, and a group such as ``"agent"`` its leaves."""
        names = (options or {}).get("variation")
        if isinstance(names, (list, tuple)):
            order = self._source_paths()
            chosen = set(names)
            if chosen == {"all"}:
                leaves: tuple = order
            else:
                leaves = tuple(p for p in order if p in chosen or p.split(".")[0] in chosen)
                groups = {p.split(".")[0] for p in order}
                leaves += tuple(sorted(chosen - set(order) - groups, key=str))
            options = {**options, "variation": leaves}
        return super()._reset_request(options)

    def draw_reset_values(self, seed=None, options=None):
        names = (options or {}).get("variation")
        self._variation_names = tuple(names) if isinstance(names, (list, tuple)) else None
        try:
            return super().draw_reset_values(seed, options)
        finally:
            self._variation_names = None

    def _held_rows(self, sampler) -> list[dict]:
        """The values of each row before the draws: the defaults, as the source resets its space before it draws."""
        defaults = self._default_style.for_batch(self.B, owner=f"{type(self).__name__}.reset")
        columns = {
            p: defaults[p].detach().cpu().numpy().reshape(self.B, -1) for p in sampler.order if p in defaults.layout
        }
        starts = {leaf.path: leaf.default for leaf in self.reset_leaves if leaf.path in sampler.nodes}
        return [sampler.held({**{p: v[i] for p, v in columns.items()}, **starts}) for i in range(self.B)]

    def _refusal(self, instance: int, refusal: _Refused) -> ValueError:
        path = next((p for p in self._rule_text if p in str(refusal)), None)
        detail = f": {self._rule_text[path]}" if path else ""
        return ValueError(f"{type(self).__name__}.reset: environment {instance}: {refusal}{detail}")

    def _sample_variation_leaves(self, paths, seed):
        """Draw the named leaves of each row from the row's own seed, as the source draws them."""
        names = self._variation_names
        if not paths or names is None:
            return {}
        sampler = self._sampler()
        out: dict[str, list] = {p: [] for p in sampler.order}
        drawn: set = set()
        rows = zip(self._held_rows(sampler), row_seed_list(seed, self.B), strict=True)
        for instance, (held, row_seed) in enumerate(rows):
            try:
                drawn |= sampler.draw(row_seed, held, names)
                sampler.check(held, drawn)
            except _Refused as refusal:
                raise self._refusal(instance, refusal) from None
            for p in sampler.order:
                out[p].append(held[p].reshape(-1))
        return {p: np.stack(rows) for p, rows in out.items() if p in drawn}


_EXECUTION_MODES = {"torch": "NATIVE_TORCH", "jax": "NATIVE_JAX", "numba": "NATIVE_NUMBA"}
_NO_MASK = np.zeros(0, np.bool_)


#: Shipped CUDA render switch point of TwoRoom and TwoRoomTarget: the smallest batch that draws with the Triton
#: compositor; smaller batches draw with the Numba compositor on the CPU and move the frames to CUDA in one copy.
#: docs/performance-tuning.md (Renderers) says how the shipped value was measured.
TWO_ROOM_CUDA_RENDER_MIN_ROWS: int | None = 64  # RTX 3090 64, RTX A5000 64


def _numba_available() -> bool:
    from ...render import cpu_raster

    return cpu_raster.available()


def _u(env):
    return getattr(env, "unwrapped", env)


def _trunc_color(c: torch.Tensor) -> torch.Tensor:
    """Truncate color channels to match reference uint8 conversion."""
    return c.trunc()


def _gaussian_dot(gy, gx, pos, radius) -> torch.Tensor:
    """Compute normalized Gaussian alpha ``(B, H, W)``.

    Keep the squared distance in float32, but evaluate the divisor and exp
    in float64 before casting. Changing these rounding points can change
    uint8 pixels at truncation boundaries.
    """
    dx = gx.unsqueeze(0) - pos[:, 0].view(-1, 1, 1)
    dy = gy.unsqueeze(0) - pos[:, 1].view(-1, 1, 1)
    dist2 = dx * dx + dy * dy
    std = radius.double().clamp_min(1e-6)
    denom = (2.0 * std * std).to(torch.float32).view(-1, 1, 1)
    dot = torch.exp((-dist2 / denom).double()).to(torch.float32)
    m = dot.amax(dim=(1, 2), keepdim=True)
    return torch.where(m > 0, dot / m, dot)


# The uint8 alpha cutoff shared with the fused renderer.
_ALPHA_FLOOR = navdot.ALPHA_FLOOR


def _dot_window(pos, sigma):
    """Return pixel windows ``(k, 4)`` outside which a dot cannot change uint8 output."""
    return navdot.dot_window(pos, sigma.reshape(pos.shape[0]), IMG, IMG)


def _alpha_blend(img_u8: torch.Tensor, alpha: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
    """Blend in float32 and return uint8.

    Quantize after each dot: combining consecutive blends before conversion
    changes pixels where the dots overlap.
    """
    a = alpha.clamp(0.0, 1.0).unsqueeze(-1)
    out = img_u8.to(torch.float32)
    out = out * (1.0 - a) + _trunc_color(rgb).view(-1, 1, 1, 3) * a
    return out.to(torch.uint8)


def _seed_leaf(shape=(1,), low=0.0, high=1.0, dtype=np.float32):
    """Build a Gymnasium leaf for the source-shaped reset RNG tree.

    Keep sibling leaves even when reset does not sample them: Dict.seed
    assigns child seeds according to the whole tree.
    """
    return gym_spaces.Box(low=low, high=high, shape=shape, dtype=dtype)


def _rgb_leaf():
    return gym_spaces.Box(low=0, high=255, shape=(3,), dtype=np.uint8)


def _two_room_reset_tree():
    """The distributions of the source TwoRoom variation space, with its key order and leaf types.

    Seeded as the source seeds its space, each leaf draws the values that the source leaf draws.
    """
    return gym_spaces.Dict(
        {
            "agent": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "radius": _seed_leaf((1,), 7.0, 14.0),
                    "position": _seed_leaf((2,), POS_LO, POS_HI),
                    "speed": _seed_leaf((1,), 1.75, 10.5),
                }
            ),
            "background": gym_spaces.Dict({"color": _rgb_leaf()}),
            "door": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "number": gym_spaces.Discrete(3, start=1),
                    "position": gym_spaces.MultiDiscrete([IMG] * MAX_DOOR),
                    "size": gym_spaces.MultiDiscrete([21] * MAX_DOOR, start=[1] * MAX_DOOR),
                }
            ),
            "rendering": gym_spaces.Dict({"render_target": gym_spaces.Discrete(2)}),
            "target": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "position": _seed_leaf((2,), POS_LO, POS_HI),
                    "radius": _seed_leaf((1,), 7.0, 14.0),
                }
            ),
            "task": gym_spaces.Dict({"min_steps": gym_spaces.Discrete(100, start=15)}),
            "wall": gym_spaces.Dict(
                {
                    "axis": gym_spaces.Discrete(2),
                    "border_color": _rgb_leaf(),
                    "color": _rgb_leaf(),
                    "thickness": gym_spaces.Discrete(35, start=7),
                }
            ),
        }
    )


def _piecewise_reset_tree(grid_n: int = GRID_N):
    """The distributions of the source Piecewise variation space with ``grid_n`` x ``grid_n`` zones."""
    zones = {}
    for i in range(grid_n * grid_n):
        zones[f"bias_{i}"] = _seed_leaf((2,), -4.0, 4.0)
        zones[f"color_{i}"] = _rgb_leaf()
    return gym_spaces.Dict(
        {
            "agent": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "radius": _seed_leaf((1,), 7.0, 14.0),
                    "position": _seed_leaf((2,), POS_LO, POS_HI),
                    "speed": _seed_leaf((1,), 1.75, 10.5),
                }
            ),
            "background": gym_spaces.Dict({"color": _rgb_leaf()}),
            "border": gym_spaces.Dict({"color": _rgb_leaf()}),
            "rendering": gym_spaces.Dict(
                {
                    "render_bias_field": gym_spaces.Discrete(2),
                    "render_target": gym_spaces.Discrete(2),
                    "render_zones": gym_spaces.Discrete(2),
                }
            ),
            "target": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "position": _seed_leaf((2,), POS_LO, POS_HI),
                    "radius": _seed_leaf((1,), 7.0, 14.0),
                }
            ),
            "task": gym_spaces.Dict({"min_steps": gym_spaces.Discrete(100, start=15)}),
            "zones": gym_spaces.Dict(zones),
        }
    )


def _simple_maze_reset_tree(max_walls: int, min_walls: int, wall_min_size: float, wall_max_size: float):
    """The distributions of the source SimplePointMaze variation space with its wall settings."""
    return gym_spaces.Dict(
        {
            "agent": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "position": _seed_leaf((2,), 0.0, 5.0),
                    "radius": _seed_leaf((), 0.05, 0.5),
                    "speed": _seed_leaf((), 0.05, 2.0),
                }
            ),
            "background": gym_spaces.Dict({"color": _rgb_leaf()}),
            "goal": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "position": _seed_leaf((2,), 0.0, 5.0),
                    "radius": _seed_leaf((), 0.05, 0.5),
                }
            ),
            "walls": gym_spaces.Dict(
                {
                    "color": _rgb_leaf(),
                    "number": gym_spaces.Discrete(max_walls - min_walls + 1, start=min_walls),
                    "positions": _seed_leaf((max_walls, 2), 0.0, 5.0),
                    "shape": _seed_leaf((max_walls, 2), wall_min_size, wall_max_size),
                }
            ),
        }
    )


class _GymReferencePort(Env):
    """Shared Gymnasium reference construction, restoration and stepping hooks."""

    family = "navigation"

    reference_kwargs: dict = {}
    # Matplotlib references take a render mode argument; torch references take none.
    reference_render_args: tuple = ()

    step_reference_checkable = True
    step_reference_exact = True
    step_reference_control = "agent"
    step_reference_gate = "agent"
    step_reference_hold = 8
    step_reference_groups = (("agent", (0, 1), "euclidean"),)

    @classmethod
    def reference_env(cls, size: int | None = None):
        """Construct the reference supplied by the testing certification overlay."""
        del size
        gym_id = getattr(cls, "_se_cert_gym_id", None) or cls.reference_id
        if not gym_id:
            raise LookupError(
                f"{cls.__name__} has no production reference_id; certification gym ids live in "
                "tests.helpers.reference.certification"
            )
        import gymnasium

        return gymnasium.make(gym_id, **cls.reference_kwargs)

    @classmethod
    def reference_set_state(cls, u, st) -> None:
        """Write a compact pose to the unwrapped reference environment."""
        raise NotImplementedError

    @classmethod
    def reference_render(cls, env, states) -> np.ndarray:
        """Render reference states with default appearance.

        Reset with ``variation=[]`` to prevent the source from resampling
        appearance leaves before restoring the requested poses.
        """
        u = env.unwrapped
        env.reset(seed=0, options={"variation": []})
        out = []
        for st in np.asarray(states):
            cls.reference_set_state(u, st)
            got = cls.reference_sim_state(u)
            err = float(np.abs(np.asarray(got, np.float64) - np.asarray(st, np.float64)).max())
            if err > 1e-6:
                raise AssertionError(
                    f"the reference env did not reach the requested state (max err {err:.3e}); asked "
                    f"{np.asarray(st)}, got {np.asarray(got)}. Parity measured against this frame "
                    f"would be comparing two different scenes."
                )
            out.append(np.ascontiguousarray(u.render(*cls.reference_render_args)))
        return np.stack(out)

    #: Fields of the State and their groups; ``state_layout`` names the same fields.
    STATE: StateSchema

    def get_state(self) -> TensorDict:
        self._require_state("get_state")
        rows = self._get_render_state()
        self._require_finite(rows)
        return self._snapshot(rows)

    def _require_finite(self, rows) -> None:
        """Raise ValueError, naming the environments, when ``rows`` hold NaN or infinite values."""
        if not bool(torch.isfinite(rows).all()):
            check_states(self, rows, f"{type(self).__name__}.unpack")

    def _step_checks_finite(self) -> bool:
        """Whether a step checks its new state as ``get_state`` does: on the CPU, except for JAX steps.

        On an accelerator the check would wait for the device every step, and so would it for a JAX step.
        """
        return self.device.type == "cpu" and getattr(self, "simulation_backend", None) != "jax"

    def _stepped_state(self) -> TensorDict:
        """The State after a step, checked when ``_step_checks_finite``."""
        rows = self._get_render_state()
        if self._step_checks_finite():
            self._require_finite(rows)
        return self._snapshot(rows)

    def _graph_step(self) -> GraphStep:
        graph = self.__dict__.get("_graph")
        if graph is None:
            graph = self._graph = GraphStep(
                self.B,
                self.device,
                self._graph_compute,
                self._graph_live,
                self._graph_key,
                sources=lambda: (self._style.values,),
                shared=self._graph_shared,
            )
        return graph

    def _style_of(self, values) -> StyleTensor:
        """The installed Variation's layout over ``values``, a graph's copy of the Variation rows."""
        return StyleTensor(values, self._style._layout_list())

    #: Outputs that a graph step passes through as they are (see ``GraphStep``).
    _graph_shared = None

    def _snapshot(self, rows) -> TensorDict:
        """A new State of the live environments whose drawn fields are ``rows``, without a check."""
        n = int(rows.shape[0])
        hidden, live = self._hidden_state(), self._live_state()
        values = {}
        for key, width, offset, dtype in self._state_plan():
            if offset is None:
                value = hidden[key]
            elif key in live:
                value = live[key]
            else:
                value = rows[:, offset : offset + width]
            values["/".join(key)] = value.reshape(-1, width)[:n].to(dtype)
        return self._fold(values)

    def _fold(self, values) -> TensorDict:
        """A new State from ``{field name: (n, ...) value}``, with one copy per group.

        NumPy values move to an accelerator in one copy.
        """
        groups = self.STATE.pack(values)
        leaves = {self.STATE.groups[key].path: value for key, value in groups.items()}
        first = next(iter(groups.values()))
        if isinstance(first, np.ndarray):
            if self.device.type != "cpu":
                return pack_to_device(list(leaves.items()), (len(first),), self.device)
            return build_tensordict(leaf_tree(leaves), [len(first)], self.device)
        return build_tensordict(_nest(leaves), [len(first)], self.device)

    def _groups(self, state) -> dict | None:
        """``{group key: leaf or None}`` of ``state``; None when ``state`` holds no group of ``STATE``."""
        if not isinstance(state, TensorDict):
            return None
        groups = {key: _leaf(state, group.path) for key, group in self.STATE.groups.items()}
        return groups if any(torch.is_tensor(value) for value in groups.values()) else None

    def _fields(self, state, names, groups=None) -> list[torch.Tensor]:
        """``(*batch, width)`` views of the named fields of a folded ``state``, cut from its groups."""
        out = []
        for where in map(self.STATE.slices.__getitem__, names):
            group = _leaf(state, self.STATE.groups[where.group].path) if groups is None else groups[where.group]
            if group is None:
                raise KeyError(f"{self.STATE.name} State has no group {where.group!r}")
            out.append(group.narrow(-1, where.start, where.stop - where.start))
        return out

    def _check_finite(self, state, names=None, groups=None) -> None:
        """Raise if a floating-point field of ``names`` (all by default) holds NaN or infinity.

        All values are checked with one host synchronization; only a failure reads the fields one by one.
        """
        groups = self.STATE.buffers(state) if groups is None else groups
        values = groups.values() if names is None else self._fields(state, names, groups)
        checks = [torch.isfinite(value).all() for value in values if value.is_floating_point()]
        if checks and not bool(checks[0] if len(checks) == 1 else torch.stack(checks).all()):
            names = self.STATE.names if names is None else names
            for name, value in zip(names, self._fields(state, names, groups), strict=True):
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    raise ValueError(f"State field {name.replace('/', '.')} contains non-finite values")

    def _validate_state(self, state, *, batch: int | None = None) -> None:
        if not isinstance(state, TensorDict):
            raise TypeError("Expected full State (TensorDict); compact RenderState rows cannot restore dynamics")
        if len(state.batch_size) != 1 or (batch is not None and state.batch_size != torch.Size([batch])):
            raise ValueError(f"Expected State batch [{batch or 'N'}], got {list(state.batch_size)}")
        self.STATE.validate(state)
        self._check_finite(state)

    def _render_plan(self) -> tuple[list[tuple[str, int, int]], list[str]]:
        """``(field name, width, column)`` of each field of the compact rows, and the names of the drawn fields."""
        cached = self.__dict__.get("_render_plan_cache")
        if cached is None or cached[0] is not self.state_layout:
            rows = [
                ("/".join(key), width, offset) for key, width, offset in self._check_layout() if offset is not None
            ]
            cached = (self.state_layout, rows, ["/".join(key) for key, _ in self._drawn_fields()])
            self.__dict__["_render_plan_cache"] = cached
        return cached[1], cached[2]

    def _check_drawn(self, state, groups) -> None:
        """Check the fields that ``render`` draws; a TensorDict with one leaf per field draws too."""
        if groups is None:
            check_drawn_fields(state, self._drawn_fields())
            return
        if len(state.batch_size) != 1:
            raise ValueError(f"Expected State batch [N], got {list(state.batch_size)}")
        for key, group in self.STATE.groups.items():
            value = groups[key]
            if not torch.is_tensor(value) or value.dtype != group.dtype or value.shape[1:] != (group.size,):
                # The schema names the group that doesn't fit.
                self.STATE.validate(state)
        self._check_finite(state, self._render_plan()[1], groups)

    def _rows(self, state, groups) -> torch.Tensor:
        """The float32 compact rows of ``state``."""
        if groups is None:
            return super()._pack_render_state(state)
        fields = self._render_plan()[0]
        values = self._fields(state, [name for name, _, _ in fields], groups)
        n = int(state.batch_size[0]) if state.batch_size else 1
        out = torch.zeros(n, int(self.state_dim), device=self.device, dtype=torch.float32)
        for (_, width, offset), value in zip(fields, values, strict=True):
            out[:, offset : offset + width] = value.to(device=self.device, dtype=torch.float32).reshape(n, width)
        return out

    def _validate_render_state(self, state) -> None:
        self._check_drawn(state, self._groups(state))

    def _pack_render_state(self, state) -> torch.Tensor:
        return self._rows(state, self._groups(state))

    def _render_state_input(self, state, **kwargs) -> torch.Tensor:
        state = self.get_state() if state is None else state
        groups = self._groups(state)
        self._check_drawn(state, groups)
        return self._render_checked(self._rows(state, groups), **kwargs)

    #: ``{field name: (low, high, column names)}`` of the State fields that have bounds.
    STATE_FIELD_BOUNDS: dict[str, tuple[float, float, tuple[str, ...]]] = {}

    @property
    def state_spec(self) -> CompositeSpec:
        """Specs of the State groups, without the batch axis.

        A group has bounds and column names when every field of the group declares them.
        """
        out = self.STATE.spec(self.device)
        for group in self.STATE.groups.values():
            if not all(field.name in self.STATE_FIELD_BOUNDS for field in group.fields):
                continue
            low: list[float] = []
            high: list[float] = []
            names: list[str] = []
            for field in group.fields:
                lo, hi, labels = self.STATE_FIELD_BOUNDS[field.name]
                where = self.STATE.slices[field.name]
                low += [lo] * (where.stop - where.start)
                high += [hi] * (where.stop - where.start)
                names += labels
            spec = Spec(
                (group.size,),
                dtype=group.dtype,
                low=np.array(low),
                high=np.array(high),
                device=self.device,
                names=tuple(names) if len(names) == group.size else (),
            )
            node = out
            for part in group.path[:-1]:
                node = node[part]
            node.specs[group.path[-1]] = spec
        return out

    @staticmethod
    def reference_step(ref, a):
        return ref.step(np.asarray(a, np.float32))

    @classmethod
    def step_reference_reset(cls, ref, seed):
        ref.reset(seed=int(seed))
        return np.asarray(cls.reference_sim_state(ref.unwrapped), np.float64)

    def _rows_and_style(self, state, owner: str):
        """Convert state to float32 rows ``(n, state_dim)`` and resolve style for those rows."""
        rows = (
            self._pack_render_state(state)
            if isinstance(state, TensorDict)
            else check_states(self, state, f"{type(self).__name__}.{owner}")
        )
        rows = rows.reshape(-1, self.state_dim)
        return rows, self._style.for_batch(int(rows.shape[0]), owner=f"{type(self).__name__}.{owner}")

    @torch.no_grad()
    def _step(self, action, *, active=None) -> TensorDict:
        """Advance compact navigation state and return it without task outputs.

        Task-aware subclasses override this method to supply reward and done flags.
        """
        self._check_open("step")
        act = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(self.B, self.action_dim)
        next_rows = self._advance_rows(self._render_state, act, self._style)
        if active is not None:
            next_rows = torch.where(active[:, None], next_rows, self._render_state)
        self._render_state.copy_(next_rows)
        return self._step_result(self._stepped_state())

    def _advance_rows(self, rows: torch.Tensor, action: torch.Tensor, sty) -> torch.Tensor:
        """Compute the next packed rows from state, action and style without mutation."""
        raise NotImplementedError


class _HiddenTargetSemantics:
    """Task outputs and full state for navigation environments with an invisible target.

    The target is absent from the renderer projection but required for
    observations, reward and termination, so it must survive state restoration.
    """

    execution_mode = "NATIVE_TORCH"
    _step_outputs_owned = True
    extra_reset_options = ("state", "target_state")
    STATE = TARGET_STATE
    STATE_FIELD_BOUNDS = {
        "agent/position": (POS_LO, POS_HI, ("agent_x", "agent_y")),
        "target/position": (POS_LO, POS_HI, ("target_x", "target_y")),
    }
    # TwoRoom observations append the door centers.
    _numba_doors = False
    state_layout = ((("agent", "position"), 2, 0), (("target", "position"), 2, None))
    reset_leaves = (
        ResetLeaf("agent.position", (60.0, 112.0)),
        ResetLeaf("target.position", (164.0, 112.0)),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._target_position = torch.full((self.B, 2), 0.0, device=self.device, dtype=torch.float32)
        self._target_position[:, 0] = 164.0
        self._target_position[:, 1] = 112.0
        if self.device.type != "cpu" and self.state_dim == 2:
            # The live rows and target are columns of one State group, so a moved State refreshes them in one copy.
            agent, target = (TARGET_STATE.slices[name] for name in ("agent/position", "target/position"))
            instances = torch.empty(self.B, _TARGET_GROUP.size, device=self.device, dtype=torch.float32)
            instances[:, agent.start : agent.stop] = self._render_state
            instances[:, target.start : target.stop] = self._target_position
            self._render_state = instances.narrow(1, agent.start, agent.stop - agent.start)
            self._target_position = instances.narrow(1, target.start, target.stop - target.start)
            self._instances = instances
        if self.device.type == "cuda":
            from torch._inductor import list_options

            # Older compilers can eliminate the float32 rounding points below.
            # Keep their eager path; supported compilers fuse the same task code.
            if "emulate_precision_casts" in list_options():
                self._task_tensors = torch.compile(
                    self._task_tensors,
                    fullgraph=True,
                    options={"emulate_precision_casts": True, "aggressive_fusion": True, "triton.cudagraphs": False},
                )

    def _hidden_state(self):
        return {("target", "position"): self._target_position[: self._live_rows]}

    def goal_render_state(self, state):
        """Return ``(N, state_dim)`` compact rows with the agent at the target, as the source draws its target image.

        ``render`` draws them with the current variation, and ``set_state`` refuses them.
        """
        self._check_open("goal_render_state")
        if not isinstance(state, TensorDict):
            raise TypeError(f"{type(self).__name__}.goal_render_state needs a full State")
        (target,) = self._fields(state, ("target/position",))
        target = target.to(device=self.device, dtype=torch.float32)
        return torch.cat([target] * (int(self.state_dim) // 2), dim=1)

    def _restore_state(self, state):
        self._set_render_state(self._pack_render_state(state))
        (target,) = self._fields(state, ("target/position",))
        self._target_position.copy_(target.to(device=self.device, dtype=torch.float32).reshape(self.B, 2))

    @staticmethod
    def _option_position(value, instance, batch):
        value = np.asarray(value, np.float32)
        if value.shape == (2,):
            return value.copy()
        if value.shape == (batch, 2):
            return value[instance].copy()
        raise ValueError(f"reset position option must have shape (2,) or ({batch}, 2), got {value.shape}")

    def _reset(self, seed=None, options=None):
        options = dict(options or {})
        values = self.draw_reset_values(seed, options)
        agent_rows, target_rows = list(values["agent.position"]), list(values["target.position"])
        for instance in range(self.B):
            if "state" in options:
                agent_rows[instance] = self._option_position(options["state"], instance, self.B)
            if "target_state" in options:
                target_rows[instance] = self._option_position(options["target_state"], instance, self.B)
        if self.state_dim != 2:
            self._set_render_state(np.stack(agent_rows))
            self._target_position.copy_(torch.as_tensor(np.stack(target_rows), device=self.device))
            self._live_rows = self.B
            return self.get_state()
        agent = check_states(self, np.stack(agent_rows), f"{type(self).__name__}.set_state", move=False)
        values = {"agent/position": agent.numpy(), "target/position": np.stack(target_rows)}
        # The State moves in one copy; the live rows and target come from it, with no host wait.
        state = self._fold({name: value.astype(np.float32, copy=False) for name, value in values.items()})
        agent, target = self._fields(state, ("agent/position", "target/position"))
        self._render_state.copy_(agent)
        self._target_position.copy_(target)
        self._live_rows = self.B
        return state

    def _full_state(self, agent):
        n = int(agent.shape[0])
        return self._fold({"agent/position": agent, "target/position": self._target_position[:n]})

    def _observation(self, agent, target, style=None):
        """The observation; ``style`` is Variation rows to read in place of the installed ones."""
        return torch.cat([agent, target], dim=1)

    #: The observation hook that the Numba step computes in its kernel; another hook runs after the kernel.
    _numba_observation = _observation

    def _task_tensors(self, agent, target, style=None):
        # The hook takes two arguments unless a graph step passes its Variation rows.
        observation = self._observation(agent, target) if style is None else self._observation(agent, target, style)
        # Match the two-element CPU torch.norm: round x*x, accumulate y*y with
        # one float32 rounding, then round sqrt. Reassociation can flip success at 16 px.
        delta = (agent - target).detach().double()
        first = delta[:, 0].square().float()
        squared = torch.addcmul(first.double(), delta[:, 1], delta[:, 1]).float()
        distance = squared.double().sqrt().float().double()
        n = int(agent.shape[0])
        return {
            "reward": torch.zeros(n, device=self.device, dtype=torch.float64),
            "terminated": distance < 16.0,
            "truncated": torch.zeros(n, device=self.device, dtype=torch.bool),
            "observation": observation,
            "info": {
                "proprio": agent.clone(),
                "state": agent.clone(),
                "goal_state": target.clone(),
                "distance_to_target": distance,
            },
        }

    def _outputs(self, state, style=None):
        fields = self._fields(state, ("agent/position", "target/position"))
        if style is None:
            values = self._task_tensors(*fields)
        else:
            # A graph step captures the class's own task code: the graph replays it in one launch, and compiling
            # it again for the graph's Variation rows would spend the compiler's recompile budget.
            values = type(self)._task_tensors(self, *fields, style)
        return build_tensordict({"state": state, **values}, state.batch_size, self.device)

    @torch.no_grad()
    def _step(self, action, *, active=None):
        self._check_open("step")
        act = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(self.B, self.action_dim)
        if self.simulation_backend == "numba":
            return self._numba_step(act, active)
        next_rows = self._advance_rows(self._render_state, act, self._style)
        if active is not None:
            next_rows = torch.where(active[:, None], next_rows, self._render_state)
        self._render_state.copy_(next_rows)
        if self._step_checks_finite():
            self._require_finite(self._render_state)
        # The snapshot leaves out get_state's check, which would read back from an accelerator every step.
        return self._outputs(self._full_state(self._render_state))

    @torch.no_grad()
    def _host_step(self, action, move):
        """Step with Numba and hand the host arrays to ``move``, which puts them on the device in one copy.

        ``move({key path: array})`` returns the step result and the moved State. None when this env doesn't step
        with Numba.
        """
        if self.simulation_backend != "numba":
            return super()._host_step(action, move)
        self._check_open("step")
        act = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(self.B, self.action_dim)
        return self._numba_step(act, None, move)

    def _graph_compute(self, action, style):
        next_rows = self._advance_rows(self._render_state, action, self._style_of(style))
        self._render_state.copy_(next_rows)
        return self._outputs(self._full_state(self._render_state), style)

    def _steps_on_host(self) -> bool:
        """Whether a step of several actions advances host copies of the environments and moves its result once."""
        return self.simulation_backend == "numba" and self.device.type != "cpu"

    @torch.no_grad()
    def _host_advance(self, action, *, active=None, capture_state=True):
        """``_step`` on the host copies of the environments: the actions, the mask and the result stay on the CPU.

        The result always holds the State, which the kernel builds anyway. The device rows are behind until
        ``_end_host_steps``.
        """
        self._check_open("step")
        act = torch.as_tensor(action, dtype=torch.float32).reshape(self.B, self.action_dim)
        return self._numba_step(act, active, host=True)

    def _end_host_steps(self):
        """Put the rows that ``_host_advance`` advanced on the device."""
        hit = self.__dict__.get("_host_arrays", {}).get("rows")
        if hit is not None and hit[0] is self._render_state and hit[1] == self._render_state._version:
            before = self._target_position._version
            self._render_state.copy_(torch.from_numpy(hit[2]))
            self._keep_host_copies(hit[2], before)

    def _keep_host_copies(self, rows, before):
        """Record ``rows`` as the host copy of the device rows after a write that left the target as it was.

        The rows and the target can share a version counter, so the target's host copy is kept when its version
        was ``before`` the write.
        """
        cache = self._host_arrays
        cache["rows"] = (self._render_state, self._render_state._version, rows)
        hit = cache.get("target")
        if hit is not None and hit[0] is self._target_position and hit[1] == before:
            cache["target"] = (hit[0], self._target_position._version, hit[2])

    def _numba_step(self, action, active, move=None, host=False):
        """Advance the environments and build state and task outputs in one Numba call.

        On an accelerator the call runs on host copies. ``move`` builds the result from the host arrays when it is
        given. With ``host``, the result stays on the CPU and the device rows are not updated.
        """
        from . import navstep_cpu

        inputs = self._numba_inputs(action, active)
        target = self._host_array("target", self._target_position)
        values = navstep_cpu.task_step(self._numba_kind, *inputs, target, self._numba_doors)
        positions, observation, proprio, state, goal_state, distance, terminated = values
        if self._step_checks_finite() and not np.isfinite(inputs[0]).all():
            self._require_finite(self._render_state)
        if getattr(self._observation, "__func__", None) is not type(self)._numba_observation:
            fields = self.STATE.views({_TARGET_GROUP.key: torch.from_numpy(positions)})
            observation = self._observation(fields["agent/position"], fields["target/position"]).numpy()
        n = self.B
        leaves = {
            ("state", *_TARGET_GROUP.path): positions,
            ("reward",): np.zeros(n, np.float64),
            ("terminated",): terminated,
            ("truncated",): np.zeros(n, np.bool_),
            ("observation",): observation,
            ("info", "proprio"): proprio,
            ("info", "state"): state,
            ("info", "goal_state"): goal_state,
            ("info", "distance_to_target"): distance,
        }
        if move is not None:
            result, moved = move(leaves)
        else:
            result = build_tensordict(leaf_tree(leaves), [n], "cpu")
            if host:
                return result
            if self.device.type != "cpu":
                result = to_device(result, self.device)
            moved = result["state"]
        if self.device.type == "cpu":
            # The kernel advanced the live rows in place.
            return result
        rows = inputs[0]
        before = self._target_position._version
        if self.state_dim == 2:
            # The moved State group holds the new rows and the target, already on the device: one device copy,
            # without a host wait.
            self._instances.copy_(_leaf(moved, _TARGET_GROUP.path))
        else:
            self._render_state.copy_(torch.from_numpy(rows))
        # The host rows already hold the new values: the next step reads them without a device copy.
        self._keep_host_copies(rows, before)
        return result


class _TorchNavBase(_GymReferencePort):
    """Shared Gaussian-dot rendering for TwoRoom and Piecewise environments."""

    # Reference geometry and dot radii are defined at this pixel resolution.
    default_size = native_size = IMG
    action_dim = 2
    action_low = -1.0
    action_high = 1.0

    dynamics_variation_leaves = frozenset({"agent.speed"})

    #: Physics implementations that ``simulation_backend`` accepts in addition to ``"auto"``.
    simulation_backends: tuple[str, ...] = ("torch", "numba")
    #: Whether Numba may step host copies of the rows for an accelerator device.
    _numba_on_host = False
    #: Kernel selector and variation columns of the Numba step.
    _numba_kind = 0
    _numba_paths: tuple[str, ...] = ()

    def __init__(self, *args, simulation_backend="auto", **kwargs):
        """Select the physics implementation; ``"auto"`` uses Numba on CPU when it imports and Torch otherwise."""
        choices = ("auto", *self.simulation_backends)
        simulation_backend = "auto" if simulation_backend is None else simulation_backend
        if simulation_backend not in choices:
            raise ValueError(
                f"simulation_backend must be one of {', '.join(map(repr, choices))}; got {simulation_backend!r}"
            )
        super().__init__(*args, **kwargs)
        self._gy, self._gx = _grids(self.device)
        self._border = _border_mask(self.device)
        if simulation_backend == "auto":
            simulation_backend = self._auto_simulation_backend()
        if simulation_backend == "numba":
            if self.device.type != "cpu" and not self._numba_on_host:
                raise ValueError(f"simulation_backend='numba' needs device='cpu', got {self.device}")
            if not _numba_available():
                raise ImportError("simulation_backend='numba' needs Numba; install stable-envs[navigation]")
            layout = self._style.layout
            self._numba_cols = np.asarray([layout[path][0] for path in self._numba_paths], np.int64)
        self.simulation_backend = simulation_backend
        self.execution_mode = _EXECUTION_MODES[simulation_backend]

    def _auto_simulation_backend(self) -> str:
        return "numba" if self.device.type == "cpu" and _numba_available() else "torch"

    def _numba_inputs(self, action, active):
        """Return the arrays that every Numba step reads; the kernel updates the live rows in place.

        On an accelerator the rows, the Variation and the target are host copies, kept until the device tensor
        changes outside the step.
        """
        act = action.detach().cpu().numpy()
        if not act.flags.c_contiguous:
            act = np.ascontiguousarray(act)
        mask = _NO_MASK if active is None else active.cpu().numpy()
        style = self._host_array("style", self._style.values)
        if style.shape[0] != self.B:
            raise ValueError(f"{type(self).__name__}: the installed Variation has {style.shape[0]} rows, not {self.B}")
        rows = self._host_array("rows", self._render_state)
        return rows, act, style, self._numba_cols, mask, active is not None

    def _host_array(self, name, tensor):
        """A NumPy view of ``tensor``; on an accelerator a host copy, kept under ``name`` until the tensor changes."""
        if tensor.device.type == "cpu":
            return tensor.numpy()
        cache = self.__dict__.setdefault("_host_arrays", {})
        hit = cache.get(name)
        # The same tensor object at the same version counter: no in-place write since the copy.
        if hit is None or hit[0] is not tensor or hit[1] != tensor._version:
            hit = cache[name] = (tensor, tensor._version, tensor.cpu().numpy())
        return hit[2]

    def _advance_rows(self, rows, action, sty) -> torch.Tensor:
        numba = self.simulation_backend == "numba" and rows.dtype == action.dtype == torch.float32 and not rows.is_cuda
        if numba and sty.batch == rows.shape[0] == action.shape[0]:
            from . import navstep_cpu

            out = rows.clone(memory_format=torch.contiguous_format)
            act = np.ascontiguousarray(action.numpy())
            navstep_cpu.advance(
                self._numba_kind, out.numpy(), act, sty.values.numpy(), self._numba_cols, _NO_MASK, False
            )
            return out
        return self._advance_rows_torch(rows, action, sty)

    def _advance_rows_torch(self, rows, action, sty) -> torch.Tensor:
        raise NotImplementedError

    @torch.no_grad()
    def _step(self, action, *, active=None) -> TensorDict:
        if (
            self.simulation_backend != "numba"
            or self.device.type != "cpu"
            or self._live_rows != self.B
            or self.state_dim not in (2, 4)
        ):
            return super()._step(action, active=active)
        from . import navstep_cpu

        self._check_open("step")
        act = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(self.B, self.action_dim)
        rows, finite = navstep_cpu.state_step(self._numba_kind, *self._numba_inputs(act, active))
        if not finite:
            # get_state names the non-finite environments and raises.
            return self._step_result(self.state)
        # The State of these classes is one group that holds the rows as they are.
        (group,) = self.STATE.groups.values()
        return build_tensordict({"state": _nest({group.path: torch.from_numpy(rows)})}, [self.B], self.device)

    @torch.no_grad()
    def _host_step(self, action, move):
        """A single step: Numba on the CPU, or a Torch step on CUDA replayed as one CUDA graph; None otherwise."""
        if self._live_rows != self.B:
            return None
        if self.device.type == "cpu":
            if self.simulation_backend != "numba" or self.state_dim not in (2, 4):
                return None
            from . import navstep_cpu

            self._check_open("step")
            act = torch.as_tensor(action, dtype=torch.float32).reshape(self.B, self.action_dim)
            rows, finite = navstep_cpu.state_step(self._numba_kind, *self._numba_inputs(act, None))
            if not finite:
                # get_state names the non-finite environments and raises.
                return self._step_result(self.state)
            (group,) = self.STATE.groups.values()
            return move({("state", *group.path): rows})[0]
        if self.device.type != "cuda" or self.simulation_backend != "torch":
            return None
        self._check_open("step")
        act = torch.as_tensor(action, device=self.device, dtype=torch.float32).reshape(self.B, self.action_dim)
        return self._graph_step().result(act, move.sequence, move.state_indices, move.final_state)

    def _graph_compute(self, action, style):
        """``_step`` of every environment without host reads, for capture in a CUDA graph."""
        next_rows = self._advance_rows(self._render_state, action, self._style_of(style))
        self._render_state.copy_(next_rows)
        state = self._snapshot(self._render_state)
        return build_tensordict({"state": state}, state.batch_size, self.device)

    def _graph_live(self):
        return [self._render_state]

    def _graph_key(self):
        """The tensors the captured step reads and writes, besides the Variation rows."""
        target = self.__dict__.get("_target_position")
        return (self._render_state.data_ptr(), None if target is None else target.data_ptr())

    def _agent_space(self) -> dict:
        return {
            "color": RGBBox(init_value=AGENT_C),
            "radius": Box(low=7.0, high=14.0, shape=(1,), init_value=[AGENT_R]),
            "speed": Box(low=1.75, high=10.5, shape=(1,), init_value=[AGENT_SPEED]),
        }

    def base_image(self, sty, n: int) -> torch.Tensor:
        """Return uint8 background and structure ``(n, H, W, 3)`` before dot compositing."""
        raise NotImplementedError

    def scene(self, states, variation=None, style=None):
        raise NotImplementedError(
            f"{type(self).__name__} is not drawn from vector primitives: the reference composites a "
            f"normalised Gaussian alpha mask over the whole frame, which a Scene2D disc cannot express."
        )

    @torch.no_grad()
    def _render(
        self,
        states=None,
        size: int | None = None,
        supersample: int | None = None,
        variation: dict | None = None,
        style=None,
        out=None,
    ) -> torch.Tensor:
        s = self._render_state if states is None else torch.as_tensor(states, dtype=torch.float32)
        lead = tuple(s.shape[:-1])
        s = s.reshape(-1, self.state_dim)
        n = int(s.shape[0])
        # Rows that render() checked and left on the host are for the CPU renderer.
        if self.device.type == "cpu":
            host = False
        else:
            host = (s.device.type == "cpu" and states is self._checked_rows) or self._renders_on_host(n)
        if not host:
            s = s.to(self.device)
        t = int(size or self.size)
        if t != self.native_size:
            raise ValueError(
                f"{type(self).__name__} renders at {self.native_size}px only (got {t}); every length in "
                f"the reference is in output pixels. Resize the frames afterwards instead."
            )
        if supersample not in (None, 1):
            raise ValueError(
                f"{type(self).__name__}.render: supersample={supersample} is not available; the frame "
                f"is an exact per-pixel formula on the reference's pixel lattice."
            )
        sty = self.resolve_style(style, variation, batch=n)

        if out is not None:
            if not out.is_contiguous():
                raise ValueError(
                    f"{type(self).__name__}.render(out=): the destination must be contiguous; a strided "
                    f"view such as frames[:, t] would be written linearly across neighbouring slices."
                )
            img = out.view(n, IMG, IMG, 3)
        else:
            img = None
        if host:
            img = host_render.draw_rows(self, s, sty, IMG, 1, img)
            return img.view(*lead, IMG, IMG, 3) if lead else img
        if img is None:
            img = torch.empty((n, IMG, IMG, 3), dtype=torch.uint8, device=self.device)

        # Chunks bound intermediate image memory independently of the batch size.
        tuning.on_render("navigation", IMG, n, self)
        chunk = tuning.get("nav_render_chunk", path="navigation", size=IMG, batch=n, device=self.device)
        for lo in range(0, n, chunk):
            dst = img[lo : min(lo + chunk, n)]
            part = self._render_chunk(s, sty, lo, min(lo + chunk, n), out=dst)
            if part is not dst:
                dst.copy_(part)
        return img.view(*lead, IMG, IMG, 3) if lead else img

    def _renders_on_host(self, rows: int) -> bool:
        return host_render.on_host(self, "navigation", rows, self.backend)

    def _numba_dots(self) -> bool:
        """Draw CPU dots with the Numba compositor; ``backend="torch"`` selects the Torch path."""
        if self.device.type != "cpu" or self.backend == "torch":
            return False
        from ...render import cpu_raster

        return cpu_raster.available()

    def _render_chunk(self, s, sty, lo: int, hi: int, out=None) -> torch.Tensor:
        k = hi - lo
        sl = lambda p: sty[p][lo:hi]
        base = self._base_image(sty, lo, hi)
        if navdot.available(self.device):
            pos, sig, col = self._dots(s[lo:hi], sl, k)
            return navdot.blend_dots(base.expand(k, IMG, IMG, 3).contiguous(), pos, sig, col)
        if self._numba_dots():
            from . import navdot_cpu

            pos, sig, col = self._dots(s[lo:hi], sl, k)
            return navdot_cpu.blend_dots(base.expand(k, IMG, IMG, 3), pos, sig, col, out=out)
        return self.blend_dots(base, s[lo:hi], sl, k)

    def _dots(self, s, sl, k):
        """Return centers ``(k, ND, 2)``, radii ``(k, ND)`` and colors ``(k, ND, 3)``.

        Dots are listed in compositing order, with the agent last.
        """
        return (s[:, 0:2].reshape(k, 1, 2), sl("agent.radius").reshape(k, 1), sl("agent.color").reshape(k, 1, 3))

    _BAKE_CACHE_MAX = 64
    _BAKE_CACHE = _RES.BoundedCache(_BAKE_CACHE_MAX, name="navigation.bake")

    def _base_image(self, sty, lo: int, hi: int) -> torch.Tensor:
        """Return background rows [lo, hi), reusing images for identical CPU style rows.

        Cache keys include every style leaf so new appearance settings cannot
        reuse a stale image. Treat returned tensors as read-only: they may be
        views of shared cache entries.
        """
        k = hi - lo
        if self.device.type == "cuda":
            # Host-side grouping would synchronize the CUDA render loop.
            return self.base_image(lambda p: sty[p][lo:hi], k)
        rows = sty.values[lo:hi].detach().cpu().contiguous()
        # Compare bytes, as the cache keys do; one comparison replaces the per-row grouping for a shared style.
        raw = rows.view(torch.uint8).reshape(k, -1)
        if k > 1 and bool((raw == raw[:1]).all()):
            blob = raw[0].numpy().tobytes()
            order: dict = {blob: list(range(k))}
        else:
            blob = raw.numpy().tobytes()
            w = blob and len(blob) // k or 0
            keys = [blob[i * w : (i + 1) * w] for i in range(k)] if w else [b""] * k
            order = {}
            for i, key in enumerate(keys):
                order.setdefault(key, []).append(i)
        if len(order) == k and k > 1:
            return self.base_image(lambda p: sty[p][lo:hi], k)

        cls = type(self).__name__
        plates = []
        for key, idx in order.items():
            ck = (cls, int(self.native_size), str(self.device), key)
            hit = _TorchNavBase._BAKE_CACHE.get(ck)
            if hit is None:
                first = lo + idx[0]
                hit = _TorchNavBase._BAKE_CACHE.put(ck, self.base_image(lambda p, a=first: sty[p][a : a + 1], 1))
            plates.append(hit)
        if len(plates) == 1:
            return plates[0].expand(k, IMG, IMG, 3)
        pick = torch.empty(k, dtype=torch.long, device=self.device)
        for g, (_, idx) in enumerate(order.items()):
            pick[torch.as_tensor(idx, device=self.device)] = g
        return torch.cat(plates, dim=0)[pick]

    def blend_dots(self, img, s, sl, k) -> torch.Tensor:
        return self._blend_dot(img, s[:, 0:2], sl("agent.radius"), sl("agent.color"))

    def _blend_dot(self, img, pos, sigma, colour) -> torch.Tensor:
        """Blend a dot within windows where its alpha can affect uint8 pixels.

        Each window must contain the nearest in-frame pixel to the center. That
        keeps the normalization maximum equal to the full-frame maximum.
        """
        from ...render.raster2d import row_groups

        k = int(pos.shape[0])
        if self.device.type == "cuda":
            return _alpha_blend(img, _gaussian_dot(self._gy, self._gx, pos, sigma), colour)
        if self._numba_dots():
            from . import navdot_cpu

            return navdot_cpu.blend_dots(
                img.expand(k, IMG, IMG, 3), pos.reshape(k, 1, 2), sigma.reshape(k, 1), colour.reshape(k, 1, 3)
            )
        win = _dot_window(pos, sigma)
        wins = row_groups(
            win.cpu().numpy(), *(int(v) for v in (win[:, 0].min(), win[:, 1].max(), win[:, 2].min(), win[:, 3].max()))
        )
        if len(wins) == 1 and wins[0][0] is None:
            r0, r1, c0, c1 = wins[0][1:]
            if (r1 - r0) * (c1 - c0) >= IMG * IMG:
                return _alpha_blend(img, _gaussian_dot(self._gy, self._gx, pos, sigma), colour)
        # Always clone: contiguous() may alias a cached image, which must not be painted in place.
        out = img.expand(k, IMG, IMG, 3).clone()
        for rows, r0, r1, c0, c1 in wins:
            if r1 <= r0 or c1 <= c0:
                continue
            gy, gx = self._gy[r0:r1, c0:c1], self._gx[r0:r1, c0:c1]
            if rows is None:
                dot = _gaussian_dot(gy, gx, pos, sigma)
                out[:, r0:r1, c0:c1] = _alpha_blend(out[:, r0:r1, c0:c1], dot, colour)
            else:
                idx = torch.as_tensor(rows, device=out.device)
                dot = _gaussian_dot(gy, gx, pos[idx], sigma.reshape(-1)[idx])
                out[idx, r0:r1, c0:c1] = _alpha_blend(out[idx, r0:r1, c0:c1], dot, colour[idx])
        return out

    def _fill(self, k, color) -> torch.Tensor:
        c = _trunc_color(color).to(torch.uint8).view(k, 1, 1, 3)
        return c.expand(k, IMG, IMG, 3).contiguous()

    def _paint(self, img, mask, color) -> torch.Tensor:
        """Paint color through a shared ``(H, W)`` or batched ``(k, H, W)`` mask."""
        m = mask if mask.dim() == 3 else mask.unsqueeze(0)
        c = _trunc_color(color).to(torch.uint8).view(-1, 1, 1, 3)
        return torch.where(m.unsqueeze(-1), c, img)

    @classmethod
    def reference_set_state(cls, u, st) -> None:
        u.agent_position = torch.as_tensor(np.asarray(st, np.float32)[:2], dtype=torch.float32)

    def _clamp_border(self, pos, radius):
        """Clamp in float64, then cast, matching the source Python-float boundary arithmetic."""
        r = radius.double()
        lo = (float(BORDER) + r).to(torch.float32)
        hi = (float(IMG - BORDER) - r).to(torch.float32)
        return torch.maximum(torch.minimum(pos, hi.unsqueeze(1)), lo.unsqueeze(1))


class _TwoRoomBase(_TorchNavBase):
    reference_id = None
    render_backends = {
        "cpu": BackendPair("cpu", "cpu"),
        "cuda": BackendPair("cpu", "cuda", TWO_ROOM_CUDA_RENDER_MIN_ROWS),
    }
    _numba_paths = (
        "agent.speed",
        "agent.radius",
        "wall.thickness",
        "wall.axis",
        "door.number",
        "door.position",
        "door.size",
    )

    def _render_frame_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Draw (B, F, state_dim) rows of the live environments to (B, F, H, W, 3) frames in one render call.

        The frames go straight into one buffer, without a copy per action. On the CPU the buffer is the memory of a
        previous step's frames once no tensor uses it, so the renderer writes to pages that are already mapped.
        """
        from ..._core.stepping import _padded_buffer

        b, f = rows.shape[:2]
        if not bool(torch.isfinite(rows).all()):
            check_states(self, rows.reshape(b * f, -1), f"{type(self).__name__}.render")
        spares = self.__dict__.setdefault("_frame_buffers", {})
        like = torch.empty(0, dtype=torch.uint8, device=self.device)
        out = _padded_buffer(spares, "frames", like, (b, f, IMG, IMG, 3))
        style = self._style
        if f == 1 or style.shared:
            return self._render_checked(rows, out=out)
        return self._render_checked(rows, style=style.values.repeat_interleave(f, 0), out=out)

    def _structure_space(self) -> dict:
        return {
            "background": Dict({"color": RGBBox(init_value=BG_C)}),
            "wall": Dict(
                {
                    "color": RGBBox(init_value=WALL_C),
                    "thickness": Discrete(35, start=7, init_value=WALL_THICKNESS),
                    "axis": Discrete(2, init_value=WALL_AXIS),
                }
            ),
            "door": Dict(
                {
                    "color": RGBBox(init_value=DOOR_C),
                    "number": Discrete(3, start=1, init_value=N_DOORS),
                    "position": Box(low=0.0, high=223.0, shape=(MAX_DOOR,), init_value=list(DOOR_POS)),
                    "size": Box(low=1.0, high=21.0, shape=(MAX_DOOR,), init_value=list(DOOR_SIZE)),
                }
            ),
        }

    def _masks(self, sl, k):
        """Return door and wall masks ``(k, H, W)``, including the arena border."""
        half = sl("wall.thickness").trunc().long().div(2, rounding_mode="floor").view(-1, 1, 1)
        axis = (sl("wall.axis") > 0.5).view(-1, 1, 1)
        gy = self._gy.unsqueeze(0)
        gx = self._gx.unsqueeze(0)
        lo = (WALL_CENTER - half).to(torch.float32)
        hi = (WALL_CENTER + half).to(torch.float32)
        stripe = torch.where(axis, (gx >= lo) & (gx <= hi), (gy >= lo) & (gy <= hi))

        pos = sl("door.position")
        size = sl("door.size")
        num = sl("door.number").trunc().view(-1, 1, 1)
        # Compute the coordinate along the wall once; duplicating this batch image wastes memory.
        along = torch.where(axis, gy, gx)
        span = torch.zeros(k, IMG, IMG, dtype=torch.bool, device=self.device)
        for i in range(MAX_DOOR):
            c = pos[:, i].view(-1, 1, 1)
            s = size[:, i].view(-1, 1, 1)
            span |= ((along >= (c - s)) & (along <= (c + s))) & (num > i)

        door = stripe & span
        wall = (stripe & ~span) | self._border.unsqueeze(0)
        return door, wall

    _reset_walls: dict | None = None

    def draw_reset_values(self, seed=None, options=None):
        self._reset_walls = {}
        try:
            return super().draw_reset_values(seed, options)
        finally:
            self._reset_walls = None

    def _reset_value_ok(self, path, value, instance):
        """Reject agent positions inside the band that the wall and the agent radius cover."""
        if path != "agent.position":
            return True
        # A reset reads the installed variation once, not once for each environment.
        walls = self._reset_walls
        if not walls:
            walls = {p: self._style[p].detach().cpu().numpy().reshape(-1) for p in _WALL_RESET_PATHS}
            if self._reset_walls is not None:
                self._reset_walls = walls
        axis = int(walls["wall.axis"][instance])
        thickness = int(walls["wall.thickness"][instance])
        radius = float(walls["agent.radius"][instance])
        lo = WALL_CENTER - thickness // 2 - radius
        hi = WALL_CENTER + thickness // 2 + radius
        return not (lo <= float(value[0 if axis == 1 else 1]) <= hi)

    def base_image(self, sl, k) -> torch.Tensor:
        img = self._fill(k, sl("background.color"))
        door, wall = self._masks(sl, k)
        img = self._paint(img, door, sl("door.color"))
        return self._paint(img, wall, sl("wall.color"))

    def _in_any_door(self, coord, sl):
        pos, size, num = sl("door.position"), sl("door.size"), sl("door.number").trunc()
        hit = torch.zeros_like(coord, dtype=torch.bool)
        for i in range(MAX_DOOR):
            inside = (coord >= pos[:, i] - size[:, i] - DOOR_MARGIN) & (coord <= pos[:, i] + size[:, i] + DOOR_MARGIN)
            hit |= inside & (num > i)
        return hit

    def _advance_rows_torch(self, rows, action, sty) -> torch.Tensor:
        """Move the agent through doors or clamp it to the wall face with pushback.

        Use the pre-move position to determine which side of the wall it starts on.
        """
        a = action.clamp(-1.0, 1.0)
        sl = lambda p: sty[p]
        r = sl("agent.radius").reshape(-1)
        pos = rows[:, 0:2]
        nxt = self._clamp_border(pos + a * sty["agent.speed"].reshape(-1, 1), r)

        half = sl("wall.thickness").trunc().long().div(2, rounding_mode="floor")
        axis1 = sl("wall.axis") > 0.5
        c = float(WALL_CENTER)
        rd = r.double()
        eff_lo = (c - half.double() - rd).to(torch.float32)
        eff_hi = (c + half.double() + rd).to(torch.float32)

        # Use x across a vertical wall and y across a horizontal wall; the other axis locates doors.
        moving = torch.where(axis1, nxt[:, 0], nxt[:, 1])
        started = torch.where(axis1, pos[:, 0], pos[:, 1]) < c
        other = torch.where(axis1, nxt[:, 1], nxt[:, 0])
        open_door = self._in_any_door(other, sl)
        block_lo = started & (moving > eff_lo) & ~open_door
        block_hi = (~started) & (moving < eff_hi) & ~open_door
        moved = torch.where(block_lo, eff_lo - WALL_PUSHBACK, torch.where(block_hi, eff_hi + WALL_PUSHBACK, moving))
        new = torch.stack([torch.where(axis1, moved, nxt[:, 0]), torch.where(axis1, nxt[:, 1], moved)], dim=1)
        out = rows.clone()
        out[:, 0:2] = new
        return out

    def _target_dots(self, s, sl, k):
        """The dots of ``(k, 4)`` agent and target rows: the target, then the agent."""
        return (
            torch.cat([s[:, 2:4].reshape(k, 1, 2), s[:, 0:2].reshape(k, 1, 2)], dim=1),
            torch.cat([sl("target.radius").reshape(k, 1), sl("agent.radius").reshape(k, 1)], dim=1),
            torch.cat([sl("target.color").reshape(k, 1, 3), sl("agent.color").reshape(k, 1, 3)], dim=1),
        )

    def _blend_target_dots(self, img, s, sl, k) -> torch.Tensor:
        """Blend the target before the agent, quantizing to uint8 between blends."""
        img = self._blend_dot(img, s[:, 2:4], sl("target.radius"), sl("target.color"))
        return self._blend_dot(img, s[:, 0:2], sl("agent.radius"), sl("agent.color"))

    @staticmethod
    def reference_sim_state(env) -> np.ndarray:
        return np.asarray(_u(env).agent_position.detach().cpu().numpy(), np.float64)


@register
class TwoRoom(_SourceVariation, _HiddenTargetSemantics, _TwoRoomBase):
    """Two rooms separated by a wall with doors; the reward target is invisible unless ``rendering.render_target``.

    Full state includes the target even though the renderer reads only agent
    position. A compact render row cannot restore the task, and cannot draw the target.
    """

    name = "two-room"
    execution_mode = "NATIVE_JAX"
    state_dim = 2
    state_names = ("agent_x", "agent_y")
    reference_kwargs = {"render_target": False}
    reset_tree_factory = staticmethod(_two_room_reset_tree)
    dynamics_variation_leaves = frozenset(
        {
            "agent.speed",
            "agent.radius",
            "wall.thickness",
            "wall.axis",
            "door.number",
            "door.position",
            "door.size",
        }
    )
    # The source declares these and reads neither.
    undrawn_variation_leaves = frozenset({"wall.border_color", "task.min_steps"})

    simulation_backends = ("torch", "jax", "numba")
    _numba_doors = True
    _numba_on_host = True

    _layered = False
    #: Hidden target positions of the rows that a render call draws; None draws the live targets.
    _frame_targets = None
    #: Whether the current render call can draw the target, known without reading the device.
    _target_call = False
    _with_target = False
    #: The rows that goal_render_state returned last.
    _goal_rows = None

    def __init__(self, *args, simulation_backend="auto", **kwargs):
        """Select the physics implementation.

        With ``"auto"``, environments step in Numba on every device when it imports. Without Numba, CPU environments
        step in JAX and CUDA environments in Torch. ``simulation_backend="torch"``, ``"jax"`` or ``"numba"`` selects
        that implementation. On CUDA, Numba steps host copies of the rows and moves the results to the device.
        """
        super().__init__(*args, simulation_backend=simulation_backend, **kwargs)
        if self.simulation_backend == "jax":
            from .tworoom_jax import Kernel

            self._jax_kernel = Kernel(self.device, self._style.layout)

    def _auto_simulation_backend(self) -> str:
        if _numba_available():
            return "numba"
        return "jax" if self.device.type == "cpu" else "torch"

    def make_variation_space(self) -> Dict:
        structure = self._structure_space()
        structure["wall"] = Dict({**dict(structure["wall"].items()), "border_color": RGBBox(init_value=WALL_C)})
        return Dict(
            {
                "agent": Dict(self._agent_space()),
                "target": Dict(
                    {
                        "color": RGBBox(init_value=TARGET_C),
                        "radius": Box(low=7.0, high=14.0, shape=(1,), init_value=[TARGET_R]),
                    }
                ),
                **structure,
                "rendering": Dict({"render_target": Discrete(2, init_value=0)}),
                "task": Dict({"min_steps": Discrete(100, start=15, init_value=25)}),
            }
        )

    _rule_reads = {"door.size": ("door.size", "door.number", "agent.radius")}
    _rule_text = {"door.size": "one of the first door.number doors needs door.size >= 1.1 * agent.radius"}

    def _source_order(self) -> tuple[str, ...]:
        return _TWO_ROOM_ORDER

    def _source_rule(self, path, value, held) -> bool:
        """The door rule of the source: a door that ``door.number`` opens fits the agent."""
        return _door_fits(value, held["door.number"], held["agent.radius"])

    def draw_reset_values(self, seed=None, options=None):
        """As ``Env.draw_reset_values``; it also refuses the configurations that the source reset refuses.

        When the options sample a leaf of a rule and leave a leaf that the rule reads at its value, the result can
        break the rule: no door that ``door.number`` opens has ``door.size >= 1.1 * agent.radius``, or the agent
        starts in the band of the wall. The source raises then, and so does this reset, with the variation as it was.
        """
        kept, kept_default = self._style, self._variation_is_default
        values = super().draw_reset_values(seed, options)
        sampled = set(self._reset_request(options)[0])
        problem = None
        if sampled & _DOOR_FIT_PATHS:
            leaf = lambda p: self._style[p].detach().cpu().numpy().reshape(self.B, -1)  # noqa: E731
            number, size, radius = leaf("door.number"), leaf("door.size"), leaf("agent.radius")
            bad = [i for i in range(self.B) if not _door_fits(size[i], number[i, 0], radius[i, 0])]
            if bad:
                problem = (
                    f"no door fits the agent in environments {bad}: one of the first door.number doors needs "
                    "door.size >= 1.1 * agent.radius. Sample door.size with door.number and agent.radius"
                )
        if problem is None and sampled & set(_WALL_RESET_PATHS) and "state" not in (options or {}):
            walls = {p: self._style[p].detach().cpu().numpy().reshape(-1) for p in _WALL_RESET_PATHS}
            half = walls["wall.thickness"].astype(np.int64) // 2
            lo = WALL_CENTER - half - walls["agent.radius"].astype(np.float64)
            hi = WALL_CENTER + half + walls["agent.radius"].astype(np.float64)
            positions = np.asarray(values["agent.position"], np.float64)
            across = np.where(walls["wall.axis"] > 0.5, positions[:, 0], positions[:, 1])
            bad = np.flatnonzero((lo <= across) & (across <= hi)).tolist()
            if bad:
                problem = (
                    f"the agent starts in the wall in environments {bad}. Sample agent.position with wall.axis, "
                    "wall.thickness and agent.radius, or pass options['state']"
                )
        if problem is not None:
            self._put_back_variation(kept, kept_default)
            raise ValueError(f"{type(self).__name__}.reset: {problem}")
        return values

    def _configure_variation(self, exact=None) -> None:
        super()._configure_variation(exact)
        self._layered = bool((self._style["rendering.render_target"] > 0.5).any())

    def _advance_rows(self, rows, action, sty):
        if self.simulation_backend == "jax":
            return self._jax_kernel.advance(rows, action, sty.values)
        return super()._advance_rows(rows, action, sty)

    def _observation(self, agent, target, style=None):
        n = int(agent.shape[0])
        rows = self._style.values if style is None else style

        def leaf(path):
            offset, width = self._style.layout[path]
            return rows[:n, offset : offset + width]

        axis = (leaf("wall.axis") > 0.5).reshape(n, 1)
        count = leaf("door.number").trunc().reshape(n, 1)
        positions = leaf("door.position")
        center = torch.full_like(positions, float(WALL_CENTER))
        doors = torch.stack((torch.where(axis, center, positions), torch.where(axis, positions, center)), dim=-1)
        live = torch.arange(MAX_DOOR, device=self.device) < count
        doors = torch.where(live[..., None], doors, 0.0)
        return torch.cat((agent, target, doors.flatten(1)), dim=1)

    _numba_observation = _observation

    def _render_state_input(self, state, **kwargs) -> torch.Tensor:
        """Render a full State; with ``rendering.render_target`` on, the hidden target is drawn from it."""
        variation, style = kwargs.get("variation"), kwargs.get("style")
        if style is None and (variation is None or (isinstance(variation, dict) and _FLAG not in variation)):
            if not self._layered:
                return super()._render_state_input(state, **kwargs)
        state = self.get_state() if state is None else state
        groups = self._groups(state)
        self._check_drawn(state, groups)
        if groups is None:
            targets = state.get(("target", "position"), None)
        else:
            (targets,) = self._fields(state, ("target/position",), groups)
        if targets is not None and not bool(torch.isfinite(targets).all()):
            raise ValueError("State field target.position contains non-finite values")
        self._frame_targets = targets
        try:
            return self._render_checked(self._rows(state, groups), **kwargs)
        finally:
            self._frame_targets = None

    def _render_frame_rows(self, rows: torch.Tensor) -> torch.Tensor:
        if not self._layered:
            return super()._render_frame_rows(rows)
        b, f = rows.shape[:2]
        self._frame_targets = self._target_position[:b].repeat_interleave(f, 0)
        try:
            return super()._render_frame_rows(rows)
        finally:
            self._frame_targets = None

    @torch.no_grad()
    def _render(self, states=None, size=None, supersample=None, variation=None, style=None, out=None):
        # Rows drawn with the installed variation can skip the target without reading the device.
        installed = variation is None and (style is None or self._frame_targets is None and not self._layered)
        self._target_call = self._layered or self._frame_targets is not None or not installed
        try:
            return super()._render(states, size, supersample, variation, style, out)
        finally:
            self._target_call = False

    def _renders_on_host(self, rows: int) -> bool:
        return not (self._target_call or self._layered) and super()._renders_on_host(rows)

    def goal_render_state(self, state):
        """Return ``(N, state_dim)`` compact rows with the agent at the target, as the source draws its target image.

        ``render`` draws them with the current variation; with ``rendering.render_target`` on, it also draws the
        target under the agent. ``set_state`` refuses them.
        """
        rows = super().goal_render_state(state)
        self._goal_rows = rows.detach().clone()
        return rows

    def _render_chunk(self, s, sty, lo: int, hi: int, out=None) -> torch.Tensor:
        if not self._target_call:
            return super()._render_chunk(s, sty, lo, hi, out=out)
        k = hi - lo
        on = (sty[_FLAG][lo:hi] > 0.5).reshape(k)
        count = int(on.sum())
        if count == 0:
            return super()._render_chunk(s, sty, lo, hi, out=out)
        targets = self._frame_targets
        if targets is None:
            goal = self._goal_rows
            if int(s.shape[0]) == self._live_rows and s.data_ptr() == self._get_render_state().data_ptr():
                targets = self._target_position[: self._live_rows]
            elif goal is not None and goal.shape == s.shape and torch.equal(goal.to(s.device), s):
                # Rows from goal_render_state hold the agent on the target.
                targets = s[:, 0:2]
            else:
                raise ValueError(
                    "TwoRoom draws rendering.render_target from the hidden target position, which compact rows "
                    "do not carry; render a full State, or rows from goal_render_state, instead"
                )
        rows = torch.cat([s[:, 0:2], torch.as_tensor(targets, dtype=torch.float32).to(s.device).reshape(-1, 2)], 1)
        self._with_target = True
        try:
            drawn = super()._render_chunk(rows, sty, lo, hi, out=out if count == k else None)
        finally:
            self._with_target = False
        if count == k:
            return drawn
        plain = super()._render_chunk(s, sty, lo, hi, out=out)
        return torch.where(on.to(drawn.device).view(k, 1, 1, 1), drawn, plain)

    def _dots(self, s, sl, k):
        return self._target_dots(s, sl, k) if self._with_target else super()._dots(s, sl, k)

    def blend_dots(self, img, s, sl, k) -> torch.Tensor:
        if self._with_target:
            return self._blend_target_dots(img, s, sl, k)
        return super().blend_dots(img, s, sl, k)

    def sample_states(self, batch: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample agent positions in [14, 209]^2, rejecting positions inside the central wall."""
        rng = rng or self.rng
        n = int(batch)
        lo = WALL_CENTER - WALL_THICKNESS // 2 - AGENT_R
        hi = WALL_CENTER + WALL_THICKNESS // 2 + AGENT_R
        xs = np.empty(n, np.float32)
        filled = 0
        while filled < n:
            cand = rng.uniform(POS_LO, POS_HI, n).astype(np.float32)
            cand = cand[(cand < lo) | (cand > hi)]
            take = min(n - filled, cand.size)
            xs[filled : filled + take] = cand[:take]
            filled += take
        ys = rng.uniform(POS_LO, POS_HI, n).astype(np.float32)
        return np.stack([xs, ys], axis=1)


@register
class TwoRoomTarget(_TwoRoomBase):
    """TwoRoom renderer with a visible target stored in the compact pose."""

    name = "two-room-target"
    state_dim = 4
    state_names = ("agent_x", "agent_y", "target_x", "target_y")
    reference_kwargs = {"render_target": True}
    state_layout = ((("agent", "position"), 2, 0), (("target", "position"), 2, 2))
    STATE = TARGET_STATE
    STATE_FIELD_BOUNDS = {
        "agent/position": (POS_LO, POS_HI, ("agent_x", "agent_y")),
        "target/position": (POS_LO, POS_HI, ("target_x", "target_y")),
    }
    step_reference_groups = (("agent", (0, 1), "euclidean"), ("target", (2, 3), "euclidean"))
    # Seeded resets draw from the same tree and rejection rule as TwoRoom, so they start where
    # stable-worldmodel's TwoRoom does.
    reset_leaves = (
        ResetLeaf("agent.position", (60.0, 112.0)),
        ResetLeaf("target.position", (164.0, 112.0)),
    )
    reset_tree_factory = staticmethod(_two_room_reset_tree)
    row_seeds = True
    goal_render_state = _HiddenTargetSemantics.goal_render_state

    def _reset(self, seed=None, options=None):
        self._reseed(None if per_row(seed) else seed)
        values = self.draw_reset_values(seed, dict(options or {}))
        agent, target = np.stack(list(values["agent.position"])), np.stack(list(values["target.position"]))
        self._set_render_state(np.concatenate([agent, target], axis=1))
        self._live_rows = self.B
        return self.get_state()

    def make_variation_space(self) -> Dict:
        return Dict(
            {
                "agent": Dict(self._agent_space()),
                "target": Dict(
                    {
                        "color": RGBBox(init_value=TARGET_C),
                        "radius": Box(low=7.0, high=14.0, shape=(1,), init_value=[TARGET_R]),
                    }
                ),
                **self._structure_space(),
            }
        )

    def _step(self, action, *, active=None) -> TensorDict:
        return super()._step(action, active=active)

    def _dots(self, s, sl, k):
        return self._target_dots(s, sl, k)

    def blend_dots(self, img, s, sl, k) -> torch.Tensor:
        return self._blend_target_dots(img, s, sl, k)

    def sample_states(self, batch: int, rng: np.random.Generator | None = None) -> np.ndarray:
        rng = rng or self.rng
        agent = TwoRoom.sample_states(self, batch, rng)
        target = rng.uniform(POS_LO, POS_HI, (int(batch), 2)).astype(np.float32)
        return np.concatenate([agent, target], axis=1)

    @staticmethod
    def reference_sim_state(env) -> np.ndarray:
        u = _u(env)
        return np.concatenate(
            [u.agent_position.detach().cpu().numpy(), u.target_position.detach().cpu().numpy()]
        ).astype(np.float64)

    @classmethod
    def reference_set_state(cls, u, st) -> None:
        v = np.asarray(st, np.float32)
        u.agent_position = torch.as_tensor(v[:2], dtype=torch.float32)
        u.target_position = torch.as_tensor(v[2:4], dtype=torch.float32)


class _PiecewiseBase(_TorchNavBase):
    """The open room of the Piecewise classes, with ``grid_n`` x ``grid_n`` motion-bias zones."""

    reference_id = None
    _numba_kind = 1
    _numba_paths: tuple[str, ...] = ("agent.speed", "agent.radius", *(f"zones.bias_{i}" for i in range(N_ZONES)))
    state_dim = 2
    state_names = ("agent_x", "agent_y")
    state_layout = ((("agent", "position"), 2, 0),)
    STATE = AGENT_STATE
    STATE_FIELD_BOUNDS = {"agent/position": (POS_LO, POS_HI, ("agent_x", "agent_y"))}
    dynamics_variation_leaves = frozenset(_numba_paths)
    #: Zones along each side of the arena. The ``grid_n`` argument sets it for one environment.
    grid_n = GRID_N
    reset_tree_factory = staticmethod(_piecewise_reset_tree)

    #: Discrete rendering flags that need the layered compositing path when any environment sets them.
    layer_flags: tuple[str, ...] = ("rendering.render_bias_field",)
    #: The rendering flag that draws the zone tint, or None when the class draws no tint or always draws it.
    tint_flag: str | None = None
    _layered = False
    _tinted = False
    #: Whether the current render call can draw the zone tint, known without reading the device.
    _tint_call = False
    _FIELD_CACHE = _RES.BoundedCache(16, name="navigation.bias_field")

    def __init__(self, *args, grid_n: int = GRID_N, **kwargs):
        """Split the arena into ``grid_n`` x ``grid_n`` zones, as the source's ``grid_n`` argument does.

        Each zone has the ``zones.bias_<i>`` and ``zones.color_<i>`` leaves, ``i = row * grid_n + column``.
        """
        if isinstance(grid_n, bool) or not isinstance(grid_n, (int, np.integer)) or grid_n < 1:
            raise ValueError(f"grid_n must be a positive int, got {grid_n!r}")
        self.grid_n = int(grid_n)
        biases = tuple(f"zones.bias_{i}" for i in range(self.grid_n**2))
        self._numba_paths = ("agent.speed", "agent.radius", *biases)
        self.dynamics_variation_leaves = frozenset(self._numba_paths)
        self.reset_tree_factory = functools.partial(_piecewise_reset_tree, self.grid_n)
        self.render_worker_kwargs = {"grid_n": self.grid_n}
        super().__init__(*args, **kwargs)
        self._zones = _zone_map(self.device, self.grid_n)

    def _common_space(self) -> dict:
        flags = self.layer_flags + (() if self.tint_flag is None else (self.tint_flag,))
        return {
            "agent": Dict(self._agent_space()),
            "background": Dict({"color": RGBBox(init_value=BG_C)}),
            "border": Dict({"color": RGBBox(init_value=BORDER_C)}),
            "rendering": Dict({flag.split(".")[1]: Discrete(2, init_value=0) for flag in flags}),
        }

    def _zone_space(self) -> dict:
        """The bias and the tint of each zone, with the source's bounds and defaults."""
        zones = self.grid_n**2
        biases, colors = _zone_biases(zones), _zone_colors(zones)
        return {
            **{f"bias_{i}": Box(low=-4.0, high=4.0, shape=(2,), init_value=list(biases[i])) for i in range(zones)},
            **{f"color_{i}": RGBBox(init_value=colors[i]) for i in range(zones)},
        }

    def _configure_variation(self, exact=None) -> None:
        super()._configure_variation(exact)
        self._layered = any(bool((self._style[flag] > 0.5).any()) for flag in self.layer_flags)
        self._tinted = self.tint_flag is not None and bool((self._style[self.tint_flag] > 0.5).any())

    def _render_chunk(self, s, sty, lo: int, hi: int, out=None) -> torch.Tensor:
        # The installed variation's flags are cached on the host, so the default path never synchronizes.
        if sty is self._style:
            layered, tinted = self._layered, self._tinted
        else:
            layered = any(bool((sty[flag][lo:hi] > 0.5).any()) for flag in self.layer_flags)
            tinted = self.tint_flag is not None and bool((sty[self.tint_flag][lo:hi] > 0.5).any())
        self._tint_call = tinted
        try:
            if not layered:
                return super()._render_chunk(s, sty, lo, hi, out=out)
            k = hi - lo
            sl = lambda p: sty[p][lo:hi]
            img = self._base_image(sty, lo, hi).expand(k, IMG, IMG, 3)
            img = self._target_layer(img, s, sl, lo, hi)
            on = (sl("rendering.render_bias_field") > 0.5).view(k, 1, 1, 1)
            img = torch.where(on, self._bias_layer(img, sl, k), img)
            return self._blend_dot(img, s[lo:hi, 0:2], sl("agent.radius"), sl("agent.color"))
        finally:
            self._tint_call = False

    def _tint(self, img, sl, k, on=None) -> torch.Tensor:
        """Paint each zone with its ``zones.color_<i>``; ``on`` selects the rows to paint."""
        for i in range(self.grid_n**2):
            mask = self._zones == i
            if on is not None:
                mask = mask.unsqueeze(0) & on.reshape(k, 1, 1)
            img = self._paint(img, mask, sl(f"zones.color_{i}"))
        return img

    def _target_layer(self, img, s, sl, lo, hi):
        return img

    def _bias_layer(self, img, sl, k) -> torch.Tensor:
        """Composite each environment's bias arrows over ``img`` in float32, truncating to uint8."""
        biases = torch.stack([sl(f"zones.bias_{i}").reshape(k, 2) for i in range(self.grid_n**2)], dim=1)
        host = biases.detach().cpu().numpy().astype(np.float32)
        layers = []
        for instance in range(k):
            key = (str(self.device), self.grid_n, host[instance].tobytes())
            hit = _PiecewiseBase._FIELD_CACHE.get(key)
            if hit is None:
                rgba = torch.as_tensor(_bias_field_rgba(host[instance], self.grid_n))
                alpha = rgba[..., 3:].to(torch.float32) / 255.0
                hit = _PiecewiseBase._FIELD_CACHE.put(
                    key, (alpha.to(self.device), rgba[..., :3].to(torch.float32).to(self.device))
                )
            layers.append(hit)
        alpha = torch.stack([a for a, _ in layers])
        overlay = torch.stack([o for _, o in layers])
        return (img.to(torch.float32) * (1.0 - alpha) + overlay * alpha).to(torch.uint8)

    def _source_order(self) -> tuple[str, ...]:
        return _piecewise_order(self.grid_n**2)

    def sample_states(self, batch: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample agent positions uniformly from [14, 209]^2."""
        rng = rng or self.rng
        return rng.uniform(POS_LO, POS_HI, (int(batch), 2)).astype(np.float32)

    def _advance_rows_torch(self, rows, action, sty) -> torch.Tensor:
        """Apply the current zone bias to the action, then clamp the result to the arena."""
        a = action.clamp(-1.0, 1.0)
        r = sty["agent.radius"].reshape(-1)
        pos = rows[:, 0:2]
        play = float(IMG - 2 * BORDER)
        grid = self.grid_n
        # Compute zone indices in float64 like the source Python floats; rounding can select another zone.
        offset = pos.double() - float(BORDER)
        # Keep a tensor denominator: CUDA scalar division may use a rounded reciprocal at zone boundaries.
        denominator = torch.full_like(offset, play)
        idx = (offset / denominator * grid).trunc().long().clamp(0, grid - 1)
        zone = idx[:, 1] * grid + idx[:, 0]
        n = int(pos.shape[0])
        biases = torch.stack([sty[f"zones.bias_{i}"].reshape(n, 2) for i in range(grid * grid)], dim=1)
        bias = biases[torch.arange(n, device=pos.device), zone]
        nxt = pos + a * sty["agent.speed"].reshape(n, 1) + bias
        out = rows.clone()
        out[:, 0:2] = self._clamp_border(nxt, r)
        return out

    @staticmethod
    def reference_sim_state(env) -> np.ndarray:
        return np.asarray(_u(env).agent_position.detach().cpu().numpy(), np.float64)


@register
class Piecewise(_SourceVariation, _HiddenTargetSemantics, _PiecewiseBase):
    """Open room with motion-bias zones and a reward target; the zones and the target are invisible by default.

    The ``rendering.render_zones``, ``rendering.render_target`` and ``rendering.render_bias_field`` leaves draw the
    zone tint, the target and the bias arrows, as the source draws them.
    """

    name = "piecewise"
    reference_kwargs: dict = {}
    layer_flags = ("rendering.render_target", "rendering.render_bias_field")
    tint_flag = "rendering.render_zones"
    # The source declares it and reads it nowhere.
    undrawn_variation_leaves = frozenset({"task.min_steps"})
    #: The rows that goal_render_state returned last.
    _goal_rows = None

    def make_variation_space(self) -> Dict:
        target = {
            "color": RGBBox(init_value=TARGET_C),
            "radius": Box(low=7.0, high=14.0, shape=(1,), init_value=[TARGET_R]),
        }
        return Dict(
            {
                **self._common_space(),
                "target": Dict(target),
                "task": Dict({"min_steps": Discrete(100, start=15, init_value=25)}),
                "zones": Dict(self._zone_space()),
            }
        )

    def _step(self, action, *, active=None) -> TensorDict:
        return super()._step(action, active=active)

    def base_image(self, sl, k) -> torch.Tensor:
        img = self._fill(k, sl("background.color"))
        if self._tint_call:
            img = self._tint(img, sl, k, sl("rendering.render_zones") > 0.5)
        return self._paint(img, self._border, sl("border.color"))

    _frame_targets = None

    def _render_state_input(self, state, **kwargs) -> torch.Tensor:
        """Render full state; the target, hidden from the compact rows, is drawn from it when enabled."""
        state = self.get_state() if state is None else state
        groups = self._groups(state)
        self._check_drawn(state, groups)
        if groups is None:
            self._frame_targets = state.get(("target", "position"))
        else:
            (self._frame_targets,) = self._fields(state, ("target/position",), groups)
        try:
            return self._render_checked(self._rows(state, groups), **kwargs)
        finally:
            self._frame_targets = None

    def _drawn_fields(self):
        return (*super()._drawn_fields(), (("target", "position"), 2))

    def goal_render_state(self, state):
        """Return ``(N, state_dim)`` compact rows with the agent at the target, as the source draws its target image.

        ``render`` draws them with the current variation; with ``rendering.render_target`` on, it also draws the
        target under the agent. ``set_state`` refuses them.
        """
        rows = super().goal_render_state(state)
        self._goal_rows = rows.detach().clone()
        return rows

    def _target_layer(self, img, s, sl, lo, hi):
        targets = self._frame_targets
        if targets is None:
            goal = self._goal_rows
            if int(s.shape[0]) == self._live_rows and s.data_ptr() == self._get_render_state().data_ptr():
                targets = self._target_position[: self._live_rows]
            elif goal is not None and goal.shape == s.shape and torch.equal(goal.to(s.device), s):
                # Rows from goal_render_state hold the agent on the target.
                targets = s[:, 0:2]
            else:
                raise ValueError(
                    "Piecewise draws rendering.render_target from the hidden target position, which "
                    "compact rows do not carry; render a full State, or rows from goal_render_state, instead"
                )
        pos = torch.as_tensor(targets, device=self.device, dtype=torch.float32).reshape(-1, 2)[lo:hi]
        on = (sl("rendering.render_target") > 0.5).view(-1, 1, 1, 1)
        return torch.where(on, self._blend_dot(img, pos, sl("target.radius"), sl("target.color")), img)


@register
class PiecewiseZones(_SourceVariation, _PiecewiseBase):
    """Piecewise renderer with a distinct tint for each motion-bias zone."""

    name = "piecewise-zones"
    # Seeded resets draw the agent from the same tree as Piecewise, so they start where
    # stable-worldmodel's Piecewise does.
    reset_leaves = (ResetLeaf("agent.position", (60.0, 112.0)),)

    def _reset(self, seed=None, options=None):
        self._reseed(None if per_row(seed) else seed)
        values = self.draw_reset_values(seed, dict(options or {}))
        self._set_render_state(np.stack(list(values["agent.position"])))
        self._live_rows = self.B
        return self.get_state()

    def make_variation_space(self) -> Dict:
        return Dict({**self._common_space(), "zones": Dict(self._zone_space())})

    def _step(self, action, *, active=None) -> TensorDict:
        return super()._step(action, active=active)

    def base_image(self, sl, k) -> torch.Tensor:
        img = self._tint(self._fill(k, sl("background.color")), sl, k)
        return self._paint(img, self._border, sl("border.color"))


# Reference figure size is 5×5 inches at 100 dpi.
SIZE = 500
WORLD = 5.0
PX_PER_UNIT = SIZE / WORLD
MAX_WALLS = 6
MIN_WALLS = 4

MAZE_AGENT_C = (255, 0, 0)
MAZE_GOAL_C = (0, 255, 0)
MAZE_WALL_C = (0, 0, 0)
MAZE_BG_C = (255, 255, 255)
MAZE_AGENT_R = 0.1
MAZE_GOAL_R = 0.2
MAZE_GOAL_POS = (4.5, 4.5)
N_WALLS = 5
ACTION_LIMIT = 0.2
MAZE_AGENT_SPEED = 1.0

# One output pixel in world units, used by the fixed-resolution axes border.
PX = WORLD / SIZE
# Fractional darkening of the antialiased axes border against the background.
SPINE_AA = 14.0 / 255.0


def _default_walls(
    max_walls: int = MAX_WALLS, wall_min_size: float = 0.5, wall_max_size: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """Generate the source default wall sizes and positions.

    Draw sizes before positions from the same seeded RNG; swapping the draws
    changes the maze. The source passes the size bounds as float32 arrays.
    """
    rng = np.random.default_rng(234232)
    low, high = np.float32(wall_min_size), np.float32(wall_max_size)
    shape = rng.uniform(low=low, high=high, size=(max_walls, 2)).astype(np.float32)
    pos = rng.uniform(low=1.0, high=3.5, size=(max_walls, 2)).astype(np.float32)
    return shape, pos


DEFAULT_WALL_SHAPE, DEFAULT_WALL_POS = _default_walls()
_GOAL_IMAGE_PATHS = (
    "background.color",
    "walls.number",
    "walls.shape",
    "walls.positions",
    "walls.color",
    "goal.radius",
    "goal.color",
    "agent.radius",
    "agent.color",
    "rendering.show_goal",
)


def _maze_touches(position, radius, number, shapes, positions) -> bool:
    """The source's wall test in its float32 arithmetic: the disc touches one of the first ``number`` walls."""
    x, y = position[0], position[1]
    for (x1, y1), (w, h) in zip(positions[:number], shapes[:number], strict=True):
        x2, y2 = x1 + w, y1 + h
        left, right = (x1, x2) if x1 <= x2 else (x2, x1)
        top, bottom = (y1, y2) if y1 <= y2 else (y2, y1)
        if radius <= 0:
            if left <= x <= right and top <= y <= bottom:
                return True
            continue
        cx, cy = np.clip(x, left, right), np.clip(y, top, bottom)
        if (cx - x) ** 2 + (cy - y) ** 2 <= radius**2:
            return True
    return False


def _maze_walls_fit(positions, held) -> bool:
    """The source's wall rule: the first ``walls.number`` walls lie in the arena and touch neither disc."""
    number, shapes = int(held["walls.number"]), held["walls.shape"]
    pos, size = positions[:number], shapes[:number]
    x, y, w, h = pos[:, 0], pos[:, 1], size[:, 0], size[:, 1]
    inside = (
        np.all((x >= 0) & (x <= WORLD))
        and np.all((y >= 0) & (y <= WORLD))
        and np.all(x + w <= WORLD)
        and np.all(y + h <= WORLD)
    )
    return bool(inside) and not any(
        _maze_touches(held[f"{entity}.position"], held[f"{entity}.radius"], number, shapes, positions)
        for entity in ("agent", "goal")
    )


@register
class SimplePointMaze(_SourceVariation, _GymReferencePort):
    """Point navigation in a 5×5 arena with rectangular walls and a reward goal that ``rendering.show_goal`` draws."""

    name = "simple-point-maze"
    execution_mode = "NATIVE_TORCH"
    _step_outputs_owned = True
    # The goal image is replaced at reset and restore and never written, so steps share it.
    _shared_outputs = (("info", "goal"),)
    state_dim = 4
    state_names = ("agent_x", "agent_y", "goal_x", "goal_y")
    default_size = native_size = SIZE
    reference_id = None
    reference_kwargs = {"show_goal": True}
    reference_render_args = ("rgb_array",)
    action_dim = 2
    action_low = -ACTION_LIMIT
    action_high = ACTION_LIMIT
    state_layout = (
        (("agent", "position"), 2, 0, torch.float64),
        (("goal", "position"), 2, 2),
        (("task", "cached_goal_agent_position"), 2, None),
        (("task", "state_is_float64"), 1, None, torch.bool),
    )
    STATE = MAZE_STATE
    STATE_FIELD_BOUNDS = {
        "agent/position": (0.0, WORLD, ("agent_x", "agent_y")),
        "goal/position": (0.0, WORLD, ("goal_x", "goal_y")),
        "task/cached_goal_agent_position": (0.0, WORLD, ()),
        "task/state_is_float64": (0, 1, ()),
    }

    #: The source's wall settings; the constructor arguments of the same names set them for one environment.
    max_walls = MAX_WALLS
    min_walls = MIN_WALLS
    wall_min_size = 0.5
    wall_max_size = 1.5
    reset_tree_factory = staticmethod(functools.partial(_simple_maze_reset_tree, MAX_WALLS, MIN_WALLS, 0.5, 1.5))
    reset_leaves = (
        ResetLeaf("agent.position", (0.5, 0.5)),
        ResetLeaf("goal.position", MAZE_GOAL_POS, sampled=False),
    )
    _draws_reset_leaves = True
    _rule_reads = {
        "agent.position": ("agent.position", "agent.radius", "walls.number", "walls.shape", "walls.positions"),
        "goal.position": ("goal.position", "goal.radius", "walls.number", "walls.shape", "walls.positions"),
        "walls.positions": (
            "walls.positions",
            "walls.number",
            "walls.shape",
            "agent.position",
            "agent.radius",
            "goal.position",
            "goal.radius",
        ),
    }
    _rule_text = {
        "agent.position": "the agent disc must not touch a wall",
        "goal.position": "the goal disc must not touch a wall",
        "walls.positions": "each wall must lie in the arena and touch neither the agent disc nor the goal disc",
    }
    color_exactness_applicability = {
        "leaves": ("goal.color",),
        "mechanism": "the source draws the goal as a matplotlib Circle with alpha=0.5, which Agg "
        "composites as floor(bg + (c - bg) * 128/255) over the background",
        "max_shading_factor": 128 / 255,
        "official_renderer_fails_the_same_check": True,
        "official_renderer_evidence": "on the default white background the official goal centre is "
        "[135, 143, 227] for [17, 33, 200] and [227, 135, 143] for [200, 17, 33], the composite above",
        "evidence": ("tests/unit/test_envs_classic_nav.py::test_simple_point_maze_goal_is_an_agg_alpha_composite",),
    }
    dynamics_variation_leaves = frozenset(
        {
            "agent.speed",
            "agent.radius",
            "goal.radius",
            "walls.number",
            "walls.shape",
            "walls.positions",
        }
    )

    def make_variation_space(self) -> Dict:
        shape, positions = _default_walls(self.max_walls, self.wall_min_size, self.wall_max_size)
        walls = (self.max_walls, 2)
        return Dict(
            {
                "agent": Dict(
                    {
                        "color": RGBBox(init_value=MAZE_AGENT_C),
                        "radius": Box(low=0.05, high=0.5, shape=(1,), init_value=[MAZE_AGENT_R]),
                        "speed": Box(low=0.05, high=2.0, shape=(1,), init_value=[MAZE_AGENT_SPEED]),
                    }
                ),
                "goal": Dict(
                    {
                        "color": RGBBox(init_value=MAZE_GOAL_C),
                        "radius": Box(low=0.05, high=0.5, shape=(1,), init_value=[MAZE_GOAL_R]),
                    }
                ),
                "walls": Dict(
                    {
                        "number": Discrete(
                            self.max_walls - self.min_walls + 1, start=self.min_walls, init_value=N_WALLS
                        ),
                        "color": RGBBox(init_value=MAZE_WALL_C),
                        "shape": Box(low=self.wall_min_size, high=self.wall_max_size, shape=walls, init_value=shape),
                        "positions": Box(low=0.0, high=WORLD, shape=walls, init_value=positions),
                    }
                ),
                "background": Dict({"color": RGBBox(init_value=MAZE_BG_C)}),
                "rendering": Dict({"show_goal": Discrete(2, init_value=1)}),
            }
        )

    def __init__(
        self,
        *args,
        max_walls: int = MAX_WALLS,
        min_walls: int = MIN_WALLS,
        wall_min_size: float = 0.5,
        wall_max_size: float = 1.5,
        **kwargs,
    ):
        """Build the walls as the source's constructor arguments of the same names build them.

        Args:
            *args: Forwarded to ``Env``, such as ``num_envs``.
            max_walls: The number of wall slots: ``walls.shape`` and ``walls.positions`` hold ``(max_walls, 2)``
                values, and ``walls.number`` is at most ``max_walls``.
            min_walls: The smallest ``walls.number``.
            wall_min_size: The lower bound of the width and the height of a wall, ``walls.shape``.
            wall_max_size: The upper bound of the width and the height of a wall.
            **kwargs: Forwarded to ``Env``, such as ``device``.

        Raises:
            ValueError: If the default variation does not fit these settings: ``walls.number`` 5 must be in
                ``[min_walls, max_walls]``, and the default walls must keep the wall rule. The source raises
                ``AssertionError`` then.
        """
        if not min_walls <= N_WALLS <= max_walls:
            raise ValueError(
                f"SimplePointMaze: the default walls.number, {N_WALLS}, must be in [min_walls, max_walls]; got "
                f"[{min_walls}, {max_walls}]"
            )
        if not wall_min_size <= wall_max_size:
            raise ValueError(
                f"SimplePointMaze: wall_min_size {wall_min_size} is larger than wall_max_size {wall_max_size}"
            )
        self.max_walls, self.min_walls = int(max_walls), int(min_walls)
        self.wall_min_size, self.wall_max_size = float(wall_min_size), float(wall_max_size)
        settings = (self.max_walls, self.min_walls, self.wall_min_size, self.wall_max_size)
        self.reset_tree_factory = functools.partial(_simple_maze_reset_tree, *settings)
        self.render_worker_kwargs = dict(zip(("max_walls", "min_walls", "wall_min_size", "wall_max_size"), settings))
        super().__init__(*args, **kwargs)
        held = self._held_rows(self._sampler())[0]
        for path, text in self._rule_text.items():
            if not self._source_rule(path, held[path], held):
                raise ValueError(f"SimplePointMaze: the default variation breaks the rule of {path}: {text}")
        self._cached_goal_agent_position = torch.full((self.B, 2), 0.5, device=self.device, dtype=torch.float32)
        self._agent_position = torch.full((self.B, 2), 0.5, device=self.device, dtype=torch.float64)
        self._state_is_float64 = torch.zeros(self.B, 1, device=self.device, dtype=torch.bool)
        # False while no environment holds a float64 state: steps of narrower actions then skip the float64 path.
        self._wide = False
        self._cached_goal_image = torch.zeros(self.B, SIZE, SIZE, 3, device=self.device, dtype=torch.uint8)
        self._goal_painter = GoalPainter(WORLD)

    def _source_order(self) -> tuple[str, ...]:
        return _MAZE_ORDER

    def _source_rule(self, path, value, held) -> bool:
        if path == "walls.positions":
            return _maze_walls_fit(value, held)
        entity = path.split(".")[0]
        radius = held[f"{entity}.radius"]
        return not _maze_touches(
            value, radius, int(held["walls.number"]), held["walls.shape"], held["walls.positions"]
        )

    def _hidden_state(self):
        return {
            ("task", "cached_goal_agent_position"): self._cached_goal_agent_position[: self._live_rows],
            ("task", "state_is_float64"): self._state_is_float64[: self._live_rows],
        }

    def _live_state(self):
        return {("agent", "position"): self._agent_position[: self._live_rows]}

    def _restore_state(self, state):
        self._set_render_state(self._pack_render_state(state))
        cached, state_is_float64, agent = self._fields(
            state, ("task/cached_goal_agent_position", "task/state_is_float64", "agent/position")
        )
        self._cached_goal_agent_position.copy_(cached.to(device=self.device, dtype=torch.float32).reshape(self.B, 2))
        state_is_float64 = state_is_float64.to(device=self.device, dtype=torch.bool).reshape(self.B, 1)
        agent = agent.to(device=self.device, dtype=torch.float64).reshape(self.B, 2)
        agent = torch.where(state_is_float64, agent, agent.to(torch.float32).to(torch.float64))
        self._agent_position.copy_(agent)
        self._render_state[:, 0:2].copy_(agent.to(torch.float32))
        self._state_is_float64.copy_(state_is_float64)
        self._wide = bool(state_is_float64.any())
        self._regenerate_cached_goal()

    def _set_render_state(self, states, variation=None, style=None):
        super()._set_render_state(states, variation=variation, style=style)
        n = self._live_rows
        self._agent_position[:n].copy_(self._render_state[:n, 0:2].to(torch.float64))
        self._state_is_float64[:n].zero_()
        if n == self.B:
            self._wide = False
        return self

    def draw_reset_values(self, seed=None, options=None):
        """Draw the reset as the source draws it: the named leaves, the rules, then the start of the goal image.

        The source draws its goal image with the agent at one more draw of ``agent.position``, which
        ``task.cached_goal_agent_position`` keeps. ``variation_values``, which the source does not take, set their
        leaves after the draws and before the rule checks. When the options name leaves or set values and a value
        breaks a rule, the reset raises ``ValueError`` where the source raises, and the variation does not change.
        A reset without ``options["variation"]`` checks only the rules of the ``variation_values``, so a variation
        from ``set_variation`` that breaks a rule still resets.
        """
        leaves, values = self._reset_request(options)
        named = "variation" in (options or {})
        names = (options or {}).get("variation", leaves)
        sampler = self._sampler()
        rows = self._held_rows(sampler)
        cached, drawn = [], set()
        for instance, (held, row_seed) in enumerate(zip(rows, row_seed_list(seed, self.B), strict=True)):
            try:
                drawn |= sampler.draw(row_seed, held, names)
                for path, value in values.items():
                    if path in sampler.nodes:
                        held.update(
                            sampler.held({path: _instance_value(value, instance, self.B, sampler.width(path))})
                        )
                sampler.check(held, (drawn if named else set()) | set(values))
                cached.append(sampler.leaf("agent.position", held, keep=False))
            except _Refused as refusal:
                raise self._refusal(instance, refusal) from None
        reset_paths = {leaf.path for leaf in self.reset_leaves}
        variation = {p: np.stack([held[p].reshape(-1) for held in rows]) for p in sampler.order if p in drawn}
        variation = {p: v for p, v in variation.items() if p not in reset_paths}
        variation.update({p: v for p, v in values.items() if p not in reset_paths})
        self._restore_variation(variation)
        out = {path: np.asarray(value) for path, value in variation.items()}
        for path in reset_paths:
            out[path] = np.stack([held[path] for held in rows]).astype(np.float32)
        out["task.cached_goal_agent_position"] = np.stack(cached).astype(np.float32)
        return out

    def _reset(self, seed=None, options=None):
        values = self.draw_reset_values(seed, options)
        starts, goals = values["agent.position"], values["goal.position"]
        self._set_render_state(np.concatenate([starts, goals], axis=1))
        self._agent_position.copy_(torch.as_tensor(starts, device=self.device, dtype=torch.float64))
        self._state_is_float64.zero_()
        self._wide = False
        self._cached_goal_agent_position.copy_(
            torch.as_tensor(values["task.cached_goal_agent_position"], device=self.device)
        )
        self._live_rows = self.B
        self._regenerate_cached_goal()
        return self.get_state()

    def _regenerate_cached_goal(self):
        """Rebuild the source-compatible ``info.goal`` image from state and variation.

        Use Matplotlib Agg for this cached task image; stepping and normal
        rendering use the native implementation. Step outputs share the image,
        so replace it and never write into it.
        """
        n = self.B
        style = {path: self._style[path].detach().cpu().numpy() for path in _GOAL_IMAGE_PATHS}
        rows = dict(
            background=style["background.color"] / 255.0,
            number=style["walls.number"].reshape(n),
            shapes=style["walls.shape"].reshape(n, self.max_walls, 2),
            positions=style["walls.positions"].reshape(n, self.max_walls, 2),
            wall_color=style["walls.color"] / 255.0,
            goal=self._render_state[:n, 2:4].detach().cpu().numpy(),
            goal_radius=style["goal.radius"].reshape(n),
            goal_color=style["goal.color"] / 255.0,
            agent=self._cached_goal_agent_position[:n].detach().cpu().numpy(),
            agent_radius=style["agent.radius"].reshape(n),
            agent_color=style["agent.color"] / 255.0,
            show_goal=style["rendering.show_goal"].reshape(n) > 0.5,
        )
        images = goal_frames(self._goal_painter, rows, SIZE)
        self._cached_goal_image = torch.as_tensor(images, device=self.device)

    def goal_render_state(self, state):
        """Return ``(N, 4)`` compact rows of the goal frame, which ``render`` draws as the source draws its goal image.

        The agent is at ``task.cached_goal_agent_position``, the extra start that the reset drew for the goal image,
        and the goal is at ``goal.position``. ``render`` draws them with the current variation, so with
        ``rendering.show_goal`` set to 0 the goal is not drawn. ``set_state`` refuses them.
        """
        self._check_open("goal_render_state")
        if not isinstance(state, TensorDict):
            raise TypeError("SimplePointMaze.goal_render_state needs a full State")
        agent, goal = self._fields(state, ("task/cached_goal_agent_position", "goal/position"))
        return torch.cat([agent, goal], dim=1).to(device=self.device, dtype=torch.float32)

    def scene(self, states, variation: dict | None = None, style=None) -> Scene2D:
        s = torch.as_tensor(states, device=self.device, dtype=torch.float32).reshape(-1, 4)
        n = int(s.shape[0])
        sty = self.resolve_style(style, variation, batch=n)
        sb = SceneBuilder(n, device=self.device, vertices=4)

        bg = sty["background.color"]
        shape = sty["walls.shape"].reshape(n, self.max_walls, 2)
        pos = sty["walls.positions"].reshape(n, self.max_walls, 2)
        num = sty["walls.number"].trunc()
        wcol = sty["walls.color"]
        for i in range(self.max_walls):
            # Keep disabled wall slots so primitive count stays fixed; rectangles use center coordinates.
            sb.add_rect(pos[:, i] + 0.5 * shape[:, i], shape[:, i], wcol, enabled=num > i)
        # Static caching is valid only when wall appearance is shared across the batch.
        sb.mark_static()

        # Agg rounds alpha=.5 to 128/255. The goal avoids walls, so pre-blend against the background.
        bg64 = bg.to(torch.float64)
        goal64 = sty["goal.color"].to(torch.float64)
        goal_blend = torch.floor(bg64 + (goal64 - bg64) * ((128.0 - 1e-9) / 255.0)).to(torch.float32)
        sb.add_disc(s[:, 2:4], sty["goal.radius"], goal_blend, enabled=sty["rendering.show_goal"] > 0.5)
        sb.add_disc(s[:, 0:2], sty["agent.radius"], sty["agent.color"])

        # Draw the axes border last, above walls. The gray top band is row 1, below the black row 0.
        grey = bg * (1.0 - SPINE_AA)
        edges = (
            (0.0, WORLD - 2 * PX, WORLD, WORLD - PX, grey),  # row 1
            (0.0, 0.0, WORLD, PX, grey),  # row 499
            (PX, 0.0, 2 * PX, WORLD, grey),  # col 1
            (WORLD - PX, 0.0, WORLD, WORLD, grey),  # col 499
            (0.0, WORLD - PX, WORLD, WORLD, None),  # row 0   (black)
            (0.0, 0.0, PX, WORLD, None),
        )  # col 0   (black)
        black = torch.zeros(n, 3, device=self.device, dtype=torch.float32)
        for x0, y0, x1, y1, col in edges:
            sb.add_rect(((x0 + x1) * 0.5, (y0 + y1) * 0.5), (x1 - x0, y1 - y0), black if col is None else col)
        return sb.build(background=bg, world=(0.0, 0.0, WORLD, WORLD), flip_y=True)

    def _render(
        self,
        states=None,
        size: int | None = None,
        supersample: int | None = None,
        variation: dict | None = None,
        style=None,
        out=None,
    ) -> torch.Tensor:
        """Render at 500×500 only; the reference axes borders are defined in output pixels."""
        t = int(size or self.size)
        if t != SIZE:
            raise ValueError(
                f"SimplePointMaze renders at {SIZE}px only (got {t}): the reference is a 5x5 inch "
                f"matplotlib figure at 100 dpi whose axes spine is a fixed width in output pixels."
            )
        return super()._render(states, size=t, supersample=supersample, variation=variation, style=style, out=out)

    def _wall_boxes(self, sty, n):
        shape = sty["walls.shape"].reshape(n, self.max_walls, 2)
        pos = sty["walls.positions"].reshape(n, self.max_walls, 2)
        num = sty["walls.number"].trunc().view(n, 1)
        lo = torch.minimum(pos, pos + shape)
        hi = torch.maximum(pos, pos + shape)
        live = torch.arange(self.max_walls, device=self.device).view(1, -1) < num
        return lo, hi, live

    def _collides(self, p, sty, n) -> torch.Tensor:
        """Return whether each agent disc touches a live wall, using closest-point box distances."""
        lo, hi, live, reach = self._walls(sty, n)
        c = torch.clamp(p.unsqueeze(1), lo, hi)
        d2 = ((c - p.unsqueeze(1)) ** 2).sum(-1)
        return (live & (d2 <= reach)).any(1)

    def _walls(self, sty, n):
        """The wall boxes, the live walls and the squared agent radius of ``sty``.

        On the CPU they are kept for the installed Variation until its values change.
        """
        values = sty.values
        hit = self.__dict__.get("_wall_cache")
        if hit is not None and hit[0] is values and hit[1] == values._version and hit[2] == n:
            return hit[3]
        r = sty["agent.radius"].reshape(n, 1)
        walls = (*self._wall_boxes(sty, n), r * r)
        if sty is self._style and self.device.type == "cpu":
            self.__dict__["_wall_cache"] = (values, values._version, n, walls)
        return walls

    def sample_states(self, batch: int, rng: np.random.Generator | None = None) -> np.ndarray:
        """Sample positions uniformly from [0, 5]^2, rejecting discs that touch walls."""
        rng = rng or self.rng
        n = int(batch)
        sty = self.resolve_style(batch=1)
        out = np.empty((n, 2), np.float32)
        filled = 0
        for _ in range(1000):
            if filled >= n:
                break
            cand = rng.uniform(0.0, WORLD, (n, 2)).astype(np.float32)
            t = torch.as_tensor(cand, device=self.device)
            ok = ~self._collides(t, sty.for_batch(n, owner="SimplePointMaze.sample_states"), n)
            keep = cand[ok.cpu().numpy()]
            take = min(n - filled, len(keep))
            out[filled : filled + take] = keep[:take]
            filled += take
        if filled < n:
            raise RuntimeError(
                "agent.position rejection sampling did not converge; the wall layout leaves no free space"
            )
        goal = np.broadcast_to(np.asarray(MAZE_GOAL_POS, np.float32), (n, 2)).copy()
        return np.concatenate([out, goal], axis=1)

    def _advance_rows(self, rows, action, sty) -> torch.Tensor:
        """Move, reject collisions, then clamp to the arena.

        Check collisions before clamping the candidate position; reversing that
        order can allow movement along walls that the source rejects.
        """
        a = action.clamp(-ACTION_LIMIT, ACTION_LIMIT)
        pos = rows[:, 0:2]
        nxt = pos + sty["agent.speed"].reshape(-1, 1) * a
        blocked = self._collides(nxt, sty, int(rows.shape[0]))
        nxt = torch.where(blocked.unsqueeze(1), pos, nxt).clamp(0.0, WORLD)
        out = rows.clone()
        out[:, 0:2] = nxt
        return out

    def _outputs(self, state, goal_image: bool = True, style=None):
        agent, goal, flags = self._fields(state, ("agent/position", "goal/position", "task/state_is_float64"))
        distance = torch.linalg.vector_norm(agent.to(torch.float32) - goal, dim=1).to(torch.float64)
        if self._wide:
            distance64 = torch.linalg.vector_norm(agent - goal.to(torch.float64), dim=1)
            distance = torch.where(flags.reshape(-1), distance64, distance)
        radius = (self._style if style is None else style)["goal.radius"]
        terminated = distance < radius[: len(agent)].reshape(-1).to(torch.float64)
        n = int(state.batch_size[0])
        reward = torch.where(
            terminated,
            torch.ones(n, device=self.device, dtype=torch.float64),
            torch.full((n,), -0.01, device=self.device, dtype=torch.float64),
        )
        observation = agent.clone() if self._wide and bool(flags.any()) else agent.to(torch.float32)
        outputs = {
            "state": state,
            "reward": reward,
            "terminated": terminated,
            "truncated": torch.zeros(n, device=self.device, dtype=torch.bool),
            "observation": observation,
        }
        if goal_image:
            outputs["info"] = {"goal": self._cached_goal_image if n == self.B else self._cached_goal_image[:n]}
        return build_tensordict(outputs, [n], self.device)

    @staticmethod
    def _action_tensor(action, device) -> torch.Tensor:
        """The action as NumPy promotes it: float16 and float32 stay, other types become float64."""
        action_tensor = torch.as_tensor(action, device=device)
        if action_tensor.dtype not in (torch.float16, torch.float32, torch.float64):
            action_tensor = action_tensor.to(torch.float64)
        return action_tensor

    def _advance_agent(self, agent, action, sty, state_is_float64):
        """Advance with the source NumPy dtype-promotion rules for float16/32/64 actions."""
        action_tensor = self._action_tensor(action, self.device).reshape(-1, self.action_dim)
        action_promotes = action_tensor.dtype == torch.float64
        use64 = state_is_float64.reshape(-1) | action_promotes
        limit = float(np.float32(ACTION_LIMIT))

        def advance(dtype):
            p = agent.to(dtype)
            a = action_tensor.to(dtype).clamp(-limit, limit)
            speed = sty["agent.speed"].reshape(-1, 1).to(dtype)
            nxt = p + speed * a
            blocked = self._collides(nxt, sty, int(p.shape[0]))
            return torch.where(blocked.unsqueeze(1), p, nxt).clamp(0.0, WORLD), blocked

        value32, _ = advance(torch.float32)
        if not (self._wide or action_promotes):
            # No environment holds or takes a float64 value, so every one steps in float32.
            return value32.to(torch.float64), state_is_float64
        value64, blocked64 = advance(torch.float64)
        value = torch.where(use64.unsqueeze(1), value64, value32.to(torch.float64))
        next_is_float64 = state_is_float64.reshape(-1) | (action_promotes & ~blocked64)
        return value, next_is_float64.reshape(-1, 1)

    def _step(self, action, *, active=None) -> TensorDict:
        self._check_open("step")
        action = self._action_tensor(action, self.device)
        agent, state_is_float64 = self._advance_agent(
            self._agent_position, action, self._style, self._state_is_float64
        )
        self._wide = self._wide or action.dtype == torch.float64
        if active is not None:
            agent = torch.where(active[:, None], agent, self._agent_position)
            state_is_float64 = torch.where(active[:, None], state_is_float64, self._state_is_float64)
        self._agent_position.copy_(agent)
        self._state_is_float64.copy_(state_is_float64)
        self._render_state[:, 0:2].copy_(agent.to(torch.float32))
        return self._outputs(self._stepped_state())

    @torch.no_grad()
    def _host_step(self, action, move):
        """A single float32 step on CUDA, replayed as one CUDA graph; None otherwise."""
        if self.device.type != "cuda" or self._wide or self._live_rows != self.B:
            return None
        act = self._action_tensor(action, self.device)
        if act.dtype == torch.float64:
            return None
        self._check_open("step")
        graph = self._graph_step()
        return graph.result(act.reshape(self.B, self.action_dim), move.sequence, move.state_indices, move.final_state)

    def _graph_compute(self, action, style):
        """``_step`` of float32 actions while no environment holds a float64 state, without host reads."""
        sty = self._style_of(style)
        agent, _ = self._advance_agent(self._agent_position, action, sty, self._state_is_float64)
        self._agent_position.copy_(agent)
        self._render_state[:, 0:2].copy_(agent.to(torch.float32))
        return self._outputs(self._snapshot(self._render_state), goal_image=False, style=sty)

    def _graph_live(self):
        return [self._agent_position, self._render_state]

    def _graph_key(self):
        return (
            self._agent_position.data_ptr(),
            self._render_state.data_ptr(),
            self._state_is_float64.data_ptr(),
            self._cached_goal_agent_position.data_ptr(),
        )

    def _graph_shared(self):
        return {("info", "goal"): self._cached_goal_image}

    @classmethod
    def reference_set_state(cls, u, st) -> None:
        value = np.asarray(st, np.float32).reshape(4)
        u.state = value[:2].copy()
        u.variation_space["agent"]["position"]._value = value[:2].copy()
        u.variation_space["goal"]["position"]._value = value[2:4].copy()

    @staticmethod
    def reference_sim_state(env) -> np.ndarray:
        u = getattr(env, "unwrapped", env)
        return np.concatenate(
            [np.asarray(u.state, np.float32), np.asarray(u.variation_space["goal"]["position"].value, np.float32)]
        ).astype(np.float64)

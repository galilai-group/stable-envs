from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np

from . import physics as _physics
from .batch import XX, XZ, ZZ, scalar_tolerance, tolerance
from .goals import VARIANTS, domain_key, goal_reward, make_task
from .instances import DMCInstances
from .registered import apply_appearance, apply_floor_friction, compile_physics, normalized, source_model
from .state import core_fields

CONFIG: dict[str, dict[str, Any]] = {
    "cheetah": {"nq": 9, "nv": 9, "nu": 6, "time_limit": 25.0, "control_timestep": None},
    "hopper": {"nq": 7, "nv": 7, "nu": 4, "time_limit": 20.0, "control_timestep": 0.02},
    "walker": {"nq": 9, "nv": 9, "nu": 6, "time_limit": 25.0, "control_timestep": 0.025},
}


CONTINUATION_FIELDS = {
    domain: {**core_fields(cfg["nq"], cfg["nv"]), **_physics.state_fields(domain)} for domain, cfg in CONFIG.items()
}


def _apply_registered_defaults(domain, model):
    """Apply registered reset values before compiling the model."""
    apply_appearance(model, light="top" if domain == "hopper" else "light")
    floor = model.find("geom", "ground" if domain == "cheetah" else "floor")
    apply_floor_friction(floor)

    density_geoms = {
        "cheetah": ("torso", "bfoot"),
        "hopper": ("torso", "foot"),
        "walker": ("torso", "left_foot"),
    }[domain]
    for name in density_geoms:
        model.find("geom", name).density = 1000.0

    if domain == "walker":
        floor.zaxis = np.array([0.0, 0.0, 1.0], np.float32)


def _make_env(key, seed):
    """Construct Cheetah, Hopper or Walker simulator ``key`` (a domain or a variant) with registered defaults."""
    from dm_control.rl import control

    domain = domain_key(key)
    if domain == "cheetah":
        from dm_control.suite import cheetah as module
    elif domain == "hopper":
        from dm_control.suite import hopper as module
    elif domain == "walker":
        from dm_control.suite import walker as module
    else:
        raise ValueError(f"Unsupported continuation domain {key!r}")

    task = make_task(key, seed)
    xml, assets = module.get_model_and_assets()
    model = source_model(module, xml, assets)
    _apply_registered_defaults(domain, model)
    physics = compile_physics(module.Physics, model, f"{domain}.xml")
    cfg = CONFIG[domain]
    kwargs = {"time_limit": cfg["time_limit"]}
    if cfg["control_timestep"] is not None:
        kwargs["control_timestep"] = cfg["control_timestep"]
    return normalized(control.Environment(physics, task, **kwargs))


class DMCContinuationAdapter(DMCInstances):
    """Cheetah, Hopper and Walker environments, of the domain task or a variant."""

    def __init__(self, key, num_envs, device="cpu", seed=0):
        domain = domain_key(key)
        if domain not in CONFIG:
            raise ValueError(f"Unsupported continuation domain {key!r}")
        self.domain = domain
        cfg = CONFIG[domain]
        super().__init__(key, num_envs, device, seed, lambda s: _make_env(key, s), core_fields(cfg["nq"], cfg["nv"]))

    def _info(self, env, instance):
        physics, domain = env.physics, self.domain
        if domain == "cheetah":
            extra = {
                "speed": physics.speed(),
                "torso_height": physics.named.data.xpos["torso", "z"],
                "bfoot_height": physics.named.data.xpos["bfoot", "z"],
                "ffoot_height": physics.named.data.xpos["ffoot", "z"],
                "angmomentum": physics.named.data.subtree_angmom["torso"][1],
            }
        elif domain == "hopper":
            extra = {
                "speed": physics.speed(),
                "height": physics.height(),
                "angmomentum": physics.named.data.subtree_angmom["torso"][1],
            }
        else:
            extra = {
                "speed": physics.horizontal_velocity(),
                "torso_height": physics.torso_height(),
                "torso_upright": physics.torso_upright(),
                "left_foot_height": physics.named.data.xpos["left_foot", "z"],
                "right_foot_height": physics.named.data.xpos["right_foot", "z"],
                "left_thigh_height": physics.named.data.xpos["left_thigh", "z"],
                "right_thigh_height": physics.named.data.xpos["right_thigh", "z"],
            }
        common = {"qpos": physics.data.qpos.copy(), "qvel": physics.data.qvel.copy()}
        return float("nan"), {**common, **{key: np.asarray(value, np.float64) for key, value in extra.items()}}


class HopperBatch:
    """Hopper Hop, or with ``hopping`` False Hopper Stand, batch environments."""

    def __init__(self, b, models, hopping=True):
        m, self.hopping = models[0], hopping
        self.torso, self.foot = m.body("torso").id, m.body("foot").id
        self.speed_adr = int(m.sensor("torso_subtreelinvel").adr[0])
        self.touch = [int(m.sensor(name).adr[0]) for name in ("touch_toe", "touch_heel")]
        self.qpos, self.qvel, self.xipos = b.bind("qpos"), b.bind("qvel"), b.bind("xipos")
        self.sensordata, self.angmom, self.ctrl = b.bind("sensordata"), b.bind("subtree_angmom"), b.bind("ctrl")

    def _height(self):
        return self.xipos[:, self.torso, 2] - self.xipos[:, self.foot, 2]

    def reward(self):
        standing = tolerance(self._height(), (0.6, 2))
        if not self.hopping:
            small_control = tolerance(self.ctrl, margin=1, value_at_margin=0, sigmoid="quadratic").mean(axis=1)
            return standing * ((small_control + 4) / 5)
        speed = self.sensordata[:, self.speed_adr]
        return standing * tolerance(speed, bounds=(2, float("inf")), margin=1, value_at_margin=0.5, sigmoid="linear")

    def observation(self):
        touch = np.log1p(self.sensordata[:, self.touch])
        return np.concatenate([self.qpos[:, 1:], self.qvel, touch], axis=1, dtype=np.float32)

    def info(self):
        return np.full(len(self.qpos), np.nan), {
            "qpos": self.qpos,
            "qvel": self.qvel,
            "speed": self.sensordata[:, self.speed_adr],
            "height": self._height(),
            "angmomentum": self.angmom[:, self.torso, 1],
        }


class CheetahBatch:
    """Cheetah Run batch environments."""

    #: Settling steps of dm_control's reset that the batch runs between ``begin_reset`` and ``end_reset``.
    RESET_STEPS = 199
    #: The reset draws no normal variates, so a seeded reset leaves no cached gaussian in the task RNG.
    RESET_DRAWS_NORMALS = False
    #: A batch of the same models on more threads for the settling steps, or None to settle on the step batch.
    settle_batch = None

    def __init__(self, b, models):
        import mujoco

        m = models[0]
        self.b, self._spec = b, mujoco.mjtState.mjSTATE_INTEGRATION
        self._actuation = mujoco.mjtDisableBit.mjDSBL_ACTUATION
        self._limits = [self._joint_limits(model) for model in models]
        self.torso, self.bfoot, self.ffoot = (m.body(name).id for name in ("torso", "bfoot", "ffoot"))
        self.speed_adr = int(m.sensor("torso_subtreelinvel").adr[0])
        self.qpos, self.qvel, self.xpos = b.bind("qpos"), b.bind("qvel"), b.bind("xpos")
        self.sensordata, self.angmom = b.bind("sensordata"), b.bind("subtree_angmom")

    @staticmethod
    def _joint_limits(m):
        """The model, its limited joints and their ranges, which dm_control's Cheetah reset draws uniformly from."""
        import mujoco

        assert m.nq == m.njnt and m.opt.integrator != mujoco.mjtIntegrator.mjINT_RK4
        limited = m.jnt_limited == 1
        return m, limited, *m.jnt_range[limited].T.copy()

    @property
    def _settling(self):
        return self.b if self.settle_batch is None else self.settle_batch

    def begin_reset(self, env, instance):
        """dm_control's Cheetah reset up to its 200 settling steps, and ``mj_step2`` of the first one.

        dm_control's legacy step ends the first settling step with ``mj_step2`` on the stages of the state before the
        draw. The other 199 steps and the closing ``mj_step1`` are ``mj_step`` calls, which the batch runs. The MuJoCo
        calls are those of dm_control, without its wrappers. Returns the warning counts after the reset's forward pass,
        which dm_control does not check.
        """
        import mujoco

        physics = env.physics
        assert physics.legacy_step
        m, d = physics.model.ptr, physics.data.ptr
        limits = self._limits[instance]
        _, limited, lower, upper = limits if limits[0] is m else self._joint_limits(m)
        mujoco.mj_resetData(m, d)
        flags = m.opt.disableflags
        m.opt.disableflags = flags | self._actuation
        mujoco.mj_forward(m, d)
        m.opt.disableflags = flags
        warnings = physics._warnings.copy()
        d.qpos[limited] = env.task.random.uniform(lower, upper)
        mujoco.mj_step2(m, d)
        mujoco.mj_getState(m, d, self._settling.state[instance], self._spec)
        return warnings

    def batch_reset(self, ids, begun):
        """The settling steps of environments ``ids`` on the batch threads."""
        import mujoco
        from dm_control.rl.control import PhysicsError

        b = self._settling
        warnings = b.warning[ids, :, 1].copy()
        b.step(ids, self.RESET_STEPS, stage=mujoco.mjtStage.mjSTAGE_VEL)
        if (bad := ids[(b.warning[ids, :, 1] > warnings).any(axis=1)]).size:
            raise PhysicsError(f"Physics state is invalid in environments {bad.tolist()}")
        return begun

    def end_reset(self, env, instance, value):
        """The rest of dm_control's Cheetah reset after the settling steps: time 0 and a forward pass."""
        import mujoco
        from dm_control.rl.control import PhysicsError

        physics, task = env.physics, env.task
        m, d = physics.model.ptr, physics.data.ptr
        mujoco.mj_setState(m, d, self._settling.state[instance], self._spec)
        d.time = 0
        task._timeout_progress = 0
        if task.visualize_reward:
            task.after_step(physics)
        flags = m.opt.disableflags
        m.opt.disableflags = flags | self._actuation
        mujoco.mj_forward(m, d)
        m.opt.disableflags = flags
        if (physics._warnings > value).any():
            raise PhysicsError(f"Physics state is invalid in environment {instance}")

    def reward(self):
        speed = self.sensordata[:, self.speed_adr]
        return tolerance(speed, bounds=(10, float("inf")), margin=10, value_at_margin=0, sigmoid="linear")

    def observation(self):
        return np.concatenate([self.qpos[:, 1:], self.qvel], axis=1, dtype=np.float32)

    def info(self):
        return np.full(len(self.qpos), np.nan), {
            "qpos": self.qpos,
            "qvel": self.qvel,
            "speed": self.sensordata[:, self.speed_adr],
            "torso_height": self.xpos[:, self.torso, 2],
            "bfoot_height": self.xpos[:, self.bfoot, 2],
            "ffoot_height": self.xpos[:, self.ffoot, 2],
            "angmomentum": self.angmom[:, self.torso, 1],
        }


class WalkerBatch:
    """Walker batch environments of dm_control's planar walker task at ``move_speed`` (Walk at 1)."""

    def __init__(self, b, models, move_speed=1):
        m, self.move_speed = models[0], move_speed
        self.torso = m.body("torso").id
        limbs = ("left_foot", "right_foot", "left_thigh", "right_thigh")
        self.limbs = {f"{name}_height": m.body(name).id for name in limbs}
        self.speed_adr = int(m.sensor("torso_subtreelinvel").adr[0])
        self.qpos, self.qvel, self.xpos = b.bind("qpos"), b.bind("qvel"), b.bind("xpos")
        self.xmat, self.sensordata = b.bind("xmat"), b.bind("sensordata")

    def reward(self):
        standing = scalar_tolerance(self.xpos[:, self.torso, 2], bounds=(1.2, float("inf")), margin=0.6)
        stand_reward = (3 * standing + (1 + self.xmat[:, self.torso, ZZ]) / 2) / 4
        if self.move_speed == 0:
            return stand_reward
        speed, target = self.sensordata[:, self.speed_adr], self.move_speed
        move = tolerance(
            speed, bounds=(target, float("inf")), margin=target / 2, value_at_margin=0.5, sigmoid="linear"
        )
        return stand_reward * (5 * move + 1) / 6

    def observation(self):
        orientations = self.xmat[:, 1:][:, :, [XX, XZ]].reshape(len(self.xmat), -1)
        return np.concatenate([orientations, self.xpos[:, self.torso, 2:], self.qvel], axis=1, dtype=np.float32)

    def info(self):
        return np.full(len(self.qpos), np.nan), {
            "qpos": self.qpos,
            "qvel": self.qvel,
            "speed": self.sensordata[:, self.speed_adr],
            "torso_height": self.xpos[:, self.torso, 2],
            "torso_upright": self.xmat[:, self.torso, ZZ],
            **{key: self.xpos[:, body, 2] for key, body in self.limbs.items()},
        }


def goal_tolerance(x, bounds=(0.0, 0.0), margin=0.0, sigmoid="gaussian", value_at_margin=0.1):
    """dm_control's ``rewards.tolerance`` of a per-environment scalar, as the goal rewards call it."""
    if margin != 0 and sigmoid in ("gaussian", "long_tail"):
        return scalar_tolerance(x, bounds, margin, sigmoid, value_at_margin)
    return tolerance(x, bounds, margin, sigmoid, value_at_margin)


def _goal_batch(key, base):
    """The batch task of goal variant ``key``: ``base`` with the goal's reward of its task quantities."""

    class GoalBatch(base):
        def reward(self):
            return goal_reward(key, self.info()[1], goal_tolerance)

    GoalBatch.__name__ = GoalBatch.__qualname__ = f"{base.__name__}[{key}]"
    return GoalBatch


_DOMAIN_BATCH = {"cheetah": CheetahBatch, "hopper": HopperBatch, "walker": WalkerBatch}
CONTINUATION_BATCH = {
    **_DOMAIN_BATCH,
    "hopper-stand": partial(HopperBatch, hopping=False),
    "walker-stand": partial(WalkerBatch, move_speed=0),
    "walker-run": partial(WalkerBatch, move_speed=8),
    **{
        key: _goal_batch(key, _DOMAIN_BATCH[domain])
        for key, (domain, args) in VARIANTS.items()
        if domain in _DOMAIN_BATCH and "goal" in args
    },
}

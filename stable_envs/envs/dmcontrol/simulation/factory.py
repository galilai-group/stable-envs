"""Construct the same domain implementation in local and batch execution."""

from collections.abc import Callable
from functools import partial

import torch

from .... import tuning
from ...._core.cpus import cpu_limit
from .aligned import ALIGNED_BATCH, ALIGNED_FIELDS, MODEL_KEYS, DMCAlignedAdapter
from .aligned import CONFIG as ALIGNED
from .batch import DMCBatchAdapter
from .continuation import CONFIG as CONTINUATION
from .continuation import CONTINUATION_BATCH, CONTINUATION_FIELDS, DMCContinuationAdapter
from .first_family import FIRST_FAMILY_BATCH, FIRST_FAMILY_FIELDS, REACHER_FIELDS, FirstFamilyAdapter, ReacherAdapter
from .goals import VARIANTS, aliased
from .humanoid import HUMANOID_CONFIG, HUMANOID_FIELDS, DMCHumanoidAdapter, HumanoidBatch
from .reacher_qpos import QPOS_BATCH, QPOS_FIELDS, ReacherQPosAdapter

DMCAdapter = FirstFamilyAdapter | ReacherAdapter | DMCAlignedAdapter | DMCContinuationAdapter | DMCHumanoidAdapter
FACTORIES: dict[str, Callable[..., DMCAdapter]] = {
    **{domain: partial(FirstFamilyAdapter, domain) for domain in FIRST_FAMILY_FIELDS},
    **{domain: partial(DMCAlignedAdapter, domain) for domain in ALIGNED},
    **{domain: partial(DMCContinuationAdapter, domain) for domain in CONTINUATION},
    "reacher": ReacherAdapter,
    "humanoid": DMCHumanoidAdapter,
    "reacher-qpos_match": ReacherQPosAdapter,
}
_VARIANT_FACTORIES: dict[str, Callable[[str], Callable[..., DMCAdapter]]] = {
    "quadruped": lambda key: partial(DMCAlignedAdapter, key),
    **dict.fromkeys(CONTINUATION, lambda key: partial(DMCContinuationAdapter, key)),
    "reacher": lambda key: partial(ReacherAdapter, key=key),
    "humanoid": lambda key: partial(DMCHumanoidAdapter, key=key),
}
FACTORIES.update({key: _VARIANT_FACTORIES[domain](key) for key, (domain, _) in VARIANTS.items()})
#: Full state fields per simulator key.
FIELDS = aliased(
    {
        **FIRST_FAMILY_FIELDS,
        **REACHER_FIELDS,
        **ALIGNED_FIELDS,
        **CONTINUATION_FIELDS,
        "humanoid": HUMANOID_FIELDS,
        "reacher-qpos_match": QPOS_FIELDS,
    }
)
ACTION_DIMS = aliased(
    {
        **dict.fromkeys(FIRST_FAMILY_FIELDS, 1),
        **dict.fromkeys(REACHER_FIELDS, 2),
        **{key: cfg["nu"] for key, cfg in ALIGNED.items()},
        **{key: cfg["nu"] for key, cfg in CONTINUATION.items()},
        "humanoid": HUMANOID_CONFIG["nu"],
        "reacher-qpos_match": 2,
    }
)
#: Batch task per simulator key: rewards, observations and info for all environments at once.
BATCH_TASKS = {
    **FIRST_FAMILY_BATCH,
    **ALIGNED_BATCH,
    **CONTINUATION_BATCH,
    **QPOS_BATCH,
    "humanoid": HumanoidBatch,
    "humanoid-stand": partial(HumanoidBatch, move_speed=0),
    "humanoid-run": partial(HumanoidBatch, move_speed=10),
}
#: State fields that follow qpos in the compact render row, in order.
RENDER_KEYS = aliased(MODEL_KEYS)


def make_local(domain: str, num_envs: int, device: str | torch.device = "cpu", seed: int = 0) -> DMCAdapter:
    try:
        factory = FACTORIES[domain]
    except KeyError:
        raise ValueError(f"Unsupported DMC domain {domain!r}") from None
    return factory(num_envs, device, seed)


#: Batch rows per ``mujoco.batch`` thread by domain: about 0.1 ms of MuJoCo work per thread and step call (waking a
#: thread can cost about as much), and at least two rows, as each thread that a call waits for can be the late one.
#: Measured on two hosts; see "DM Control threads" in docs/performance-tuning.md.
ENVS_PER_THREAD: dict[str, int] = {
    "acrobot": 13,
    "ball_in_cup": 2,
    "cartpole": 12,
    "cartpole-balance": 12,
    "cheetah": 10,
    "finger": 10,
    "finger-spin": 10,
    "finger-turn_easy": 10,
    "hopper": 3,
    "humanoid": 2,
    "manipulator": 2,
    "pendulum": 40,
    "point_mass-easy": 36,
    "quadruped": 2,
    "reacher": 33,
    "reacher-qpos_match": 33,
    "swimmer-swimmer6": 2,
    "walker": 2,
}
ENVS_PER_THREAD = aliased(ENVS_PER_THREAD)


def batch_threads(num_envs: int) -> int:
    """The ``dmc_threads`` setting, at most one thread per CPU in the process affinity and one per environment."""
    cpus = cpu_limit()
    return min(tuning.get("dmc_threads", path="dmc-sim", size=0, batch=num_envs) or 1, cpus, num_envs)


def step_threads(domain: str, num_envs: int, most: int) -> int:
    """At most ``most`` threads, and one per ``ENVS_PER_THREAD`` rows of ``domain``."""
    return max(1, min(most, -(-num_envs // ENVS_PER_THREAD.get(domain, 1))))


def make_batch(
    domain: str, num_envs: int, device: str | torch.device = "cpu", seed: int = 0, threads: int | None = None
) -> DMCBatchAdapter:
    """``make_local`` environments stepped in one mujoco.batch on ``threads`` threads.

    Without ``threads``, a step uses at most ``batch_threads`` threads, and fewer for a domain whose step has little
    MuJoCo work (``step_threads``); the long settling call of a ``THREADED_RESETS`` reset uses ``batch_threads``.
    """
    reset_threads = threads
    if threads is None:
        reset_threads = batch_threads(num_envs)
        threads = step_threads(domain, num_envs, reset_threads)
    instances = make_local(domain, num_envs, device, seed)
    return DMCBatchAdapter(instances, BATCH_TASKS[domain], threads, reset_threads)

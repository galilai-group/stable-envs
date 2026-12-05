"""Independent pinned Fetch snapshots and public-State field extraction."""

import copy
import weakref

import gymnasium as gym
import numpy as np
import torch

#: The values that each source env's last reset drew, which the source doesn't keep after a step.
_RESETS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def record_reset(env):
    """Keep the object start position that the reset of ``env`` drew; call it after every reset.

    The comparisons reset without variation, so no ``block.angle`` or ``camera.angle_delta`` is set and both are zero.
    """
    raw = env.unwrapped
    _RESETS[raw] = dict(
        initial_object_position=raw.data.qpos[15:18].copy() if raw.has_object else None,
        initial_object_angle=np.zeros(1) if raw.has_object else None,
        camera_angle_delta=np.zeros(2),
    )


def snapshot(env):
    """Read the independent source's continuation fields, without a library adapter."""
    raw = env.unwrapped
    limit = env
    while not isinstance(limit, gym.wrappers.TimeLimit):
        limit = limit.env
    gripper = raw.model.body("robot0:gripper_link").id
    return dict(
        {
            name: getattr(raw.data, name).copy()
            for name in (
                "qpos",
                "qvel",
                "qacc_warmstart",
                "mocap_pos",
                "mocap_quat",
                "ctrl",
                "qfrc_applied",
                "xfrc_applied",
            )
        },
        time=np.asarray(raw.data.time),
        goal=raw.goal.copy(),
        initial_gripper_xpos=raw.initial_gripper_xpos.copy(),
        elapsed=np.asarray(limit._elapsed_steps),
        max_episode_steps=np.asarray(limit._max_episode_steps),
        rng=copy.deepcopy(raw.np_random.bit_generator.state),
        controller_position=raw.data.xpos[gripper].copy(),
        controller_quaternion=raw.data.xquat[gripper].copy(),
        **{key: value.copy() for key, value in _RESETS[raw].items() if value is not None},
    )


def differences(a, b, prefix=""):
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys()
        result = {}
        for key in a:
            result.update(differences(a[key], b[key], prefix + "/" + str(key)))
        return result
    if isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b)
        result = {}
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            result.update(differences(x, y, prefix + "/" + str(i)))
        return result
    a, b = np.asarray(a), np.asarray(b)
    assert a.shape == b.shape and a.dtype == b.dtype, (prefix, a.shape, b.shape, a.dtype, b.dtype)
    if np.array_equal(a, b):
        return {}
    delta = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.dtype.kind in "bifu" else None
    return {prefix: dict(max_abs=delta, shape=list(a.shape), dtype=str(a.dtype))}


def source_state(rows):
    """Independent extraction from source snapshots, never an adapter export."""
    columns = {}
    for key, source in [
        ("qpos", "qpos"),
        ("qvel", "qvel"),
        ("time", "time"),
        ("warmstart", "qacc_warmstart"),
        ("goal", "goal"),
        ("task/initial_gripper_xpos", "initial_gripper_xpos"),
        ("controller/position", "controller_position"),
        ("controller/quaternion", "controller_quaternion"),
        ("lifecycle/elapsed_steps", "elapsed"),
        ("task/camera_angle_delta", "camera_angle_delta"),
    ]:
        columns[key] = torch.from_numpy(np.stack([np.atleast_1d(row[source]) for row in rows]))
    # The source has one mocap body, the target of the gripper.
    columns["mocap/position"] = torch.from_numpy(np.stack([row["mocap_pos"][0] for row in rows]))
    columns["mocap/quaternion"] = torch.from_numpy(np.stack([row["mocap_quat"][0] for row in rows]))
    has_object = "initial_object_position" in rows[0]
    if has_object:
        for key in ("initial_object_position", "initial_object_angle"):
            columns[f"task/{key}"] = torch.from_numpy(np.stack([row[key] for row in rows]))
    for key, field in [("state_words", "state"), ("increment_words", "inc")]:
        words = [
            np.frombuffer(int(row["rng"]["state"][field]).to_bytes(16, "little"), dtype="<u4").astype(np.int64)
            for row in rows
        ]
        columns[f"rng/{key}"] = torch.from_numpy(np.stack(words))
    for field in ("has_uint32", "uinteger"):
        columns[f"rng/{field}"] = torch.tensor([[row["rng"][field]] for row in rows], dtype=torch.int64)
    assert all(row["rng"]["bit_generator"] == "PCG64" for row in rows)
    from stable_envs.envs.fetch.simulation.adapter import fetch_schema

    schema = fetch_schema(columns["qpos"].shape[1], columns["qvel"].shape[1], has_object)
    return schema.fold(columns, [len(rows)])

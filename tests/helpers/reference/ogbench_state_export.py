"""Reference OGBench per-row State exporters for exact paired export checks.

A fixed copy of the export formulas and dtype conversions, kept separate from the
env's column-based exporter so the two can be compared.
"""

import mujoco
import numpy as np
import torch

from stable_envs.envs.ogbench.simulation.manipulation import (
    FLAGS,
    MODEL_VALUES,
    field,
    pcg_encode,
    rngs,
    site_ids,
    target_values,
    task_values,
)
from stable_envs.envs.ogbench.simulation.maze import _uint128_bytes, maze_schema


def maze_state(self):
    self._check_open()
    schema = maze_schema("point")
    rows = []
    for i, env in enumerate(self.envs):
        algorithm, keys, position, has_gauss, cached = self._global_rng[i]
        assert algorithm == "MT19937"
        pcg = env.np_random.bit_generator.state
        assert pcg["bit_generator"] == "PCG64"
        values = {
            "root/position": env.data.qpos.copy(),
            "root/velocity": env.data.qvel.copy(),
            "simulator/time": [env.data.time],
            "simulator/warmstart": env.data.qacc_warmstart.copy(),
            "output/prev_qpos": self._prev_qpos[i].copy(),
            "output/prev_qvel": self._prev_qvel[i].copy(),
            "task/goal_pos": env.model.geom("target").pos.copy(),
            "task/id": [0 if env.cur_task_id is None else env.cur_task_id],
            "rng/env_state": _uint128_bytes(pcg["state"]["state"]),
            "rng/env_inc": _uint128_bytes(pcg["state"]["inc"]),
            "rng/env_has_uint32": [pcg["has_uint32"]],
            "rng/env_uinteger": [pcg["uinteger"]],
            "rng/global_keys": keys.astype(np.int64),
            "rng/global_position": [position],
            "rng/global_has_gauss": [has_gauss],
            "rng/global_cached_gaussian": [cached],
        }
        rows.append({name: torch.as_tensor(values[name], dtype=where.dtype) for name, where in schema.slices.items()})
    stacked = {name: torch.stack([row[name] for row in rows]) for name in schema.slices}
    return schema.fold(stacked, [len(rows)], self.device)


def manipulation_row(self, env):
    values = {"compatibility/signature": self.signature}
    for name, flag in FLAGS.items():
        size = mujoco.mj_stateSize(env.model, flag)
        if size:
            value = np.empty(size, np.float64)
            mujoco.mj_getState(env.model, env.data, value, flag)
            values[field("physics", name)] = value.astype(bool) if name == "eq_active" else value
    pos, rot = site_ids(env)
    values.update(
        {
            "controller/site_xpos": env.data.site_xpos[pos].copy(),
            "controller/site_xmat": env.data.site_xmat[rot].copy(),
            "output/gripper_force": env.data.body("ur5e/robotiq/right_pad").cfrc_ext.copy(),
            "output/prev_qpos": env._prev_qpos.copy(),
            "output/prev_qvel": env._prev_qvel.copy(),
            "task/goal_observation": env._cur_goal_ob.copy(),
            **{f"task/goal_scene/{name}": value.copy() for name, value in env.goal_scene.items()},
            "task/id": np.array([-1 if env.cur_task_id is None else env.cur_task_id], np.int64),
            "task/reward_id": np.array([-1 if env._reward_task_id is None else env._reward_task_id], np.int64),
            **target_values(env),
            "task/success": np.array([env._success], bool),
            "lifecycle/reset_next_step": np.array([env._reset_next_step], bool),
        }
    )
    for key, value in task_values(env).items():
        values[field("task", "payload", key)] = value
    if self.family == "Scene":
        for key in ("cur_button_states", "prev_button_states", "target_button_states"):
            values[field("scene", key)] = np.asarray(getattr(env, "_" + key), np.int64).copy()
        for key in ("target_drawer_pos", "target_window_pos"):
            values[field("scene", key)] = np.array([getattr(env, "_" + key)], np.float64)
    for name in sorted(env.supported_variations):
        node = env.variation_space._walk(name)
        values[field("variation", "current", name)] = np.asarray(node.value, np.float64).copy()
        values[field("variation", "anchor", name)] = np.asarray(node.init_value, np.float64).copy()
    for namespace, source in [("compiled", env._model_values), ("mjcf", env._mjcf_values)]:
        for key in MODEL_VALUES:
            values[field("model", namespace, key)] = source[key].copy()
    for name, rng in rngs(env).items():
        for key, value in pcg_encode(rng).items():
            values[field("rng", name, key)] = value
    _, key, position, flag, cached = env.task_rng.get_state()
    values.update(
        {
            "rng/task/key": key.astype(np.int64),
            "rng/task/position": np.array([position], np.int64),
            "rng/task/has_gauss": np.array([flag], np.int64),
            "rng/task/cached_gaussian": np.array([cached], np.float64),
        }
    )
    return self.schema.fold({k: torch.as_tensor(v.copy()) for k, v in values.items()}, [], self.device)


def manipulation_state(self):
    self._check_open()
    return torch.stack([manipulation_row(self, env) for env in self.envs])

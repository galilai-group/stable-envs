# OGBench

[OGBench](https://github.com/seohongpark/ogbench) ([Park et al., 2024](https://arxiv.org/abs/2410.20092)) is a benchmark for offline goal-conditioned reinforcement learning. stable-envs has 27 of its tasks as classes: 25 locomotion mazes, where a point mass, an ant or a humanoid moves through a maze to a goal cell, and 2 manipulation tasks, `OGBCube` and `OGBScene`, where a UR5e arm with a gripper moves objects on a table. MuJoCo steps every environment of a batch in one call on CPU and MuJoCo Warp steps them on CUDA. stable-envs draws the maze [frames](../terms.md#frame) with its own ray caster, and Cube and Scene with MuJoCo OpenGL or MJWarp.

```python
# needs the ogbench extra
import stable_envs as snv

with snv.PointMazeLargeNavigate(num_envs=8, device="cpu") as env:
    state = env.reset(seed=0)
    print(env.render().shape)      # torch.Size([8, 224, 224, 3])
```

## Install

The mazes need the `ogbench` extra, and their default physics on CUDA also needs the `mjwarp` extra. Cube and Scene need `mujoco==3.17.0` and the `ogbench-manipulation` extra, and on CUDA their default physics and `supersample` 2 or more also need `ogbench-manipulation-gpu`; see [What each family needs](../install.md#what-each-family-needs).

The maze classes default to `device="cuda"`; pass `device="cpu"` on a machine without a GPU. Cube and Scene default to `device="cpu"`.

## Task

OGBench sets `success` when the agent reaches the goal, and the step output reports that value as `success`. In a maze, the body must be close to the goal position. In Cube and Scene, each object must match its goal state.

Each maze class name has three parts:

- The body: `PointMaze`, `AntMaze` or `HumanoidMaze`.
- The maze size: `Medium`, `Large`, `Giant` or `Teleport`. The teleport maze has cells that move the agent to another cell.
- The dataset: `Navigate`, `Stitch` or `Explore`. The suffix selects the OGBench task and leaves the frames unchanged: classes that differ only in the suffix have the same clips. The exception is `PointMazeLargeNavigate`, which draws OGBench's state-observation scene, with a checker floor, white walls and the goal disc.

The argument `ob_type` selects the scene, as OGBench's argument of that name does. `ob_type="pixels"` draws the scene of OGBench's pixel observations, with gray walls and no goal. `ob_type="states"` draws the state-observation scene, with the checker floor, white walls, the light that follows the body and the goal disc. The default is the scene of the class: `"states"` for `PointMazeLargeNavigate` and `"pixels"` for the other classes. In the state-observation scene, the compact render rows also hold the goal position. The step output `observation` is OGBench's state observation for each value of `ob_type`.

The maze classes take the task arguments of OGBench's maze:

| Argument | Default | Effect |
|---|---|---|
| `terminate_at_goal` | `True` | Sets `terminated` when the body reaches the goal. |
| `success_timing` | `"post"` | Computes the success, the reward and `terminated` before (`"pre"`) or after (`"post"`) the action. |
| `add_noise_to_goal` | `True` | Adds OGBench's noise to the goal cell of a task. |
| `reward_task_id` | `None` | Selects OGBench's single-task mode: each reset starts this task (0 selects task 1), the reset options `task_id` and `task_info` have no effect, and the reward is 0 at the goal and -1 at other positions. |

OGBench's single-task environments, such as `pointmaze-large-singletask-task2-v0`, use `reward_task_id`, `add_noise_to_goal=False` and `success_timing="pre"`.

stable-envs does not have OGBench's arena maze (`maze_type="arena"`) and ball maze (the `antsoccer` tasks) yet. A name such as `PointMazeArenaNavigate` or `AntSoccerArenaNavigate` raises `NotImplementedError`.

`env.source_info(state)` gives OGBench's maze info for each batch row of a state: `observation` (OGBench's state observation), `xy`, `qpos`, `qvel`, `prev_qpos`, `prev_qvel` and `success` (1.0 when `xy` is in the goal tolerance, else 0.0). The values come from the state. After a teleport, the step outputs hold the position before the teleport, and `source_info` holds the position after it. With `success_timing="pre"`, the step `success` is that of the state before the step. `prev_qpos` and `prev_qvel` are the `qpos` and `qvel` before the last step, as in OGBench's step info. OGBench does not give them after a reset. After a reset, the state holds the `qpos` and `qvel` of the reset in these fields.

## Simulation

The maze [state](../terms.md#state) holds the joint positions and velocities of the body, the clock and the solver warm start, the joint positions and velocities before the last step, the task and goal, and the generators. It has one tensor for each group: `maze.physics.float64` changes on every step, and `maze.host.float64`, `maze.host.int64`, `maze.host.uint8` and `maze.host.bool` change only at reset, restore and teleport. The fields are `root.position`, `root.orientation` and `joints.position` (the point body has only `root.position`), `root.velocity`, `joints.velocity`, `simulator.time`, `simulator.warmstart`, `output.prev_qpos`, `output.prev_qvel`, `task.goal_pos`, `task.id` and `rng.*`. `output.prev_qpos` has one value for each joint position (2 for the point, 15 for the ant, 28 for the humanoid), and `output.prev_qvel` one for each joint velocity (2, 14 and 27). Read a field by name with `snv.get_field(state, "root.position")`.

A reset draws the task from NumPy's legacy global RNG, as OGBench does, and each environment keeps its own copy of that RNG in the state. The reset option `task_id` selects one of the five OGBench evaluation tasks instead: `reset(seed, options={"task_id": 3})` gives task 3 to every environment, and `options={"task_id": [1, 2, 3, 4]}` gives one task to each environment. The start and the goal are the cells of the task, with the noise that OGBench adds, and `task.id` holds the task. As in OGBench, a reset with `task_id` does not draw a task from the RNG. `OGBCube` and `OGBScene` also accept one `task_id` for each environment.

The reset option `task_info` gives the start and the goal cells, as OGBench's option of that name: `options={"task_info": {"init_ij": (1, 1), "goal_ij": (6, 6)}}` gives these cells to every environment. The cells can also be `(num_envs, 2)` arrays, or the option can be a list with one mapping for each environment. The reset adds OGBench's noise to the cells, and `task.id` is 0. When the options have both `task_id` and `task_info`, `task_id` selects the task, as in OGBench.

The reset options `qpos` and `qvel` start the body from a stored OGBench state. Give the two options together: one row for all environments, or a `(num_envs, n)` array with one row for each environment. `n` is the number of joint positions (2 for the point, 15 for the ant, 28 for the humanoid) for `qpos`, and the number of joint velocities (2, 14 and 27) for `qvel`. The reset draws its task and goal first. Then it writes the values and runs `mj_forward`, as OGBench's `set_state(qpos, qvel)` after `reset`. `output.prev_qpos` and `output.prev_qvel` hold the written values.

The maze classes take one seed for each row (`row_seeds`): `reset(seed=[5, 9, 11])` resets each environment with its own seed, which seeds both the environment's generator and its copy of NumPy's legacy RNG. A row seed is in `[0, 2**32)`, because NumPy's legacy RNG takes 32-bit seeds. An int seed `s` gives row `i` the seed `s + i`, as before.

### Maze physics

One call steps all the environments of a batch, and `simulation_backend` selects the physics:

| Value | Device | Physics | Agreement with OGBench |
|---|---|---|---|
| `"auto"` (default) | CPU | `mujoco.batch`, float64 | equal, bit for bit: state, observations, task outputs, resets and RNG streams |
| `"auto"` (default) | CUDA | `mujoco.batch`, float64 | equal, bit for bit |
| `"native"` | CPU or CUDA | `mujoco.batch`, float64 | equal, bit for bit |
| `"mjwarp"` | CUDA | MuJoCo Warp, float32 | equal resets, goals, tasks, teleports and RNG streams; approximate physics |

`"auto"` steps on `mujoco.batch` on every device. The default is the same at every batch size, so a seed gives the same trajectory at every batch size ([Physics backends](../performance-tuning.md#physics-backends)). The outputs are on the device of the environment. On CUDA, `mujoco.batch` moves the outputs and the state of a step to the device in one copy.

On CPU, `mujoco.batch` steps the physics on its own threads, and the step does its Torch operations on one thread. Idle Torch threads would otherwise keep the CPU cores busy while the `mujoco.batch` threads wait for them. The frames and the state do not change with the thread count.

```python
# CUDA only; needs the ogbench and mjwarp extras
import stable_envs as snv

with snv.AntMazeMediumNavigate(num_envs=64, device="cuda") as env:
    print(env.simulation_backend)  # native
```

MuJoCo Warp agrees with MuJoCo to float32 rounding on a step where no contact starts or stops. When contacts start or stop, the contact forces of the two solvers differ and the trajectories move apart. After 200 steps of smooth actions from the same state on 64 environments, the median distance between the `xy` positions of MuJoCo Warp and OGBench was:

| Body | Median `xy` distance after 200 steps |
|---|---|
| PointMaze | less than 1e-5 (largest: 0.13 after wall contacts) |
| AntMaze | 0.05 |
| HumanoidMaze | 0.23 (0.11 when only the start state is rounded to float32 in MuJoCo) |

A PointMaze agent that follows the OGBench subgoal oracle reaches the goal at the same step on both backends.

On MuJoCo Warp, PointMaze integrates with Euler, where OGBench uses RK4. The point's step moves the position by the action and sets the velocity to zero, so away from walls the two integrators give the same positions, and only the response to a wall contact differs: over 300 steps of smooth actions on 32 environments, the largest `xy` distance from OGBench was 0.13 (2e-5 with RK4). RK4 runs four forward passes in each substep, so the Euler step is about four times faster.

### Cube and Scene physics

`simulation_backend` picks the physics:

| Value | CPU device | CUDA device |
|---|---|---|
| `"auto"` (default) | `mujoco.batch` | `mujoco.batch` |
| `"native"` | `mujoco.batch` | `mujoco.batch` |
| `"mjwarp"` | error | [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) |

`"auto"` steps on `mujoco.batch` on every device. The default is the same at every batch size, so a seed gives the same trajectory at every batch size ([Physics backends](../performance-tuning.md#physics-backends)).

With two or more environments, `mujoco.batch` steps every environment in one native call on up to 8 threads. One environment steps on one `MjData` with OGBench's own `mj_step` calls. The step does the operations of OGBench's step in the same order: the end-effector controller and its inverse kinematics, the 25 `mj_step` substeps, `mj_rnePostConstraint` and the task's `post_step`. The state and the outputs equal OGBench's bit for bit, and a CUDA environment on `mujoco.batch` returns its state on CUDA. The default model has the OGBench physics, with a cube size of 0.02.

MuJoCo Warp steps the substeps of every environment in one captured CUDA graph, in float32, and one Warp kernel computes the controller and its inverse kinematics in float64. The state has the same fields as on CPU, and its physics fields hold the float32 values. On the scripted OGBench Cube oracle, each episode ends with the same success at the same first-success step as OGBench (see `tests/gpu/test_ogbench_manipulation_warp.py`). Over a few hundred steps, contacts can make the cube positions differ from OGBench.

MuJoCo Warp doesn't test the links of the Robotiq gripper against each other for contact. The pads keep their contacts with each other and with all other geoms. The linkage has one degree of freedom and the pads touch before two links can, so these pairs make no contacts in OGBench either, and the step is faster without their mesh-mesh tests.

The MuJoCo Warp step doesn't synchronize with the host. When a Scene cube leaves the workspace, OGBench puts it at a new position drawn from the environment's generator. The host draws the next two of these positions for each environment before the step, and the device uses them. The host draws again for an environment after it reads that the device used them, and then prints OGBench's message. If an environment needs a third position before that read, the device uses the second one again.

### Cube and Scene state

The Cube and Scene state has one leaf for each section and dtype, such as `physics/float64`. Each leaf holds the fields of its section side by side, for example `physics/qpos`, `physics/qvel` and `physics/mocap_pos`. Read and write a field by its name with `snv.get_field` and `snv.set_field`:

```python
import stable_envs as snv

with snv.make("OGBCube", num_envs=2) as env:
    state = env.reset(seed=0)
    qpos = snv.get_field(state, "physics/qpos")  # (2, 21) float64
    size = snv.get_field(state, "variation/current/cube/size")  # also "variation.current.cube.size"
```

A variation leaf name such as `cube.size` becomes the field path `cube/size`. `env.state_spec` and `describe()` list the leaves.

### Cube and Scene resets

A reset is the OGBench reset: resets, restores and variations run OGBench's own code on one OGBench object per environment, and the physics backend then loads the result. On Linux, a batch of two or more environments resets in up to `workers` [worker processes](../performance-tuning.md#worker-processes), which reset the environments at the same time. Set `worker_min_envs` to change the smallest batch that uses them. OGBench samples the task from NumPy's global RNG, and each environment in the batch keeps its own copy of that RNG in state (`rng/task`). A seeded reset seeds the copy the way `np.random.seed(seed)` would with that environment's seed, and an unseeded reset continues it. OGBench samples the two settling actions of a reset from an unseeded action space. stable-envs samples them from the seeded `rng/action` generator instead. Restoring a state therefore also fixes the next reset.

## Rendering

The analytic ray caster `raycast3d` draws the maze, the body and the floor from the state on CPU or CUDA. On CPU, the render uses the Torch thread count (`torch.set_num_threads`). It draws batches of fewer than 256 frames on one thread when the scene has no tracking light, which is the pixel scene (`ob_type="pixels"`).

In the state-observation scene, the light follows the centre of mass of the body. For the ant and the humanoid, MuJoCo kinematics on CPU gives the position of the light in each frame. On CPU, the state-observation scene draws the tracking light on the static pixels with Numba kernels that do all the frames of a render in one pass. The square roots and the powers of the light stay Torch operations on the same tensors as the Torch path, thus the frames are equal to the frames of the Torch path, byte for byte. Without Numba, the Torch path draws the light. The `ogbench` extra installs Numba.

### Cube and Scene render backends

The frames have the look of the OGBench pixel tasks `visual-cube-single-v0` and `visual-scene-v0`: the `front_pixels` camera, a purple gripper, a see-through arm and no goal cube.

The variation leaf `agent.opacity` sets the opacity of the arm. At the default value 0, the arm has the alphas of the OGBench pixel tasks. At 1, the arm is opaque, as in the OGBench state tasks and in swm's `swm/OGBCube-v0` and `swm/OGBScene-v0`. The variation leaf `target.opacity` shows the goal cube. At the default value 0, the goal cube is hidden, as in the OGBench pixel tasks. At 1, the goal cube has alpha 0.2, as with OGBench's `visualize_info=True` and in swm's environments. Set the leaves with `set_variation`, then call `reset`. Each value of `agent.opacity` and `target.opacity` compiles its own render model on the MJWarp backends.

| Device and setting | `backend="auto"` draws with | Frames |
|---|---|---|
| CPU | the MuJoCo rasterizer in Numba, as `backend="numba"` | differ from MuJoCo OpenGL; a draw of the same state gives the same frame each time, in any batch |
| CUDA, `supersample=1` | NVIDIA OpenGL | the driver can change a pixel by 1 or 2 levels (of 255) between two draws of the same state, and so can the OpenGL reference |
| CUDA, `supersample` 2 or more | two-pass MJWarp, as `backend="mjwarp_fidelity"` | can differ from MuJoCo in lighting and transparency |

- `backend="numba"` is the shared [MuJoCo rasterizer](../contributing/renderers.md#mujoco-rasterizer). It follows MuJoCo's OpenGL renderer: the same meshes and primitive tessellations, per-vertex lighting, the 4096 shadow map of the scene light, the floor texture with its mipmaps, the skybox, the see-through arm and 4 samples per pixel. It draws the arm meshes with one vertex per grid cell of 2 mm. On CPU, the first render after an install compiles the Numba kernels in about 1 to 2 minutes, and Numba keeps the compiled code in a cache for later processes. On CUDA, `backend="numba"` raises `ValueError`. `render_semantic(rows)` gives the segmentation and the planar depth of compact render rows.
- Without Numba, the CPU default is software OpenGL (`backend="opengl"`). The CUDA default at `supersample=1` is NVIDIA OpenGL.
- `backend="opengl"` draws the frames of the source. On CPU, these frames are bit-exact. On CUDA, the NVIDIA driver can change a pixel by 1 or 2 levels (of 255) between two draws of the same state, and so can the OpenGL reference.
- CPU OpenGL rendering refuses a hardware GL context. For `backend="opengl"`, configure [Mesa software OpenGL](../install.md#what-each-family-needs) before you import MuJoCo.
- The default `supersample` is 1 on every device. An explicit `supersample` argument keeps its value, and so does the sampling setting stored in a render state you pass in.
- `backend="mjwarp"` needs CUDA.
- On Linux, a batch of states draws in OpenGL [worker processes](../performance-tuning.md#worker-processes), at most `ogb_gl_workers`. On CPU, the workers start when there are at least 2 of them and at least as many states as workers. On CUDA, there is one worker for every 8 states, and the workers start from 16 states. On CPU, the frames are the same as from one process. On CUDA, each worker has its own OpenGL context, so the frames can differ from one process by the driver variation in the table above: a pixel can change by 1 level, and the mean squared difference was below 2e-3 (on the 0-255 scale) on RTX A5000 and A5500 hosts.
- `light.intensity`, `camera.angle_delta`, `cube.size` and Scene `lock_color` are per-world inputs to one MJWarp context per family. Changing them adds no contexts or compiled models.

## Variation

The maze [variation leaves](../tutorials/variation.md) set the colors of the body, the walls and the floor, the camera, the light and the body's `agent.scale`. Cube and Scene vary colors, the opacity of the arm and of the goal cube, the camera, the light, the cube size and the start and goal poses of the cube.

In Cube and Scene, the arm starts at the position OGBench samples. It starts at the [variation](../terms.md#variation) leaf `agent.ee_start_position` only when the reset options name this leaf, or when `set_variation` sets it to a non-default value.

The leaves `cube.start_position`, `cube.start_yaw`, `cube.goal_position` and `cube.goal_yaw` are the cube start pose and the cube target pose of a reset in `mode="data_collection"`. Their ranges are the OGBench sampling ranges. A leaf applies only when the reset options name it (in `variation` or `variation_values`), or when `set_variation` sets it to a non-default value. Then the reset puts the cube or the target at the value of the leaf. Each value that no leaf sets comes from the OGBench draw of the environment's `np_random`, so a reset that names no leaf is the OGBench reset. In Scene, when the OGBench draw gives another target (a button, the drawer, the window or the cube in the drawer), a target leaf changes the target to the cube. Then both target values come from the leaves, and the button, drawer and window targets stay as they were before the draw.

In `mode="task"`, the task sets the cube start and goal. A reset that names one of these leaves in `variation`, or that gives a value that is not the default in `variation_values`, raises `ValueError`. `set_variation` keeps such values in the variation, but a task-mode reset does not use them. To set the start and goal in task mode, use the reset options `task_info` or `qpos`.

A Cube reset without the `variation` option draws the cube pose leaves that `set_variation` did not set, in both modes. These drawn values do not move the cube or the target. The state holds the cube pose in `physics/qpos` and the target pose in `physics/mocap_pos` and `physics/mocap_quat`.

## Classes

### PointMaze

#### PointMazeMediumNavigate

<!-- env: PointMazeMediumNavigate -->

#### PointMazeMediumStitch

<!-- env: PointMazeMediumStitch -->

#### PointMazeLargeNavigate

<!-- env: PointMazeLargeNavigate -->

#### PointMazeLargeStitch

<!-- env: PointMazeLargeStitch -->

#### PointMazeGiantNavigate

<!-- env: PointMazeGiantNavigate -->

#### PointMazeGiantStitch

<!-- env: PointMazeGiantStitch -->

#### PointMazeTeleportNavigate

<!-- env: PointMazeTeleportNavigate -->

#### PointMazeTeleportStitch

<!-- env: PointMazeTeleportStitch -->

### AntMaze

#### AntMazeMediumNavigate

<!-- env: AntMazeMediumNavigate -->

#### AntMazeMediumStitch

<!-- env: AntMazeMediumStitch -->

#### AntMazeMediumExplore

<!-- env: AntMazeMediumExplore -->

#### AntMazeLargeNavigate

<!-- env: AntMazeLargeNavigate -->

#### AntMazeLargeStitch

<!-- env: AntMazeLargeStitch -->

#### AntMazeLargeExplore

<!-- env: AntMazeLargeExplore -->

#### AntMazeGiantNavigate

<!-- env: AntMazeGiantNavigate -->

#### AntMazeGiantStitch

<!-- env: AntMazeGiantStitch -->

#### AntMazeTeleportNavigate

<!-- env: AntMazeTeleportNavigate -->

#### AntMazeTeleportStitch

<!-- env: AntMazeTeleportStitch -->

#### AntMazeTeleportExplore

<!-- env: AntMazeTeleportExplore -->

### HumanoidMaze

#### HumanoidMazeMediumNavigate

<!-- env: HumanoidMazeMediumNavigate -->

#### HumanoidMazeMediumStitch

<!-- env: HumanoidMazeMediumStitch -->

#### HumanoidMazeLargeNavigate

<!-- env: HumanoidMazeLargeNavigate -->

#### HumanoidMazeLargeStitch

<!-- env: HumanoidMazeLargeStitch -->

#### HumanoidMazeGiantNavigate

<!-- env: HumanoidMazeGiantNavigate -->

#### HumanoidMazeGiantStitch

<!-- env: HumanoidMazeGiantStitch -->

### Manipulation

#### OGBCube

The arm moves one cube to a goal pose. This is the OGBench `cube-single` task, and the constructor argument `reward_task_id` picks the evaluation task the reward uses.

<!-- env: OGBCube -->

#### OGBScene

The scene has a cube, a drawer, a window and two button locks. The agent changes the objects to match a goal configuration. A locked object stays in place until the agent presses its button.

<!-- env: OGBScene -->

#### OGBench options of Cube and Scene

`OGBCube` and `OGBScene` take these OGBench constructor arguments, with the OGBench defaults:

| Argument | Default | Effect |
| --- | --- | --- |
| `mode` | `"task"` | `"data_collection"` resets as the OGBench data-collection mode: random start poses, a target drawn at reset, success on that target only, and no goal. `reward_task_id` must then be None. |
| `terminate_at_goal` | `True` | With `False`, `terminated` is always False. |
| `success_timing` | `"post"` | With `"pre"`, `reward`, `success` and `terminated` are those of the state before the action. The OGBench single-task environments use `"pre"`. |
| `permute_blocks` | `True` | Permute the cubes at a task-mode reset. One cube gives the same reset for both values. |
| `use_oracle_rep` | `False` | With `True`, the goal observation is the OGBench oracle representation. |
| `physics_timestep`, `control_timestep` | `0.002`, `0.05` | The control timestep must be an integer multiple of the physics timestep. |

`env_type` accepts only `"single"` for Cube and `"scene"` for Scene. Cells with more cubes are not supported yet.

`reset` takes these options:

- `task_id`: an OGBench task from 1 to 5, one for the batch or one for each row.
- `task_info`: an OGBench task dictionary, one for the batch, a list with one for each row, or one dictionary whose arrays have a leading batch axis. Success is the OGBench success: a cube is at its goal when its position is at most 0.04 from the goal position.
- `qpos` and `qvel`, and for Scene `button_states`: a stored OGBench state, one for the batch or one row for each row. The reset draws its task and goal, then runs the OGBench `set_state`, `pre_step`, `mj_forward` and `post_step`. Success is False after the reset.
- `variation` and `variation_values` with the cube pose leaves, in `mode="data_collection"` only: see [Variation](#variation).

`reset(seed=...)` also takes one seed for each row. `source_info(state)` has the key `observation`, the state vector of the OGBench `compute_observation` with `ob_type="states"`.

## Limitations

- Cube and Scene are compared with frames from MuJoCo's OpenGL renderer on the model stable-envs compiles, not with a default OGBench install. The [fidelity record](../environments.md#comparison-with-the-upstream-library) of the NVIDIA OpenGL path compares two stable-envs OpenGL instances with the same compiled appearance.
- With `supersample` 2 or more, MJWarp draws the CUDA frames. It is measured against the same stable-envs OpenGL path, but `visual_fidelity` holds only the values of `backend="opengl"`.
- `HumanoidMazeGiantNavigate` on CUDA isn't reproducible across processes on at least one GPU.
- MuJoCo Warp orders contacts with atomic operations, so two runs from one state can differ by rounding. Use `simulation_backend="native"` when you need results equal to OGBench.
- The default CPU `numba` frames differ from the `backend="opengl"` frames that `visual_fidelity` records. Only `backend="opengl"` gives the frames of the source.
- After a step, a Cube frame shows the cube at the position of the last physics substep. OGBench's Cube step doesn't update the derived positions after its last substep, so an OGBench frame shows the cube one substep behind. After steps, the mean squared difference from OGBench's frames was 1 to 2.3 (on the 0-255 scale). Scene frames don't have this difference.

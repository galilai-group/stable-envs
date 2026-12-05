# Fetch

A Fetch arm with seven joints and a parallel gripper works on a table: it moves the gripper to a goal, or pushes, slides or picks up an object. These are the Fetch tasks of [Gymnasium-Robotics](https://robotics.farama.org/envs/fetch/) ([Plappert et al., 2018](https://arxiv.org/abs/1802.09464)), in 12 classes that follow the stable-worldmodel wrappers. `mujoco.batch` steps the batch in one call on every device, and MuJoCo Warp steps it on CUDA with `simulation_backend="mjwarp"`. A Numba rasterizer, MuJoCo OpenGL or MJWarp draws the [frames](../terms.md#frame).

```python
# needs the robotics extra
import stable_envs as snv

with snv.FetchPush(num_envs=8, device="cpu") as env:
    state = env.reset(seed=0)
    print(env.render().shape)      # torch.Size([8, 480, 480, 3])
```

## Install

Fetch needs `mujoco<3.12`. Install the `robotics` extra in an environment of its own. CUDA also needs the `mjwarp` extra; see [what each family needs](../install.md#what-each-family-needs) for both setups.

These classes default to `device="cpu"`. Pass `device="cuda"` for the CUDA path.

## Task

The action has four values in [-1, 1]: the first three move the gripper in x, y and z, and the fourth opens or closes the gripper.

A task succeeds when the gripper (Reach) or the block (Push, Slide, PickAndPlace) is within 5 cm of the goal, and the step output reports it as `success`.

The step outputs also have Gymnasium-Robotics' goal-conditioned observation, in float64:

- `observation`: 10 values for Reach (gripper position, finger positions, gripper velocity and finger velocities) and 25 values for the tasks with an object (also the object position, its position relative to the gripper, its rotation as Euler angles, and its linear and angular velocities).
- `achieved_goal`: the gripper position (Reach) or the object position.
- `desired_goal`: the goal position.

`env.source_info(state)` gives the same three keys for each row of a state, and `is_success`, the key of the source's step info. It computes them from the state only. For Reach, Push and Slide, and for the state of a reset, the values equal the source bit for bit. After a PickAndPlace step, the source reads the positions at the start of the last substep, so `source_info` computes these positions back from the state, and its values equal the source up to rounding (about 1e-15). The step outputs of the CPU batch and of `"source"` equal the source bit for bit for every task.

An episode is truncated after 50 steps, as in the registered Gymnasium-Robotics tasks. The `max_episode_steps` constructor argument changes this limit, as `gymnasium.make(..., max_episode_steps=...)` does.

Each task comes in three classes:

- `Fetch<Task>` uses the sparse reward, which is 0 at the goal and -1 otherwise.
- `Fetch<Task>Dense` uses the dense reward, the negative distance to the goal.
- `Fetch<Task>Dict` has the same task and reward as `Fetch<Task>`, and its name matches the stable-worldmodel id `swm/Fetch<Task>Dict-v3`.

`env.compute_reward(achieved_goal, desired_goal, info)` gives the reward of gymnasium-robotics' `compute_reward` for goals of any leading batch shape: `-(d > 0.05)` in float32 for `Fetch<Task>` and `Fetch<Task>Dict`, and `-d` for `Fetch<Task>Dense`, where `d` is the distance between the two goals. It does not read `info`. Goal relabelling, such as hindsight experience replay, calls it with the relabelled goals. NumPy goals give a NumPy array, and tensors give a tensor on the same device.

## Simulation

`simulation_backend` picks the physics when you construct the environment:

| Value | CPU device | CUDA device |
|---|---|---|
| `"auto"` (default) | CPU batch | CPU batch |
| `"native"` | CPU batch | CPU batch |
| `"mjwarp"` | error | [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) |
| `"source"` | Gymnasium-Robotics' `step`, one environment at a time | the same |

The [state](../terms.md#state) has three tensors: `fetch_state.physics.float64` (`qpos`, `qvel`, `time`, `warmstart`, `controller.position`, `controller.quaternion`, `mocap.position` and `mocap.quaternion`), `fetch_state.task.float64` (`task.initial_gripper_xpos`, `goal`, `task.initial_object_position`, `task.initial_object_angle` and `task.camera_angle_delta`) and `fetch_state.host.int64` (`lifecycle.elapsed_steps` and the `rng.*` words). Read a field by name with `snv.get_field(state, "qpos")`.

`controller.position` and `controller.quaternion` are the gripper pose that the next step adds the action to. `mocap.position` and `mocap.quaternion` are the mocap target, as Gymnasium-Robotics keeps it in `data.mocap_pos` and `data.mocap_quat`. After a reset, the target is at the world origin with the identity rotation. After a step, it is the gripper pose before the step plus the action offset, and the quaternion is not normalized. The physics does not read the target from the state, because each step sets it again before it steps. The frames draw the translucent mocap markers at the target.

The task fields keep the values that the reset of the episode drew: `task.initial_gripper_xpos` is the point from which the reset samples the object and goal positions, `goal` is the goal position, `task.initial_object_position` is the object start position and `task.initial_object_angle` is the rotation in radians about the vertical axis that the reset option `block.angle` set, or zero when the reset kept the registered start orientation (the classes with an object), and `task.camera_angle_delta` is the camera offset of the reset option `camera.angle_delta`, or zero.

`"auto"` steps on the CPU batch on every device. On CUDA, one copy moves the results to the device. The default is the same at every batch size, so a seed gives the same trajectory at every batch size ([Physics backends](../performance-tuning.md#physics-backends)).

The CPU batch runs Gymnasium-Robotics' step for every environment in one call: the action scaling, the mocap target and the gripper controls on arrays, then 20 MuJoCo substeps for every environment in `mujoco.batch`, then the reward and the 50-step time limit on arrays. Without `mujoco.batch` in the installed MuJoCo, up to 8 threads call `mj_step`, and each thread takes the next environment from one shared queue when it completes its last one. A thread that is slower than the others then steps fewer environments. Resets draw the object and goal positions from each environment's PCG64 stream, as Gymnasium-Robotics does. The [state](../terms.md#state) and the step outputs equal Gymnasium-Robotics' bit for bit on the same MuJoCo version, and a CUDA environment on the CPU batch returns its state on CUDA. With `"source"`, a batch of at least `worker_min_envs` environments steps in up to `workers` [worker processes](../performance-tuning.md#worker-processes) on Linux with at least four CPUs, and otherwise in one process on up to `fetch_threads` threads.

MuJoCo Warp steps every environment in float32, with the 20 substeps of a step in one captured CUDA graph and no host synchronization. A step takes about the same time for any batch up to a few hundred environments, so MuJoCo Warp is faster than the CPU batch only for large batches. Its resets draw the same starts and goals as the CPU batch. MuJoCo Warp doesn't support the source model as it is, so the model has two changes:

- Push, PickAndPlace and Reach turn off multi-contact and native collision detection, and keep the 1 mm contact margin of the robot geoms.
- Slide replaces the cylinder puck with a 24-sided prism of the same size and inertia, and sets the contact margins to 0. MuJoCo Warp makes one contact for each cylinder pair, and with one contact the puck sinks into the table.

A scripted controller ran 200 steps on Gymnasium-Robotics, and its actions were replayed on MuJoCo Warp. Over 32 episodes per task, the replay reached the source task outcome in 32 Reach, 30 Push, 30 Slide and 32 PickAndPlace episodes.

## Rendering

On CPU, `backend="auto"` (the default) and `backend="numba"` draw the frames at the requested size with a compiled Numba rasterizer that follows MuJoCo's OpenGL renderer: the same meshes and primitive tessellations, per-vertex lighting with the headlight, 4 samples per pixel, the skybox, and the translucent mocap markers and arm blended after the opaque scene. Its frames differ from Gymnasium-Robotics' frames only at some edges and by rounding. For the same states after a reset and after up to 49 steps, the mean squared error per frame at 480 pixels is about 0.05 on average and below 0.09 on the 0-255 scale. The first render after an install compiles the rasterizer in about 30 s, and Numba caches the result for later processes. Without Numba, `backend="auto"` uses MuJoCo OpenGL.

`render_semantic(rows)` gives the segmentation and the planar depth of compact render rows on CPU, with the goal as the site `target0` of the Gymnasium-Robotics model. The shared [MuJoCo rasterizer](../contributing/renderers.md#mujoco-rasterizer) computes them from the OpenGL render model.

`backend="opengl"` draws with MuJoCo OpenGL, as Gymnasium-Robotics does. On CPU it needs a software OpenGL backend and gives the source frames, except for the float32 rounding of the poses in the render rows: the mean squared error per frame is below 0.005. On CUDA, MJWarp draws the frames by default, and `backend="opengl"` draws them with NVIDIA OpenGL instead.

On Linux, a CPU batch of at least `render_worker_min_rows` [states](../terms.md#state) drawn with `backend="opengl"` uses up to `render_workers` [worker processes](../performance-tuning.md#worker-processes), each with its own OpenGL context, and gives the same frames as one process.

## Variation

Every class has [variation leaves](../tutorials/variation.md) for the colors of the arm, the table, the floor, the sky and the goal, plus `camera.*`, `light.diffuse` and `rendering.transparent_arm`. The classes with an object also have `object.color` and `block.mass`, and `block.mass` changes the dynamics.

The reset option `camera.angle_delta` has no visual effect, as in the source: the source moves the fixed cameras of the model, and Gymnasium-Robotics draws with its free camera. As every source visual leaf does, the option replaces the table, floor and object materials with their geom colors. The state keeps its value in `task.camera_angle_delta`.

## Classes

### Reach

The agent moves the gripper to a goal position in the air. The table has no block.

#### FetchReach

<!-- env: FetchReach -->

#### FetchReachDense

<!-- env: FetchReachDense -->

#### FetchReachDict

<!-- env: FetchReachDict -->

### Push

The agent pushes a block across the table to a goal position on the table. The gripper stays closed.

#### FetchPush

<!-- env: FetchPush -->

#### FetchPushDense

<!-- env: FetchPushDense -->

#### FetchPushDict

<!-- env: FetchPushDict -->

### Slide

The goal is out of the arm's reach on a long table with low friction. The agent hits a puck so that it slides to the goal.

#### FetchSlide

<!-- env: FetchSlide -->

#### FetchSlideDense

<!-- env: FetchSlideDense -->

#### FetchSlideDict

<!-- env: FetchSlideDict -->

### PickAndPlace

The agent grasps a block and moves it to a goal position. The goal can be on the table or in the air.

#### FetchPickAndPlace

<!-- env: FetchPickAndPlace -->

#### FetchPickAndPlaceDense

<!-- env: FetchPickAndPlaceDense -->

#### FetchPickAndPlaceDict

<!-- env: FetchPickAndPlaceDict -->

## Limitations

- MJWarp has no alpha blending, so it leaves out the translucent mocap markers (the 1 cm cube and three crosshair bars). The Numba rasterizer and OpenGL draw them at the mocap target of the state, as Gymnasium-Robotics does.
- On MuJoCo Warp, two steps from the same state can differ in the last bits, because MuJoCo Warp sums contact forces with atomic operations. The puck of Slide slides freely, so small differences grow: after 200 replayed steps its mean position differs from the source by 10 cm, while an action noise of 1e-6 on the CPU source alone moves it by 3.3 cm.
- The default CPU frames differ from the source frames at some edges and by rounding. `backend="opengl"` on CPU gives the frames of the source, up to the float32 rounding of the render rows.
- `sky.color` at its default draws the registered gradient skybox, which the official wrapper's single-color `background.color` can't express.
